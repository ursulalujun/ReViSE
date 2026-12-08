"""VLM dataset adapters for co-training.

Supports LLaVA-style JSON manifests with image or video inputs.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import random
import re
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from revise.data import image_utils

if TYPE_CHECKING:
    PaliGemmaConversationTokenizer = Any

try:
    import orjson

    _HAS_ORJSON = True
except ImportError:
    _HAS_ORJSON = False

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conversation parsing utilities
# ---------------------------------------------------------------------------

_MEDIA_TAG_PATTERN = re.compile(r"</?(image|video)>", flags=re.IGNORECASE)


def _load_json(path: str) -> list:
    """Load JSON/JSONL, using orjson if available for ~5-10x speedup."""
    if _HAS_ORJSON:
        with open(path, "rb") as f:
            data = f.read()
        if path.endswith(".jsonl"):
            return [orjson.loads(line) for line in data.split(b"\n") if line.strip()]
        return orjson.loads(data)
    with open(path, encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def parse_sampling_ratio(strategy: str | None) -> float:
    """Parse sampling_strategy string into a ratio (0, 1].

    Used as a weight multiplier in the task scheduler so that large
    datasets with e.g. ``"random:10%"`` get 0.1x weight instead of
    being subsampled at load time. All data is loaded; the scheduler
    controls how often each source is visited (genie 9c59f1e refactor).
    """
    if strategy is None:
        return 1.0
    normalized = strategy.strip().lower()
    if normalized == "all":
        return 1.0
    match = re.fullmatch(r"random:(\d+(?:\.\d+)?)%", normalized)
    if match is None:
        logger.warning(
            "Unknown sampling strategy '%s', treating as weight=1.0.", strategy
        )
        return 1.0
    return float(match.group(1)) / 100.0


# ---------------------------------------------------------------------------
# Load-time sampling strategy
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SamplingSpec:
    """Parsed ``sampling_strategy`` for load-time static cropping."""

    mode: str  # all / first / end / random
    value: float | int | None
    is_percent: bool


_SAMPLING_MODES = frozenset({"all", "first", "end", "random"})
# Compat form without a colon, e.g. ``random10%`` -> ``random:10%``.
_COMPAT_PATTERN = re.compile(
    r"(first|end|random)(\d+(?:\.\d+)?)(%?)$", flags=re.IGNORECASE
)


def parse_sampling_strategy(strategy: str | None) -> SamplingSpec:
    """Parse a ``sampling_strategy`` string into a :class:`SamplingSpec`.

    Unlike :func:`parse_sampling_ratio` (which yields a scheduler weight and
    keeps all records), this drives *load-time static cropping*. Supported forms::
        all
        first:N     first:N%
        end:N       end:N%
        random:N    random:N%
        random10%   (colon-less compat form)

    Illegal strategies raise ``ValueError`` rather than silently falling back
    to ``all`` — silent fallback risks training on the wrong subset.
    """
    if strategy is None:
        return SamplingSpec(mode="all", value=None, is_percent=False)
    normalized = strategy.strip().lower()
    if normalized in {"", "all"}:
        return SamplingSpec(mode="all", value=None, is_percent=False)

    if ":" in normalized:
        mode, _, number = normalized.partition(":")
        mode = mode.strip()
    else:
        compat = _COMPAT_PATTERN.fullmatch(normalized)
        if compat is None:
            raise ValueError(f"Invalid sampling_strategy: {strategy!r}")
        mode = compat.group(1)
        number = compat.group(2) + compat.group(3)

    if mode not in _SAMPLING_MODES or mode == "all":
        raise ValueError(f"Invalid sampling_strategy: {strategy!r}")

    number = number.strip()
    is_percent = number.endswith("%")
    if is_percent:
        number = number[:-1]
    try:
        value: float | int = float(number) if is_percent else int(number)
    except ValueError as exc:
        raise ValueError(f"Invalid sampling_strategy: {strategy!r}") from exc
    if value < 0:
        raise ValueError(f"Invalid sampling_strategy: {strategy!r}")

    return SamplingSpec(mode=mode, value=value, is_percent=is_percent)


def _resolve_sampling_count(n: int, spec: SamplingSpec) -> int:
    """Resolve the number of records to keep, clamped to ``[0, n]``."""
    if spec.mode == "all" or spec.value is None:
        return n
    if spec.is_percent:
        count = math.ceil(float(spec.value) * n / 100.0)
    else:
        count = int(spec.value)
    return max(0, min(n, count))


def apply_sampling_strategy(
    records: list, strategy: str | None, *, rng: random.Random
) -> list:
    """Statically crop ``records`` according to ``strategy``.

    ``random`` picks a subset with the given ``rng`` then re-sorts the selected
    indices, so a random subset is chosen while the original JSON order is kept
    for easier debugging.
    """
    spec = parse_sampling_strategy(strategy)
    n = len(records)
    if spec.mode == "all":
        return records
    k = _resolve_sampling_count(n, spec)
    if spec.mode == "first":
        return records[:k]
    if spec.mode == "end":
        return records[-k:] if k > 0 else []
    if spec.mode == "random":
        indices = list(range(n))
        rng.shuffle(indices)
        selected = sorted(indices[:k])
        return [records[i] for i in selected]
    raise AssertionError(spec.mode)


def _normalize_chat_role(role: str | None) -> str:
    """Normalize heterogeneous role names to {'user', 'assistant'}."""
    if role is None:
        return "user"
    lowered = role.strip().lower()
    if lowered in {"human", "user"}:
        return "user"
    if lowered in {"gpt", "assistant", "bot"}:
        return "assistant"
    return lowered


def _strip_media_tokens(text: str) -> str:
    """Remove media placeholders used in multimodal chat corpora."""
    cleaned = _MEDIA_TAG_PATTERN.sub(" ", text)
    cleaned = cleaned.replace("\r", " ").strip()
    return re.sub(r"\s+", " ", cleaned)


@dataclasses.dataclass(frozen=True)
class _ConversationUnit:
    """One supervision unit for VLM SFT."""

    context: list[dict[str, str]]
    assistant_text: str


def _expand_conversation_units(
    conversations: Sequence[dict[str, str]] | None,
    *,
    expand_assistant_turns: bool = True,
) -> list[_ConversationUnit]:
    """Expand one conversation into supervision units.

    Every assistant turn becomes one training unit; ``expand_assistant_turns``
    only controls how much prior context each unit carries:

      * ``True``  — context is the full preceding history (multi-turn context),
        so a k-th round unit sees all earlier rounds.
      * ``False`` — context is only the user turn(s)

    Fallback: if malformed/ambiguous (no valid unit produced), keep only the
    first valid user→assistant pair.
    """
    if not conversations:
        return []

    normalized: list[dict[str, str]] = []
    for turn in conversations:
        role = _normalize_chat_role(turn.get("from"))
        raw_value = turn.get("value", "")
        if not isinstance(raw_value, str):
            raw_value = str(raw_value) if raw_value is not None else ""
        text = _strip_media_tokens(raw_value)
        if not text:
            continue
        if role not in {"user", "assistant"}:
            continue
        normalized.append({"role": role, "text": text})

    if not normalized:
        return []

    # Each assistant turn becomes one supervision unit.
    expanded: list[_ConversationUnit] = []
    boundary = 0  # start index of the current history-free context window
    for i, turn in enumerate(normalized):
        if turn["role"] != "assistant":
            continue
        context = normalized[:i] if expand_assistant_turns else normalized[boundary:i]
        boundary = i + 1
        # Require context to end at a user turn for unambiguous supervision.
        if context and context[-1]["role"] == "user":
            expanded.append(
                _ConversationUnit(context=context, assistant_text=turn["text"])
            )
    if expanded:
        return expanded

    # Fallback: first valid user→assistant pair only.
    for i in range(len(normalized) - 1):
        if normalized[i]["role"] != "user":
            continue
        for j in range(i + 1, len(normalized)):
            if normalized[j]["role"] == "assistant":
                return [
                    _ConversationUnit(
                        context=normalized[:j], assistant_text=normalized[j]["text"]
                    )
                ]
    return []


def compute_qwen_style_frame_indices(
    num_frames: int,
    *,
    fps: float,
    min_frames: int,
    max_frames: int,
    source_fps: float | None = None,
    frame_factor: int = 2,
) -> np.ndarray:
    """Compute uniform frame indices using a Qwen-style policy."""
    if num_frames <= 0:
        return np.zeros((0,), dtype=np.int64)

    if source_fps is None or source_fps <= 1e-6:
        source_fps = 30.0
    duration = num_frames / source_fps
    target = int(round(duration * fps))
    target = max(min_frames, min(max_frames, target))
    target = max(1, min(target, num_frames))

    if frame_factor > 1:
        # Align to frame factor while still keeping >=1 frame.
        aligned = max(frame_factor, (target // frame_factor) * frame_factor)
        if aligned <= num_frames:
            target = aligned

    return np.linspace(0, num_frames - 1, num=target, dtype=np.int64)


# ---------------------------------------------------------------------------
# Dataset classes
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class VlmSourceConfig:
    """One VLM source entry from a manifest file."""

    source_name: str
    json_path: str
    data_root: str
    sampling_strategy: str = "all"
    source_fps: float | None = None
    coordinate_annotation: CoordinateAnnotation | None = None


_COORDINATE_ANNOTATION_TYPES = frozenset({"bbox", "point", "trace"})


@dataclasses.dataclass(frozen=True)
class CoordinateAnnotation:
    """Source contract for labels expressed in original-image coordinates.

    The supported source format is normalized ``[0, 1000]`` coordinates in a
    single original image. Labels are dynamically projected into the
    letterboxed image and remain normalized integer coordinates in
    ``[0, 1000]``.
    """

    kind: str
    output_scale: int = 1000

    def __post_init__(self) -> None:
        if self.kind not in _COORDINATE_ANNOTATION_TYPES:
            raise ValueError(
                "coordinate_annotation.type must be one of "
                f"{sorted(_COORDINATE_ANNOTATION_TYPES)}, got {self.kind!r}."
            )
        if self.output_scale <= 0:
            raise ValueError(
                "coordinate_annotation output_scale must be positive, got "
                f"{self.output_scale}."
            )


@dataclasses.dataclass(frozen=True)
class _UnitRecord:
    record_id: str
    source_name: str
    data_root: str
    media_type: str
    media_path: str | list[str]
    context: list[dict[str, str]]
    assistant_text: str
    source_fps: float | None
    coordinate_annotation: CoordinateAnnotation | None


def _resolve_source_name(entry: dict[str, Any], index: int) -> str:
    if isinstance(entry.get("name"), str) and entry["name"].strip():
        return entry["name"].strip()
    json_path = str(entry.get("json_path", ""))
    return Path(json_path).stem if json_path else f"vlm_source_{index}"


def _parse_coordinate_annotation(
    entry: dict[str, Any], source_name: str
) -> CoordinateAnnotation | None:
    raw_annotation = entry.get("coordinate_annotation")
    if raw_annotation is None:
        return None
    if not isinstance(raw_annotation, dict):
        raise ValueError(
            f"VLM source={source_name}: coordinate_annotation must be a mapping."
        )

    kind = raw_annotation.get("type")
    if not isinstance(kind, str):
        raise ValueError(
            f"VLM source={source_name}: coordinate_annotation.type must be a string."
        )
    input_space = raw_annotation.get("input_space")
    reference = raw_annotation.get("reference")
    if input_space != "normalized_0_1000" or reference != "original_image":
        raise ValueError(
            f"VLM source={source_name}: only "
            "input_space='normalized_0_1000' with "
            "reference='original_image' is supported, got "
            f"input_space={input_space!r}, reference={reference!r}."
        )
    return CoordinateAnnotation(kind=kind)


def load_vlm_manifest(manifest_path: str) -> list[VlmSourceConfig]:
    """Load a VLM manifest YAML and return a list of source configs."""
    with open(manifest_path, encoding="utf-8") as f:
        manifest = yaml.safe_load(f)

    datasets = manifest.get("datasets", [])
    if not isinstance(datasets, list):
        raise ValueError("Invalid VLM manifest: `datasets` should be a list.")

    parsed: list[VlmSourceConfig] = []
    for i, entry in enumerate(datasets):
        json_path = str(entry.get("json_path", "")).strip()
        data_root = str(entry.get("data_root", "")).strip()
        if not json_path:
            continue
        strategy = str(entry.get("sampling_strategy", "all"))
        source_name = _resolve_source_name(entry, i)
        coordinate_annotation = _parse_coordinate_annotation(entry, source_name)
        source_fps = None
        if "fps" in entry:
            source_fps = float(entry["fps"])
        parsed.append(
            VlmSourceConfig(
                source_name=source_name,
                json_path=json_path,
                data_root=data_root,
                sampling_strategy=strategy,
                source_fps=source_fps,
                coordinate_annotation=coordinate_annotation,
            )
        )
    return parsed


def _coordinate_error(record_id: str, message: str) -> ValueError:
    return ValueError(f"VLM coordinate annotation record={record_id}: {message}")


def _as_source_coordinate(value: Any, *, record_id: str, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _coordinate_error(
            record_id,
            f"{field_name} must be a finite numeric coordinate, got {value!r}.",
        )
    coordinate = float(value)
    if not math.isfinite(coordinate) or not 0.0 <= coordinate <= 1000.0:
        raise _coordinate_error(
            record_id,
            f"{field_name} must be within [0, 1000], got {value!r}.",
        )
    return coordinate


def _as_source_point(
    value: Any, *, record_id: str, field_name: str
) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise _coordinate_error(
            record_id,
            f"{field_name} must be a [x, y] list, got {value!r}.",
        )
    return (
        _as_source_coordinate(
            value[0], record_id=record_id, field_name=f"{field_name}[0]"
        ),
        _as_source_coordinate(
            value[1], record_id=record_id, field_name=f"{field_name}[1]"
        ),
    )


def _parse_coordinate_payload(
    assistant_text: str,
    annotation: CoordinateAnnotation,
    *,
    record_id: str,
) -> dict[str, Any] | list[Any]:
    try:
        payload = json.loads(assistant_text)
    except json.JSONDecodeError as exc:
        raise _coordinate_error(
            record_id, "assistant text must be valid JSON."
        ) from exc

    # The source prompts explicitly permit [] when no target is visible. It is
    # independent of image geometry and therefore remains unchanged.
    if payload == []:
        return payload
    if not isinstance(payload, dict):
        raise _coordinate_error(
            record_id,
            f"assistant JSON must be an object or [], got {type(payload).__name__}.",
        )

    if annotation.kind == "point":
        _as_source_point(payload.get("point"), record_id=record_id, field_name="point")
    elif annotation.kind == "bbox":
        bbox = payload.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise _coordinate_error(
                record_id,
                f"bbox must be an [x1, y1, x2, y2] list, got {bbox!r}.",
            )
        _as_source_point(bbox[:2], record_id=record_id, field_name="bbox[:2]")
        _as_source_point(bbox[2:], record_id=record_id, field_name="bbox[2:]")
    else:
        path = payload.get("path")
        if not isinstance(path, list) or not path:
            raise _coordinate_error(
                record_id,
                f"path must be a non-empty [[x, y], ...] list, got {path!r}.",
            )
        for index, point in enumerate(path):
            _as_source_point(point, record_id=record_id, field_name=f"path[{index}]")
    return payload


def _project_source_point(
    point: tuple[float, float],
    geometry: image_utils.ResizeWithPadGeometry,
    output_scale: int,
) -> list[int]:
    source_x, source_y = point
    projected_x = (
        source_x / output_scale * geometry.resized_width + geometry.pad_left
    ) / geometry.target_width
    projected_y = (
        source_y / output_scale * geometry.resized_height + geometry.pad_top
    ) / geometry.target_height
    return [
        int(round(projected_x * output_scale)),
        int(round(projected_y * output_scale)),
    ]


def _resize_coordinate_annotation(
    assistant_text: str,
    annotation: CoordinateAnnotation,
    geometry: image_utils.ResizeWithPadGeometry,
    *,
    record_id: str,
) -> str:
    payload = _parse_coordinate_payload(
        assistant_text,
        annotation,
        record_id=record_id,
    )
    if payload == []:
        return assistant_text

    if annotation.kind == "point":
        payload["point"] = _project_source_point(
            _as_source_point(payload["point"], record_id=record_id, field_name="point"),
            geometry,
            annotation.output_scale,
        )
    elif annotation.kind == "bbox":
        bbox = payload["bbox"]
        payload["bbox"] = [
            *_project_source_point(
                _as_source_point(bbox[:2], record_id=record_id, field_name="bbox[:2]"),
                geometry,
                annotation.output_scale,
            ),
            *_project_source_point(
                _as_source_point(bbox[2:], record_id=record_id, field_name="bbox[2:]"),
                geometry,
                annotation.output_scale,
            ),
        ]
    else:
        path = payload["path"]
        payload["path"] = [
            _project_source_point(
                _as_source_point(
                    point, record_id=record_id, field_name=f"path[{index}]"
                ),
                geometry,
                annotation.output_scale,
            )
            for index, point in enumerate(path)
        ]

    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def build_vlm_inline_messages(
    record: _UnitRecord, images: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Build a ``conversations`` already carry inline PIL images.

    ret data as:
    [
        {"role": "user", "content": [
            {"type": "image", "image": <PIL.Image>},
            {"type": "text",  "text": "What is the man doing?"}
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "He is riding a bicycle."}
        ]}
    ]
    """
    # Loaded views are HWC uint8 (or resized) arrays; wrap as PIL directly.
    pil_images = [Image.fromarray(np.asarray(v)) for v in images.values()]

    turns = [{"role": t["role"], "text": t["text"]} for t in record.context]
    turns.append({"role": "assistant", "text": record.assistant_text})

    conversations: list[dict[str, Any]] = []
    first_user_done = False
    for turn in turns:
        role = turn["role"]
        text = turn["text"]
        if role == "user" and not first_user_done:
            content: list[dict[str, Any]] = [
                {"type": "image", "image": img} for img in pil_images
            ]
            content.append({"type": "text", "text": text})
            conversations.append({"role": "user", "content": content})
            first_user_done = True
        else:
            conversations.append(
                {"role": role, "content": [{"type": "text", "text": text}]}
            )

    # Degenerate case: no user turn seen — attach images to a synthetic
    # empty user turn so the processor still receives them.
    if not first_user_done:
        conversations.insert(
            0,
            {
                "role": "user",
                "content": [{"type": "image", "image": img} for img in pil_images]
                + [{"type": "text", "text": ""}],
            },
        )
    return conversations


class VlmSourceDataset(Dataset):
    """Single-source VLM dataset loaded from a LLaVA-style JSON file."""

    def __init__(
        self,
        source: VlmSourceConfig,
        *,
        tokenizer: PaliGemmaConversationTokenizer | None = None,
        image_size: tuple[int, int] | None = None,
        state_dim: int = 32,
        video_fps: float = 2.0,
        video_min_frames: int = 4,
        video_max_frames: int = 8,
        expand_assistant_turns: bool = True,
        seed: int = 42,
        load_time_sampling: bool = False,
        pack_inline_image_conversations: bool = False,
    ):
        self._source = source
        self._tokenizer = tokenizer
        self._image_size = image_size
        self._state_dim = state_dim
        self._video_fps = video_fps
        self._video_min_frames = video_min_frames
        self._video_max_frames = video_max_frames
        self._expand_assistant_turns = expand_assistant_turns
        self._pack_inline = pack_inline_image_conversations
        self._seed = seed
        self._rng = random.Random(seed)
        self._records: list[_UnitRecord] = []
        self._skip_count = 0
        self._load_time_sampling = load_time_sampling
        if source.coordinate_annotation is not None and image_size is None:
            raise ValueError(
                f"VLM source={source.source_name}: coordinate_annotation requires "
                "an explicit image_size so label geometry is known."
            )
        # In merge mode records are cropped at load time,
        # so the scheduler must NOT also down-weight this source
        self._sampling_ratio = (
            1.0
            if load_time_sampling
            else parse_sampling_ratio(source.sampling_strategy)
        )
        self._load_records()

    @property
    def sampling_ratio(self) -> float:
        """Weight multiplier derived from yaml ``sampling_strategy``.

        Read by ``MixtureDataLoader`` to scale a source's effective epoch
        size — a 10%-sampled source contributes 10% of its raw record count
        to the per-task epoch batches budget.
        """
        return self._sampling_ratio

    def _load_records(self) -> None:
        json_path = self._source.json_path
        if not os.path.exists(json_path):
            logger.warning(
                "VLM source json not found, skipping source=%s: %s",
                self._source.source_name,
                json_path,
            )
            return

        raw_items = _load_json(json_path)

        for item in raw_items:
            units = _expand_conversation_units(
                item.get("conversations"),
                expand_assistant_turns=self._expand_assistant_turns,
            )
            if not units:
                continue

            image_field = item.get("image")
            video_field = item.get("video")
            if image_field is not None:
                media_type = "image"
                media_value = image_field
            elif video_field is not None:
                media_type = "video"
                media_value = video_field
            else:
                continue

            annotation = self._source.coordinate_annotation
            record_id = str(item.get("id", "<missing-id>"))
            if annotation is not None:
                if media_type != "image":
                    raise _coordinate_error(
                        record_id,
                        "coordinate_annotation supports image records only, not video.",
                    )
                if isinstance(media_value, list) and len(media_value) != 1:
                    raise _coordinate_error(
                        record_id,
                        "coordinate_annotation requires exactly one image view.",
                    )

            for unit in units:
                if annotation is not None:
                    _parse_coordinate_payload(
                        unit.assistant_text,
                        annotation,
                        record_id=record_id,
                    )
                self._records.append(
                    _UnitRecord(
                        record_id=record_id,
                        source_name=self._source.source_name,
                        data_root=self._source.data_root,
                        media_type=media_type,
                        media_path=media_value,
                        context=unit.context,
                        assistant_text=unit.assistant_text,
                        source_fps=self._source.source_fps,
                        coordinate_annotation=annotation,
                    )
                )

        # Pre-validate file existence to skip records pointing to missing media.
        # Many open-source VLM datasets (e.g. BAAI ShareRobot) ship sparse frame
        # subsets while the JSON references non-existent paths. Without this
        # pre-pass, __getitem__ exhausts _MAX_RETRIES then throws a fatal
        # RuntimeError that kills the DataLoader worker and aborts training.
        n_before = len(self._records)
        if n_before > 0:
            keep_mask = self._validate_paths()
            self._records = [
                r for r, ok in zip(self._records, keep_mask, strict=False) if ok
            ]
            n_dropped = n_before - len(self._records)
            if n_dropped > 0:
                logger.warning(
                    "VLM source=%s pre-validation dropped %d/%d records with missing media files",
                    self._source.source_name,
                    n_dropped,
                    n_before,
                )

        # merge mode: statically crop the validated records according to the
        # source's ``sampling_strategy`` (e.g. ``random:10%`` keeps only 10%).
        if self._load_time_sampling and self._records:
            n_raw = len(self._records)
            self._records = apply_sampling_strategy(
                self._records,
                self._source.sampling_strategy,
                rng=self._rng,
            )
            logger.info(
                "[VLM_SAMPLING] source=%s strategy=%s kept=%d raw=%d",
                self._source.source_name,
                self._source.sampling_strategy,
                len(self._records),
                n_raw,
            )

        logger.info(
            "Loaded VLM source=%s records=%d from %s",
            self._source.source_name,
            len(self._records),
            json_path,
        )

    def _check_record_paths_exist(self, record: _UnitRecord) -> bool:
        paths = (
            record.media_path
            if isinstance(record.media_path, list)
            else [record.media_path]
        )
        if record.media_type == "image":
            return all(os.path.exists(self._resolve_media_path(str(p))) for p in paths)
        return os.path.exists(self._resolve_media_path(str(paths[0])))

    def _validate_paths(self) -> list[bool]:
        """Return per-record keep_mask via parallel stat calls."""
        with ThreadPoolExecutor(max_workers=32) as ex:
            return list(ex.map(self._check_record_paths_exist, self._records))

    _MAX_RETRIES: int = 10

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        for _ in range(self._MAX_RETRIES):
            try:
                return self._build_sample(index)
            except Exception as exc:
                self._skip_count += 1
                rec = self._records[index]
                logger.warning(
                    "Skip sample %d [%s] (skipped=%d): %s",
                    index,
                    rec.source_name,
                    self._skip_count,
                    exc,
                )
                index = random.randrange(len(self._records))
        raise RuntimeError(
            f"All {self._MAX_RETRIES} retries exhausted for "
            f"source={self._source.source_name} (skipped={self._skip_count})"
        )

    # -- internals -----------------------------------------------------------

    def _build_sample(self, index: int) -> dict[str, Any]:
        record = self._records[index]
        sample: dict[str, Any] = {
            "state": np.zeros((self._state_dim,), dtype=np.float32),
            "task_name": f"vlm:{record.source_name}",
            "modality": "vlm",
            "source_name": record.source_name,
        }

        images, resize_geometry = self._load_visual_inputs(record)
        context = record.context
        assistant_text = record.assistant_text
        if record.coordinate_annotation is not None:
            if resize_geometry is None:
                raise _coordinate_error(
                    record.record_id,
                    "coordinate_annotation expected letterbox geometry for an image.",
                )
            assistant_text = _resize_coordinate_annotation(
                assistant_text,
                record.coordinate_annotation,
                resize_geometry,
                record_id=record.record_id,
            )

        if self._pack_inline:
            transformed_record = dataclasses.replace(
                record,
                context=context,
                assistant_text=assistant_text,
            )
            conversations = build_vlm_inline_messages(transformed_record, images)
            sample["conversations"] = conversations
        else:
            conversations = [{"role": t["role"], "content": t["text"]} for t in context]
            conversations.append({"role": "assistant", "content": assistant_text})
            sample["conversations"] = conversations
            sample["image"] = images
            sample["image_mask"] = {k: np.True_ for k in images}

        if self._tokenizer is not None:
            tokens, token_mask, ar_mask, loss_mask = self._tokenizer.encode_unit(
                context,
                assistant_text,
            )
            sample.update(
                {
                    "tokenized_prompt": tokens,
                    "tokenized_prompt_mask": token_mask,
                    "token_ar_mask": ar_mask,
                    "token_loss_mask": loss_mask,
                    "labels": tokens.copy(),
                }
            )

        return sample

    def _resolve_media_path(self, media_path: str) -> str:
        if os.path.isabs(media_path):
            return media_path
        if not self._source.data_root:
            return media_path
        return os.path.join(self._source.data_root, media_path)

    def _load_image(
        self, image_path: str
    ) -> tuple[np.ndarray, image_utils.ResizeWithPadGeometry | None]:
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        # When image_size is unset, keep the original resolution
        if self._image_size is None:
            return rgb, None
        geometry = image_utils.compute_resize_with_pad_geometry(
            rgb.shape[0],
            rgb.shape[1],
            *self._image_size,
        )
        return image_utils.resize_with_pad(rgb, *self._image_size), geometry

    def _load_visual_inputs(
        self, record: _UnitRecord
    ) -> tuple[dict[str, np.ndarray], image_utils.ResizeWithPadGeometry | None]:
        paths = (
            record.media_path
            if isinstance(record.media_path, list)
            else [record.media_path]
        )

        if record.media_type == "image":
            loaded: dict[str, np.ndarray] = {}
            resize_geometry: image_utils.ResizeWithPadGeometry | None = None
            for i, p in enumerate(paths):
                resolved = self._resolve_media_path(str(p))
                if not os.path.exists(resolved):
                    logger.warning(
                        "Image file not found, source=%s path=%s",
                        record.source_name,
                        resolved,
                    )
                    raise FileNotFoundError(f"Image not found: {resolved}")
                loaded[f"view_{i}_rgb"], geometry = self._load_image(resolved)
                if i == 0:
                    resize_geometry = geometry
            return loaded, resize_geometry

        # video: use first path
        video_path = self._resolve_media_path(str(paths[0]))
        if not os.path.exists(video_path):
            logger.warning(
                "Video file not found, source=%s path=%s",
                record.source_name,
                video_path,
            )
            raise FileNotFoundError(f"Video not found: {video_path}")
        from revise.data.video import read_video_to_frames

        frames = read_video_to_frames(video_path)
        if frames.size == 0:
            logger.warning(
                "Decoded empty video, fallback to black frame: %s", video_path
            )
            fallback = self._image_size if self._image_size is not None else (224, 224)
            return {"view_0_rgb": np.zeros((*fallback, 3), dtype=np.uint8)}, None

        frame_indices = compute_qwen_style_frame_indices(
            frames.shape[0],
            fps=self._video_fps,
            min_frames=self._video_min_frames,
            max_frames=self._video_max_frames,
            source_fps=record.source_fps,
        )
        # When image_size is unset, keep original frame resolution.
        if self._image_size is None:
            return (
                {
                    f"view_{i}_rgb": frame
                    for i, frame in enumerate(frames[frame_indices])
                },
                None,
            )
        return (
            {
                f"view_{i}_rgb": image_utils.resize_with_pad(frame, *self._image_size)
                for i, frame in enumerate(frames[frame_indices])
            },
            None,
        )


