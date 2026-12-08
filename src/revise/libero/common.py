"""Shared contracts for isolated LIBERO-Pro self-evolving rollouts.

This module intentionally depends only on the Python standard library and
NumPy so it can be imported by both the Python 3.8 simulator and the Python
3.12 qwen35_vla environment.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np

CAMPAIGN_SCHEMA_VERSION = "libero_self_evolving_campaign_v1"
COLLECTION_PLAN_SCHEMA_VERSION = "libero_self_evolving_collection_plan_v1"
PROMOTION_MANIFEST_SCHEMA_VERSION = "libero_self_evolving_promotion_manifest_v1"
INIT_STATE_SCHEMA_VERSION = "libero_self_evolving_init_state_v1"
RAW_EPISODE_SCHEMA_VERSION = "libero_self_evolving_raw_episode_v1"
EXPORT_RECEIPT_SCHEMA_VERSION = "libero_self_evolving_export_receipt_v1"
BASELINE_CANDIDATES_SCHEMA_VERSION = "libero_self_evolving_baseline_candidates_v1"

DEFAULT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUPPORTED_CONDITIONS = ("base", "swap", "task")
FPS = 20
ACTION_STRIDE = 1
ACTION_DIMENSION = 7
STATE_DIMENSION = 8
CAMERA_KEYS = ("observation.images.top_head", "observation.images.hand_left")

_CAMPAIGN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_campaign_id(campaign_id: str) -> str:
    if not isinstance(campaign_id, str) or not _CAMPAIGN_ID_PATTERN.fullmatch(
        campaign_id
    ):
        raise ValueError(
            "campaign_id must be 1-128 characters using letters, digits, '.', '_' or '-'"
        )
    return campaign_id


def benchmark_suite_name(base_suite: str, condition: str) -> str:
    if base_suite not in DEFAULT_SUITES:
        raise ValueError(f"Unsupported LIBERO base suite: {base_suite}")
    if condition not in SUPPORTED_CONDITIONS:
        raise ValueError(f"Unsupported LIBERO-Pro condition: {condition}")
    return base_suite if condition == "base" else f"{base_suite}_{condition}"


def task_group_id(base_suite: str, condition: str, task_index: int) -> str:
    return f"{base_suite}__{condition}__task-{task_index:02d}"


def episode_id(
    base_suite: str, condition: str, task_index: int, episode_index: int
) -> str:
    return f"{task_group_id(base_suite, condition, task_index)}__episode-{episode_index:03d}"


def derive_seed(campaign_seed: int, episode_identifier: str, attempt: int = 0) -> int:
    if isinstance(campaign_seed, bool) or not isinstance(campaign_seed, int):
        raise TypeError("campaign_seed must be an integer")
    if campaign_seed < 0:
        raise ValueError("campaign_seed must be nonnegative")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError("attempt must be a nonnegative integer")
    payload = f"{campaign_seed}\0{episode_identifier}\0{attempt}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def canonical_init_state(state: Any) -> np.ndarray:
    array = np.asarray(state, dtype="<f8")
    if array.ndim != 1 or array.size == 0:
        raise ValueError("An init state must be a non-empty one-dimensional vector")
    if not np.isfinite(array).all():
        raise ValueError("An init state contains non-finite values")
    return np.ascontiguousarray(array)


def init_state_sha256(state: Any) -> str:
    array = canonical_init_state(state)
    digest = hashlib.sha256()
    digest.update(f"dtype=<f8;shape={array.shape[0]};".encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(document: Any) -> bytes:
    return (
        json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}-", dir=str(path.parent)
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(str(temporary_path), str(path))
    except BaseException:
        with suppress(FileNotFoundError):
            temporary_path.unlink()
        raise


def atomic_write_json(path: Path, document: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(document))


def jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        for row in rows
    )


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    atomic_write_bytes(path, jsonl_bytes(rows))


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as source:
        document = json.load(source)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return document


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {path}:{line_number}")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def relative_to_root(path: Path, root: Path) -> str:
    resolved_path = Path(path).resolve()
    resolved_root = Path(root).resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"{path} is outside repository root {root}") from exc


def resolve_below(root: Path, relative_path: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("Expected a non-empty relative path")
    candidate = (Path(root) / relative_path).resolve()
    resolved_root = Path(root).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes root: {relative_path}") from exc
    return candidate


def build_collection_plan(
    task_records: Sequence[Mapping[str, Any]],
    episodes_per_task: int,
    campaign_seed: int,
) -> List[Dict[str, Any]]:
    if isinstance(episodes_per_task, bool) or not isinstance(episodes_per_task, int):
        raise TypeError("episodes_per_task must be an integer")
    if episodes_per_task < 1:
        raise ValueError("episodes_per_task must be positive")
    rows = []
    for task in task_records:
        group_id = task_group_id(
            task["base_suite"], task["condition"], task["task_index"]
        )
        for rollout_index in range(episodes_per_task):
            identifier = episode_id(
                task["base_suite"], task["condition"], task["task_index"], rollout_index
            )
            rows.append(
                {
                    "schema_version": COLLECTION_PLAN_SCHEMA_VERSION,
                    "role": "collection",
                    "trainable_candidate": True,
                    "episode_id": identifier,
                    "task_group_id": group_id,
                    "base_suite": task["base_suite"],
                    "condition": task["condition"],
                    "benchmark_suite": task["benchmark_suite"],
                    "task_index": task["task_index"],
                    "task_name": task["task_name"],
                    "instruction": task["instruction"],
                    "bddl_path": task["bddl_path"],
                    "bddl_sha256": task["bddl_sha256"],
                    "rollout_index": rollout_index,
                    "initial_seed": derive_seed(campaign_seed, identifier),
                    "init_state_path": f"collection/init_states/{group_id}/{identifier}",
                    "raw_episode_path": f"collection/episodes/{group_id}/{identifier}",
                }
            )
    identifiers = [row["episode_id"] for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise AssertionError("Collection episode identifiers are not unique")
    return rows


def validate_init_index(
    plan_rows: Sequence[Mapping[str, Any]],
    init_rows: Sequence[Mapping[str, Any]],
    reserved_hashes: Iterable[str],
) -> None:
    planned_ids = [row["episode_id"] for row in plan_rows]
    indexed_ids = [row["episode_id"] for row in init_rows]
    if indexed_ids != planned_ids:
        raise ValueError(
            "Init-state index order or episode coverage differs from collection plan"
        )
    for plan, row in zip(plan_rows, init_rows):
        for key in ("instruction", "bddl_path", "bddl_sha256", "task_group_id"):
            if key in plan and row.get(key) != plan[key]:
                raise ValueError(
                    f"Init-state index differs from plan field {key}: {plan['episode_id']}"
                )
    hashes = [row["init_state_sha256"] for row in init_rows]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Collection init-state index contains duplicate states")
    overlap = sorted(set(hashes).intersection(set(reserved_hashes)))
    if overlap:
        raise ValueError(
            f"Collection init-state hashes overlap promotion states: {overlap[:5]}"
        )


def benchmark_init_index(plan_rows, benchmark_rows):
    by_index = {
        (row["benchmark_suite"], row["task_index"], row["official_init_state_index"]): row
        for row in benchmark_rows
    }
    if len(by_index) != len(benchmark_rows):
        raise ValueError("Official benchmark index contains duplicate episode identities")
    indexed = []
    for row in plan_rows:
        if row["role"] != "evaluation" or row["trainable_candidate"]:
            raise ValueError("Official benchmark states are for evaluation only")
        offset = row["rollout_index"]
        official = by_index[row["benchmark_suite"], row["task_index"], offset]
        for field in ("bddl_path", "bddl_sha256", "instruction"):
            if row[field] != official[field]:
                raise ValueError(
                    f"Official benchmark task differs in {field}: {row['episode_id']}"
                )
        indexed.append(
            {
                **row,
                "official_init_state_index": offset,
                "init_state_sha256": official["init_state_sha256"],
                "seed": row["initial_seed"],
            }
        )
    return indexed


def validate_raw_episode(
    episode_root: Path, expected: Mapping[str, Any]
) -> Dict[str, Any]:
    episode_root = Path(episode_root)
    metadata = load_json(episode_root / "metadata.json")
    if metadata.get("schema_version") != RAW_EPISODE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported raw episode schema in {episode_root}")
    if metadata.get("episode_id") != expected["episode_id"]:
        raise ValueError(f"Raw episode identity mismatch in {episode_root}")
    if metadata.get("init_state_sha256") != expected["init_state_sha256"]:
        raise ValueError(f"Raw episode init-state hash mismatch in {episode_root}")
    for key in ("instruction", "bddl_path", "bddl_sha256", "task_group_id"):
        if key in expected and metadata.get(key) != expected[key]:
            raise ValueError(
                f"Raw episode {key} differs from the current plan in {episode_root}; "
                "preserve the recorded episode and rerun in a new output directory"
            )
    if metadata.get("fps") != FPS or metadata.get("action_stride") != ACTION_STRIDE:
        raise ValueError(f"Raw episode timing contract mismatch in {episode_root}")

    trajectory_path = episode_root / "trajectory.npz"
    with np.load(str(trajectory_path), allow_pickle=False) as trajectory:
        if set(trajectory.files) != {"action", "observation_state", "timestamp"}:
            raise ValueError(f"Unexpected trajectory fields in {trajectory_path}")
        actions = trajectory["action"]
        states = trajectory["observation_state"]
        timestamps = trajectory["timestamp"]
    frame_count = metadata.get("frame_count")
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count < 1
    ):
        raise ValueError("Raw episode frame_count must be a positive integer")
    max_steps = metadata.get("max_steps")
    if max_steps is not None and (
        isinstance(max_steps, bool)
        or not isinstance(max_steps, int)
        or max_steps < 1
        or frame_count > max_steps
    ):
        raise ValueError("Raw episode max_steps must cover its frame_count")
    if actions.shape != (frame_count, ACTION_DIMENSION):
        raise ValueError(f"Raw episode action shape mismatch in {episode_root}")
    if states.shape != (frame_count, STATE_DIMENSION):
        raise ValueError(f"Raw episode state shape mismatch in {episode_root}")
    if timestamps.shape != (frame_count,):
        raise ValueError(f"Raw episode timestamp shape mismatch in {episode_root}")
    expected_timestamps = np.arange(frame_count, dtype=np.float64) / FPS
    if not np.allclose(timestamps, expected_timestamps, rtol=0.0, atol=1e-9):
        raise ValueError("Raw episode timestamps are not frame_index / 20")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError("Raw episode contains non-finite action or state values")
    for video_name in ("top_head.mp4", "hand_left.mp4"):
        video_path = episode_root / video_name
        if not video_path.is_file() or video_path.stat().st_size == 0:
            raise ValueError(f"Missing raw episode video {video_path}")
    return metadata


def validate_recorded_episode(
    episode_root: Path, expected: Mapping[str, Any], campaign_root: Path
) -> Dict[str, Any]:
    """Accept a frozen historical recording only with an explicit migration receipt."""
    receipt_path = Path(campaign_root) / "control/recorded_instruction_history.json"
    if not receipt_path.is_file():
        return validate_raw_episode(episode_root, expected)
    receipt = load_json(receipt_path)
    if receipt["schema_version"] != "libero_recorded_instruction_history_v1":
        raise ValueError("Unsupported recorded instruction history")
    entry = receipt["episodes"].get(expected["episode_id"])
    if entry is None:
        return validate_raw_episode(episode_root, expected)
    if (
        entry["current_init_sha256"]
        != hashlib.sha256(canonical_json_bytes(expected)).hexdigest()
    ):
        raise ValueError(
            "Historical recording receipt differs from current initialization"
        )
    if entry["metadata_sha256"] != file_sha256(Path(episode_root) / "metadata.json"):
        raise ValueError("Historical recording metadata changed after attestation")
    historical = dict(expected)
    historical.update(entry["recorded_fields"])
    return validate_raw_episode(episode_root, historical)


def group_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    grouped = {}
    for row in rows:
        grouped.setdefault(row["task_group_id"], []).append(row)
    for values in grouped.values():
        values.sort(key=lambda item: item["rollout_index"])
    return dict(sorted(grouped.items()))
