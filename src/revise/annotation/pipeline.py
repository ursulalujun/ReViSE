"""Failure-only annotation; the Markdown templates are the runtime prompts."""

import base64
import hashlib
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from revise.data.video import rgb_frames
from revise.libero.common import (
    atomic_write_json,
    atomic_write_jsonl,
    file_sha256,
    load_json,
    resolve_below,
)


PROMPTS = Path(__file__).with_name("prompts")
MODES = {
    "grounding": {"bbox", "point", "trace"},
    "dense-caption": {"text"},
    "both": {"bbox", "point", "trace", "text"},
}


def image_part(image):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + encoded},
    }


def text_part(value):
    return {"type": "text", "text": json.dumps(value, ensure_ascii=False)}


class VLM:
    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(timeout=180, max_retries=2)
        self.prompts = {
            path.stem: path.read_text() for path in sorted(PROMPTS.glob("*.md"))
        }

    def call(self, role, model, payload):
        result = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": self.prompts[role]},
                {"role": "user", "content": payload},
            ],
            response_format={"type": "json_object"},
        )
        parsed = json.loads(result.choices[0].message.content)
        if not isinstance(parsed, dict):
            raise ValueError(f"{role} must return a JSON object")
        return parsed


def _point(value):
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(
            type(coordinate) is int and 0 <= coordinate <= 1000 for coordinate in value
        )
    )


def validate_candidate(candidate, allowed, box):
    if not isinstance(candidate, dict) or candidate.get("kind") not in allowed:
        raise ValueError("Unexpected answer type for this annotation mode")
    question, answer, kind = (
        candidate.get("question"),
        candidate.get("answer"),
        candidate["kind"],
    )
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Missing question")
    if kind == "bbox":
        if (
            not isinstance(answer, list)
            or len(answer) != 4
            or not _point(answer[:2])
            or not _point(answer[2:])
            or not (answer[0] < answer[2] and answer[1] < answer[3])
        ):
            raise ValueError("Malformed simulator bbox")
    elif kind == "point":
        if (
            not _point(answer)
            or box is None
            or not (box[0] <= answer[0] <= box[2] and box[1] <= answer[1] <= box[3])
        ):
            raise ValueError("Point must be in the validated simulator bbox")
    elif kind == "trace":
        if (
            not isinstance(answer, list)
            or not 2 <= len(answer) <= 64
            or not all(_point(point) for point in answer)
        ):
            raise ValueError("Expected two or more trace waypoints")
    elif not isinstance(answer, str) or not answer.strip():
        raise ValueError("Missing natural-language answer")


def overlay(image, kind, answer):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)

    def pixel(point):
        return (
            round(point[0] * (image.width - 1) / 1000),
            round(point[1] * (image.height - 1) / 1000),
        )

    if kind == "bbox":
        draw.rectangle((pixel(answer[:2]), pixel(answer[2:])), outline="lime", width=3)
    elif kind == "point":
        center_x, center_y = pixel(answer)
        draw.ellipse(
            (center_x - 4, center_y - 4, center_x + 4, center_y + 4),
            fill="yellow",
            outline="black",
        )
    elif kind == "trace":
        points = [pixel(point) for point in answer]
        draw.line(points, fill="cyan", width=3)
        for tag, (center_x, center_y) in (("start", points[0]), ("end", points[-1])):
            draw.text(
                (center_x, center_y),
                tag,
                fill="yellow",
                stroke_width=1,
                stroke_fill="black",
            )
    return marked


def _audit_filter(vlm, model, instruction, candidate, image):
    kind = candidate["kind"]
    payload = [
        text_part({"instruction": instruction, "candidate": candidate}),
        image_part(image),
    ]
    if kind != "text":
        payload += [
            text_part(
                {
                    "overlay_legend": {
                        "bbox": "green box",
                        "point": "yellow dot",
                        "trace": "cyan path",
                    }[kind]
                }
            ),
            image_part(overlay(image, kind, candidate["answer"])),
        ]
    result = vlm.call("filter", model, payload)
    if type(result.get("accept")) is not int or result["accept"] not in (0, 1):
        raise ValueError("Filter returned no valid accept decision")
    for field in ("semantic_score", "grounding_score", "overall_score"):
        score = result.get(field)
        if (
            type(score) not in (float, int)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError(f"Filter returned invalid {field}")
    if not math.isclose(
        result["overall_score"],
        min(result["semantic_score"], result["grounding_score"]),
        abs_tol=1e-5,
    ):
        raise ValueError("Filter scores violate the minimum rule")
    if not isinstance(result.get("reason"), str) or not result["reason"].strip():
        raise ValueError("Filter returned no reason")
    return result


def annotate_episode(root, row, bbox_path, output, args, vlm):
    episode = resolve_below(root, row["raw_episode_path"])
    metadata = load_json(episode / "metadata.json")
    if metadata.get("success") is not False:
        raise ValueError("Only simulator failures are eligible for annotation")
    history_count = min(4, metadata["frame_count"])
    historical = sorted(
        {
            index * metadata["frame_count"] // history_count
            for index in range(history_count)
        }
    )
    terminal = episode / "terminal_head.png"
    inputs = [
        text_part({"instruction": metadata["instruction"], "environment_outcome": 0})
    ]
    for index in historical:
        inputs.extend(
            (
                text_part({"frame_index": index}),
                image_part(
                    Image.fromarray(
                        next(
                            rgb_frames(
                                episode / "top_head.mp4", index, 1, metadata["fps"]
                            )
                        )
                    )
                ),
            )
        )
    terminal_image = (
        Image.open(terminal).convert("RGB")
        if terminal.is_file()
        else Image.fromarray(
            next(
                rgb_frames(
                    episode / "top_head.mp4",
                    metadata["frame_count"] - 1,
                    1,
                    metadata["fps"],
                )
            )
        )
    )
    inputs.extend(
        (text_part({"terminal": terminal.is_file()}), image_part(terminal_image))
    )
    instruction = metadata["instruction"]
    diagnosis = vlm.call("assessor", args.assessor_model, inputs)
    if (
        diagnosis.get("success") != 0
        or diagnosis.get("error_category") not in {"goal_mismatch", "execution_failure"}
        or not isinstance(diagnosis.get("failure_description"), str)
        or not diagnosis["failure_description"].strip()
    ):
        raise ValueError("Assessor returned invalid failure diagnosis")
    allowed = MODES[args.annotation_mode]
    if bbox_path is not None:
        simulated = load_json(bbox_path)
        if simulated["source"].get("success") is not False:
            raise ValueError("Simulator bbox source is not a failure")
        priors = {frame["frame_index"]: frame for frame in simulated["frames"]}
    else:
        priors = {index: {} for index in historical}
    episode_id = row["episode_id"]
    audit, accepted = [], []
    for index, frame in priors.items():
        source = frame.get("raw_annotations", {}).get("bbox", {})
        aligned = frame.get("source_video_rgb_mae", 0) <= 10
        box = source.get("bbox") if source.get("found") and aligned else None
        current = Image.fromarray(
            next(rgb_frames(episode / "top_head.mp4", index, 1, metadata["fps"]))
        )
        image_path = Path("vqa/images") / episode_id / f"{index:06d}.png"
        candidates = []
        if box is not None:
            candidates += [
                {
                    "kind": "bbox",
                    "question": f"Instruction: {instruction}\nLocate the relevant object or destination for the next unfinished substep. Return a bounding box.",
                    "answer": box,
                    "provenance": "simulator",
                }
            ]
        request = {
            "instruction": instruction,
            "diagnosis": diagnosis,
            "annotation_mode": args.annotation_mode,
            "frame_index": index,
            "simulator_bbox": box,
            "phase": frame.get("phase"),
        }
        if box is not None or "text" in allowed:
            raw = vlm.call(
                "annotator",
                args.annotator_model,
                [text_part(request), image_part(current)],
            )
            if not isinstance(raw.get("annotations"), list):
                raise ValueError("Annotator response is missing its annotations array")
            for candidate in raw["annotations"]:
                try:
                    validate_candidate(candidate, allowed - {"bbox"}, box)
                    candidates.append({**candidate, "provenance": "vlm"})
                except ValueError as exc:
                    audit.append(
                        {
                            "frame": index,
                            "candidate": candidate,
                            "decision": {"accept": 0, "reason": str(exc)},
                        }
                    )
        points = [
            candidate["answer"]
            for candidate in candidates
            if candidate.get("kind") == "point"
        ]
        for candidate in candidates:
            try:
                validate_candidate(candidate, allowed, box)
                if (
                    candidate["kind"] == "trace"
                    and candidate["answer"][-1] not in points
                ):
                    raise ValueError("Trace must end at a same-frame interaction point")
            except ValueError as exc:
                decision = {"accept": 0, "reason": str(exc)}
            else:
                decision = _audit_filter(
                    vlm, args.filter_model, instruction, candidate, current
                )
            audit.append({"frame": index, "candidate": candidate, "decision": decision})
            if decision["accept"] != 1:
                continue
            kind = candidate["kind"]
            answer = candidate["answer"]
            if kind != "text":
                answer = json.dumps(
                    {"path" if kind == "trace" else kind: answer}, ensure_ascii=False
                )
            accepted.append(
                {
                    "kind": kind,
                    "record": {
                        "image": str(image_path.relative_to("vqa/images")),
                        "id": f"{episode_id}-{index}-{len(accepted)}",
                        "conversations": [
                            {
                                "from": "human",
                                "value": "<image>\n" + candidate["question"],
                            },
                            {"from": "gpt", "value": answer},
                        ],
                    },
                }
            )
            if not (output / image_path).is_file():
                (output / image_path).parent.mkdir(parents=True, exist_ok=True)
                current.save(output / image_path)
    relabel = None
    if not args.skip_relabel and terminal.is_file() and terminal.stat().st_size:
        proposal = vlm.call(
            "relabel",
            args.annotator_model,
            [*inputs, text_part({"diagnosis": diagnosis})],
        )
        if (
            isinstance(proposal.get("instruction"), str)
            and proposal["instruction"].strip().casefold()
            != instruction.strip().casefold()
            and proposal["instruction"].strip()
        ):
            verdict = vlm.call(
                "relabel_verify",
                args.filter_model,
                [*inputs, text_part({"proposed_instruction": proposal["instruction"]})],
            )
            if type(verdict.get("accept")) is not int or verdict["accept"] not in (
                0,
                1,
            ):
                raise ValueError("Relabel verifier returned no valid accept decision")
            relabel = {**proposal, "verification": verdict}
    return {
        "id": episode_id,
        "diagnosis": diagnosis,
        "candidates": audit,
        "accepted": accepted,
        "relabel_proposal": relabel,
    }


def annotate_failures(root, failures, bbox_root, output, args):
    if not failures:
        return {}, []
    vlm = VLM()
    prompt_hashes = {
        role: hashlib.sha256(prompt.encode()).hexdigest()
        for role, prompt in vlm.prompts.items()
    }
    run = {
        "mode": args.annotation_mode,
        "assessor": args.assessor_model,
        "annotator": args.annotator_model,
        "filter": args.filter_model,
        "skip_relabel": args.skip_relabel,
        "prompts": prompt_hashes,
    }

    def process(row):
        episode_id = row["episode_id"]
        episode = resolve_below(root, row["raw_episode_path"])
        bbox_path = (
            bbox_root / row["task_group_id"] / f"{episode_id}.json"
            if bbox_root
            else None
        )
        input_paths = [episode / "metadata.json", episode / "top_head.mp4"]
        if (episode / "terminal_head.png").is_file():
            input_paths.append(episode / "terminal_head.png")
        if bbox_path:
            input_paths.append(bbox_path)
        contract = {**run, "inputs": [file_sha256(path) for path in input_paths]}
        receipt = output / "receipts" / f"{episode_id}.json"
        if receipt.is_file():
            saved = load_json(receipt)
            if saved["contract"] != contract:
                raise ValueError(
                    f"Changed annotation inputs, prompts or models for {episode_id}; use a fresh annotation directory"
                )
            return saved["result"]
        result = annotate_episode(root, row, bbox_path, output, args, vlm)
        atomic_write_json(receipt, {"contract": contract, "result": result})
        return result

    with ThreadPoolExecutor(max_workers=args.annotation_workers) as pool:
        result = list(pool.map(process, failures))
    atomic_write_jsonl(output / "audit.jsonl", result)
    seen = {}
    for episode in result:
        for item in episode["accepted"]:
            seen.setdefault(item["kind"], []).append(item["record"])
    sources = []
    for kind, records in sorted(seen.items()):
        relative = f"vqa/{kind}.json"
        atomic_write_json(output / relative, records)
        source = {
            "json_path": relative,
            "data_root": "vqa/images",
            "count": len(records),
        }
        if kind != "text":
            source["coordinate_annotation"] = {
                "type": kind,
                "input_space": "normalized_0_1000",
                "reference": "original_image",
            }
        sources.append(source)
    return {row["id"]: row for row in result}, sources
