"""Instruction-aware LIBERO sampling, shared by simulator generation and VQA."""

from __future__ import annotations

# The simulator imports this module under Python 3.8.
# ruff: noqa: UP006, UP035, UP038
import hashlib
import json
import math
import random
import re
from typing import Any, Mapping, Sequence, Tuple

SAMPLING_POLICY = {
    "version": "libero_instruction_sampling_v1",
    "composite_instruction_words": ["and", "put", "place"],
    "composite_sampling": "uniform_prefix",
    "composite_sample_count": 4,
    "atomic_sampling": "random_prefix",
    "atomic_sample_count": 1,
    "prefix_fraction": 0.7,
    "random_seed": "sha256_policy_episode_instruction",
}


def is_composite_instruction(instruction: str) -> bool:
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be non-empty text")
    return (
        re.search(r"\b(?:and|put|place)\b", instruction, flags=re.IGNORECASE)
        is not None
    )


def prefix_window(frame_count: int, prefix_fraction: float = 0.7) -> int:
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count < 1
    ):
        raise ValueError("frame_count must be a positive integer")
    if (
        isinstance(prefix_fraction, bool)
        or not isinstance(prefix_fraction, (int, float))
        or not math.isfinite(prefix_fraction)
        or not 0 < prefix_fraction <= 1
    ):
        raise ValueError("prefix_fraction must be in (0, 1]")
    return max(1, int(math.floor(frame_count * prefix_fraction + 1e-12)))


def uniform_frame_indices(
    frame_count: int, sample_count: int = 4, prefix_fraction: float = 0.7
) -> Tuple[int, ...]:
    window = prefix_window(frame_count, prefix_fraction)
    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count < 1
    ):
        raise ValueError("sample_count must be a positive integer")
    if sample_count >= window:
        return tuple(range(window))
    if sample_count == 1:
        return ((window - 1) // 2,)
    return tuple(
        (2 * i * (window - 1) + sample_count - 1) // (2 * (sample_count - 1))
        for i in range(sample_count)
    )


def _rng(episode_id: str, instruction: str) -> random.Random:
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError("episode_id must be non-empty")
    payload = json.dumps(
        [SAMPLING_POLICY["version"], episode_id, instruction],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest(), "big"))


def instruction_frame_indices(
    frame_count: int, instruction: str, episode_id: str
) -> Tuple[int, ...]:
    if is_composite_instruction(instruction):
        return uniform_frame_indices(frame_count)
    return (_rng(episode_id, instruction).randrange(prefix_window(frame_count)),)


def choose_recorded_atomic_frame(
    frame_indices: Sequence[int], instruction: str, episode_id: str
) -> int:
    if is_composite_instruction(instruction):
        raise ValueError("only atomic instructions can reduce existing frames")
    if not frame_indices or list(frame_indices) != sorted(set(frame_indices)):
        raise ValueError("recorded frame indices must be non-empty, unique and ordered")
    return _rng(episode_id, instruction).choice(tuple(frame_indices))


def sampling_request(
    instruction: str, indices: Sequence[int], *, migrated: bool = False
) -> dict:
    composite = is_composite_instruction(instruction)
    if migrated and composite:
        raise ValueError("composite samples are not reduced")
    return {
        "sample_count": len(indices),
        "sampling_policy": dict(SAMPLING_POLICY),
        "sampling_method": "uniform_prefix"
        if composite
        else "random_recorded_uniform_subset"
        if migrated
        else "random_prefix",
    }


def validate_document_sampling(
    document: Mapping[str, Any], frame_count: int
) -> Tuple[int, ...]:
    request = document["request"]
    frames = document["frames"]
    indices = tuple(frame["frame_index"] for frame in frames)
    if (
        not indices
        or any(
            isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < frame_count
            for i in indices
        )
        or indices != tuple(sorted(set(indices)))
    ):
        raise ValueError(
            "sampled frame indices must be unique, increasing and within the video"
        )
    policy = request.get("sampling_policy")
    if policy is None:
        if (
            isinstance(request["sample_count"], bool)
            or request["sample_count"] != 4
            or len(indices) != 4
        ):
            raise ValueError("legacy simulator annotations require four sampled frames")
        return indices
    if policy != SAMPLING_POLICY or request["prefix_fraction"] != 0.7:
        raise ValueError("unsupported instruction-aware sampling policy")
    source = document["source"]
    instruction, episode_id = source["instruction"], source["episode_id"]
    composite = is_composite_instruction(instruction)
    method = request["sampling_method"]
    if method == "random_recorded_uniform_subset" and not composite:
        candidates = uniform_frame_indices(frame_count)
        expected = (choose_recorded_atomic_frame(candidates, instruction, episode_id),)
    elif method == ("uniform_prefix" if composite else "random_prefix"):
        expected = instruction_frame_indices(frame_count, instruction, episode_id)
    else:
        raise ValueError("sampling method does not match instruction complexity")
    if (
        indices != expected
        or isinstance(request["sample_count"], bool)
        or request["sample_count"] != len(expected)
    ):
        raise ValueError("sampled frames differ from their recorded sampling policy")
    return indices
