#!/usr/bin/env python3
"""Roll out a TCP policy on planned LIBERO-Pro states and atomically record episodes.

Run with the LIBERO Python 3.8 environment through the matching ``run_with_egl.sh`` or ``run_with_osmesa.sh``.
Start the qwen35_vla policy server first.
"""

from __future__ import annotations

import sys
from pathlib import Path



import argparse
import concurrent.futures
import json
import os
import socket
import tempfile
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

from .common import (
    ACTION_DIMENSION,
    ACTION_STRIDE,
    CAMERA_KEYS,
    CAMPAIGN_SCHEMA_VERSION,
    FPS,
    RAW_EPISODE_SCHEMA_VERSION,
    atomic_write_json,
    atomic_write_jsonl,
    file_sha256,
    group_rows,
    init_state_sha256,
    load_json,
    load_jsonl,
    resolve_below,
    validate_init_index,
    validate_raw_episode,
)
from .protocol import request_actions
from .render import (
    add_render_arguments,
    check_render_backend,
    check_rollout_contract,
    parse_render_gpus,
    record_render_settings,
    submit_render_jobs,
)
from .runtime import configure_libero, validate_scene_instruction
from .simulator import MAX_STEPS, SETTLE_ACTION, model_state


def _inference_endpoints(
    host: str, primary_port: int, additional_ports: Sequence[int]
) -> List[Tuple[str, int]]:
    ports = [primary_port] + list(additional_ports)
    if any(port < 1 or port > 65535 for port in ports):
        raise ValueError("server ports must be between 1 and 65535")
    if len(set(ports)) != len(ports):
        raise ValueError("server ports must be unique")
    return [(host, port) for port in ports]


def _write_trajectory(
    path: Path, actions: Sequence[np.ndarray], states: Sequence[np.ndarray]
) -> None:
    action_array = np.asarray(actions, dtype=np.float32)
    state_array = np.asarray(states, dtype=np.float32)
    timestamps = np.arange(len(actions), dtype=np.float64) / FPS
    with path.open("wb") as output:
        np.savez_compressed(
            output,
            action=action_array,
            observation_state=state_array,
            timestamp=timestamps,
        )
        output.flush()
        os.fsync(output.fileno())


class _EpisodeVideoWriters:
    def __init__(self, episode_root: Path, image_size: int) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writers = {
            "top_head": cv2.VideoWriter(
                str(episode_root / "top_head.mp4"),
                fourcc,
                FPS,
                (image_size, image_size),
            ),
            "hand_left": cv2.VideoWriter(
                str(episode_root / "hand_left.mp4"),
                fourcc,
                FPS,
                (image_size, image_size),
            ),
        }
        unopened = [
            name for name, writer in self._writers.items() if not writer.isOpened()
        ]
        if unopened:
            self.close()
            raise RuntimeError(f"OpenCV could not create MP4 streams: {unopened}")
        self._image_size = image_size

    def write(self, top_head_rgb: np.ndarray, hand_left_rgb: np.ndarray) -> None:
        for name, image in (("top_head", top_head_rgb), ("hand_left", hand_left_rgb)):
            image = np.asarray(image)
            if (
                image.shape != (self._image_size, self._image_size, 3)
                or image.dtype != np.uint8
            ):
                raise ValueError(
                    f"{name} image must have uint8 shape ({self._image_size}, {self._image_size}, 3), got {image.shape} {image.dtype}"
                )
            self._writers[name].write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        for writer in self._writers.values():
            writer.release()


def _oriented_rgb(obs: Mapping[str, Any], key: str) -> np.ndarray:
    image = np.asarray(obs[key])
    return np.ascontiguousarray(image[::-1, ::-1], dtype=np.uint8)


def _record_episode(
    env: Any,
    connection: socket.socket,
    plan_row: Mapping[str, Any],
    init_row: Mapping[str, Any],
    campaign_root: Path,
    image_size: int,
    settle_steps: int,
    checkpoint_id: str,
    *,
    request_fn=None,
    initial_state=None,
) -> Dict[str, Any]:
    final_root = resolve_below(campaign_root, plan_row["raw_episode_path"])
    final_root.parent.mkdir(parents=True, exist_ok=True)
    if final_root.exists():
        metadata = validate_raw_episode(final_root, init_row)
        return {"episode_id": plan_row["episode_id"], "resumed": True, **metadata}

    init_state = initial_state
    if init_state is None:
        init_bundle = resolve_below(campaign_root, plan_row["init_state_path"])
        init_state = np.load(str(init_bundle / "state.npy"), allow_pickle=False)
    if init_state_sha256(init_state) != init_row["init_state_sha256"]:
        raise ValueError(
            f"Initial state changed after preparation: {plan_row['episode_id']}"
        )
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(settle_steps):
        obs, _, _, _ = env.step(SETTLE_ACTION)

    prompt = str(env.language_instruction).strip()
    if not prompt:
        raise ValueError(
            "BDDL has no language instruction: {}".format(plan_row["bddl_path"])
        )
    if prompt != plan_row["instruction"]:
        raise ValueError(
            "Runtime instruction differs from collection plan for {}".format(
                plan_row["episode_id"]
            )
        )

    max_steps = MAX_STEPS[plan_row["base_suite"]]
    actions = []
    states = []
    success = bool(env.check_success())
    action_chunk = np.empty((0, ACTION_DIMENSION), dtype=np.float32)
    chunk_index = 0
    started = time.monotonic()
    with tempfile.TemporaryDirectory(
        prefix=".{}-".format(plan_row["episode_id"]), dir=str(final_root.parent)
    ) as temporary:
        staged_root = Path(temporary) / plan_row["episode_id"]
        staged_root.mkdir()
        writers = _EpisodeVideoWriters(staged_root, image_size)
        try:
            while not success and len(actions) < max_steps:
                top_head = _oriented_rgb(obs, "agentview_image")
                hand_left = _oriented_rgb(obs, "robot0_eye_in_hand_image")
                state = np.asarray(model_state(obs), dtype=np.float32)
                if state.shape != (8,) or not np.isfinite(state).all():
                    raise ValueError(
                        "Model observation state must be a finite 8D vector"
                    )
                if chunk_index >= len(action_chunk):
                    action_chunk = (
                        request_actions if request_fn is None else request_fn
                    )(connection, prompt, state, top_head, hand_left)
                    if (
                        action_chunk.ndim != 2
                        or action_chunk.shape[1] != ACTION_DIMENSION
                    ):
                        raise ValueError(
                            "Model returned an action chunk with the wrong shape"
                        )
                    if len(action_chunk) < 1 or not np.isfinite(action_chunk).all():
                        raise ValueError(
                            "Model returned an empty or non-finite action chunk"
                        )
                    chunk_index = 0
                action = np.asarray(action_chunk[chunk_index], dtype=np.float32).copy()
                action[6] = 1.0 if action[6] >= 0 else -1.0

                writers.write(top_head, hand_left)
                states.append(state)
                actions.append(action)
                obs, _, _, _ = env.step(action.tolist())
                success = bool(env.check_success())
                chunk_index += 1
        finally:
            writers.close()

        if not actions:
            raise ValueError(
                "Episode was successful before any policy action; zero-frame rollouts are invalid"
            )
        terminal_rgb = _oriented_rgb(obs, "agentview_image")
        if not cv2.imwrite(str(staged_root / "terminal_head.png"), cv2.cvtColor(terminal_rgb, cv2.COLOR_RGB2BGR)):
            raise OSError("Failed to record terminal head-camera frame")
        _write_trajectory(staged_root / "trajectory.npz", actions, states)
        metadata = {
            "schema_version": RAW_EPISODE_SCHEMA_VERSION,
            "episode_id": plan_row["episode_id"],
            "task_group_id": plan_row["task_group_id"],
            "base_suite": plan_row["base_suite"],
            "condition": plan_row["condition"],
            "benchmark_suite": plan_row["benchmark_suite"],
            "task_index": plan_row["task_index"],
            "task_name": plan_row["task_name"],
            "instruction": prompt,
            "rollout_index": plan_row["rollout_index"],
            "bddl_path": plan_row["bddl_path"],
            "bddl_sha256": plan_row["bddl_sha256"],
            "init_state_sha256": init_row["init_state_sha256"],
            "init_state_seed": init_row["seed"],
            "checkpoint_id": checkpoint_id,
            "fps": FPS,
            "action_stride": ACTION_STRIDE,
            "camera_keys": list(CAMERA_KEYS),
            "max_steps": max_steps,
            "frame_count": len(actions),
            "success": success,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        atomic_write_json(staged_root / "metadata.json", metadata)
        validate_raw_episode(staged_root, init_row)
        os.replace(str(staged_root), str(final_root))
    return {"episode_id": plan_row["episode_id"], "resumed": False, **metadata}


def _run_group(job: Tuple[Any, ...]) -> List[Dict[str, Any]]:
    (
        plan_rows,
        init_rows_by_id,
        campaign_root_text,
        repo_root_text,
        image_size,
        settle_steps,
        checkpoint_id,
        host,
        port,
        max_successful_episodes,
        successful_episodes,
    ) = job
    configure_libero(Path(repo_root_text))
    from libero.libero.envs import OffScreenRenderEnv

    campaign_root = Path(campaign_root_text)
    repo_root = Path(repo_root_text)
    first = plan_rows[0]
    bddl_path = resolve_below(repo_root, first["bddl_path"])
    if file_sha256(bddl_path) != first["bddl_sha256"]:
        raise ValueError(f"BDDL changed after campaign planning: {bddl_path}")
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=image_size,
        camera_widths=image_size,
    )
    completed = []
    try:
        validate_scene_instruction(bddl_path, first["instruction"], env)
        with socket.create_connection((host, port), timeout=600) as connection:
            connection.settimeout(600)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for plan_row in plan_rows:
                if (
                    max_successful_episodes
                    and successful_episodes >= max_successful_episodes
                ):
                    break
                result = _record_episode(
                    env,
                    connection,
                    plan_row,
                    init_rows_by_id[plan_row["episode_id"]],
                    campaign_root,
                    image_size,
                    settle_steps,
                    checkpoint_id,
                )
                completed.append(result)
                successful_episodes += int(result["success"])
                print(
                    "EPISODE {} success={} frames={} group_successes={}".format(
                        result["episode_id"],
                        result["success"],
                        result["frame_count"],
                        successful_episodes,
                    ),
                    flush=True,
                )
    finally:
        env.close()
    return completed


def _selected_plan(
    args: argparse.Namespace, rows: Sequence[Mapping[str, Any]]
) -> List[Mapping[str, Any]]:
    selected = []
    for row in rows:
        if args.suite and row["base_suite"] != args.suite:
            continue
        if args.condition and row["condition"] != args.condition:
            continue
        if args.task_index is not None and row["task_index"] != args.task_index:
            continue
        selected.append(row)
    if args.max_episodes:
        selected = selected[: args.max_episodes]
    if not selected:
        raise ValueError("Episode selection is empty")
    return selected


def _scan_completed(
    campaign_root: Path,
    plan_rows: Sequence[Mapping[str, Any]],
    init_by_id: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    completed = []
    for row in plan_rows:
        episode_root = resolve_below(campaign_root, row["raw_episode_path"])
        if episode_root.is_dir():
            completed.append(
                validate_raw_episode(episode_root, init_by_id[row["episode_id"]])
            )
        elif episode_root.exists():
            raise ValueError(f"Raw episode path is not a directory: {episode_root}")
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        help="Simulator repository; defaults to campaign repo_root",
    )
    parser.add_argument(
        "--checkpoint-id",
        required=True,
        help="Explicit attestation matching the checkpoint loaded by the policy server",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument(
        "--additional-port",
        action="append",
        type=int,
        default=[],
        help=(
            "Additional policy-server port. Repeat once per extra GPU; task "
            "groups are assigned round-robin across all endpoints."
        ),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--suite",
        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
    )
    parser.add_argument("--condition", choices=("swap", "object", "lan", "task", "env"))
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument(
        "--max-successful-episodes-per-task",
        type=int,
        default=0,
        help="Stop a task group at this many successes; 0 disables the cap",
    )
    parser.add_argument("--resume", action="store_true")
    add_render_arguments(parser)
    args = parser.parse_args()
    check_render_backend(args.render_backend)
    devices = parse_render_gpus(args.render_backend, args.render_gpus)
    if args.worker_cpu_threads < 1 or args.workers < max(1, len(devices)):
        parser.error("Need positive threads and at least one worker per render GPU")
    if (
        args.workers < 1
        or args.max_episodes < 0
        or args.max_successful_episodes_per_task < 0
    ):
        parser.error("workers must be positive and max-episodes nonnegative")
    if args.task_index is not None and not 0 <= args.task_index < 10:
        parser.error("task-index must be between 0 and 9")
    try:
        endpoints = _inference_endpoints(args.host, args.port, args.additional_port)
    except ValueError as exc:
        parser.error(str(exc))
    if devices and len(devices) != len(endpoints):
        parser.error("EGL requires one render GPU per policy endpoint")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        parser.error("checkpoint/model.safetensors not found")

    campaign_root = args.campaign_root.expanduser().resolve()
    campaign = load_json(campaign_root / "campaign.json")
    if campaign.get("schema_version") != CAMPAIGN_SCHEMA_VERSION:
        parser.error("unsupported campaign schema")
    plan_rows = load_jsonl(campaign_root / "collection" / "plan.jsonl")
    init_rows = load_jsonl(campaign_root / "collection" / "init_states.jsonl")
    promotion_rows = load_jsonl(campaign_root / "promotion" / "episodes.jsonl")
    validate_init_index(
        plan_rows, init_rows, (row["init_state_sha256"] for row in promotion_rows)
    )
    init_by_id = {row["episode_id"]: row for row in init_rows}
    selected = _selected_plan(args, plan_rows)

    run_manifest_path = campaign_root / "collection" / "rollout.json"
    run_contract = {
        "schema_version": "libero_self_evolving_rollout_v1",
        "campaign_id": campaign["campaign_id"],
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_path": str(checkpoint),
        "server": f"{args.host}:{args.port}",
        "fps": FPS,
        "action_stride": ACTION_STRIDE,
        "image_size": campaign["image_size"],
        "settle_steps": campaign["settle_steps"],
    }
    if args.render_backend == "egl":
        run_contract["render_backend"] = "egl"
    if args.max_successful_episodes_per_task:
        run_contract["max_successful_episodes_per_task"] = (
            args.max_successful_episodes_per_task
        )
    if run_manifest_path.exists():
        if not args.resume:
            parser.error("rollout manifest already exists; pass --resume")
        check_rollout_contract(load_json(run_manifest_path), run_contract)
    else:
        if args.resume:
            parser.error(
                "collection/rollout.json does not exist, so rollout cannot be resumed"
            )
        atomic_write_json(run_manifest_path, run_contract)

    already_completed = _scan_completed(campaign_root, selected, init_by_id)
    if already_completed and not args.resume:
        parser.error("selected raw episodes already exist; pass --resume")
    completed_ids = {row["episode_id"] for row in already_completed}
    success_counts = {}
    for row in already_completed:
        success_counts[row["task_group_id"]] = success_counts.get(
            row["task_group_id"], 0
        ) + int(row["success"])
    cap = args.max_successful_episodes_per_task
    if cap and any(count > cap for count in success_counts.values()):
        raise ValueError("Existing episodes exceed the requested success cap")
    pending = [
        row
        for row in selected
        if row["episode_id"] not in completed_ids
        and (not cap or success_counts.get(row["task_group_id"], 0) < cap)
    ]
    print(
        f"Rollout preflight OK: {len(selected)} selected, {len(completed_ids)} completed, {len(pending)} pending",
        flush=True,
    )
    if pending:
        for endpoint in endpoints:
            with socket.create_connection(endpoint, timeout=5):
                pass
    grouped = group_rows(pending)
    jobs = [
        (
            rows,
            init_by_id,
            str(campaign_root),
            str(args.repo_root.expanduser().resolve())
            if args.repo_root
            else campaign["repo_root"],
            campaign["image_size"],
            campaign["settle_steps"],
            args.checkpoint_id,
            endpoints[index % len(endpoints)][0],
            endpoints[index % len(endpoints)][1],
            cap,
            success_counts.get(rows[0]["task_group_id"], 0),
        )
        for index, rows in enumerate(grouped.values())
    ]
    endpoint_group_counts = {
        f"{host}:{port}": sum(
            1 for index in range(len(jobs)) if index % len(endpoints) == endpoint_index
        )
        for endpoint_index, (host, port) in enumerate(endpoints)
    }
    print(
        f"Inference endpoint assignment: {json.dumps(endpoint_group_counts, sort_keys=True)}",
        flush=True,
    )
    failures = []
    render_settings = record_render_settings(campaign_root, args, devices, jobs)
    if jobs:
        with submit_render_jobs(
            _run_group,
            jobs,
            workers=args.workers,
            backend=args.render_backend,
            devices=devices,
            threads=args.worker_cpu_threads,
        ) as submitted:
            for future in concurrent.futures.as_completed(submitted):
                group_id = submitted[future][0][0]["task_group_id"]
                try:
                    results = future.result()
                except Exception as exc:
                    failures.append({"task_group_id": group_id, "error": repr(exc)})
                    print(f"FAILED {group_id}: {exc}", flush=True)
                    continue
                for result in results:
                    print(
                        "DONE {} success={} frames={} resumed={}".format(
                            result["episode_id"],
                            result["success"],
                            result["frame_count"],
                            result["resumed"],
                        ),
                        flush=True,
                    )

    completed = _scan_completed(campaign_root, selected, init_by_id)
    completed_by_group = group_rows(completed)
    group_summaries = []
    for group_id, rows in group_rows(selected).items():
        done = completed_by_group.get(group_id, [])
        successes = sum(int(row["success"]) for row in done)
        capped = bool(cap and successes == cap)
        group_summaries.append(
            {
                "task_group_id": group_id,
                "planned_episodes": len(rows),
                "completed_episodes": len(done),
                "successful_episodes": successes,
                "complete": len(done) == len(rows) or capped,
                "stop_reason": "success_cap"
                if capped
                else "episode_limit"
                if len(done) == len(rows)
                else "incomplete",
            }
        )
    complete = not failures and all(row["complete"] for row in group_summaries)
    summary = {
        "schema_version": "libero_self_evolving_rollout_summary_v1",
        "selected_episodes": len(selected),
        "completed_episodes": len(completed),
        "successful_episodes": sum(int(row["success"]) for row in completed),
        "failed_policy_episodes": sum(int(not row["success"]) for row in completed),
        "execution_failures": failures,
        "render_settings": render_settings,
        "max_successful_episodes_per_task": cap,
        "skipped_episodes_due_to_success_cap": sum(
            row["planned_episodes"] - row["completed_episodes"]
            for row in group_summaries
            if row["stop_reason"] == "success_cap"
        ),
        "completed_task_groups": sum(int(row["complete"]) for row in group_summaries),
        "selected_task_groups": len(group_summaries),
        "complete": complete,
        "groups": group_summaries,
        "inference_servers": [f"{host}:{port}" for host, port in endpoints],
    }
    atomic_write_json(campaign_root / "collection" / "rollout_summary.json", summary)
    if not complete:
        raise SystemExit("Rollout incomplete; rerun the same command with --resume")
    effective_ids = {row["episode_id"] for row in completed}
    atomic_write_jsonl(
        campaign_root / "collection" / "collected_plan.jsonl",
        [row for row in selected if row["episode_id"] in effective_ids],
    )
    print(
        f"Rollout selection complete: {json.dumps(summary, sort_keys=True)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
