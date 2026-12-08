#!/usr/bin/env python3
"""Collect every eligible episode, isolating failures and retrying them on resume."""

from __future__ import annotations

import sys
from pathlib import Path


import argparse
import concurrent.futures
import random
import socket
from contextlib import suppress
from itertools import count

import numpy as np

from . import rollout
from .common import (
    ACTION_STRIDE,
    FPS,
    atomic_write_json,
    atomic_write_jsonl,
    benchmark_init_index,
    file_sha256,
    group_rows,
    load_json,
    load_jsonl,
    resolve_below,
    validate_init_index,
    validate_recorded_episode,
)
from .render import (
    add_render_arguments,
    check_render_backend,
    check_rollout_contract,
    parse_render_gpus,
    record_render_settings,
    submit_render_jobs,
)
from .protocol import request_actions, seeded_prompt
from .runtime import configure_libero


def _scan(campaign_root, rows, init_by_id):
    valid = []
    invalid = []
    for row in rows:
        path = resolve_below(campaign_root, row["raw_episode_path"])
        if not path.exists():
            continue
        try:
            valid.append(
                validate_recorded_episode(
                    path, init_by_id[row["episode_id"]], campaign_root
                )
            )
        except Exception as exc:
            invalid.append({"episode_id": row["episode_id"], "error": repr(exc)})
    return valid, invalid


def _seeded_request(env, seed):
    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    chunks = count()

    def request(connection, instruction, state, head, wrist):
        prompt = seeded_prompt(instruction, seed, next(chunks))
        return request_actions(connection, prompt, state, head, wrist)

    return request


def _collect_group(job):
    (
        rows,
        init_by_id,
        root_text,
        repo_text,
        image_size,
        settle_steps,
        checkpoint_id,
        endpoint,
        cap,
        prior_successes,
        timeout,
        seed_policy,
    ) = job
    root = Path(root_text)
    repo = Path(repo_text)
    configure_libero(repo)
    from libero.libero.envs import OffScreenRenderEnv

    env = None
    connection = None
    results = []
    official_states = None
    for row in rows:
        if cap and prior_successes >= cap:
            break
        try:
            if env is None:
                bddl = resolve_below(repo, row["bddl_path"])
                if file_sha256(bddl) != row["bddl_sha256"]:
                    raise ValueError("BDDL changed since initialization")
                env = OffScreenRenderEnv(
                    bddl_file_name=str(bddl),
                    camera_heights=image_size,
                    camera_widths=image_size,
                )
            if connection is None:
                connection = socket.create_connection(endpoint, timeout=timeout)
                connection.settimeout(timeout)
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            init = init_by_id[row["episode_id"]]
            initial_state = None
            if "official_init_state_index" in init:
                if official_states is None:
                    from libero.libero import benchmark

                    suite = benchmark.get_benchmark_dict()[row["benchmark_suite"]]()
                    official_states = suite.get_task_init_states(row["task_index"])
                initial_state = np.asarray(
                    official_states[init["official_init_state_index"]]
                )
            request_fn = _seeded_request(env, init["seed"]) if seed_policy else None
            result = rollout._record_episode(
                env,
                connection,
                row,
                init,
                root,
                image_size,
                settle_steps,
                checkpoint_id,
                request_fn=request_fn,
                initial_state=initial_state,
            )
            prior_successes += int(result["success"])
            result["status"] = "completed"
        except Exception as exc:
            # A simulator or TCP failure affects this attempt, not later episodes.
            result = {
                "episode_id": row["episode_id"],
                "status": "failed",
                "error": repr(exc),
            }
            atomic_write_json(
                root / "collection/rollout_errors" / (row["episode_id"] + ".json"),
                result,
            )
            if connection is not None:
                with suppress(OSError):
                    connection.close()
                connection = None
            if env is not None:
                with suppress(Exception):
                    env.close()
                env = None
        results.append(result)
        print(
            "EPISODE {} status={} success={} error={}".format(
                row["episode_id"],
                result["status"],
                result.get("success"),
                result.get("error"),
            ),
            flush=True,
        )
    if connection is not None:
        connection.close()
    if env is not None:
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--episode-ids", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--port", type=int, default=29920)
    parser.add_argument("--additional-port", type=int, action="append", default=[])
    parser.add_argument("--max-successful-episodes-per-task", type=int, default=30)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--seed-policy", action="store_true")
    add_render_arguments(parser)
    args = parser.parse_args()
    check_render_backend(args.render_backend)
    devices = parse_render_gpus(args.render_backend, args.render_gpus)
    if args.worker_cpu_threads < 1 or args.workers < max(1, len(devices)):
        parser.error("Need positive threads and at least one worker per render GPU")
    if (
        args.workers < 1
        or args.max_successful_episodes_per_task < 0
        or args.request_timeout <= 0
    ):
        parser.error("Invalid workers, cap or timeout")
    root = args.campaign_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint if checkpoint.is_file() else checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(checkpoint / "model.safetensors")
    campaign = load_json(root / "campaign.json")
    plan = load_jsonl(root / "collection/plan.jsonl")
    init = load_jsonl(root / "collection/init_states.jsonl")
    promotion = load_jsonl(root / "promotion/episodes.jsonl")
    official = campaign.get("initial_state_source") == "libero_pro_benchmark"
    if official:
        if args.max_successful_episodes_per_task:
            parser.error("Official evaluation must run without a success cap")
        if init != benchmark_init_index(plan, promotion):
            raise ValueError("Initial-state index differs from the official benchmark manifest")
    else:
        validate_init_index(plan, init, (row["init_state_sha256"] for row in promotion))
    rows = load_jsonl(args.episode_ids) if args.episode_ids else plan
    by_id = {row["episode_id"]: row for row in plan}
    if (
        not rows
        or any(row != by_id.get(row["episode_id"]) for row in rows)
        or len({row["episode_id"] for row in rows}) != len(rows)
    ):
        raise ValueError("Rollout subset must be a distinct subset of immutable plan")
    init_by_id = {row["episode_id"]: row for row in init}
    cap = args.max_successful_episodes_per_task
    endpoints = rollout._inference_endpoints(
        "127.0.0.1", args.port, args.additional_port
    )
    if devices and len(devices) != len(endpoints):
        parser.error("EGL requires one render GPU per policy endpoint")
    contract = {
        "schema_version": "libero_self_evolving_rollout_v1",
        "campaign_id": campaign["campaign_id"],
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_path": str(checkpoint),
        "server": f"127.0.0.1:{args.port}",
        "fps": FPS,
        "action_stride": ACTION_STRIDE,
        "image_size": campaign["image_size"],
        "settle_steps": campaign["settle_steps"],
    }
    if args.render_backend == "egl":
        contract["render_backend"] = "egl"
    if cap:
        contract["max_successful_episodes_per_task"] = cap
    if args.seed_policy:
        contract["seed_policy"] = True
    path = root / "collection/rollout.json"
    if path.exists():
        check_rollout_contract(load_json(path), contract)
    atomic_write_json(path, contract)
    valid, invalid = _scan(root, rows, init_by_id)
    completed_ids = {row["episode_id"] for row in valid}
    invalid_ids = {row["episode_id"] for row in invalid}
    successes = {
        group: sum(int(row["success"]) for row in items)
        for group, items in group_rows(valid).items()
    }
    if cap and any(value > cap for value in successes.values()):
        raise ValueError("Existing rollout exceeds requested success cap")
    pending = [
        row
        for row in rows
        if row["episode_id"] not in completed_ids | invalid_ids
        and (not cap or successes.get(row["task_group_id"], 0) < cap)
    ]
    jobs = [
        (
            items,
            init_by_id,
            str(root),
            str(args.repo_root.resolve()) if args.repo_root else campaign["repo_root"],
            campaign["image_size"],
            campaign["settle_steps"],
            args.checkpoint_id,
            endpoints[index % len(endpoints)],
            cap,
            successes.get(group, 0),
            args.request_timeout,
            args.seed_policy,
        )
        for index, (group, items) in enumerate(group_rows(pending).items())
    ]
    failures = list(invalid)
    render_settings = record_render_settings(root, args, devices, jobs)
    if jobs:
        with submit_render_jobs(
            _collect_group,
            jobs,
            workers=args.workers,
            backend=args.render_backend,
            devices=devices,
            threads=args.worker_cpu_threads,
        ) as futures:
            for future in concurrent.futures.as_completed(futures):
                try:
                    failures.extend(
                        result
                        for result in future.result()
                        if result["status"] == "failed"
                    )
                except Exception as exc:
                    failures.extend(
                        {"episode_id": row["episode_id"], "error": repr(exc)}
                        for row in futures[future][0]
                    )
    valid, invalid = _scan(root, rows, init_by_id)
    groups = []
    valid_groups = group_rows(valid)
    for group, items in group_rows(rows).items():
        done = valid_groups.get(group, [])
        count = sum(int(row["success"]) for row in done)
        capped = bool(cap and count >= cap)
        groups.append(
            {
                "task_group_id": group,
                "planned_episodes": len(items),
                "completed_episodes": len(done),
                "successful_episodes": count,
                "complete": capped or len(done) == len(items),
                "stop_reason": "success_cap"
                if capped
                else "episode_limit"
                if len(done) == len(items)
                else "execution_errors",
            }
        )
    done_ids = {row["episode_id"] for row in valid}
    failures = [row for row in failures if row["episode_id"] not in done_ids]
    summary = {
        "schema_version": "libero_resilient_rollout_summary_v1",
        "selected_episodes": len(rows),
        "initial_state_source": "libero_pro_benchmark" if official else "sampled",
        "completed_episodes": len(valid),
        "successful_episodes": sum(int(row["success"]) for row in valid),
        "execution_failures": failures,
        "render_settings": render_settings,
        "groups": groups,
        "complete": not failures and all(row["complete"] for row in groups),
        "max_successful_episodes_per_task": cap,
        "completed_task_groups": sum(int(row["complete"]) for row in groups),
    }
    atomic_write_json(root / "collection/resilient_rollout_summary.json", summary)
    atomic_write_jsonl(
        root / "collection/materialized_plan.jsonl",
        [row for row in rows if row["episode_id"] in done_ids],
    )
    print("ROLL OUT FINISHED", summary, flush=True)
    # Execution failures are recorded; successful later attempts and annotation proceed.


if __name__ == "__main__":
    main()
