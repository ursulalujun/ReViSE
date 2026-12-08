#!/usr/bin/env python3
"""Retry a frozen set of first-round failures before any LIBERO annotation."""

from __future__ import annotations

import sys
from pathlib import Path


import argparse
import concurrent.futures
import copy
import fcntl
import os
import random
import socket

import numpy as np

from .common import (
    atomic_write_json,
    atomic_write_jsonl,
    derive_seed,
    file_sha256,
    group_rows,
    init_state_sha256,
    load_json,
    load_jsonl,
    resolve_below,
    validate_init_index,
    validate_raw_episode,
    validate_recorded_episode,
)
from .render import (
    add_render_arguments,
    check_render_backend,
    check_resume_backend,
    parse_render_gpus,
    record_render_settings,
    submit_render_jobs,
)

DIRECTORY = "control/supplemental_rollout"
FILES = ("metadata.json", "trajectory.npz", "top_head.mp4", "hand_left.mp4", "terminal_head.png")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hashes(path):
    return {name: file_sha256(path / name) for name in FILES}


def _write_once(path, document):
    if path.exists():
        _require(
            load_json(path) == document, "Saved retry receipt changed: " + str(path)
        )
    else:
        atomic_write_json(path, document)


def attempt_seeds(seed, episode, attempts):
    _require(1 <= attempts <= 100, "Retry attempts must be between 1 and 100")
    base = derive_seed(seed, "supplemental:" + episode)
    values = [
        (base + number * 104729) % 2147483647 for number in range(1, attempts + 1)
    ]
    _require(len(set(values)) == attempts, "Retry seeds must be distinct")
    return values


def frozen_targets(plan, metadata, threshold):
    by_id = {row["episode_id"]: row for row in metadata}
    groups = group_rows(metadata)
    eligible = {
        group
        for group, rows in groups.items()
        if threshold == 0 or sum(int(row["success"]) for row in rows) < threshold
    }
    return [
        row
        for row in plan
        if row["episode_id"] in by_id
        and row["task_group_id"] in eligible
        and by_id[row["episode_id"]]["success"] is False
    ]


def _no_annotations(root):
    for name in (
        "collection/sim_grounding_bbox_all_v1",
        "collection/sim_grounding_bbox_point_trace_success_v1",
        "collection/vlm_grounding_bbox_point_failed_v1",
        "collection/vlm_grounding_bbox_point_trace_failed_v1",
        "analysis/collect_annotation_relabel_v1",
    ):
        _require(
            not (root / name).exists(),
            "Cannot introduce retries after annotation: " + name,
        )


def prepare(root, selection, attempts, threshold, seed, success_cap=0):
    _require(
        1 <= attempts <= 100 and threshold >= 0 and seed >= 0 and success_cap >= 0,
        "Invalid retry parameters",
    )
    work = root / DIRECTORY
    contract = {
        "format": "libero_supplemental_rollout_v1",
        "attempts": attempts,
        "group_success_threshold": threshold,
        "seed": seed,
        "code_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "retry_rollout.py",
                "rollout.py",
                "protocol.py",
                "qwen_server.py",
            )
        },
        "inputs": {
            str(path.relative_to(root)): file_sha256(path)
            for path in [
                root / "campaign.json",
                root / "collection/plan.jsonl",
                root / "collection/init_states.jsonl",
                root / "collection/rollout.json",
                root / "collection/materialized_plan.jsonl",
                selection,
            ]
        },
    }
    if success_cap:
        contract["max_successful_episodes_per_task"] = success_cap
    frozen = work / "freeze.json"
    if frozen.exists():
        saved = load_json(frozen)
        _require(
            saved["contract"] == contract, "Retry parameters or frozen inputs changed"
        )
        for name, digest in saved["files"].items():
            _require(
                file_sha256(work / name) == digest, "Frozen retry file changed: " + name
            )
        if not (work / "summary.json").exists():
            _no_annotations(root)
        return load_jsonl(work / "plan.jsonl")
    _no_annotations(root)
    baseline = load_json(root / "collection/resilient_rollout_summary.json")
    _require(
        baseline["complete"] is True and not baseline.get("supplemental_retry"),
        "A complete first round without previous supplemental rollout is required",
    )
    _require(
        not success_cap
        or all(
            group["successful_episodes"] <= success_cap for group in baseline["groups"]
        ),
        "First-round task group already exceeds retry success cap",
    )
    plan = load_jsonl(root / "collection/plan.jsonl")
    rows = load_jsonl(selection)
    by_id = {row["episode_id"]: row for row in plan}
    _require(
        bool(rows)
        and len({row["episode_id"] for row in rows}) == len(rows)
        and all(by_id.get(row["episode_id"]) == row for row in rows),
        "Retry selection differs from immutable plan",
    )
    init = load_jsonl(root / "collection/init_states.jsonl")
    promotion = load_jsonl(root / "promotion/episodes.jsonl")
    validate_init_index(plan, init, (row["init_state_sha256"] for row in promotion))
    init_by_id = {row["episode_id"]: row for row in init}
    metadata, inventory = [], []
    for row in rows:
        path = resolve_below(root, row["raw_episode_path"])
        if not path.exists():
            continue
        initial = init_by_id[row["episode_id"]]
        meta = validate_recorded_episode(path, initial, root)
        _require(type(meta["success"]) is bool, "Episode success must be boolean")
        metadata.append(meta)
        inventory.append(
            {"plan": row, "metadata_sha256": file_sha256(path / "metadata.json")}
        )
    grouped = group_rows(metadata)
    _require(
        len(metadata) == baseline["completed_episodes"]
        and sum(int(row["success"]) for row in metadata)
        == baseline["successful_episodes"],
        "First-round summary differs from recorded episodes",
    )
    _require(
        {g["task_group_id"] for g in baseline["groups"]} == set(group_rows(rows)),
        "First-round groups differ from selection",
    )
    for group in baseline["groups"]:
        actual = grouped.get(group["task_group_id"], [])
        _require(
            group["complete"]
            and group["completed_episodes"] == len(actual)
            and group["successful_episodes"] == sum(int(m["success"]) for m in actual),
            "First-round task group differs from recordings",
        )
    recorded = {m["episode_id"] for m in metadata}
    _require(
        load_jsonl(root / "collection/materialized_plan.jsonl")
        == [row for row in rows if row["episode_id"] in recorded],
        "Materialized plan differs from recorded episodes",
    )
    targets = []
    for row in frozen_targets(rows, metadata, threshold):
        initial = init_by_id[row["episode_id"]]
        validate_raw_episode(resolve_below(root, row["raw_episode_path"]), initial)
        state = resolve_below(root, row["init_state_path"]) / "state.npy"
        _require(
            init_state_sha256(np.load(str(state), allow_pickle=False))
            == initial["init_state_sha256"],
            "Initial scene changed: " + row["episode_id"],
        )
        targets.append(
            {
                "episode_id": row["episode_id"],
                "task_group_id": row["task_group_id"],
                "rollout_index": row["rollout_index"],
                "plan": row,
                "init": initial,
                "state_file_sha256": file_sha256(state),
                "original_sha256": _hashes(
                    resolve_below(root, row["raw_episode_path"])
                ),
                "seeds": attempt_seeds(seed, row["episode_id"], attempts),
            }
        )
    work.mkdir(parents=True, exist_ok=True)
    _write_once(work / "initial_rollout_summary.json", baseline)
    for name, content in [
        ("plan.jsonl", targets),
        ("initial_inventory.jsonl", inventory),
    ]:
        path = work / name
        if path.exists():
            _require(load_jsonl(path) == content, "Frozen retry plan changed: " + name)
        else:
            atomic_write_jsonl(path, content)
    _write_once(
        frozen,
        {
            "contract": contract,
            "files": {
                name: file_sha256(work / name)
                for name in (
                    "initial_rollout_summary.json",
                    "plan.jsonl",
                    "initial_inventory.jsonl",
                )
            },
        },
    )
    return targets


def _promote(root, row, candidate, result):
    work = root / DIRECTORY
    original = resolve_below(root, row["plan"]["raw_episode_path"])
    backup = work / "original_failures" / row["task_group_id"] / row["episode_id"]
    receipt = work / "transactions" / (row["episode_id"] + ".json")
    if not receipt.exists():
        _require(
            not backup.exists() and _hashes(original) == row["original_sha256"],
            "Original failure changed before backup",
        )
        _write_once(
            receipt,
            {
                "candidate": str(candidate.relative_to(root)),
                "original_sha256": row["original_sha256"],
                "candidate_sha256": _hashes(candidate),
                "result": result,
            },
        )
    intent = load_json(receipt)
    _require(
        intent["candidate"] == str(candidate.relative_to(root))
        and intent["original_sha256"] == row["original_sha256"],
        "Replacement transaction differs from frozen scene",
    )
    if not backup.exists():
        _require(
            _hashes(original) == intent["original_sha256"]
            and _hashes(candidate) == intent["candidate_sha256"],
            "Replacement inputs changed",
        )
        backup.parent.mkdir(parents=True, exist_ok=True)
        os.rename(str(original), str(backup))
    _require(
        _hashes(backup) == row["original_sha256"], "Original failure backup changed"
    )
    if not original.exists():
        _require(
            _hashes(candidate) == intent["candidate_sha256"],
            "Successful candidate changed",
        )
        os.rename(str(candidate), str(original))
    _require(
        _hashes(original) == intent["candidate_sha256"], "Replaced episode changed"
    )
    return intent["result"]


def retry_scene(root, row, record):
    work = root / DIRECTORY
    outcome_path = work / "outcomes" / (row["episode_id"] + ".json")
    if outcome_path.exists():
        return load_json(outcome_path)
    transaction = work / "transactions" / (row["episode_id"] + ".json")
    if transaction.exists():
        intent = load_json(transaction)
        result = _promote(
            root, row, resolve_below(root, intent["candidate"]), intent["result"]
        )
        atomic_write_json(outcome_path, result)
        return result
    original = resolve_below(root, row["plan"]["raw_episode_path"])
    _require(
        _hashes(original) == row["original_sha256"],
        "Original failure changed before retry",
    )
    attempts = []
    for number, seed in enumerate(row["seeds"], 1):
        relative = DIRECTORY + "/attempts/{}/{}/attempt-{}".format(
            row["task_group_id"], row["episode_id"], number
        )
        candidate = root / relative
        metadata = record(row, relative, seed)
        _require(
            metadata["episode_id"] == row["episode_id"]
            and type(metadata["success"]) is bool,
            "Retry returned invalid episode identity or outcome",
        )
        attempts.append(
            {
                "number": number,
                "seed": seed,
                "success": metadata["success"],
                "path": relative,
                "sha256": _hashes(candidate),
            }
        )
        print(
            "RETRY",
            row["episode_id"],
            number,
            "seed",
            seed,
            "success",
            metadata["success"],
            flush=True,
        )
        if metadata["success"]:
            result = {
                "episode_id": row["episode_id"],
                "recovered": True,
                "attempts": attempts,
            }
            result = _promote(root, row, candidate, result)
            atomic_write_json(outcome_path, result)
            return result
    _require(
        _hashes(original) == row["original_sha256"],
        "All-failed scene lost its original trajectory",
    )
    result = {"episode_id": row["episode_id"], "recovered": False, "attempts": attempts}
    atomic_write_json(outcome_path, result)
    return result


def retry_group(root, rows, record, initial_successes=0, success_cap=0):
    _require(
        initial_successes >= 0
        and (not success_cap or initial_successes <= success_cap),
        "Initial group successes exceed retry success cap",
    )
    successes = initial_successes
    results = []
    for row in rows:
        work = root / DIRECTORY
        outcome = work / "outcomes" / (row["episode_id"] + ".json")
        transaction = work / "transactions" / (row["episode_id"] + ".json")
        # Finish any interrupted promotion before counting that scene's success.
        if outcome.exists() or transaction.exists():
            result = retry_scene(root, row, record)
        elif success_cap and successes >= success_cap:
            original = resolve_below(root, row["plan"]["raw_episode_path"])
            _require(
                _hashes(original) == row["original_sha256"],
                "Skipped scene must preserve its original failure",
            )
            result = {
                "episode_id": row["episode_id"],
                "recovered": False,
                "attempts": [],
                "skipped": "group_success_cap_reached",
            }
            atomic_write_json(outcome, result)
        else:
            result = retry_scene(root, row, record)
        successes += int(result["recovered"])
        _require(
            not success_cap or successes <= success_cap,
            "Supplemental rollout exceeded group success cap",
        )
        results.append(result)
    return results


def _run_group(job):
    rows, root_text, endpoint, timeout, initial_successes, success_cap = job
    from . import rollout
    from .protocol import request_actions, seeded_prompt
    from .runtime import configure_libero

    root = Path(root_text)
    campaign = load_json(root / "campaign.json")
    manifest = load_json(root / "collection/rollout.json")
    repo = Path(campaign["repo_root"])
    configure_libero(repo)
    from libero.libero.envs import OffScreenRenderEnv

    bddl = resolve_below(repo, rows[0]["plan"]["bddl_path"])
    _require(
        file_sha256(bddl) == rows[0]["plan"]["bddl_sha256"], "BDDL changed before retry"
    )
    env, connection = None, None

    def record(row, relative, seed):
        nonlocal env, connection
        state = resolve_below(root, row["plan"]["init_state_path"]) / "state.npy"
        _require(
            file_sha256(state) == row["state_file_sha256"],
            "Retry initial scene changed",
        )
        _write_once(
            root / (relative + ".seed.json"),
            {
                "episode_id": row["episode_id"],
                "seed": seed,
                "initial_state_sha256": row["init"]["init_state_sha256"],
            },
        )
        if env is None:
            env = OffScreenRenderEnv(
                bddl_file_name=str(bddl),
                camera_heights=campaign["image_size"],
                camera_widths=campaign["image_size"],
            )
        if connection is None:
            connection = socket.create_connection(endpoint, timeout=timeout)
            connection.settimeout(timeout)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        random.seed(seed)
        np.random.seed(seed)
        env.seed(seed)
        chunk = [0]

        def seeded_request(sock, prompt, state, agent, wrist):
            encoded = seeded_prompt(prompt, seed, chunk[0])
            chunk[0] += 1
            return request_actions(sock, encoded, state, agent, wrist)

        result = rollout._record_episode(
            env,
            connection,
            dict(row["plan"], raw_episode_path=relative),
            row["init"],
            root,
            campaign["image_size"],
            campaign["settle_steps"],
            manifest["checkpoint_id"],
            request_fn=seeded_request,
        )
        meta = validate_raw_episode(root / relative, row["init"])
        _require(
            meta["checkpoint_id"] == manifest["checkpoint_id"]
            and meta["success"] == result["success"],
            "Retry checkpoint or outcome differs from recording",
        )
        return meta

    try:
        return retry_group(root, rows, record, initial_successes, success_cap)
    finally:
        if connection is not None:
            connection.close()
        if env is not None:
            env.close()


def finalize(root, rows, success_cap=0):
    work = root / DIRECTORY
    baseline = load_json(work / "initial_rollout_summary.json")
    group_successes = {
        group["task_group_id"]: group["successful_episodes"]
        for group in baseline["groups"]
    }
    selected = {row["episode_id"]: row for row in rows}
    init = {
        row["episode_id"]: row
        for row in load_jsonl(root / "collection/init_states.jsonl")
    }
    metadata, outcomes = [], []
    for item in load_jsonl(work / "initial_inventory.jsonl"):
        plan = item["plan"]
        eid = plan["episode_id"]
        path = resolve_below(root, plan["raw_episode_path"])
        meta = validate_recorded_episode(path, init[eid], root)
        metadata.append(meta)
        if eid not in selected:
            _require(
                file_sha256(path / "metadata.json") == item["metadata_sha256"],
                "Unselected episode changed: " + eid,
            )
            continue
        row = selected[eid]
        _require(
            file_sha256(resolve_below(root, plan["init_state_path"]) / "state.npy")
            == row["state_file_sha256"],
            "Retry initial state changed",
        )
        outcome = load_json(work / "outcomes" / (eid + ".json"))
        attempts = outcome["attempts"]
        _require(
            outcome["episode_id"] == eid and type(outcome["recovered"]) is bool,
            "Invalid retry outcome",
        )
        group = row["task_group_id"]
        if "skipped" in outcome:
            _require(
                outcome["skipped"] == "group_success_cap_reached"
                and success_cap > 0
                and group_successes[group] == success_cap
                and not outcome["recovered"]
                and not attempts,
                "Skipped retry scene requires a reached group success cap",
            )
        else:
            _require(
                1 <= len(attempts) <= len(row["seeds"])
                and (not success_cap or group_successes[group] < success_cap),
                "Invalid retry attempts or retry continued after group success cap",
            )
            _require(
                outcome["recovered"] or len(attempts) == len(row["seeds"]),
                "All-failed scene must exhaust its attempts",
            )
        group_successes[group] += int(outcome["recovered"])
        for number, attempt in enumerate(attempts, 1):
            _require(
                attempt["number"] == number
                and attempt["seed"] == row["seeds"][number - 1]
                and attempt["success"]
                == (outcome["recovered"] and number == len(attempts)),
                "Retry attempts must have distinct seeds and stop at first success",
            )
            recorded = (
                path if attempt["success"] else resolve_below(root, attempt["path"])
            )
            _require(
                _hashes(recorded) == attempt["sha256"], "Saved retry attempt changed"
            )
            attempt_meta = validate_raw_episode(recorded, row["init"])
            _require(
                attempt_meta["success"] == attempt["success"]
                and attempt_meta["checkpoint_id"] == meta["checkpoint_id"],
                "Retry outcome does not match recording",
            )
            seed_receipt = load_json(root / (attempt["path"] + ".seed.json"))
            _require(
                seed_receipt
                == {
                    "episode_id": eid,
                    "seed": attempt["seed"],
                    "initial_state_sha256": row["init"]["init_state_sha256"],
                },
                "Retry seed receipt changed",
            )
        if outcome["recovered"]:
            backup = work / "original_failures" / row["task_group_id"] / eid
            _require(
                meta["success"] is True and _hashes(backup) == row["original_sha256"],
                "Successful replacement lacks original failure backup",
            )
        else:
            _require(
                meta["success"] is False and _hashes(path) == row["original_sha256"],
                "All-failed scene must preserve original recording",
            )
        outcomes.append(outcome)
    summary = copy.deepcopy(baseline)
    grouped = group_rows(metadata)
    for group in summary["groups"]:
        group["successful_episodes"] = sum(
            int(m["success"]) for m in grouped.get(group["task_group_id"], [])
        )
    summary["successful_episodes"] = sum(int(m["success"]) for m in metadata)
    _require(
        not success_cap
        or all(
            group["successful_episodes"] <= success_cap for group in summary["groups"]
        ),
        "Final task group exceeds retry success cap",
    )
    recovered = sum(int(result["recovered"]) for result in outcomes)
    _require(
        summary["successful_episodes"] - baseline["successful_episodes"] == recovered,
        "Recovered scene count differs from success increase",
    )
    report = {
        "complete": True,
        "scenes": len(rows),
        "groups": len(group_rows(rows)),
        "attempts": sum(len(result["attempts"]) for result in outcomes),
        "maximum_attempts": sum(len(row["seeds"]) for row in rows),
        "recovered_scenes": recovered,
        "initial_successful_episodes": baseline["successful_episodes"],
        "final_successful_episodes": summary["successful_episodes"],
        "selection": "frozen_first_round_failures",
    }
    if success_cap:
        report["max_successful_episodes_per_task"] = success_cap
        report["skipped_scenes"] = sum("skipped" in result for result in outcomes)
    summary["supplemental_retry"] = dict(
        report,
        report=str(work / "summary.json"),
        original_success_cap_applies_to_initial_round_only=not bool(success_cap),
    )
    path = root / "collection/resilient_rollout_summary.json"
    _require(
        load_json(path) in (baseline, summary),
        "Rollout summary changed outside retry stage",
    )
    _write_once(work / "summary.json", report)
    atomic_write_json(path, summary)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--episode-ids", type=Path, required=True)
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--group-success-threshold", type=int, default=10)
    parser.add_argument("--max-successful-episodes-per-task", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--additional-port", type=int, action="append", default=[])
    add_render_arguments(parser)
    args = parser.parse_args()
    check_render_backend(args.render_backend)
    devices = parse_render_gpus(args.render_backend, args.render_gpus)
    if args.worker_cpu_threads < 1 or args.workers < max(1, len(devices)):
        parser.error("Need positive threads and at least one worker per render GPU")
    if (
        args.workers < 1
        or args.request_timeout <= 0
        or args.max_successful_episodes_per_task < 0
    ):
        parser.error(
            "Workers and request timeout must be positive; success cap must be nonnegative"
        )
    root = args.campaign_root.expanduser().resolve()
    (root / "control").mkdir(exist_ok=True)
    with (root / "control/supplemental_rollout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_resume_backend(
            load_json(root / "collection/rollout.json"), args.render_backend
        )
        rows = prepare(
            root,
            args.episode_ids.resolve(),
            args.attempts,
            args.group_success_threshold,
            args.seed,
            args.max_successful_episodes_per_task,
        )
        from .rollout import _inference_endpoints

        endpoints = _inference_endpoints("127.0.0.1", args.port, args.additional_port)
        if devices and len(devices) != len(endpoints):
            parser.error("EGL requires one render GPU per policy endpoint")
        baseline = load_json(root / DIRECTORY / "initial_rollout_summary.json")
        initial_successes = {
            group["task_group_id"]: group["successful_episodes"]
            for group in baseline["groups"]
        }
        jobs = [
            (
                items,
                str(root),
                endpoints[index % len(endpoints)],
                args.request_timeout,
                initial_successes[group],
                args.max_successful_episodes_per_task,
            )
            for index, (group, items) in enumerate(group_rows(rows).items())
        ]
        record_render_settings(root, args, devices, jobs, name="retry_rollout")
        if jobs:
            with submit_render_jobs(
                _run_group,
                jobs,
                workers=args.workers,
                backend=args.render_backend,
                devices=devices,
                threads=args.worker_cpu_threads,
            ) as futures:
                for future in concurrent.futures.as_completed(futures):
                    print("RETRY_GROUP_DONE", len(future.result()), flush=True)
        print(
            "SUPPLEMENTAL_ROLLOUT_FINISHED",
            finalize(root, rows, args.max_successful_episodes_per_task),
            flush=True,
        )


if __name__ == "__main__":
    main()
