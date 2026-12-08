#!/usr/bin/env python3
"""Create an isolated LIBERO-Pro collection plan and collision-free init states.

Run simulation-dependent commands through ``run_with_osmesa.sh``
and the repository's Python 3.8 environment.
"""

from __future__ import annotations

import sys
from pathlib import Path



import argparse
import concurrent.futures
import multiprocessing
import os
import tempfile
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .common import (
    ACTION_STRIDE,
    CAMPAIGN_SCHEMA_VERSION,
    DEFAULT_SUITES,
    FPS,
    INIT_STATE_SCHEMA_VERSION,
    PROMOTION_MANIFEST_SCHEMA_VERSION,
    SUPPORTED_CONDITIONS,
    atomic_write_json,
    atomic_write_jsonl,
    benchmark_init_index,
    benchmark_suite_name,
    build_collection_plan,
    canonical_init_state,
    derive_seed,
    file_sha256,
    init_state_sha256,
    load_json,
    load_jsonl,
    relative_to_root,
    resolve_below,
    validate_campaign_id,
    validate_init_index,
)
from .runtime import DEFAULT_LIBERO_ROOT, configure_libero, validate_scene_instruction


def _parse_names(value: str, allowed: Sequence[str], label: str) -> Tuple[str, ...]:
    selected = tuple(part.strip() for part in value.split(",") if part.strip())
    if not selected or len(selected) != len(set(selected)):
        raise ValueError(f"{label} must contain distinct comma-separated names")
    unsupported = sorted(set(selected).difference(allowed))
    if unsupported:
        raise ValueError(f"Unsupported {label}: {unsupported}")
    return selected


def _parse_task_indices(value: str) -> Tuple[int, ...]:
    if value.strip().lower() == "all":
        return tuple(range(10))
    indices = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if (
        not indices
        or len(indices) != len(set(indices))
        or any(index < 0 or index > 9 for index in indices)
    ):
        raise ValueError(
            "task-indices must be 'all' or distinct integers from 0 through 9"
        )
    return indices


def _discover_tasks(
    repo_root: Path,
    suites: Sequence[str],
    conditions: Sequence[str],
    task_indices: Sequence[int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    configure_libero(repo_root)
    from libero.libero import benchmark
    from libero.libero.envs import bddl_utils
    from libero.libero.utils.instruction_consistency import validate_instruction

    registered = benchmark.get_benchmark_dict()
    task_records = []
    promotion_rows = []
    for base_suite in suites:
        for condition in conditions:
            suite_label = benchmark_suite_name(base_suite, condition)
            if suite_label not in registered:
                raise ValueError(f"Benchmark suite is not registered: {suite_label}")
            suite = registered[suite_label]()
            if suite.n_tasks != 10:
                raise ValueError(
                    f"Expected 10 tasks in {suite_label}, found {suite.n_tasks}"
                )
            for task_index in task_indices:
                task = suite.get_task(task_index)
                bddl_path = Path(suite.get_task_bddl_file_path(task_index)).resolve()
                instruction = str(
                    bddl_utils.get_problem_info(str(bddl_path))["language_instruction"]
                ).strip()
                validate_instruction(bddl_path, instruction)
                task_record = {
                    "base_suite": base_suite,
                    "condition": condition,
                    "benchmark_suite": suite_label,
                    "task_index": task_index,
                    "task_name": task.name,
                    "instruction": instruction,
                    "bddl_path": relative_to_root(bddl_path, repo_root),
                    "bddl_sha256": file_sha256(bddl_path),
                }
                task_records.append(task_record)
                formal_states = np.asarray(suite.get_task_init_states(task_index))
                if formal_states.ndim != 2 or len(formal_states) != 50:
                    raise ValueError(
                        f"Expected 50 promotion init states for {suite_label} task {task_index}, found {len(formal_states)}"
                    )
                for promotion_index, formal_state in enumerate(formal_states):
                    promotion_rows.append(
                        {
                            "schema_version": PROMOTION_MANIFEST_SCHEMA_VERSION,
                            "role": "promotion",
                            "trainable": False,
                            "episode_id": f"promotion__{suite_label}__task-{task_index:02d}__episode-{promotion_index:03d}",
                            "base_suite": base_suite,
                            "condition": condition,
                            "benchmark_suite": suite_label,
                            "task_index": task_index,
                            "task_name": task.name,
                            "instruction": instruction,
                            "bddl_path": task_record["bddl_path"],
                            "bddl_sha256": task_record["bddl_sha256"],
                            "official_init_state_index": promotion_index,
                            "init_state_sha256": init_state_sha256(formal_state),
                        }
                    )
    if len({row["init_state_sha256"] for row in promotion_rows}) != len(promotion_rows):
        raise ValueError("Official benchmark initial states must be globally unique")
    return task_records, promotion_rows


def _campaign_contract(args: argparse.Namespace, repo_root: Path) -> Dict[str, Any]:
    suites = _parse_names(args.suites, DEFAULT_SUITES, "suites")
    conditions = _parse_names(args.conditions, SUPPORTED_CONDITIONS, "conditions")
    task_indices = _parse_task_indices(args.task_indices)
    contract = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "campaign_id": validate_campaign_id(args.campaign_id),
        "repo_root": str(repo_root),
        "suites": list(suites),
        "conditions": list(conditions),
        "task_indices": list(task_indices),
        "episodes_per_task_condition": args.episodes_per_task,
        "campaign_seed": args.seed,
        "fps": FPS,
        "action_stride": ACTION_STRIDE,
        "image_size": args.image_size,
        "settle_steps": args.settle_steps,
        "evolving_mode": "baseline",
        "roles": {
            "collection": {"path": "collection", "may_train": True},
            "promotion": {"path": "promotion", "may_train": False},
        },
    }
    if args.official_evaluation:
        contract["initial_state_source"] = "libero_pro_benchmark"
        contract["roles"]["collection"]["may_train"] = False
    return contract


def _initialize_campaign(
    campaign_root: Path,
    contract: Mapping[str, Any],
    plan_rows: Sequence[Mapping[str, Any]],
    promotion_rows: Sequence[Mapping[str, Any]],
) -> None:
    campaign_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{campaign_root.name}-", dir=str(campaign_root.parent)
    ) as temporary:
        staged_root = Path(temporary) / campaign_root.name
        (staged_root / "collection" / "init_states").mkdir(parents=True)
        (staged_root / "collection" / "episodes").mkdir()
        (staged_root / "collection" / "exports").mkdir()
        (staged_root / "promotion").mkdir()
        campaign = dict(contract)
        campaign["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        campaign["expected_task_condition_count"] = len(
            {row["task_group_id"] for row in plan_rows}
        )
        campaign["expected_collection_episode_count"] = len(plan_rows)
        campaign["promotion_episode_count"] = len(promotion_rows)
        atomic_write_json(staged_root / "campaign.json", campaign)
        atomic_write_jsonl(staged_root / "collection" / "plan.jsonl", plan_rows)
        atomic_write_jsonl(staged_root / "promotion" / "episodes.jsonl", promotion_rows)
        os.replace(str(staged_root), str(campaign_root))


def _verify_existing_campaign(
    campaign_root: Path,
    contract: Mapping[str, Any],
    expected_plan: Sequence[Mapping[str, Any]],
    expected_promotion: Sequence[Mapping[str, Any]],
) -> None:
    campaign = load_json(campaign_root / "campaign.json")
    for key, value in contract.items():
        if campaign.get(key) != value:
            raise ValueError(f"Cannot resume: campaign field {key!r} differs")
    if load_jsonl(campaign_root / "collection" / "plan.jsonl") != list(expected_plan):
        raise ValueError(
            "Cannot resume: collection plan differs from repository task files"
        )
    if load_jsonl(campaign_root / "promotion" / "episodes.jsonl") != list(
        expected_promotion
    ):
        raise ValueError(
            "Cannot resume: promotion manifest differs from repository test data"
        )


def _load_init_bundle(
    campaign_root: Path, plan_row: Mapping[str, Any], campaign_seed: int
) -> Dict[str, Any]:
    bundle_root = resolve_below(campaign_root, plan_row["init_state_path"])
    metadata = load_json(bundle_root / "metadata.json")
    state = np.load(str(bundle_root / "state.npy"), allow_pickle=False)
    if metadata.get("schema_version") != INIT_STATE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported init-state bundle schema: {bundle_root}")
    if metadata.get("episode_id") != plan_row["episode_id"]:
        raise ValueError(f"Init-state episode identity mismatch: {bundle_root}")
    if metadata.get("task_group_id") != plan_row["task_group_id"]:
        raise ValueError(f"Init-state task-group identity mismatch: {bundle_root}")
    attempt = metadata.get("seed_attempt")
    seed = metadata.get("seed")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError(f"Invalid init-state seed attempt: {bundle_root}")
    if seed != derive_seed(campaign_seed, plan_row["episode_id"], attempt):
        raise ValueError(f"Init-state seed metadata mismatch: {bundle_root}")
    actual_hash = init_state_sha256(state)
    if metadata.get("init_state_sha256") != actual_hash:
        raise ValueError(f"Init-state hash mismatch: {bundle_root}")
    if metadata.get("state_dimension") != int(state.shape[0]):
        raise ValueError(f"Init-state dimension metadata mismatch: {bundle_root}")
    return metadata


def _write_init_bundle(
    campaign_root: Path,
    plan_row: Mapping[str, Any],
    state: np.ndarray,
    seed: int,
    attempt: int,
) -> Dict[str, Any]:
    bundle_root = resolve_below(campaign_root, plan_row["init_state_path"])
    bundle_root.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": INIT_STATE_SCHEMA_VERSION,
        "episode_id": plan_row["episode_id"],
        "task_group_id": plan_row["task_group_id"],
        "seed": seed,
        "seed_attempt": attempt,
        "init_state_sha256": init_state_sha256(state),
        "state_dimension": int(state.shape[0]),
    }
    with tempfile.TemporaryDirectory(
        prefix=".{}-".format(plan_row["episode_id"]), dir=str(bundle_root.parent)
    ) as temporary:
        staged_root = Path(temporary) / plan_row["episode_id"]
        staged_root.mkdir()
        with (staged_root / "state.npy").open("wb") as output:
            np.save(output, state, allow_pickle=False)
            output.flush()
            os.fsync(output.fileno())
        atomic_write_json(staged_root / "metadata.json", metadata)
        os.replace(str(staged_root), str(bundle_root))
    return metadata


@contextmanager
def _init_sampler(task_group_id):
    from libero.libero.envs.regions import REGION_SAMPLERS, Libero100TableRegionSampler

    # Boundary shrinking collapses these 5cm regions to fixed promotion states.
    # Use the existing LIBERO-10 sampler to keep centers inside the BDDL ranges.
    samplers = REGION_SAMPLERS["libero_tabletop_manipulation"]
    original = samplers["table"]
    if task_group_id in ("libero_10__env__task-04", "libero_10__env__task-06"):
        samplers["table"] = Libero100TableRegionSampler
        print(
            f"INIT SAMPLER {task_group_id}: object centers inside original BDDL ranges",
            flush=True,
        )
    try:
        yield
    finally:
        samplers["table"] = original


def _generate_init_states(
    campaign_root: Path,
    repo_root: Path,
    plan_rows: Sequence[Mapping[str, Any]],
    promotion_rows: Sequence[Mapping[str, Any]],
    additional_reserved_hashes: Sequence[str],
    campaign_seed: int,
    max_new_states: int,
) -> Tuple[List[Dict[str, Any]], int]:
    configure_libero(repo_root)
    from libero.libero.envs import OffScreenRenderEnv

    reserved_hashes = {row["init_state_sha256"] for row in promotion_rows}
    reserved_hashes.update(additional_reserved_hashes)
    seen_hashes = set()
    init_rows = []
    new_count = 0
    current_group = None
    env = None
    sampler_context = None
    try:
        for plan_row in plan_rows:
            bundle_root = resolve_below(campaign_root, plan_row["init_state_path"])
            if bundle_root.is_dir():
                metadata = _load_init_bundle(campaign_root, plan_row, campaign_seed)
                state_hash = metadata["init_state_sha256"]
                if state_hash in reserved_hashes or state_hash in seen_hashes:
                    raise ValueError(
                        f"Existing collection init state is not isolated: {state_hash}"
                    )
                seen_hashes.add(state_hash)
                init_rows.append({**dict(plan_row), **metadata})
                continue
            if max_new_states and new_count >= max_new_states:
                break
            if bundle_root.exists():
                raise ValueError(
                    f"Incomplete init-state bundle path exists: {bundle_root}"
                )
            if current_group != plan_row["task_group_id"]:
                if env is not None:
                    env.close()
                    env = None
                if sampler_context is not None:
                    sampler_context.__exit__(None, None, None)
                    sampler_context = None
                bddl_path = resolve_below(repo_root, plan_row["bddl_path"])
                if file_sha256(bddl_path) != plan_row["bddl_sha256"]:
                    raise ValueError(
                        f"BDDL changed after campaign planning: {bddl_path}"
                    )
                sampler_context = _init_sampler(plan_row["task_group_id"])
                sampler_context.__enter__()
                env = OffScreenRenderEnv(
                    bddl_file_name=str(bddl_path), camera_heights=64, camera_widths=64
                )
                validate_scene_instruction(bddl_path, plan_row["instruction"], env)
                current_group = plan_row["task_group_id"]
            metadata = None
            for attempt in range(1000):
                seed = derive_seed(campaign_seed, plan_row["episode_id"], attempt)
                env.seed(seed)
                env.reset()
                state = canonical_init_state(env.get_sim_state())
                state_hash = init_state_sha256(state)
                if state_hash in reserved_hashes or state_hash in seen_hashes:
                    continue
                metadata = _write_init_bundle(
                    campaign_root, plan_row, state, seed=seed, attempt=attempt
                )
                seen_hashes.add(state_hash)
                init_rows.append({**dict(plan_row), **metadata})
                new_count += 1
                print(
                    "INIT {}/{} {} seed={} attempt={}".format(
                        len(init_rows),
                        len(plan_rows),
                        plan_row["episode_id"],
                        seed,
                        attempt,
                    ),
                    flush=True,
                )
                break
            if metadata is None:
                raise RuntimeError(
                    "Could not generate a unique init state for {} after 1000 attempts".format(
                        plan_row["episode_id"]
                    )
                )
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if sampler_context is not None:
                sampler_context.__exit__(None, None, None)
    return init_rows, new_count


def _load_existing_init_rows(
    campaign_root: Path,
    plan_rows: Sequence[Mapping[str, Any]],
    campaign_seed: int,
    reserved_hashes: Sequence[str],
) -> Tuple[Dict[str, Dict[str, Any]], set]:
    """Validate every materialized bundle before a parallel resume."""
    reserved = set(reserved_hashes)
    seen_hashes = set()
    init_by_id = {}
    for plan_row in plan_rows:
        bundle_root = resolve_below(campaign_root, plan_row["init_state_path"])
        if bundle_root.is_dir():
            metadata = _load_init_bundle(campaign_root, plan_row, campaign_seed)
            state_hash = metadata["init_state_sha256"]
            if state_hash in reserved or state_hash in seen_hashes:
                raise ValueError(
                    f"Existing collection init state is not isolated: {state_hash}"
                )
            seen_hashes.add(state_hash)
            init_by_id[plan_row["episode_id"]] = {
                **dict(plan_row),
                **metadata,
            }
        elif bundle_root.exists():
            raise ValueError(f"Incomplete init-state bundle path exists: {bundle_root}")
    return init_by_id, seen_hashes


def _generate_init_group_parallel(job: Tuple[Any, ...]) -> int:
    """Generate one task-condition group in an isolated simulator process."""
    (
        campaign_root_text,
        repo_root_text,
        plan_rows,
        campaign_seed,
        shared_hash_owners,
        shared_lock,
        shared_ready_count,
        total_plan_count,
    ) = job
    configure_libero(Path(repo_root_text))
    from libero.libero.envs import OffScreenRenderEnv

    campaign_root = Path(campaign_root_text)
    repo_root = Path(repo_root_text)
    first_row = plan_rows[0]
    bddl_path = resolve_below(repo_root, first_row["bddl_path"])
    if file_sha256(bddl_path) != first_row["bddl_sha256"]:
        raise ValueError(f"BDDL changed after campaign planning: {bddl_path}")
    with _init_sampler(first_row["task_group_id"]):
        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path), camera_heights=64, camera_widths=64
        )
        created = 0
        try:
            validate_scene_instruction(bddl_path, first_row["instruction"], env)
            for plan_row in plan_rows:
                metadata = None
                for attempt in range(1000):
                    seed = derive_seed(campaign_seed, plan_row["episode_id"], attempt)
                    env.seed(seed)
                    env.reset()
                    state = canonical_init_state(env.get_sim_state())
                    state_hash = init_state_sha256(state)
                    with shared_lock:
                        if state_hash in shared_hash_owners:
                            continue
                        shared_hash_owners[state_hash] = plan_row["episode_id"]
                    try:
                        metadata = _write_init_bundle(
                            campaign_root, plan_row, state, seed=seed, attempt=attempt
                        )
                    except BaseException:
                        with shared_lock:
                            if (
                                shared_hash_owners.get(state_hash)
                                == plan_row["episode_id"]
                            ):
                                shared_hash_owners.pop(state_hash, None)
                        raise
                    with shared_lock:
                        shared_ready_count.value += 1
                        ready_count = shared_ready_count.value
                    created += 1
                    print(
                        "INIT {}/{} {} seed={} attempt={}".format(
                            ready_count,
                            total_plan_count,
                            plan_row["episode_id"],
                            seed,
                            attempt,
                        ),
                        flush=True,
                    )
                    break
                if metadata is None:
                    raise RuntimeError(
                        "Could not generate a unique init state for {} after 1000 attempts".format(
                            plan_row["episode_id"]
                        )
                    )
        finally:
            env.close()
    return created


def _generate_init_states_parallel(
    campaign_root: Path,
    repo_root: Path,
    plan_rows: Sequence[Mapping[str, Any]],
    promotion_rows: Sequence[Mapping[str, Any]],
    additional_reserved_hashes: Sequence[str],
    campaign_seed: int,
    max_new_states: int,
    workers: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Generate independent task groups concurrently with global hash reservation."""
    reserved_hashes = {row["init_state_sha256"] for row in promotion_rows}
    reserved_hashes.update(additional_reserved_hashes)
    init_by_id, existing_hashes = _load_existing_init_rows(
        campaign_root, plan_rows, campaign_seed, reserved_hashes
    )
    missing_rows = [row for row in plan_rows if row["episode_id"] not in init_by_id]
    if max_new_states:
        missing_rows = missing_rows[:max_new_states]
    grouped = {}
    for row in missing_rows:
        grouped.setdefault(row["task_group_id"], []).append(row)
    if not grouped:
        return [init_by_id[row["episode_id"]] for row in plan_rows], 0

    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager:
        hash_owners = manager.dict(
            {state_hash: "reserved" for state_hash in reserved_hashes}
        )
        hash_owners.update({state_hash: "existing" for state_hash in existing_hashes})
        lock = manager.RLock()
        ready_count = manager.Value("i", len(init_by_id))
        jobs = [
            (
                str(campaign_root),
                str(repo_root),
                rows,
                campaign_seed,
                hash_owners,
                lock,
                ready_count,
                len(plan_rows),
            )
            for rows in grouped.values()
        ]
        print(
            f"Parallel init: {min(workers, len(jobs))} workers, {len(missing_rows)} pending states across {len(jobs)} task groups",
            flush=True,
        )
        new_count = 0
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)), mp_context=context
        ) as executor:
            futures = [
                executor.submit(_generate_init_group_parallel, job) for job in jobs
            ]
            for future in concurrent.futures.as_completed(futures):
                new_count += future.result()

    init_by_id, _ = _load_existing_init_rows(
        campaign_root, plan_rows, campaign_seed, reserved_hashes
    )
    init_rows = [
        init_by_id[row["episode_id"]]
        for row in plan_rows
        if row["episode_id"] in init_by_id
    ]
    return init_rows, new_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--campaign-root", type=Path)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_LIBERO_ROOT)
    parser.add_argument("--suites", default=",".join(DEFAULT_SUITES))
    parser.add_argument("--conditions", default=",".join(SUPPORTED_CONDITIONS))
    parser.add_argument("--task-indices", default="all")
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Independent task-group simulator processes used for init generation",
    )
    parser.add_argument(
        "--additional-reserved-init-index",
        action="append",
        type=Path,
        default=[],
        help=(
            "Additional JSONL init-state index whose SHA-256 states must be "
            "excluded; repeat for multiple prior campaigns"
        ),
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--official-evaluation",
        action="store_true",
        help="Index benchmark states for evaluation without sampling new states",
    )
    parser.add_argument(
        "--max-new-states",
        type=int,
        default=0,
        help="Stop after creating N new states; 0 means complete the plan",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        args.episodes_per_task < 1
        or args.seed < 0
        or args.image_size < 64
        or args.settle_steps < 0
    ):
        parser.error("Invalid episode, seed, image-size, or settle-step value")
    if args.max_new_states < 0 or args.workers < 1:
        parser.error("max-new-states must be nonnegative and workers must be positive")
    if args.official_evaluation and (
        args.episodes_per_task > 50
        or args.additional_reserved_init_index
        or args.max_new_states
    ):
        parser.error(
            "Official evaluation uses up to 50 benchmark states per task without exclusions"
        )

    repo_root = args.repo_root.expanduser().resolve()
    campaign_root = (
        args.campaign_root.expanduser().resolve()
        if args.campaign_root is not None
        else repo_root.parent / "self_evolving_data" / "libero_pro" / args.campaign_id
    )
    contract = _campaign_contract(args, repo_root)
    task_records, promotion_rows = _discover_tasks(
        repo_root,
        contract["suites"],
        contract["conditions"],
        contract["task_indices"],
    )
    additional_reserved_hashes = set()
    for index_path in args.additional_reserved_init_index:
        resolved_index = index_path.expanduser().resolve()
        if not resolved_index.is_file():
            raise FileNotFoundError(
                f"Additional reserved init-state index is missing: {resolved_index}"
            )
        rows = load_jsonl(resolved_index)
        hashes = [row.get("init_state_sha256") for row in rows]
        if not hashes or any(not isinstance(value, str) for value in hashes):
            raise ValueError(
                f"Additional reserved index has invalid init-state hashes: {resolved_index}"
            )
        additional_reserved_hashes.update(hashes)
        print(
            f"Reserved {len(hashes)} init states from {resolved_index}",
            flush=True,
        )
    plan_rows = build_collection_plan(task_records, args.episodes_per_task, args.seed)
    if args.official_evaluation:
        for row in plan_rows:
            row.update(role="evaluation", trainable_candidate=False)
            del row["init_state_path"]
    if campaign_root.exists():
        if not args.resume:
            parser.error(
                "campaign-root already exists; pass --resume to verify and continue it"
            )
        _verify_existing_campaign(campaign_root, contract, plan_rows, promotion_rows)
    else:
        if args.resume:
            parser.error("campaign-root does not exist, so it cannot be resumed")
        _initialize_campaign(campaign_root, contract, plan_rows, promotion_rows)
        print(f"Created isolated campaign {campaign_root}", flush=True)

    if args.plan_only:
        print(
            f"Plan ready: {len(plan_rows)} collection episodes, {len(promotion_rows)} promotion-only episodes",
            flush=True,
        )
        return

    if args.official_evaluation:
        indexed = benchmark_init_index(plan_rows, promotion_rows)
        atomic_write_jsonl(campaign_root / "collection" / "init_states.jsonl", indexed)
        print(
            f"Indexed {len(indexed)} official LIBERO-PRO initial states; no states sampled",
            flush=True,
        )
        return

    if args.workers == 1:
        init_rows, new_count = _generate_init_states(
            campaign_root,
            repo_root,
            plan_rows,
            promotion_rows,
            tuple(additional_reserved_hashes),
            args.seed,
            args.max_new_states,
        )
    else:
        init_rows, new_count = _generate_init_states_parallel(
            campaign_root,
            repo_root,
            plan_rows,
            promotion_rows,
            tuple(additional_reserved_hashes),
            args.seed,
            args.max_new_states,
            args.workers,
        )
    if len(init_rows) == len(plan_rows):
        reserved_hashes = {row["init_state_sha256"] for row in promotion_rows}
        reserved_hashes.update(additional_reserved_hashes)
        validate_init_index(plan_rows, init_rows, reserved_hashes)
        atomic_write_jsonl(
            campaign_root / "collection" / "init_states.jsonl", init_rows
        )
        print(
            f"Init-state generation complete: {len(init_rows)} unique collection states, zero promotion overlap",
            flush=True,
        )
    else:
        print(
            f"Init-state generation paused: {len(init_rows)}/{len(plan_rows)} ready ({new_count} new this run); rerun with --resume",
            flush=True,
        )


if __name__ == "__main__":
    main()
