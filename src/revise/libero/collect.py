"""Run a single qwen35_vla LIBERO-PRO collect, assess and annotate iteration."""

import argparse
import fcntl
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from revise.annotation.pipeline import annotate_failures
from revise.data.video import rgb_frames, write_lossless_video
from revise.libero.common import (
    atomic_write_json,
    atomic_write_jsonl,
    file_sha256,
    load_json,
    load_jsonl,
    resolve_below,
)
from revise.libero.runtime import DEFAULT_LIBERO_ROOT


def check_ready(process, port, timeout, log):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Policy server exited ({process.returncode}); see {log}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(f"Policy on port {port} was not ready; see {log}")


def simulator_environment(args):
    environment = {
        **os.environ,
        "MUJOCO_GL": args.render_backend,
        "PYOPENGL_PLATFORM": args.render_backend,
        "LIBERO_CONFIG_PATH": str(args.libero_config),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    local_libs = args.simulator_library_path
    if not local_libs and args.render_backend == "osmesa":
        candidate = args.libero_root / ".runtime/osmesa/lib"
        if (candidate / "libOSMesa.so.8").is_file():
            local_libs = str(candidate)
    if local_libs:
        environment["LD_LIBRARY_PATH"] = local_libs
    if args.simulator_preload:
        environment["LD_PRELOAD"] = args.simulator_preload
    package = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (package, os.environ.get("PYTHONPATH")) if value
    )
    return environment


def stage(args, env, module, *arguments):
    subprocess.run(
        [
            str(args.simulator_python),
            "-B",
            "-m",
            f"revise.{module}",
            *map(str, arguments),
        ],
        env=env,
        check=True,
    )


def initialize(args, env):
    command = [
        "--campaign-root",
        args.output,
        "--campaign-id",
        args.output.name,
        "--repo-root",
        args.libero_root,
        "--episodes-per-task",
        args.episodes_per_task,
        "--task-indices",
        args.task_indices,
        "--workers",
        args.workers,
        "--seed",
        args.seed,
    ]
    if args.suites:
        command += ["--suites", args.suites]
    if args.conditions:
        command += ["--conditions", args.conditions]
    if args.evaluate_only and args.evaluation_split == "official":
        command.append("--official-evaluation")
    for index in args.additional_reserved_init_index:
        command += ["--additional-reserved-init-index", index]
    if (args.output / "campaign.json").is_file():
        command += ["--resume"]
    stage(args, env, "libero.prepare", *command)


def collect(args, env):
    root = args.output
    summary = root / "collection/resilient_rollout_summary.json"
    retry_summary = root / "control/supplemental_rollout/summary.json"
    if (
        summary.is_file()
        and load_json(summary)["complete"]
        and (not args.retry_failed_attempts or retry_summary.is_file())
    ):
        return
    gpu_devices = [device.strip() for device in args.policy_gpus.split(",")]
    if any(not device for device in gpu_devices) or len(set(gpu_devices)) != len(
        gpu_devices
    ):
        raise ValueError("Expected distinct comma-separated policy GPU device IDs")
    if not 1 <= args.port <= 65535 - len(gpu_devices):
        raise ValueError("Invalid policy port range")
    ports = [args.port + offset for offset in range(len(gpu_devices))]
    processes = []
    try:
        for port in ports:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
        for port, gpu in zip(ports, gpu_devices, strict=True):
            log = root / f"policy-{port}.log"
            with log.open("ab") as sink:
                command = [
                    sys.executable,
                    "-B",
                    "-m",
                    "revise.libero.policy_server",
                    "--backbone",
                    args.backbone,
                    "--base-model",
                    str(args.base_model),
                    "--norm-stats",
                    str(args.norm_stats),
                    "--port",
                    str(port),
                    "--batch-size",
                    str(args.policy_batch_size),
                    "--attention",
                    args.attention,
                ]
                if args.no_liger:
                    command.append("--no-liger")
                process = subprocess.Popen(
                    command,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                )
                processes.append((process, port, log))
        for process, port, log in processes:
            check_ready(process, port, args.server_timeout, log)
        render = [
            "--render-backend",
            args.render_backend,
            "--workers",
            args.workers,
            "--port",
            args.port,
        ]
        if args.render_backend == "egl":
            render += ["--render-gpus", args.render_gpus or args.policy_gpus]
        for port in ports[1:]:
            render += ["--additional-port", port]
        if not summary.is_file() or not load_json(summary)["complete"]:
            evaluation = ["--seed-policy"] if args.seeded_evaluation else []
            stage(
                args,
                env,
                "libero.resilient_rollout",
                "--campaign-root",
                root,
                "--repo-root",
                args.libero_root,
                "--checkpoint",
                args.base_model,
                "--checkpoint-id",
                args.checkpoint_id,
                *render,
                *evaluation,
                "--max-successful-episodes-per-task",
                args.max_successful_episodes_per_task,
            )
        if not load_json(summary)["complete"]:
            raise RuntimeError(f"Rollout incomplete. See {summary}")
        if args.retry_failed_attempts and not retry_summary.is_file():
            stage(
                args,
                env,
                "libero.retry_rollout",
                "--campaign-root",
                root,
                "--episode-ids",
                root / "collection/plan.jsonl",
                *render,
                "--attempts",
                args.retry_failed_attempts,
                "--group-success-threshold",
                args.retry_group_success_threshold,
                "--seed",
                args.retry_seed,
            )
    finally:
        for process, _, _ in processes:
            if process.poll() is None:
                process.terminate()
        for process, _, _ in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def split_episodes(root):
    successes, failures = [], []
    for row in load_jsonl(root / "collection/materialized_plan.jsonl"):
        episode = resolve_below(root, row["raw_episode_path"])
        outcome = load_json(episode / "metadata.json").get("success")
        if not isinstance(outcome, bool):
            raise ValueError(f"Invalid simulator outcome: {episode}")
        (successes if outcome else failures).append(row)
    return successes, failures


def export_action(root, output, row, instruction=None):
    source = resolve_below(root, row["raw_episode_path"])
    info = load_json(source / "metadata.json")
    role = "success" if instruction is None else "relabel"
    relative = f"action/{role}/{row['episode_id']}"
    destination = output / relative
    selected = {"key": relative, "role": role, "episode_index": info["rollout_index"]}
    digest = file_sha256(source / "metadata.json")
    instruction = instruction or info["instruction"]
    if destination.is_dir():
        saved = load_json(destination / "episode.json")
        if (
            saved["instruction"] != instruction
            or saved["source_metadata_sha256"] != digest
        ):
            raise ValueError(
                "Action export already exists with a different source or instruction"
            )
        return saved
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".export-", dir=destination.parent
    ) as temporary:
        temporary = Path(temporary)
        with np.load(source / "trajectory.npz", allow_pickle=False) as trajectory:
            np.savez(
                temporary / "values.npz",
                states=trajectory["observation_state"],
                actions=trajectory["action"],
            )
        checksums = {
            camera: write_lossless_video(
                temporary / f"{camera}.mkv",
                rgb_frames(source / f"{name}.mp4", 0, info["frame_count"], info["fps"]),
                info["fps"],
            )
            for camera, name in (("head", "top_head"), ("wrist", "hand_left"))
        }
        result = {
            "selection": selected,
            "source_metadata_sha256": digest,
            "instruction": instruction,
            "fps": info["fps"],
            "frames": info["frame_count"],
            "bounded": False,
            "rgb_sha256": checksums,
            "files": {
                path.name: file_sha256(path) for path in sorted(temporary.iterdir())
            },
        }
        atomic_write_json(temporary / "episode.json", result)
        temporary.rename(destination)
    return result


def run(args):
    environment = simulator_environment(args)
    initialize(args, environment)
    policy = (
        args.base_model / "model.safetensors"
        if args.base_model.is_dir()
        else args.base_model
    )
    contract = {
        "policy_sha256": file_sha256(policy),
        "checkpoint_id": args.checkpoint_id,
        "max_success": args.max_successful_episodes_per_task,
        "retry_threshold": args.retry_group_success_threshold,
        "retry_attempts": args.retry_failed_attempts,
        "retry_seed": args.retry_seed,
    }
    contract_path = args.output / "revise_collection.json"
    if args.seeded_evaluation:
        contract["seeded_evaluation"] = True
    if contract_path.is_file() and load_json(contract_path) != contract:
        raise ValueError(
            "Collection inputs changed. Use a new output directory for a new iteration."
        )
    atomic_write_json(contract_path, contract)
    collect(args, environment)
    success, failure = split_episodes(args.output)
    print(
        f"Collected {len(success)} successful and {len(failure)} failed rollouts",
        flush=True,
    )
    if args.evaluate_only:
        return
    bbox_root = None
    if failure and args.annotation_mode in {"grounding", "both"}:
        subset = args.output / "collection/failed_plan.jsonl"
        atomic_write_jsonl(subset, failure)
        bbox_root = args.output / "simulator_bbox"
        stage(
            args,
            environment,
            "annotation.libero_sim",
            "--campaign-root",
            args.output,
            "--repo-root",
            args.libero_root,
            "--episode-ids",
            subset,
            "--output-root",
            bbox_root,
            "--bbox-only",
            "--workers",
            args.workers,
            "--resume",
        )
        if not load_json(bbox_root / "summary.json")["complete"]:
            raise RuntimeError(
                f"Simulator bbox stage incomplete. See {bbox_root / 'summary.json'}"
            )
    output = args.output / "training_data"
    results, sources = annotate_failures(args.output, failure, bbox_root, output, args)
    action = [export_action(args.output, output, row) for row in success]
    for row in failure:
        proposal = results[row["episode_id"]]["relabel_proposal"]
        if proposal and proposal["verification"]["accept"] == 1:
            action.append(
                export_action(args.output, output, row, proposal["instruction"].strip())
            )
    atomic_write_json(
        output / "manifest.json", {"version": 1, "action": action, "vqa": sources}
    )
    print(f"Wrote {output / 'manifest.json'}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        type=Path,
        required=True,
        help="qwen35_vla checkpoint directory or safetensors file",
    )
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--libero-root",
        type=Path,
        default=DEFAULT_LIBERO_ROOT,
        help="LIBERO-PRO checkout (defaults to the bundled simulator)",
    )
    parser.add_argument(
        "--libero-config",
        type=Path,
        help="LIBERO config directory, defaults to LIBERO_ROOT/.libero",
    )
    parser.add_argument(
        "--simulator-python",
        type=Path,
        help="Defaults to the current Python executable",
    )
    parser.add_argument(
        "--simulator-library-path",
        help="Override LD_LIBRARY_PATH for simulator subprocesses only",
    )
    parser.add_argument(
        "--simulator-preload",
        help="Override LD_PRELOAD for simulator subprocesses only",
    )
    parser.add_argument("--render-backend", choices=("osmesa", "egl"), default="osmesa")
    parser.add_argument("--render-gpus")
    parser.add_argument("--policy-gpus", default="0")
    parser.add_argument("--policy-batch-size", type=int, default=16)
    parser.add_argument("--port", type=int, default=29960)
    parser.add_argument("--server-timeout", type=float, default=1200)
    parser.add_argument("--checkpoint-id", default="qwen35_vla")
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--suites")
    parser.add_argument("--conditions")
    parser.add_argument("--task-indices", default="all")
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument(
        "--additional-reserved-init-index",
        action="append",
        type=Path,
        default=[],
        help="Exclude init states in this JSONL file from sampling; repeatable",
    )
    parser.add_argument("--retry-seed", type=int, default=20261025)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--annotation-workers", type=int, default=4)
    parser.add_argument(
        "--max-successful-episodes-per-task",
        type=int,
        default=20,
        help="Initial-pass success cap; 0 disables early stopping",
    )
    parser.add_argument(
        "--retry-group-success-threshold",
        type=int,
        default=10,
        help="Retry frozen failures in groups below this success count; 0 selects all groups",
    )
    parser.add_argument(
        "--retry-failed-attempts",
        type=int,
        default=3,
        help="Additional attempts per failed scene; 0 disables retries",
    )
    parser.add_argument(
        "--annotation-mode",
        choices=("grounding", "dense-caption", "both"),
        default="both",
    )
    for role in ("assessor", "annotator", "filter"):
        parser.add_argument(
            f"--{role}-model", default=os.getenv(f"REVISE_{role.upper()}_MODEL")
        )
    parser.add_argument("--skip-relabel", action="store_true")
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Run full collection, no retries and no annotation",
    )
    parser.add_argument(
        "--seeded-evaluation", action="store_true", help="Fix policy noise for evaluation"
    )
    parser.add_argument(
        "--evaluation-split",
        choices=("official", "sampled"),
        help="Evaluation states: LIBERO-PRO benchmark (default) or sampled validation",
    )
    parser.add_argument("--attention", default="flash_attention_2")
    parser.add_argument("--no-liger", action="store_true")
    args = parser.parse_args()
    if args.seeded_evaluation and not args.evaluate_only:
        parser.error("--seeded-evaluation requires --evaluate-only")
    if args.evaluation_split is not None and not args.evaluate_only:
        parser.error("--evaluation-split requires --evaluate-only")
    if args.evaluate_only:
        args.evaluation_split = args.evaluation_split or "official"
        if args.evaluation_split == "official" and (
            args.additional_reserved_init_index or args.episodes_per_task > 50
        ):
            parser.error(
                "Official evaluation uses up to 50 benchmark states per task, without exclusions"
            )
        args.retry_failed_attempts = args.max_successful_episodes_per_task = 0
    elif not all((args.assessor_model, args.annotator_model, args.filter_model)):
        parser.error(
            "Assessor, annotator and filter model names are required for annotation"
        )
    if (
        min(
            args.workers,
            args.annotation_workers,
            args.policy_batch_size,
            args.episodes_per_task,
        )
        < 1
    ):
        parser.error("Expected positive workers, batch size and episodes per task")
    if (
        min(
            args.max_successful_episodes_per_task,
            args.retry_group_success_threshold,
            args.retry_failed_attempts,
        )
        < 0
    ):
        parser.error("Success caps and retry parameters must be nonnegative")
    for name in ("output", "base_model", "norm_stats", "libero_root"):
        setattr(args, name, getattr(args, name).resolve())
    args.simulator_python = Path(
        os.path.abspath(args.simulator_python or sys.executable)
    )
    args.libero_config = (args.libero_config or args.libero_root / ".libero").resolve()
    if not args.base_model.exists() or not args.norm_stats.exists():
        parser.error("Checkpoint and normalization stats must exist")
    return args


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.parent / f".{args.output.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
