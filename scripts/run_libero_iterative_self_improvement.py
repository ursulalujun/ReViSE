#!/usr/bin/env python3
"""Iterate collection, corrective annotation, co-training and held-out evaluation."""

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from revise.libero.common import atomic_write_json, load_json


INIT_INDEX = Path("collection/init_states.jsonl")
ROLLOUT_SUMMARY = Path("collection/resilient_rollout_summary.json")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--train-gpus", type=int, default=8)
    parser.add_argument(
        "--max-steps", type=int, help="Override training steps per round"
    )
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-improvement-pp", type=float, default=1.0)
    parser.add_argument("--eval-seed", type=int, default=20261006)
    parser.add_argument("--collection-seed", type=int, default=20261010)
    parser.add_argument("--eval-episodes-per-task", type=int, default=50)
    parser.add_argument("--collection-episodes-per-task", type=int, default=50)
    parser.add_argument(
        "--libero-root", type=Path, help="Defaults to the bundled LIBERO-PRO simulator"
    )
    parser.add_argument("--simulator-python", type=Path)
    parser.add_argument("--libero-config", type=Path)
    parser.add_argument("--simulator-library-path")
    parser.add_argument("--simulator-preload")
    parser.add_argument("--suites")
    parser.add_argument("--conditions")
    parser.add_argument("--task-indices", default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--render-backend", choices=("osmesa", "egl"), default="osmesa")
    parser.add_argument("--render-gpus")
    parser.add_argument("--policy-gpus", default="0")
    parser.add_argument("--port", type=int, default=29960)
    parser.add_argument("--max-successful-episodes-per-task", type=int, default=20)
    parser.add_argument("--retry-group-success-threshold", type=int, default=10)
    parser.add_argument("--retry-failed-attempts", type=int, default=3)
    parser.add_argument(
        "--annotation-mode",
        choices=("grounding", "dense-caption", "both"),
        default="both",
    )
    for role in ("assessor", "annotator", "filter"):
        default = os.environ.get(f"REVISE_{role.upper()}_MODEL")
        parser.add_argument(f"--{role}-model", default=default, required=not default)
    args = parser.parse_args()
    if (
        min(
            args.train_gpus,
            args.patience,
            args.max_rounds,
            args.workers,
            args.eval_episodes_per_task,
            args.collection_episodes_per_task,
        )
        < 1
    ):
        parser.error(
            "GPU count, patience, rounds, workers and episodes must be positive"
        )
    if (
        not math.isfinite(args.min_improvement_pp)
        or not 0 < args.min_improvement_pp <= 100
    ):
        parser.error("--min-improvement-pp must be in (0, 100]")
    if min(args.eval_seed, args.collection_seed) < 0 or (
        args.collection_seed <= args.eval_seed < args.collection_seed + args.max_rounds
    ):
        parser.error(
            "Use nonnegative evaluation and collection seeds that do not overlap"
        )
    if (
        min(
            args.max_successful_episodes_per_task,
            args.retry_group_success_threshold,
            args.retry_failed_attempts,
        )
        < 0
        or args.retry_failed_attempts > 100
    ):
        parser.error(
            "Caps and retry parameters must be nonnegative and retries at most 100"
        )
    return args


def run_module(module, *arguments):
    subprocess.run(
        [sys.executable, "-B", "-m", module, *map(str, arguments)], check=True
    )


def prepare_evaluation_copy(reference, destination):
    campaign = load_json(reference / "campaign.json")
    campaign["campaign_id"] = destination.name
    (destination / "collection").mkdir(parents=True)
    for relative in ("collection/init_states", "promotion"):
        shutil.copytree(reference / relative, destination / relative)
    for relative in (Path("collection/plan.jsonl"), INIT_INDEX):
        shutil.copyfile(reference / relative, destination / relative)
    atomic_write_json(destination / "campaign.json", campaign)


def evaluation_counts(output):
    summary = load_json(output / ROLLOUT_SUMMARY)
    successes = summary["successful_episodes"]
    episodes = summary["selected_episodes"]
    if (
        summary["complete"] is not True
        or summary["execution_failures"]
        or summary["max_successful_episodes_per_task"] != 0
        or summary["completed_episodes"] != episodes
        or not 0 <= successes <= episodes
        or episodes == 0
    ):
        raise RuntimeError(
            f"Invalid or incomplete evaluation: {output / ROLLOUT_SUMMARY}"
        )
    return successes, episodes


def run(args, config):
    steps = args.max_steps if args.max_steps is not None else config["total_steps"]
    if type(steps) is not int or steps < 1 or config.get("baseline") != "qwen35_vla":
        raise ValueError("Expected a qwen35_vla config and positive training steps")
    shared_model = ["--backbone", args.backbone, "--norm-stats", args.norm_stats]
    simulator = [*shared_model, "--attention", config["attention"]]
    if not config["liger"]:
        simulator.append("--no-liger")
    for name in (
        "libero_root",
        "libero_config",
        "simulator_python",
        "simulator_library_path",
        "simulator_preload",
        "suites",
        "conditions",
        "task_indices",
        "workers",
        "render_backend",
        "render_gpus",
        "policy_gpus",
        "port",
    ):
        value = getattr(args, name)
        if value is not None:
            simulator += [f"--{name.replace('_', '-')}", value]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    baseline_eval = output / "evaluation_baseline"
    checkpoint = args.base_model.resolve()
    history = []
    stale_rounds = 0

    def evaluate(number, destination, checkpoint):
        run_module(
            "revise.libero.collect",
            *simulator,
            "--base-model",
            checkpoint,
            "--output",
            destination,
            "--seed",
            args.eval_seed,
            "--episodes-per-task",
            args.eval_episodes_per_task,
            "--evaluate-only",
            "--evaluation-split",
            "sampled",
            "--seeded-evaluation",
        )
        success, episodes = evaluation_counts(destination)
        rate = 100 * success / episodes
        print(
            f"Round {number}: {success}/{episodes} successes ({rate:.2f}%)", flush=True
        )
        return {
            "round": number,
            "checkpoint": str(checkpoint),
            "evaluation": str(destination),
            "successful_episodes": success,
            "episodes": episodes,
            "success_rate_percent": rate,
        }

    def record(reason):
        atomic_write_json(
            output / "progress.json",
            {
                "rounds": history,
                "best_checkpoint": best["checkpoint"],
                "best_round": best["round"],
                "best_success_rate_percent": best["success_rate_percent"],
                "rounds_without_meaningful_improvement": stale_rounds,
                "stop_reason": reason,
            },
        )

    best = evaluate(0, baseline_eval, checkpoint)
    history.append(best)
    record(None)
    for number in range(1, args.max_rounds + 1):
        round_dir = output / f"round_{number:02d}"
        collection = round_dir / "rollouts"
        train = round_dir / "training"
        run_module(
            "revise.libero.collect",
            *simulator,
            "--base-model",
            checkpoint,
            "--output",
            collection,
            "--seed",
            args.collection_seed + number - 1,
            "--episodes-per-task",
            args.collection_episodes_per_task,
            "--additional-reserved-init-index",
            baseline_eval / INIT_INDEX,
            "--max-successful-episodes-per-task",
            args.max_successful_episodes_per_task,
            "--retry-group-success-threshold",
            args.retry_group_success_threshold,
            "--retry-failed-attempts",
            args.retry_failed_attempts,
            "--annotation-mode",
            args.annotation_mode,
            "--assessor-model",
            args.assessor_model,
            "--annotator-model",
            args.annotator_model,
            "--filter-model",
            args.filter_model,
        )
        manifest = collection / "training_data/manifest.json"
        data = load_json(manifest)
        if not data["action"] or not any(source["count"] > 0 for source in data["vqa"]):
            raise RuntimeError(
                f"Co-training needs both action data and corrective VQA: {manifest}"
            )
        run_module(
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            args.train_gpus,
            "-m",
            "revise.training.train",
            *shared_model,
            "--initial-checkpoint",
            checkpoint,
            "--config",
            args.config,
            "--max-steps",
            steps,
            "--manifest",
            manifest,
            "--output",
            train,
        )
        checkpoint = train / "ckpt" / str(steps) / "model.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        eval_dir = round_dir / "evaluation"
        prepare_evaluation_copy(baseline_eval, eval_dir)
        result = evaluate(number, eval_dir, checkpoint)
        if result["episodes"] != best["episodes"]:
            raise RuntimeError(f"Evaluation episode count changed: {eval_dir}")
        gain = (
            100
            * (result["successful_episodes"] - best["successful_episodes"])
            / result["episodes"]
        )
        result["gain_over_previous_best_pp"] = gain
        history.append(result)
        if gain > 0:
            best = result
        stale_rounds = 0 if gain >= args.min_improvement_pp else stale_rounds + 1
        reason = None
        if stale_rounds >= args.patience:
            reason = "plateau"
        elif number == args.max_rounds:
            reason = "max_rounds"
        record(reason)
        if reason:
            print(
                f"Stopped ({reason}); best checkpoint: {best['checkpoint']}", flush=True
            )
            break


if __name__ == "__main__":
    args = parse_args()
    run(args, yaml.safe_load(args.config.read_text()))
