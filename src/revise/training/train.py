import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from revise.data.frozen import (
    ActionWindows,
    read_manifest,
    select_action_rows,
    vqa_sources,
)
from revise.models.qwen35_vla.model import load_policy, save_policy
from revise.models.qwen35_vla.preprocessing import LiberoInputs
from revise.models.qwen35_vla.vqa_loss import VQALoss
from revise.training.sampling import infinite_batches


class JointPolicy(nn.Module):
    def __init__(self, backbone, preprocess, config):
        super().__init__()
        self.backbone = backbone
        self.preprocess = preprocess
        self.vqa = (
            VQALoss(backbone, config["vqa_max_length"])
            if config.get("include_vqa", True)
            else None
        )
        self.action_weight = config["action_loss_weight"]
        self.vqa_weight = config["vqa_loss_weight"]

    def forward(self, task, examples):
        if task == "action":
            inputs = self.preprocess.collate(examples, self.backbone.qwen_vl_interface)
            return self.action_weight * self.backbone(inputs)["action_loss"]
        if self.vqa is None:
            raise ValueError("VQA is disabled for this training run")
        inputs = {"conversations": [example["conversations"] for example in examples]}
        return self.vqa_weight * self.vqa.forward(inputs)


def training_datasets(root, manifest, preprocess, config):
    action_rows = select_action_rows(
        manifest["action"], exclude_replay=config.get("exclude_replay", False)
    )
    if not action_rows:
        raise ValueError("No action episodes remain after applying the training config")
    datasets = {"action": ActionWindows(root, action_rows, preprocess)}
    if config.get("include_vqa", True):
        datasets.update(vqa_sources(root, manifest["vqa"], config["image_size"]))
    return datasets


def learning_rate_multiplier(step, config):
    warmup = config["warmup_steps"]
    if step < warmup:
        return step / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, config["lr_total_steps"] - warmup))
    floor = config["min_lr_rate"]
    return floor + (1 - floor) * max(0.0, (1 + math.cos(math.pi * progress)) / 2)


def main():
    parser = argparse.ArgumentParser(
        description="Train qwen35_vla on a frozen ReViSE manifest"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--backbone",
        required=True,
        help="Qwen3.5-VL-4B-Instruct model ID or local directory",
    )
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--gradient-accumulation", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--backend", choices=("deepspeed", "torch"), default="deepspeed"
    )
    parser.add_argument("--attention", choices=("eager", "sdpa", "flash_attention_2"))
    parser.add_argument("--no-liger", action="store_true")
    parser.add_argument(
        "--smoke-both-tasks",
        action="store_true",
        help="Force both branches during a short single-rank diagnostic",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config.get("baseline") != "qwen35_vla":
        parser.error("Expected baseline: qwen35_vla")
    for option, default in (("exclude_replay", False), ("include_vqa", True)):
        if not isinstance(config.get(option, default), bool):
            parser.error(f"{option} must be a boolean")
    for name, value in (
        ("total_steps", args.max_steps),
        ("microbatch", args.microbatch),
        ("gradient_accumulation", args.gradient_accumulation),
        ("workers", args.workers),
    ):
        if value is not None:
            config[name] = value
    if (
        min(
            config["total_steps"], config["microbatch"], config["gradient_accumulation"]
        )
        < 1
        or config["workers"] < 0
    ):
        parser.error(
            "Expected positive microbatch, steps and accumulation; workers cannot be negative"
        )
    rank, ranks = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if ranks > 1 or args.backend == "deepspeed":
        torch.distributed.init_process_group("nccl", rank=rank, world_size=ranks)
    seed = config["seed"] + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    root, manifest = read_manifest(args.manifest)
    preprocess = LiberoInputs(args.norm_stats, config["image_size"])
    datasets = training_datasets(root, manifest, preprocess, config)
    if args.smoke_both_tasks:
        if ranks != 1 or len(datasets) < 2:
            parser.error("Smoke checks require a single rank and action plus VQA")
    stream = infinite_batches(
        datasets, rank, ranks, config, smoke=args.smoke_both_tasks
    )
    backbone = load_policy(
        args.backbone,
        args.initial_checkpoint,
        args.attention or config["attention"],
        config["liger"] and not args.no_liger,
    )
    model = JointPolicy(backbone, preprocess, config).to(device)
    groups = [
        {"params": list(module.parameters()), "lr": config["base_lr"] * config[rate]}
        for module, rate in (
            (backbone.qwen_vl_interface, "backbone_lr_multiplier"),
            (backbone.action_model, "action_lr_multiplier"),
        )
    ]
    optimizer = torch.optim.AdamW(
        groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, config)
    )
    accumulation = config["gradient_accumulation"]
    if args.backend == "deepspeed":
        import deepspeed

        model, optimizer, _, scheduler = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            dist_init_required=False,
            config={
                "train_micro_batch_size_per_gpu": config["microbatch"],
                "train_batch_size": config["microbatch"] * accumulation * ranks,
                "gradient_accumulation_steps": accumulation,
                "bf16": {"enabled": True},
                "zero_optimization": {
                    "stage": 2,
                    "overlap_comm": True,
                    "contiguous_gradients": True,
                    "allgather_partitions": True,
                    "reduce_scatter": True,
                    "allgather_bucket_size": 500000000,
                    "reduce_bucket_size": 500000000,
                },
                "gradient_clipping": config["max_gradient_norm"],
                "zero_allow_untested_optimizer": True,
            },
        )
    elif ranks > 1:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index], find_unused_parameters=True
        )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        print(
            "Dataset sizes:",
            {task: len(dataset) for task, dataset in datasets.items()},
            flush=True,
        )
    model.train()
    try:
        for step in range(1, config["total_steps"] + 1):
            losses = []
            for _ in range(accumulation):
                task, examples = next(stream)
                loss = model(task, examples)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step} for {task}")
                losses.append((task, float(loss.detach())))
                if args.backend == "deepspeed":
                    model.backward(loss)
                    model.step()
                else:
                    (loss / accumulation).backward()
            if args.backend == "torch":
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["max_gradient_norm"]
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if rank == 0 and (step == 1 or step % 10 == 0):
                print(f"step={step} {losses}", flush=True)
            if not args.smoke_both_tasks and (
                step % config["save_every"] == 0 or step == config["total_steps"]
            ):
                if rank == 0:
                    save_policy(backbone, args.output / "ckpt" / str(step))
                if torch.distributed.is_initialized():
                    torch.distributed.barrier(device_ids=[device.index])
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
