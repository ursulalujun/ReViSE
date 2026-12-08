from itertools import groupby
from pathlib import Path
from zlib import crc32

import numpy as np
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler, Subset


def shard_action(dataset, rank, ranks, unit):
    groups = []
    index = 0
    for _, episodes in groupby(
        dataset.rows, key=lambda row: Path(row["selection"]["key"]).parent
    ):
        begin = dataset.ends[index - 1] if index else 0
        index += sum(1 for _ in episodes)
        groups.append((begin, dataset.ends[index - 1]))
    ordered = [group for offset in range(ranks) for group in groups[offset::ranks]]
    per_rank = len(dataset) // (ranks * unit) * unit
    minimum = rank * per_rank
    maximum = minimum + per_rank
    cursor = 0
    indices = []
    for start, end in ordered:
        left, right = max(0, minimum - cursor), min(end - start, maximum - cursor)
        if left < right:
            indices.extend(range(start + left, start + right))
        cursor += end - start
        if cursor >= maximum:
            break
    return Subset(dataset, indices)


class TaskDataset(Dataset):
    def __init__(self, name, dataset):
        self.name, self.dataset = name, dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.name, self.dataset[index]


class MixedBatchSampler(Sampler):
    def __init__(self, lengths, microbatch, ratio, seed, smoke=False):
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("Action/VQA ratio must be positive")
        if not lengths or any(length < microbatch for length in lengths):
            raise ValueError("Each active task must have a full rank-local minibatch")
        self.seed, self.epoch, self.microbatch, self.smoke = seed, 0, microbatch, smoke
        weights = np.array(
            [ratio, *(length / sum(lengths[1:]) for length in lengths[1:])]
        )
        self.probabilities = weights / weights.sum()
        self.batches = max(
            1,
            round(
                max(
                    length // microbatch / probability
                    for length, probability in zip(
                        lengths, self.probabilities, strict=True
                    )
                )
            ),
        )
        starts = [0, *np.cumsum(lengths)]
        seed_rng = np.random.default_rng(seed + 31 * 7919)
        self.pools = []
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            pool = np.arange(start, end)
            seed_rng.shuffle(pool)
            self.pools.append(pool)

    def __len__(self):
        return self.batches

    def __iter__(self):
        epoch_rng = np.random.default_rng(self.seed + self.epoch * 7919)
        choose_rng = np.random.default_rng(self.seed + self.epoch * 1009)
        pools = [pool.copy() for pool in self.pools]
        for pool in pools:
            epoch_rng.shuffle(pool)
        indices = [0] * len(pools)
        for step in range(self.batches):
            task = (
                step % len(pools)
                if self.smoke
                else int(choose_rng.choice(len(pools), p=self.probabilities))
            )
            start = indices[task]
            pool = pools[task]
            if start + self.microbatch > len(pool):
                wrap_seed = (
                    self.seed
                    + self.epoch * 7919
                    + crc32(str(task).encode()) % 9973
                    + start
                )
                np.random.default_rng(wrap_seed).shuffle(pool)
                start = 0
            indices[task] = start + self.microbatch
            yield pool[start : indices[task]].tolist()


def collate(rows):
    task = rows[0][0]
    if any(name != task for name, _ in rows):
        raise RuntimeError("Mixed modalities in one microbatch")
    return task, [sample for _, sample in rows]


def infinite_batches(datasets, rank, ranks, config, smoke=False):
    microbatch = config["microbatch"]
    unit = microbatch * config["gradient_accumulation"]
    subsets = {}
    for name, dataset in datasets.items():
        if name == "action":
            dataset = shard_action(dataset, rank, ranks, unit)
        elif ranks > 1:
            dataset = Subset(dataset, range(rank, len(dataset) // ranks * ranks, ranks))
        subsets[name] = dataset
    sampler = MixedBatchSampler(
        [len(dataset) for dataset in subsets.values()],
        microbatch,
        config["action_to_vqa"],
        config["seed"],
        smoke,
    )
    loader = DataLoader(
        ConcatDataset(
            [TaskDataset(name, dataset) for name, dataset in subsets.items()]
        ),
        batch_sampler=sampler,
        collate_fn=collate,
        num_workers=config["workers"],
        persistent_workers=config["workers"] > 0,
        prefetch_factor=4 if config["workers"] else None,
    )
    while True:
        yield from loader
        sampler.epoch += 1
