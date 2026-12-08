import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from revise.data.video import rgb_frames
from revise.data.vqa import CoordinateAnnotation, VlmSourceConfig, VlmSourceDataset


def read_manifest(path):
    path = Path(path).resolve()
    parsed = json.loads(path.read_text())
    if parsed["version"] != 1:
        raise ValueError("Unknown ReViSE data bundle format")
    return path.parent, parsed


def select_action_rows(rows, *, exclude_replay=False):
    if exclude_replay:
        return [
            row
            for row in rows
            if row["selection"].get("source_role", row["selection"]["role"]) != "replay"
        ]
    return rows


def at_root(root, relative):
    if Path(relative).is_absolute():
        raise ValueError(f"Dataset paths must be relative: {relative}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Dataset path escapes bundle: {relative}")
    return resolved


class ActionWindows(Dataset):
    def __init__(self, root, rows, preprocess):
        self.root = root
        self.rows = rows
        self.preprocess = preprocess
        self.ends = []
        self._cached = None
        for row in rows:
            length = row["frames"] - (9 if row["bounded"] else 0)
            if length < 1:
                raise ValueError(f"No training windows in {row['selection']['key']}")
            self.ends.append(length + (self.ends[-1] if self.ends else 0))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        frame = index - (self.ends[episode - 1] if episode else 0)
        row = self.rows[episode]
        location = at_root(self.root, row["selection"]["key"])
        if self._cached is None or self._cached[0] != episode:
            with np.load(location / "values.npz", allow_pickle=False) as values:
                self._cached = episode, values["states"], values["actions"]
        _, states, actions = self._cached
        sequence = actions[np.minimum(np.arange(frame, frame + 10), len(actions) - 1)]
        images = [
            next(rgb_frames(location / f"{camera}.mkv", frame, 1, row["fps"]))
            for camera in ("head", "wrist")
        ]
        return self.preprocess(states[frame], images, row["instruction"], sequence)


def vqa_sources(root, rows, size):
    datasets = {}
    for row in rows:
        kind = row.get("coordinate_annotation", {}).get("type")
        name = kind or "dense-caption"
        config = VlmSourceConfig(
            name,
            str(at_root(root, row["json_path"])),
            str(at_root(root, row["data_root"])),
            coordinate_annotation=CoordinateAnnotation(kind) if kind else None,
        )
        dataset = VlmSourceDataset(
            config, image_size=(size, size), pack_inline_image_conversations=True
        )
        if len(dataset) != row["count"]:
            raise ValueError(
                f"Invalid or missing VQA records: {name} expected {row['count']}, loaded {len(dataset)}"
            )
        datasets[name] = dataset
    return datasets
