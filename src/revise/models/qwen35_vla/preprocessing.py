import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from revise.data.image_utils import resize_with_pad


ROBOT = "franka_libero"
ACTION_INDICES = (1, 2, 3, 4, 5, 6, 14)
ACTION_MASK = np.isin(np.arange(32), ACTION_INDICES)


def normalize_robot_type(value):
    return str(value).strip().lower()


def upsample_actions(actions):
    if actions.shape != (10, 7):
        raise ValueError(f"Expected a 10×7 native action window, got {actions.shape}")
    following = np.concatenate((actions[1:], actions[-1:]))
    fractions = (np.arange(3, dtype=np.float32) / 3)[None, :, None]
    return (actions[:, None] + (following - actions)[:, None] * fractions).reshape(
        30, 7
    )


class LiberoInputs:
    def __init__(self, norm_stats, image_size=448):
        path = Path(norm_stats)
        stats = json.loads(
            (path / "norm_stats.json" if path.is_dir() else path).read_text()
        )["norm_stats"]
        self.quantiles = {
            key: tuple(np.asarray(stats[key][bound]) for bound in ("q01", "q99"))
            for key in ("state", "actions")
        }
        self.image_size = image_size

    def _normalize(self, values, key):
        lower, upper = self.quantiles[key]
        return ((values - lower) / (upper - lower + 1e-6) * 2 - 1).astype(np.float32)

    def __call__(self, state, images, instruction, actions=None):
        state_padded = np.zeros(32, dtype=np.float32)
        state_padded[1:7] = state[:6]
        result = {
            "state": self._normalize(state_padded, "state"),
            "instruction": f"Current robot is {ROBOT}, gripper is None, {instruction.strip()}",
            "images": [
                Image.fromarray(
                    resize_with_pad(image, self.image_size, self.image_size)
                )
                for image in images
            ],
        }
        if actions is not None:
            native = upsample_actions(actions)
            padded = np.zeros((30, 32), dtype=np.float32)
            padded[:, 1:7] = native[:, :6]
            padded[:, 14] = (native[:, 6] + 1) / 2
            padded[:, 15] = 0.5
            result["actions"] = self._normalize(padded, "actions")
        return result

    def collate(self, samples, interface):
        encoder = interface.build_qwenvl_inputs(
            images=[sample["images"] for sample in samples],
            instructions=[sample["instruction"] for sample in samples],
            robot_types=[ROBOT] * len(samples),
        )
        batch = {
            "qwen_inputs": encoder,
            "state": torch.from_numpy(
                np.stack([sample["state"] for sample in samples])
            ),
        }
        if "actions" in samples[0]:
            batch["actions"] = torch.from_numpy(
                np.stack([sample["actions"] for sample in samples])
            )
            mask = np.broadcast_to(ACTION_MASK, (len(samples), 32)).copy()
            batch["action_mask"] = torch.from_numpy(mask)
        return batch

    def output(self, actions):
        lower, upper = self.quantiles["actions"]
        restored = (actions[:, ::3] + 1) / 2 * (upper - lower + 1e-6) + lower
        native = restored[..., list(ACTION_INDICES)]
        native[..., 6] = native[..., 6] * 2 - 1
        return native.astype("<f4", copy=False)
