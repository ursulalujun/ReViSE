"""Native LIBERO observation and action limits shared by collection policies."""

import numpy as np

MAX_STEPS = {
    "libero_spatial": 200,
    "libero_object": 200,
    "libero_goal": 200,
    "libero_10": 400,
}
SETTLE_ACTION = [0.0] * 7


def model_state(obs):
    import robosuite.utils.transform_utils as transform_utils

    position = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)[:3]
    rotation = np.asarray(
        transform_utils.quat2axisangle(obs["robot0_eef_quat"]), dtype=np.float32
    ).reshape(-1)[:3]
    gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:2]
    if gripper.size != 2:
        raise ValueError(f"Expected two gripper joints, got {gripper.size}")
    return np.concatenate((position, rotation, gripper))
