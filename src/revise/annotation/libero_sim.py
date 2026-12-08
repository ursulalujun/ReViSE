#!/usr/bin/env python3
"""Replay failed LIBERO episodes to derive head-camera simulator bbox priors."""

from __future__ import annotations

# This simulator worker also runs under Python 3.8.
# ruff: noqa: UP006, UP035, UP038, UP045, B905
import sys
from pathlib import Path


import argparse
import concurrent.futures
import json
import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..libero.common import (
    ACTION_DIMENSION,
    CAMPAIGN_SCHEMA_VERSION,
    atomic_write_json,
    file_sha256,
    load_json,
    load_jsonl,
    resolve_below,
    validate_recorded_episode,
)
from ..libero.runtime import configure_libero
from .libero_sampling import (
    SAMPLING_POLICY,
    instruction_frame_indices,
    sampling_request,
    validate_document_sampling,
)

FORMAT_VERSION = "libero_sim_grounding_bbox_point_trace_success_v1"
MANIFEST_VERSION = "libero_sim_grounding_bbox_point_trace_success_manifest_v1"
SELECTION_POLICY = "successful_episodes_only"
ALL_EPISODES_SELECTION_POLICY = "all_episodes"
OUTPUT_DIRECTORY = "sim_grounding_bbox_point_trace_success_v1"
BBOX_POINT_FORMAT_VERSION = "libero_sim_grounding_bbox_point_success_v1"
BBOX_POINT_MANIFEST_VERSION = "libero_sim_grounding_bbox_point_success_manifest_v1"
BBOX_POINT_OUTPUT_DIRECTORY = "sim_grounding_bbox_point_success_v1"
BBOX_POINT_ALL_FORMAT_VERSION = "libero_sim_grounding_bbox_point_all_v1"
BBOX_POINT_ALL_MANIFEST_VERSION = "libero_sim_grounding_bbox_point_all_manifest_v1"
BBOX_POINT_ALL_OUTPUT_DIRECTORY = "sim_grounding_bbox_point_all_v1"
DEFAULT_SAMPLE_COUNT = 4
DEFAULT_PREFIX_FRACTION = 0.7
DEFAULT_TRACE_FRAME_STRIDE = 30
DEFAULT_ALIGNMENT_MAE_THRESHOLD = 10.0
CAMERA_NAME = "agentview"
CAMERA_KEY = "observation.images.top_head"
WRIST_CAMERA_NAME = "robot0_eye_in_hand"
WRIST_CAMERA_KEY = "observation.images.hand_left"
WRIST_BBOX_POINT_ALL_FORMAT_VERSION = "libero_sim_grounding_hand_left_bbox_point_all_v4"
WRIST_BBOX_POINT_ALL_MANIFEST_VERSION = (
    "libero_sim_grounding_hand_left_bbox_point_all_manifest_v4"
)
WRIST_BBOX_POINT_ALL_OUTPUT_DIRECTORY = "sim_grounding_hand_left_bbox_point_all_v4"
WRIST_MIN_VISIBLE_PIXELS = 32
WRIST_POINT_DEPTH_TOLERANCE_METERS = 0.02
SETTLE_ACTION = [0.0] * ACTION_DIMENSION
SUPPORTED_PREDICATES = frozenset(("in", "on", "open", "close", "turnon", "turnoff"))


def _annotation_contract(
    trace_enabled: bool,
    include_failed: bool = False,
    camera: str = "top_head",
    bbox_only: bool = False,
) -> Tuple[str, str, str, Tuple[str, ...], str]:
    if bbox_only:
        if trace_enabled or not include_failed or camera != "top_head":
            raise ValueError("bbox-only requires all episodes and top_head camera")
        return (
            "libero_sim_grounding_bbox_all_v1",
            "libero_sim_grounding_bbox_all_manifest_v1",
            "sim_grounding_bbox_all_v1",
            ("bbox",),
            ALL_EPISODES_SELECTION_POLICY,
        )
    if camera == "hand_left":
        if trace_enabled or not include_failed:
            raise ValueError(
                "hand_left annotation requires bbox/point and all episodes"
            )
        return (
            WRIST_BBOX_POINT_ALL_FORMAT_VERSION,
            WRIST_BBOX_POINT_ALL_MANIFEST_VERSION,
            WRIST_BBOX_POINT_ALL_OUTPUT_DIRECTORY,
            ("bbox", "point"),
            ALL_EPISODES_SELECTION_POLICY,
        )
    if camera != "top_head":
        raise ValueError(f"unsupported annotation camera: {camera}")
    if trace_enabled and include_failed:
        raise ValueError("trace annotation is limited to successful episodes")
    if trace_enabled:
        return (
            FORMAT_VERSION,
            MANIFEST_VERSION,
            OUTPUT_DIRECTORY,
            ("bbox", "point", "trace"),
            SELECTION_POLICY,
        )
    if include_failed:
        return (
            BBOX_POINT_ALL_FORMAT_VERSION,
            BBOX_POINT_ALL_MANIFEST_VERSION,
            BBOX_POINT_ALL_OUTPUT_DIRECTORY,
            ("bbox", "point"),
            ALL_EPISODES_SELECTION_POLICY,
        )
    return (
        BBOX_POINT_FORMAT_VERSION,
        BBOX_POINT_MANIFEST_VERSION,
        BBOX_POINT_OUTPUT_DIRECTORY,
        ("bbox", "point"),
        SELECTION_POLICY,
    )


def sample_frame_indices(
    frame_count: int,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    prefix_fraction: float = DEFAULT_PREFIX_FRACTION,
) -> Tuple[int, ...]:
    """Match Forge's deterministic leading-prefix, evenly spaced sampler."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise TypeError("frame_count must be an integer")
    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if not isinstance(prefix_fraction, (int, float)) or isinstance(
        prefix_fraction, bool
    ):
        raise TypeError("prefix_fraction must be numeric")
    prefix_fraction = float(prefix_fraction)
    if not math.isfinite(prefix_fraction) or not 0.0 < prefix_fraction <= 1.0:
        raise ValueError("prefix_fraction must be in (0, 1]")

    window = max(1, int(math.floor(frame_count * prefix_fraction + 1e-12)))
    if sample_count >= window:
        return tuple(range(window))
    if sample_count == 1:
        return ((window - 1) // 2,)
    last = window - 1
    denominator = sample_count - 1
    # All values are nonnegative.  Integer arithmetic implements half-up
    # rounding and avoids NumPy's bankers rounding at exact half points.
    return tuple(
        (2 * position * last + denominator) // (2 * denominator)
        for position in range(sample_count)
    )


def trace_frame_indices(
    current_frame: int, target_frame: int, frame_stride: int
) -> Tuple[int, ...]:
    """Sample an inclusive real trajectory, always retaining its endpoint."""
    for name, value in (
        ("current_frame", current_frame),
        ("target_frame", target_frame),
        ("frame_stride", frame_stride),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    if current_frame < 0 or target_frame < current_frame:
        return ()
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    indices = list(range(current_frame, target_frame + 1, frame_stride))
    if indices[-1] != target_frame:
        indices.append(target_frame)
    return tuple(indices)


def bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return an exclusive-max pixel bbox, or None for an empty mask."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    rows, columns = np.nonzero(mask)
    if not len(rows):
        return None
    return (
        int(columns.min()),
        int(rows.min()),
        int(columns.max()) + 1,
        int(rows.max()) + 1,
    )


def normalize_point(
    point: Sequence[float], width: int, height: int
) -> Optional[List[int]]:
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if len(point) != 2 or not np.isfinite(np.asarray(point, dtype=float)).all():
        return None
    x, y = float(point[0]), float(point[1])
    if x < 0.0 or x > width - 1 or y < 0.0 or y > height - 1:
        return None
    x_denominator = max(1, width - 1)
    y_denominator = max(1, height - 1)
    return [
        int(round(1000.0 * x / x_denominator)),
        int(round(1000.0 * y / y_denominator)),
    ]


def normalize_bbox(
    bbox: Optional[Sequence[int]], width: int, height: int
) -> Optional[List[int]]:
    """Normalize an exclusive-max pixel bbox to Forge's [0, 1000] contract."""
    if bbox is None:
        return None
    if width < 1 or height < 1 or len(bbox) != 4:
        raise ValueError("invalid bbox or image dimensions")
    x1, y1, x2, y2 = (int(value) for value in bbox)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("pixel bbox must be inside the image and nonempty")
    normalized = [
        int(round(1000.0 * x1 / width)),
        int(round(1000.0 * y1 / height)),
        int(round(1000.0 * x2 / width)),
        int(round(1000.0 * y2 / height)),
    ]
    normalized[2] = max(normalized[2], normalized[0] + 1)
    normalized[3] = max(normalized[3], normalized[1] + 1)
    normalized[2] = min(1000, normalized[2])
    normalized[3] = min(1000, normalized[3])
    return normalized


def choose_contact_event(
    events: Sequence[Mapping[str, Any]],
    frame_index: int,
    owner: str,
    require_grasp: bool = False,
) -> Tuple[Optional[Mapping[str, Any]], Optional[str]]:
    """Prefer a future observed contact, then the most recent past contact."""
    matching = [
        event
        for event in events
        if event["owner"] == owner and (not require_grasp or event["grasping"])
    ]
    if not matching and require_grasp:
        matching = [event for event in events if event["owner"] == owner]
    future = [event for event in matching if event["frame_index"] >= frame_index]
    if future:
        return (
            min(future, key=lambda event: event["frame_index"]),
            "actual_contact_future",
        )
    past = [event for event in matching if event["frame_index"] < frame_index]
    if past:
        return max(past, key=lambda event: event["frame_index"]), "actual_contact_past"
    return None, None


def _parent_name(sim_env: Any, logical_name: str) -> Optional[str]:
    site = sim_env.object_sites_dict.get(logical_name)
    if site is not None:
        return site.parent_name
    if logical_name in sim_env.objects_dict or logical_name in sim_env.fixtures_dict:
        return logical_name
    return None


def _object_position(sim_env: Any, logical_name: str) -> Optional[np.ndarray]:
    if logical_name in sim_env.object_sites_dict:
        return np.asarray(sim_env.sim.data.get_site_xpos(logical_name), dtype=float)
    if logical_name in sim_env.obj_body_id:
        return np.asarray(
            sim_env.sim.data.body_xpos[sim_env.obj_body_id[logical_name]], dtype=float
        )
    obj = sim_env.get_object(logical_name)
    root_body = getattr(obj, "root_body", None) if obj is not None else None
    if root_body:
        return np.asarray(sim_env.sim.data.get_body_xpos(root_body), dtype=float)
    return None


def _goal_satisfied(sim_env: Any, goal: Sequence[str]) -> bool:
    if goal[0] not in SUPPORTED_PREDICATES:
        raise ValueError(f"unsupported BDDL predicate: {goal[0]}")
    return bool(sim_env._eval_predicate(list(goal)))


def _is_grasping(sim_env: Any, logical_name: str) -> bool:
    obj = sim_env.objects_dict.get(logical_name)
    if obj is None:
        return False
    return bool(sim_env._check_grasp(sim_env.robots[0].gripper, obj))


def _geom_owner_map(sim_env: Any) -> Dict[int, str]:
    """Map MuJoCo geoms to LIBERO logical objects / fixtures."""
    model = sim_env.sim.model
    owners: Dict[int, str] = {}
    candidates = list(sim_env.objects_dict.items()) + list(
        sim_env.fixtures_dict.items()
    )
    # Prefer exact model declarations, then use the namespaced body / geom names
    # that LIBERO assigns to every composite object.
    for logical_name, obj in candidates:
        declared = set(getattr(obj, "contact_geoms", ()) or ())
        declared.update(getattr(obj, "visual_geoms", ()) or ())
        prefix = str(getattr(obj, "name", logical_name)) + "_"
        for geom_id in range(model.ngeom):
            geom_name = model.geom_id2name(geom_id)
            if geom_name in declared or (geom_name and geom_name.startswith(prefix)):
                owners[geom_id] = logical_name
    return owners


def _relevant_owners(sim_env: Any, goals: Sequence[Sequence[str]]) -> set:
    names = set(sim_env.obj_of_interest)
    for goal in goals:
        names.update(goal[1:])
    owners = set()
    for name in names:
        parent = _parent_name(sim_env, name)
        if parent:
            owners.add(parent)
    return owners


def _collect_contact_events(
    sim_env: Any,
    frame_index: int,
    geom_owners: Mapping[int, str],
    relevant_owners: Iterable[str],
) -> List[Dict[str, Any]]:
    model = sim_env.sim.model
    data = sim_env.sim.data
    relevant = set(relevant_owners)
    gripper_names = set(sim_env.robots[0].gripper.contact_geoms)
    gripper_ids = {
        model.geom_name2id(name)
        for name in gripper_names
        if model.geom_name2id(name) >= 0
    }
    grouped: Dict[Tuple[str, int], List[Tuple[np.ndarray, int]]] = {}
    for contact in data.contact[: data.ncon]:
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 in gripper_ids and geom2 not in gripper_ids:
            target_geom = geom2
        elif geom2 in gripper_ids and geom1 not in gripper_ids:
            target_geom = geom1
        else:
            continue
        owner = geom_owners.get(target_geom)
        if owner not in relevant:
            continue
        body_id = int(model.geom_bodyid[target_geom])
        grouped.setdefault((owner, body_id), []).append(
            (np.asarray(contact.pos, dtype=float).copy(), target_geom)
        )

    events = []
    for (owner, body_id), contacts in grouped.items():
        positions = [contact[0] for contact in contacts]
        world_point = np.mean(np.asarray(positions), axis=0)
        body_position = np.asarray(data.body_xpos[body_id], dtype=float)
        body_rotation = np.asarray(data.body_xmat[body_id], dtype=float).reshape(3, 3)
        local_point = body_rotation.T.dot(world_point - body_position)
        events.append(
            {
                "frame_index": frame_index,
                "owner": owner,
                "body_name": model.body_id2name(body_id),
                "local_point": local_point.tolist(),
                "contact_count": len(positions),
                "target_geom_names": sorted(
                    {
                        model.geom_id2name(contact[1])
                        for contact in contacts
                        if model.geom_id2name(contact[1])
                    }
                ),
                "grasping": _is_grasping(sim_env, owner),
            }
        )
    return events


def _body_world_point(sim_env: Any, event: Mapping[str, Any]) -> np.ndarray:
    body_id = sim_env.sim.model.body_name2id(event["body_name"])
    body_position = np.asarray(sim_env.sim.data.body_xpos[body_id], dtype=float)
    body_rotation = np.asarray(
        sim_env.sim.data.body_xmat[body_id], dtype=float
    ).reshape(3, 3)
    return body_position + body_rotation.dot(
        np.asarray(event["local_point"], dtype=float)
    )


def _project_world_point(
    sim_env: Any, world_point: Sequence[float], width: int, height: int
) -> Optional[Tuple[float, float]]:
    """Project to the 180-degree-oriented RGB coordinates stored by collector."""
    import robosuite.utils.transform_utils as transform_utils
    from robosuite.utils import camera_utils

    point = np.asarray(world_point, dtype=float)
    camera_pose = camera_utils.get_camera_extrinsic_matrix(sim_env.sim, CAMERA_NAME)
    camera_point = transform_utils.pose_inv(camera_pose).dot(
        np.concatenate((point, np.ones(1, dtype=float)))
    )
    # Corrected robosuite camera convention looks along +z after pose_inv.
    if not np.isfinite(camera_point).all() or camera_point[2] <= 1e-8:
        return None
    transform = camera_utils.get_camera_transform_matrix(
        sim_env.sim, CAMERA_NAME, height, width
    )
    row_col = camera_utils.project_points_from_world_to_camera(
        point[None], transform, height, width
    )[0]
    # camera_utils returns (row, col).  LIBERO's saved head image is a
    # 180-degree rotation of the MuJoCo render; its vertical convention has
    # already been accounted for by camera_utils, leaving x to reverse.
    x = float(width - 1 - int(row_col[1]))
    y = float(int(row_col[0]))
    if not 0.0 <= x < width or not 0.0 <= y < height:
        return None
    return x, y


def _site_world_corners(sim_env: Any, site_name: str) -> np.ndarray:
    site = sim_env.object_sites_dict[site_name]
    center = np.asarray(sim_env.sim.data.get_site_xpos(site_name), dtype=float)
    rotation = np.asarray(sim_env.sim.data.get_site_xmat(site_name), dtype=float)
    size = np.asarray(site.size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all():
        return center[None]
    signs = np.asarray(
        [
            [sx, sy, sz]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=float,
    )
    return center[None] + (rotation.dot((signs * size).T)).T


def _site_bbox(
    sim_env: Any, site_name: str, width: int, height: int
) -> Optional[Tuple[int, int, int, int]]:
    pixels = [
        _project_world_point(sim_env, point, width, height)
        for point in _site_world_corners(sim_env, site_name)
    ]
    pixels = [point for point in pixels if point is not None]
    if not pixels:
        return None
    xs = [point[0] for point in pixels]
    ys = [point[1] for point in pixels]
    x1 = max(0, int(math.floor(min(xs))))
    y1 = max(0, int(math.floor(min(ys))))
    x2 = min(width, int(math.ceil(max(xs))) + 1)
    y2 = min(height, int(math.ceil(max(ys))) + 1)
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def _segmentation(sim_env: Any, width: int, height: int) -> np.ndarray:
    return _segmentation_for_camera(sim_env, width, height, CAMERA_NAME)


def _segmentation_for_camera(
    sim_env: Any, width: int, height: int, camera_name: str
) -> np.ndarray:
    rendered = np.asarray(
        sim_env.sim.render(
            width=width,
            height=height,
            camera_name=camera_name,
            segmentation=True,
        )
    )
    if rendered.ndim != 3 or rendered.shape[2] < 2:
        raise ValueError("MuJoCo segmentation render has an unexpected shape")
    # Match collect_libero_self_evolving._oriented_rgb.
    return np.ascontiguousarray(rendered[::-1, ::-1, 1])


def _wrist_project_world_point(
    sim_env: Any,
    world_point: Sequence[float],
    width: int,
    height: int,
) -> Optional[Tuple[float, float, float]]:
    """Return unclipped coordinates in the recorded wrist image."""
    from robosuite.utils import camera_utils

    point = np.asarray(world_point, dtype=float)
    transform = camera_utils.get_camera_transform_matrix(
        sim_env.sim, WRIST_CAMERA_NAME, height, width
    )
    projected = transform.dot(np.concatenate((point, np.ones(1, dtype=float))))
    depth = float(projected[2])
    if not np.isfinite(projected).all() or depth <= 0.0:
        return None
    x = float(width - 1 - projected[0] / depth)
    y = float(projected[1] / depth)
    if not 0.0 <= x < width or not 0.0 <= y < height:
        return None
    return x, y, depth


def _wrist_depth_map(sim_env: Any, width: int, height: int) -> np.ndarray:
    from robosuite.utils import camera_utils

    _, depth = sim_env.sim.render(
        width=width, height=height, camera_name=WRIST_CAMERA_NAME, depth=True
    )
    return camera_utils.get_real_depth_map(
        sim_env.sim, np.ascontiguousarray(np.asarray(depth)[::-1, ::-1])
    )


def _wrist_visible_point(
    projection: Optional[Tuple[float, float, float]],
    target_mask: np.ndarray,
    depth_map: np.ndarray,
) -> Optional[Tuple[float, float]]:
    if projection is None:
        return None
    x, y, point_depth = projection
    px, py = int(round(x)), int(round(y))
    height, width = target_mask.shape
    if not 0 <= px < width or not 0 <= py < height:
        return None
    x1, x2 = max(0, px - 2), min(width, px + 3)
    y1, y2 = max(0, py - 2), min(height, py + 3)
    nearby_target = target_mask[y1:y2, x1:x2]
    nearby_depth = depth_map[y1:y2, x1:x2]
    if not np.any(
        nearby_target
        & np.isfinite(nearby_depth)
        & (np.abs(nearby_depth - point_depth) <= WRIST_POINT_DEPTH_TOLERANCE_METERS)
    ):
        return None
    return x, y


def _body_geom_ids(sim_env: Any, body_name: str) -> List[int]:
    model = sim_env.sim.model
    body_id = model.body_name2id(body_name)
    return [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == body_id
    ]


def _logical_geom_ids(
    sim_env: Any, logical_name: str, geom_owners: Mapping[int, str]
) -> List[int]:
    parent = _parent_name(sim_env, logical_name) or logical_name
    return [geom_id for geom_id, owner in geom_owners.items() if owner == parent]


def _joint_anchor_body(sim_env: Any, logical_name: str) -> Optional[str]:
    obj = sim_env.get_object(logical_name)
    if obj is None:
        return None
    joints = list(getattr(obj, "joints", ()) or ())
    if not joints:
        return None
    model = sim_env.sim.model
    joint_id = model.joint_name2id(joints[0])
    if joint_id < 0:
        return None
    return model.body_id2name(int(model.jnt_bodyid[joint_id]))


def _mask_for_anchor(
    sim_env: Any,
    segmentation: np.ndarray,
    logical_name: str,
    geom_owners: Mapping[int, str],
    contact_event: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, str]:
    if contact_event is not None:
        body_ids = _body_geom_ids(sim_env, contact_event["body_name"])
        model = sim_env.sim.model
        direct_ids = [
            model.geom_name2id(name)
            for name in contact_event.get("target_geom_names", ())
            if model.geom_name2id(name) >= 0
        ]
        mask = np.isin(segmentation, direct_ids)
        if mask.any():
            return mask, "contact_geom_segmentation"

        # Contacts commonly occur on invisible collision meshes.  This is the
        # fixture adapter: select the visible geom(s) on the same articulated
        # body nearest to the actual contact, instead of boxing the whole
        # drawer / stove / microwave instance.
        contact_world = _body_world_point(sim_env, contact_event)
        visible_distances = []
        for geom_id in body_ids:
            geom_mask = segmentation == geom_id
            if not geom_mask.any():
                continue
            distance = float(
                np.linalg.norm(
                    np.asarray(sim_env.sim.data.geom_xpos[geom_id], dtype=float)
                    - contact_world
                )
            )
            visible_distances.append((distance, geom_id))
        if visible_distances:
            minimum = min(distance for distance, _ in visible_distances)
            nearest_ids = [
                geom_id
                for distance, geom_id in visible_distances
                if distance <= minimum + 0.02
            ]
            mask = np.isin(segmentation, nearest_ids)
            if mask.any():
                return mask, "contact_nearest_visual_geom_segmentation"

        mask = np.isin(segmentation, body_ids)
        if mask.any():
            return mask, "contact_body_segmentation_fallback"

    anchor_body = _joint_anchor_body(sim_env, logical_name)
    if anchor_body:
        mask = np.isin(segmentation, _body_geom_ids(sim_env, anchor_body))
        if mask.any():
            return mask, "joint_body_segmentation"

    geom_ids = _logical_geom_ids(sim_env, logical_name, geom_owners)
    mask = np.isin(segmentation, geom_ids)
    if mask.any():
        return mask, "instance_segmentation"
    return np.zeros(segmentation.shape, dtype=bool), "not_visible"


def _destination_center(sim_env: Any, destination: str) -> Optional[np.ndarray]:
    return _object_position(sim_env, destination)


def _destination_parent(sim_env: Any, destination: str) -> Optional[str]:
    return _parent_name(sim_env, destination)


def _destination_requires_open(sim_env: Any, destination: str) -> bool:
    site = sim_env.object_sites_dict.get(destination)
    if site is None or not (getattr(site, "joints", ()) or ()):
        return False
    state = sim_env.object_states_dict[destination]
    return not bool(state.is_open())


def _phase_candidates(
    sim_env: Any,
    goals: Sequence[Sequence[str]],
    satisfied: Sequence[bool],
) -> List[Dict[str, Any]]:
    candidates = []
    unsatisfied_placements = [
        (index, goal)
        for index, (goal, done) in enumerate(zip(goals, satisfied))
        if not done and goal[0] in ("in", "on")
    ]
    for index, goal in unsatisfied_placements:
        source, destination = goal[1], goal[2]
        if _is_grasping(sim_env, source):
            candidates.append(
                {
                    "phase": "place",
                    "goal_index": index,
                    "predicate": goal[0],
                    "target": destination,
                    "contact_owner": _destination_parent(sim_env, destination),
                    "source": source,
                    "destination": destination,
                    "position": _destination_center(sim_env, destination),
                }
            )
            continue
        if _destination_requires_open(sim_env, destination):
            candidates.append(
                {
                    "phase": "open_destination",
                    "goal_index": index,
                    "predicate": "open",
                    "target": destination,
                    "contact_owner": _destination_parent(sim_env, destination),
                    "source": source,
                    "destination": destination,
                    "position": _destination_center(sim_env, destination),
                }
            )
        candidates.append(
            {
                "phase": "source_interaction",
                "goal_index": index,
                "predicate": goal[0],
                "target": source,
                "contact_owner": _parent_name(sim_env, source),
                "source": source,
                "destination": destination,
                "position": _object_position(sim_env, source),
            }
        )

    for index, (goal, done) in enumerate(zip(goals, satisfied)):
        if done or goal[0] in ("in", "on"):
            continue
        target = goal[1]
        # Closing a container before putting the object inside cannot advance a
        # conjunction such as IN(object, drawer) AND CLOSE(drawer).
        if goal[0] == "close":
            owner = _parent_name(sim_env, target)
            if any(
                _destination_parent(sim_env, placement[2]) == owner
                for _, placement in unsatisfied_placements
            ):
                continue
        candidates.append(
            {
                "phase": goal[0],
                "goal_index": index,
                "predicate": goal[0],
                "target": target,
                "contact_owner": _parent_name(sim_env, target),
                "source": None,
                "destination": None,
                "position": _object_position(sim_env, target),
            }
        )
    return candidates


def _select_phase(
    sim_env: Any,
    goals: Sequence[Sequence[str]],
    contact_events: Sequence[Mapping[str, Any]],
    frame_index: int,
) -> Dict[str, Any]:
    satisfied = [_goal_satisfied(sim_env, goal) for goal in goals]
    if all(satisfied):
        return {
            "phase": "completed",
            "goal_index": None,
            "predicate": None,
            "target": "completed task",
            "contact_owner": None,
            "source": None,
            "destination": None,
            "satisfied": satisfied,
            "contact_event": None,
        }
    candidates = _phase_candidates(sim_env, goals, satisfied)
    if not candidates:
        raise ValueError("no phase candidate for unfinished goals")

    held = [candidate for candidate in candidates if candidate["phase"] == "place"]
    if held:
        selected = held[0]
        selected = dict(selected)
        selected.update(satisfied=satisfied, contact_event=None)
        return selected

    # The next actually observed task-relevant contact is the strongest signal
    # for implicit substeps such as opening a destination drawer.
    future_events = [
        event for event in contact_events if event["frame_index"] >= frame_index
    ]
    if future_events:
        future_events.sort(key=lambda event: event["frame_index"])
        for next_event in future_events:
            event_candidates = [
                candidate
                for candidate in candidates
                if candidate["contact_owner"] == next_event["owner"]
            ]
            if not event_candidates:
                continue
            # An implicit open candidate sharing its fixture with a source or
            # property candidate is chosen first while the region is closed.
            event_candidates.sort(
                key=lambda candidate: (
                    0 if candidate["phase"] == "open_destination" else 1,
                    candidate["goal_index"],
                )
            )
            selected = dict(event_candidates[0])
            selected.update(satisfied=satisfied, contact_event=next_event)
            return selected

    eef_position = np.asarray(
        sim_env.sim.data.site_xpos[sim_env.robots[0].eef_site_id], dtype=float
    )

    def distance(candidate: Mapping[str, Any]) -> float:
        position = candidate.get("position")
        if position is None:
            return float("inf")
        return float(np.linalg.norm(np.asarray(position, dtype=float) - eef_position))

    selected = dict(min(candidates, key=distance))
    selected.update(satisfied=satisfied, contact_event=None)
    return selected


def _first_goal_satisfied_frame(
    goal_satisfaction_by_frame: Mapping[int, Sequence[bool]],
    goal_index: int,
    current_frame: int,
) -> Optional[int]:
    for frame_index in sorted(goal_satisfaction_by_frame):
        if frame_index < current_frame:
            continue
        satisfied = goal_satisfaction_by_frame[frame_index]
        if goal_index < len(satisfied) and satisfied[goal_index]:
            return frame_index
    return None


def _trace_annotation(
    phase: Mapping[str, Any],
    frame_index: int,
    eef_pixels_by_frame: Mapping[int, Optional[Tuple[float, float]]],
    goal_satisfaction_by_frame: Mapping[int, Sequence[bool]],
    width: int,
    height: int,
    frame_stride: int,
) -> Dict[str, Any]:
    target = str(phase["target"])
    phase_name = phase["phase"]
    target_frame: Optional[int] = None
    provenance = "no_future_phase_endpoint"
    if phase_name == "completed":
        provenance = "completed"
    elif phase_name == "place":
        goal_index = phase.get("goal_index")
        if isinstance(goal_index, int):
            target_frame = _first_goal_satisfied_frame(
                goal_satisfaction_by_frame, goal_index, frame_index
            )
        provenance = "actual_eef_trajectory_to_goal_satisfaction"
    else:
        event = phase.get("contact_event")
        if isinstance(event, Mapping):
            target_frame = int(event["frame_index"])
        provenance = "actual_eef_trajectory_to_gripper_target_contact"

    indices: Tuple[int, ...] = ()
    trace: Optional[List[List[int]]] = None
    if target_frame is not None:
        indices = trace_frame_indices(frame_index, target_frame, frame_stride)
        pixels = [eef_pixels_by_frame.get(index) for index in indices]
        if len(pixels) >= 2 and all(pixel is not None for pixel in pixels):
            normalized = [
                normalize_point(pixel, width, height)
                for pixel in pixels
                if pixel is not None
            ]
            if len(normalized) >= 2 and all(point is not None for point in normalized):
                trace = [point for point in normalized if point is not None]

    return {
        "target": target,
        "trace": trace,
        "arm": "unknown",
        "found": trace is not None,
        "provenance": provenance if trace is not None else "not_projectable",
        "waypoint_frame_indices": list(indices) if trace is not None else [],
        "target_frame_index": target_frame,
        "frame_stride": frame_stride,
        "projection_target": "end_effector_site",
    }


def _frame_annotation(
    sim_env: Any,
    goals: Sequence[Sequence[str]],
    geom_owners: Mapping[int, str],
    contact_events: Sequence[Mapping[str, Any]],
    eef_pixels_by_frame: Mapping[int, Optional[Tuple[float, float]]],
    goal_satisfaction_by_frame: Mapping[int, Sequence[bool]],
    instruction: str,
    frame_index: int,
    width: int,
    height: int,
    trace_frame_stride: int,
    trace_enabled: bool,
) -> Tuple[Dict[str, Any], np.ndarray]:
    phase = _select_phase(sim_env, goals, contact_events, frame_index)
    segmentation = _segmentation(sim_env, width, height)
    target = str(phase["target"])
    contact_owner = phase.get("contact_owner")
    event = phase.get("contact_event")
    if event is None and contact_owner:
        event, _ = choose_contact_event(
            contact_events,
            frame_index,
            contact_owner,
            require_grasp=phase["phase"] == "source_interaction",
        )
        if event is not None:
            phase = dict(phase)
            phase["contact_event"] = event

    if phase["phase"] == "completed":
        pixel_bbox = None
        bbox_provenance = "completed"
    elif phase["phase"] == "place" and target in sim_env.object_sites_dict:
        pixel_bbox = _site_bbox(sim_env, target, width, height)
        bbox_provenance = "destination_region_projection"
    else:
        mask, bbox_provenance = _mask_for_anchor(
            sim_env, segmentation, target, geom_owners, event
        )
        pixel_bbox = bbox_from_mask(mask)
        # Object destinations such as plates use their exact visible mask.
        if pixel_bbox is None and target in sim_env.object_sites_dict:
            pixel_bbox = _site_bbox(sim_env, target, width, height)
            if pixel_bbox is not None:
                bbox_provenance = "region_projection_fallback"

    bbox = normalize_bbox(pixel_bbox, width, height)
    bbox_result = {
        "target": target,
        "bbox": bbox,
        "found": bbox is not None,
        "provenance": bbox_provenance,
    }

    point_pixel: Optional[Tuple[float, float]] = None
    point_provenance = "not_visible"
    contact_frame_index = None
    if phase["phase"] == "completed":
        point_provenance = "completed"
    elif phase["phase"] == "place":
        center = _destination_center(sim_env, target)
        if center is not None:
            point_pixel = _project_world_point(sim_env, center, width, height)
            point_provenance = "destination_region_center"
    elif event is not None:
        point_pixel = _project_world_point(
            sim_env, _body_world_point(sim_env, event), width, height
        )
        if point_pixel is not None:
            point_provenance = (
                "actual_gripper_target_contact_future"
                if event["frame_index"] >= frame_index
                else "actual_gripper_target_contact_past"
            )
            contact_frame_index = int(event["frame_index"])

    point = normalize_point(point_pixel, width, height) if point_pixel else None
    point_result = {
        "target": target,
        "point": point,
        "arm": "unknown",
        "found": point is not None,
        "provenance": point_provenance,
        "contact_frame_index": contact_frame_index,
    }
    raw_annotations = {"bbox": bbox_result, "point": point_result}
    if trace_enabled:
        raw_annotations["trace"] = _trace_annotation(
            phase,
            frame_index,
            eef_pixels_by_frame,
            goal_satisfaction_by_frame,
            width,
            height,
            trace_frame_stride,
        )
    return (
        {
            "frame_index": frame_index,
            "segment_index": 0,
            "segment_instruction": instruction,
            "phase": phase["phase"],
            "active_goal_index": phase["goal_index"],
            "active_predicate": phase["predicate"],
            "source_object": phase["source"],
            "destination": phase["destination"],
            "goal_satisfied": phase["satisfied"],
            "raw_annotations": raw_annotations,
        },
        segmentation,
    )


def _wrist_frame_annotation(
    sim_env: Any,
    goals: Sequence[Sequence[str]],
    geom_owners: Mapping[int, str],
    contact_events: Sequence[Mapping[str, Any]],
    instruction: str,
    frame_index: int,
    width: int,
    height: int,
) -> Dict[str, Any]:
    phase = _select_phase(sim_env, goals, contact_events, frame_index)
    target = str(phase["target"])
    event = phase.get("contact_event")
    contact_owner = phase.get("contact_owner")
    if event is None and contact_owner:
        event, _ = choose_contact_event(
            contact_events,
            frame_index,
            contact_owner,
            require_grasp=phase["phase"] == "source_interaction",
        )

    segmentation = _segmentation_for_camera(sim_env, width, height, WRIST_CAMERA_NAME)
    if phase["phase"] == "completed":
        target_mask = np.zeros(segmentation.shape, dtype=bool)
        bbox_provenance = "completed"
    elif target in sim_env.object_sites_dict:
        target_mask = np.zeros(segmentation.shape, dtype=bool)
        bbox_provenance = "destination_region_not_object_visible"
    else:
        target_mask, source_provenance = _mask_for_anchor(
            sim_env, segmentation, target, geom_owners, event
        )
        bbox_provenance = source_provenance
    visible_pixel_count = int(np.count_nonzero(target_mask))
    if visible_pixel_count < WRIST_MIN_VISIBLE_PIXELS:
        target_mask = np.zeros(segmentation.shape, dtype=bool)
        bbox_provenance = "target_not_visibly_segmented"
    bbox = normalize_bbox(bbox_from_mask(target_mask), width, height)
    bbox_result = {
        "target": target,
        "bbox": bbox,
        "found": bbox is not None,
        "provenance": bbox_provenance,
        "visible_pixel_count": visible_pixel_count,
    }

    point_world = None
    point_provenance = "no_actual_contact"
    contact_frame_index = None
    if phase["phase"] == "completed":
        point_provenance = "completed"
    elif phase["phase"] == "place" and target not in sim_env.object_sites_dict:
        point_world = _destination_center(sim_env, target)
        point_provenance = "destination_region_center"
    elif phase["phase"] == "place":
        point_provenance = "destination_region_not_object_visible"
    elif event is not None:
        point_world = _body_world_point(sim_env, event)
        point_provenance = (
            "actual_gripper_target_contact_future"
            if event["frame_index"] >= frame_index
            else "actual_gripper_target_contact_past"
        )
        contact_frame_index = int(event["frame_index"])

    point_pixel = None
    if point_world is not None:
        projection = _wrist_project_world_point(sim_env, point_world, width, height)
        if projection is not None and bbox is not None:
            point_pixel = _wrist_visible_point(
                projection, target_mask, _wrist_depth_map(sim_env, width, height)
            )
        if point_pixel is None:
            point_provenance = "target_point_not_visible"
    point = normalize_point(point_pixel, width, height) if point_pixel else None
    return {
        "frame_index": frame_index,
        "segment_index": 0,
        "segment_instruction": instruction,
        "phase": phase["phase"],
        "active_goal_index": phase["goal_index"],
        "active_predicate": phase["predicate"],
        "source_object": phase["source"],
        "destination": phase["destination"],
        "goal_satisfied": phase["satisfied"],
        "raw_annotations": {
            "bbox": bbox_result,
            "point": {
                "target": target,
                "point": point,
                "arm": "unknown",
                "found": point is not None,
                "provenance": point_provenance,
                "contact_frame_index": contact_frame_index,
            },
        },
    }


def _render_oriented_rgb(
    sim_env: Any, width: int, height: int, camera_name: str = CAMERA_NAME
) -> np.ndarray:
    rgb = np.asarray(
        sim_env.sim.render(width=width, height=height, camera_name=camera_name)
    )
    return np.ascontiguousarray(rgb[::-1, ::-1], dtype=np.uint8)


def _read_video_frames(
    path: Path, frame_indices: Sequence[int]
) -> Dict[int, np.ndarray]:
    selected = set(frame_indices)
    frames: Dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open source video {path}")
    try:
        frame_index = 0
        last_index = max(selected)
        while frame_index <= last_index:
            ok, bgr = capture.read()
            if not ok:
                break
            if frame_index in selected:
                frames[frame_index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame_index += 1
    finally:
        capture.release()
    missing = sorted(selected.difference(frames))
    if missing:
        raise RuntimeError(f"source video is missing sampled frames {missing}: {path}")
    return frames


def _write_overlay(path: Path, rgb: np.ndarray, annotation: Mapping[str, Any]) -> None:
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    bbox = annotation["raw_annotations"]["bbox"]["bbox"]
    point_label = annotation["raw_annotations"].get("point")
    point = point_label["point"] if point_label is not None else None
    trace_annotation = annotation["raw_annotations"].get("trace")
    trace = trace_annotation["trace"] if trace_annotation is not None else None
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(
            image,
            (round(x1 * width / 1000), round(y1 * height / 1000)),
            (round(x2 * width / 1000), round(y2 * height / 1000)),
            (0, 255, 0),
            2,
        )
    if point is not None:
        cv2.circle(
            image,
            (
                round(point[0] * (width - 1) / 1000),
                round(point[1] * (height - 1) / 1000),
            ),
            4,
            (0, 0, 255),
            -1,
        )
    if trace is not None:
        points = np.asarray(
            [
                (
                    round(item[0] * (width - 1) / 1000),
                    round(item[1] * (height - 1) / 1000),
                )
                for item in trace
            ],
            dtype=np.int32,
        )
        cv2.polylines(image, [points], False, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        image,
        str(annotation["phase"]),
        (4, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to write overlay {path}")


def _discard_misaligned_wrist_labels(
    frame: Dict[str, Any], alignment_mae: float
) -> None:
    if alignment_mae <= DEFAULT_ALIGNMENT_MAE_THRESHOLD:
        return
    for modality, coordinate in (("bbox", "bbox"), ("point", "point")):
        label = frame["raw_annotations"][modality]
        label[coordinate] = None
        label["found"] = False
        label["provenance"] = "source_video_replay_misaligned"


def _validate_existing_output(
    path: Path,
    episode_id: str,
    frame_indices: Sequence[int],
    trace_enabled: bool,
    include_failed: bool,
    camera: str = "top_head",
    bbox_only: bool = False,
) -> Dict[str, Any]:
    format_version, _, _, modalities, selection_policy = _annotation_contract(
        trace_enabled, include_failed, camera, bbox_only
    )
    document = load_json(path)
    if (
        document.get("format") != format_version
        or document.get("status") != "completed"
    ):
        raise ValueError(f"invalid simulator grounding output: {path}")
    if document.get("source", {}).get("episode_id") != episode_id:
        raise ValueError(f"simulator grounding episode identity mismatch: {path}")
    actual_indices = [frame.get("frame_index") for frame in document.get("frames", [])]
    if actual_indices != list(frame_indices):
        raise ValueError(f"simulator grounding frame plan mismatch: {path}")
    for frame in document["frames"]:
        if set(frame.get("raw_annotations", {})) != set(modalities):
            raise ValueError(f"simulator grounding modalities mismatch: {path}")
    source_success = document.get("source", {}).get("success")
    if not isinstance(source_success, bool):
        raise ValueError(f"simulator grounding success is not boolean: {path}")
    if not include_failed and source_success is not True:
        raise ValueError(f"simulator grounding is not a successful episode: {path}")
    if document.get("request", {}).get("selection_policy") != selection_policy:
        raise ValueError(f"simulator grounding selection policy mismatch: {path}")
    if document.get("request", {}).get("modalities") != list(modalities):
        raise ValueError(f"simulator grounding request modalities mismatch: {path}")
    if document.get("request", {}).get("trace_enabled") is not trace_enabled:
        raise ValueError(f"simulator grounding trace mode mismatch: {path}")
    camera_key = WRIST_CAMERA_KEY if camera == "hand_left" else CAMERA_KEY
    if document.get("request", {}).get("camera_key") != camera_key:
        raise ValueError(f"simulator grounding camera mismatch: {path}")
    return document


def _annotate_episode(
    sim_env: Any,
    plan_row: Mapping[str, Any],
    init_row: Mapping[str, Any],
    campaign_root: Path,
    output_root: Path,
    image_size: int,
    settle_steps: int,
    sample_count: int,
    prefix_fraction: float,
    trace_frame_stride: int,
    trace_enabled: bool,
    include_failed: bool,
    resume: bool,
    overlays: bool,
    camera: str = "top_head",
    bbox_only: bool = False,
) -> Dict[str, Any]:
    episode_root = resolve_below(campaign_root, plan_row["raw_episode_path"])
    metadata = load_json(episode_root / "metadata.json")
    frame_indices = instruction_frame_indices(
        metadata["frame_count"], metadata["instruction"], plan_row["episode_id"]
    )
    output_path = (
        output_root / plan_row["task_group_id"] / (plan_row["episode_id"] + ".json")
    )
    if output_path.exists():
        if not resume:
            raise ValueError(f"output exists; pass --resume: {output_path}")
        existing = load_json(output_path)
        frame_indices = validate_document_sampling(existing, metadata["frame_count"])
        _validate_existing_output(
            output_path,
            plan_row["episode_id"],
            frame_indices,
            trace_enabled,
            include_failed,
            camera,
            bbox_only,
        )
        existing = load_json(output_path)
        if (
            existing["source"]["trajectory_sha256"]
            != file_sha256(episode_root / "trajectory.npz")
            or existing["source"]["init_state_sha256"] != init_row["init_state_sha256"]
        ):
            raise ValueError("Existing annotation source hashes changed")
        return {"episode_id": plan_row["episode_id"], "resumed": True}

    init_bundle = resolve_below(campaign_root, plan_row["init_state_path"])
    init_state = np.load(str(init_bundle / "state.npy"), allow_pickle=False)
    with np.load(
        str(episode_root / "trajectory.npz"), allow_pickle=False
    ) as trajectory:
        actions = np.asarray(trajectory["action"], dtype=float)
    if actions.shape != (metadata["frame_count"], ACTION_DIMENSION):
        raise ValueError(f"trajectory action shape mismatch: {episode_root}")

    sim_env.reset()
    sim_env.set_init_state(init_state)
    for _ in range(settle_steps):
        sim_env.step(SETTLE_ACTION)
    env = sim_env.env
    goals = [list(goal) for goal in env.parsed_problem["goal_state"]]
    unsupported = sorted({goal[0] for goal in goals}.difference(SUPPORTED_PREDICATES))
    if unsupported:
        raise ValueError(f"unsupported predicates: {unsupported}")
    geom_owners = _geom_owner_map(env)
    relevant_owners = _relevant_owners(env, goals)
    snapshots: Dict[int, np.ndarray] = {}
    contact_events: List[Dict[str, Any]] = []
    eef_pixels_by_frame: Dict[int, Optional[Tuple[float, float]]] = {}
    goal_satisfaction_by_frame: Dict[int, List[bool]] = {}
    selected = set(frame_indices)

    def record_replay_state(state_index: int) -> None:
        eef_position = np.asarray(
            env.sim.data.site_xpos[env.robots[0].eef_site_id], dtype=float
        )
        eef_pixels_by_frame[state_index] = _project_world_point(
            env, eef_position, image_size, image_size
        )
        goal_satisfaction_by_frame[state_index] = [
            _goal_satisfied(env, goal) for goal in goals
        ]

    if trace_enabled:
        record_replay_state(0)
    for frame_index, action in enumerate(actions):
        if frame_index in selected:
            snapshots[frame_index] = env.sim.get_state().flatten().copy()
        env.step(action.tolist())
        if trace_enabled:
            record_replay_state(frame_index + 1)
        contact_events.extend(
            _collect_contact_events(env, frame_index + 1, geom_owners, relevant_owners)
        )
    replay_success = bool(sim_env.check_success())
    replay_success_matches_metadata = replay_success == bool(metadata["success"])

    frames = []
    overlay_payloads = []
    video_name = "hand_left.mp4" if camera == "hand_left" else "top_head.mp4"
    camera_name = WRIST_CAMERA_NAME if camera == "hand_left" else CAMERA_NAME
    source_video_frames = _read_video_frames(episode_root / video_name, frame_indices)
    alignment_maes = []
    for frame_index in frame_indices:
        sim_env.regenerate_obs_from_state(snapshots[frame_index])
        if camera == "hand_left":
            frame = _wrist_frame_annotation(
                env,
                goals,
                geom_owners,
                contact_events,
                metadata["instruction"],
                frame_index,
                image_size,
                image_size,
            )
        else:
            frame, _ = _frame_annotation(
                env,
                goals,
                geom_owners,
                contact_events,
                eef_pixels_by_frame,
                goal_satisfaction_by_frame,
                metadata["instruction"],
                frame_index,
                image_size,
                image_size,
                trace_frame_stride,
                trace_enabled,
            )
        replay_rgb = _render_oriented_rgb(env, image_size, image_size, camera_name)
        source_rgb = source_video_frames[frame_index]
        if source_rgb.shape != replay_rgb.shape:
            raise ValueError(
                "source/replay image shape mismatch for {} frame {}".format(
                    plan_row["episode_id"], frame_index
                )
            )
        alignment_mae = float(
            np.mean(
                np.abs(source_rgb.astype(np.float32) - replay_rgb.astype(np.float32))
            )
        )
        if camera == "hand_left":
            _discard_misaligned_wrist_labels(frame, alignment_mae)
        if bbox_only:
            frame["raw_annotations"] = {"bbox": frame["raw_annotations"]["bbox"]}
        frame["source_video_rgb_mae"] = round(alignment_mae, 4)
        alignment_maes.append(alignment_mae)
        frames.append(frame)
        if overlays:
            # Draw over the actual recorded training image.  This makes the
            # review artifact expose even a small replay/video misalignment.
            overlay_payloads.append((frame_index, source_rgb, frame))

    max_alignment_mae = max(alignment_maes)
    all_sampled_frames_aligned = max_alignment_mae <= DEFAULT_ALIGNMENT_MAE_THRESHOLD

    format_version, _, _, modalities, selection_policy = _annotation_contract(
        trace_enabled, include_failed, camera, bbox_only
    )
    request = {
        "modalities": list(modalities),
        "trace_enabled": trace_enabled,
        "camera_key": WRIST_CAMERA_KEY if camera == "hand_left" else CAMERA_KEY,
        **sampling_request(metadata["instruction"], frame_indices),
        "prefix_fraction": prefix_fraction,
        "sampling_unit": "episode",
        "coordinate_scale": 1000,
        "selection_policy": selection_policy,
        "pick_point_policy": "actual_gripper_target_contact_only",
        "place_point_policy": "destination_region_center",
    }
    if trace_enabled:
        request.update(
            {
                "trace_policy": "actual_eef_trajectory_to_phase_endpoint",
                "trace_frame_stride": trace_frame_stride,
                "trace_projection_target": "end_effector_site",
            }
        )
    document = {
        "format": format_version,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "completed",
        "source": {
            "campaign_root": str(campaign_root),
            "episode_root": str(episode_root),
            "episode_id": plan_row["episode_id"],
            "task_group_id": plan_row["task_group_id"],
            "instruction": metadata["instruction"],
            "success": bool(metadata["success"]),
            "replay_success": replay_success,
            "replay_success_matches_metadata": replay_success_matches_metadata,
            "trajectory_sha256": file_sha256(episode_root / "trajectory.npz"),
            "init_state_sha256": init_row["init_state_sha256"],
        },
        "request": request,
        "goals": goals,
        "observed_relevant_contact_count": len(contact_events),
        "quality": {
            "source_video_alignment_metric": "mean_absolute_rgb_error",
            "source_video_alignment_threshold": DEFAULT_ALIGNMENT_MAE_THRESHOLD,
            "sampled_frame_mae_max": round(max_alignment_mae, 4),
            "all_sampled_frames_aligned": all_sampled_frames_aligned,
            "replay_success_matches_metadata": replay_success_matches_metadata,
        },
        "frames": frames,
    }
    atomic_write_json(output_path, document)
    _validate_existing_output(
        output_path,
        plan_row["episode_id"],
        frame_indices,
        trace_enabled,
        include_failed,
        camera,
        bbox_only,
    )
    for frame_index, rgb, frame in overlay_payloads:
        _write_overlay(
            output_root
            / "overlays"
            / plan_row["task_group_id"]
            / plan_row["episode_id"]
            / f"frame-{frame_index:06d}.jpg",
            rgb,
            frame,
        )
    return {
        "episode_id": plan_row["episode_id"],
        "resumed": False,
        "success": bool(metadata["success"]),
        "replay_success_matches_metadata": replay_success_matches_metadata,
        "all_sampled_frames_aligned": all_sampled_frames_aligned,
        "frame_count": len(frames),
    }


def _run_group(job: Tuple[Any, ...]) -> List[Dict[str, Any]]:
    (
        plan_rows,
        init_by_id,
        campaign_root_text,
        repo_root_text,
        output_root_text,
        image_size,
        settle_steps,
        sample_count,
        prefix_fraction,
        trace_frame_stride,
        trace_enabled,
        include_failed,
        resume,
        overlays,
        camera,
        bbox_only,
    ) = job
    configure_libero(Path(repo_root_text))
    from libero.libero.envs import OffScreenRenderEnv

    campaign_root = Path(campaign_root_text)
    repo_root = Path(repo_root_text)
    output_root = Path(output_root_text)
    first = plan_rows[0]
    bddl_path = resolve_below(repo_root, first["bddl_path"])
    if file_sha256(bddl_path) != first["bddl_sha256"]:
        raise ValueError(f"BDDL changed after campaign planning: {bddl_path}")
    sim_env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=image_size,
        camera_widths=image_size,
        # The replay loop needs physics, contacts, and task state, but not the
        # two default RGB observations on every action step.  Keep the
        # offscreen renderer for the instruction-selected segmentation/RGB samples.
        use_camera_obs=False,
    )
    results = []
    try:
        for plan_row in plan_rows:
            try:
                result = _annotate_episode(
                    sim_env,
                    plan_row,
                    init_by_id[plan_row["episode_id"]],
                    campaign_root,
                    output_root,
                    image_size,
                    settle_steps,
                    sample_count,
                    prefix_fraction,
                    trace_frame_stride,
                    trace_enabled,
                    include_failed,
                    resume,
                    overlays,
                    camera,
                    bbox_only,
                )
            except Exception as exc:
                # Per-episode isolation is required for long collection campaigns.
                result = {
                    "episode_id": plan_row["episode_id"],
                    "status": "failed",
                    "error": repr(exc),
                }
                atomic_write_json(
                    output_root / "errors" / (plan_row["episode_id"] + ".json"), result
                )
                print(
                    "ANNOTATION FAILED {}: {}".format(plan_row["episode_id"], exc),
                    flush=True,
                )
            results.append(result)
    finally:
        sim_env.close()
    return results


def _selected_plan(
    args: argparse.Namespace,
    rows: Sequence[Mapping[str, Any]],
    campaign_root: Path,
) -> List[Mapping[str, Any]]:
    selected = []
    for row in rows:
        if args.suite and row["base_suite"] != args.suite:
            continue
        if args.condition and row["condition"] != args.condition:
            continue
        if args.task_index is not None and row["task_index"] != args.task_index:
            continue
        if (
            args.episode_index is not None
            and row["rollout_index"] != args.episode_index
        ):
            continue
        episode_root = resolve_below(campaign_root, row["raw_episode_path"])
        if not (episode_root / "metadata.json").is_file():
            continue
        try:
            metadata = validate_recorded_episode(
                episode_root, args.init_by_id[row["episode_id"]], campaign_root
            )
        except Exception as exc:
            args.selection_failures.append(
                {"episode_id": row["episode_id"], "error": repr(exc)}
            )
            continue
        if (
            metadata.get("episode_id") != row["episode_id"]
            or metadata.get("task_group_id") != row["task_group_id"]
        ):
            raise ValueError(
                f"episode metadata identity does not match plan: {episode_root}"
            )
        if not isinstance(metadata.get("success"), bool):
            raise ValueError(
                f"episode metadata success must be boolean: {episode_root}"
            )
        if metadata["success"]:
            continue
        selected.append(row)
    if args.max_episodes:
        selected = selected[: args.max_episodes]
    return selected


def _group_rows(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, List[Mapping[str, Any]]]:
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["task_group_id"], []).append(row)
    for group in grouped.values():
        group.sort(key=lambda row: row["rollout_index"])
    return dict(sorted(grouped.items()))


def _prepare_manifest(
    output_root: Path,
    campaign_root: Path,
    sample_count: int,
    prefix_fraction: float,
    trace_frame_stride: int,
    trace_enabled: bool,
    include_failed: bool,
    resume: bool,
    camera: str = "top_head",
    bbox_only: bool = False,
) -> None:
    if sample_count != 4 or prefix_fraction != 0.7:
        raise ValueError(
            "instruction-aware annotation requires sample-count=4 and prefix-fraction=0.7"
        )
    _, manifest_version, _, modalities, selection_policy = _annotation_contract(
        trace_enabled, include_failed, camera, bbox_only
    )
    manifest = {
        "schema_version": manifest_version,
        "campaign_root": str(campaign_root),
        "selection_policy": selection_policy,
        "modalities": list(modalities),
        "trace_enabled": trace_enabled,
        "camera_key": WRIST_CAMERA_KEY if camera == "hand_left" else CAMERA_KEY,
        "sample_count": sample_count,
        "prefix_fraction": prefix_fraction,
        "sampling_policy": dict(SAMPLING_POLICY),
        "coordinate_scale": 1000,
    }
    if trace_enabled:
        manifest.update(
            {
                "trace_frame_stride": trace_frame_stride,
                "trace_projection_target": "end_effector_site",
            }
        )
    if camera == "hand_left":
        manifest["visibility_policy"] = {
            "min_visible_target_pixels": WRIST_MIN_VISIBLE_PIXELS,
            "point_depth_tolerance_meters": WRIST_POINT_DEPTH_TOLERANCE_METERS,
            "point_neighborhood_radius_pixels": 2,
            "requires_target_segmentation": True,
            "virtual_destination_regions_discarded": True,
            "misaligned_frame_coordinates_discarded": True,
        }
    path = output_root / "manifest.json"
    if path.exists():
        if not resume:
            raise ValueError("output manifest exists; pass --resume")
        existing = load_json(path)
        legacy_manifest = {
            key: value for key, value in manifest.items() if key != "sampling_policy"
        }
        if existing not in (manifest, legacy_manifest):
            raise ValueError("existing output manifest has different parameters")
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument(
        "--bbox-only",
        action="store_true",
        help="BBox for all valid trajectories; omit point and trace",
    )
    parser.add_argument(
        "--episode-ids", type=Path, help="JSONL subset of plan rows for a bounded run"
    )
    parser.add_argument(
        "--camera", choices=("top_head", "hand_left"), default="top_head"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help=("Defaults to a modality-specific directory below <campaign>/collection"),
    )
    parser.add_argument(
        "--bbox-point-only",
        action="store_true",
        help="Generate bbox and point annotations without trace",
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help=(
            "Annotate failed episodes too; valid only with --bbox-point-only. "
            "Direct-interaction points without a real contact remain not found"
        ),
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--sample-count",
        type=int,
        default=DEFAULT_SAMPLE_COUNT,
        help="Composite frame budget (4); atomic instructions always select one random frame",
    )
    parser.add_argument(
        "--prefix-fraction", type=float, default=DEFAULT_PREFIX_FRACTION
    )
    parser.add_argument(
        "--trace-frame-stride", type=int, default=DEFAULT_TRACE_FRAME_STRIDE
    )
    parser.add_argument(
        "--suite",
        choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
    )
    parser.add_argument("--condition", choices=("swap", "object", "lan", "task", "env"))
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--episode-index", type=int)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--write-overlays", action="store_true")
    args = parser.parse_args()
    if not args.bbox_only or args.camera != "top_head":
        parser.error("ReViSE exposes only failure head-camera bbox derivation; pass --bbox-only")
    if args.sample_count != 4 or args.prefix_fraction != 0.7:
        parser.error(
            "instruction-aware sampling requires --sample-count 4 and --prefix-fraction 0.7"
        )
    if (
        args.workers < 1
        or args.sample_count < 1
        or args.trace_frame_stride < 1
        or args.max_episodes < 0
    ):
        parser.error(
            "workers/sample-count/trace-frame-stride must be positive and "
            "max-episodes nonnegative"
        )
    if args.task_index is not None and not 0 <= args.task_index < 10:
        parser.error("task-index must be between 0 and 9")
    if args.episode_index is not None and not 0 <= args.episode_index < 50:
        parser.error("episode-index must be between 0 and 49")
    if not 0.0 < args.prefix_fraction <= 1.0:
        parser.error("prefix-fraction must be in (0, 1]")
    if args.bbox_only:
        args.bbox_point_only = True
        args.include_failed = True
    if args.include_failed and not args.bbox_point_only:
        parser.error("--include-failed requires --bbox-point-only")
    if args.camera == "hand_left" and (
        not args.bbox_point_only or not args.include_failed
    ):
        parser.error("hand_left requires --bbox-point-only --include-failed")

    campaign_root = args.campaign_root.expanduser().resolve()
    campaign = load_json(campaign_root / "campaign.json")
    if campaign.get("schema_version") != CAMPAIGN_SCHEMA_VERSION:
        parser.error("unsupported campaign schema")
    trace_enabled = not args.bbox_point_only
    _, _, output_directory, _, selection_policy = _annotation_contract(
        trace_enabled, args.include_failed, args.camera, args.bbox_only
    )
    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root
        else campaign_root / "collection" / output_directory
    )
    _prepare_manifest(
        output_root,
        campaign_root,
        args.sample_count,
        args.prefix_fraction,
        args.trace_frame_stride,
        trace_enabled,
        args.include_failed,
        args.resume,
        args.camera,
        args.bbox_only,
    )
    plan = load_jsonl(campaign_root / "collection" / "plan.jsonl")
    init_rows = load_jsonl(campaign_root / "collection" / "init_states.jsonl")
    init_by_id = {row["episode_id"]: row for row in init_rows}
    args.init_by_id = init_by_id
    args.selection_failures = []
    if args.episode_ids:
        subset = load_jsonl(args.episode_ids)
        by_id = {row["episode_id"]: row for row in plan}
        if any(row != by_id.get(row["episode_id"]) for row in subset):
            raise ValueError("Annotation subset differs from immutable plan")
        plan = subset
    try:
        selected = _selected_plan(args, plan, campaign_root)
    except ValueError as exc:
        parser.error(str(exc))
    groups = _group_rows(selected)
    jobs = [
        (
            rows,
            init_by_id,
            str(campaign_root),
            str(args.repo_root.resolve()) if args.repo_root else campaign["repo_root"],
            str(output_root),
            campaign["image_size"],
            campaign["settle_steps"],
            args.sample_count,
            args.prefix_fraction,
            args.trace_frame_stride,
            trace_enabled,
            args.include_failed,
            args.resume,
            args.write_overlays,
            args.camera,
            args.bbox_only,
        )
        for rows in groups.values()
    ]
    print(
        f"Simulator grounding: {len(selected)} episodes in {len(groups)} task groups -> {output_root}",
        flush=True,
    )
    completed = 0
    failures = list(args.selection_failures)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max(1, min(args.workers, len(jobs)))
    ) as executor:
        submitted = {
            executor.submit(_run_group, job): job[0][0]["task_group_id"] for job in jobs
        }
        for future in concurrent.futures.as_completed(submitted):
            group_id = submitted[future]
            try:
                results = future.result()
            except Exception as exc:
                failures.append({"task_group_id": group_id, "error": repr(exc)})
                print(f"FAILED {group_id}: {exc}", flush=True)
                continue
            failed_results = [
                result for result in results if result.get("status") == "failed"
            ]
            failures.extend(failed_results)
            completed += len(results) - len(failed_results)
            print(
                f"DONE {group_id} episodes={len(results)} total={completed}/{len(selected)}",
                flush=True,
            )
    summary = {
        "schema_version": "libero_sim_grounding_summary_v1",
        "selection_policy": selection_policy,
        "selected_episodes": len(selected),
        "completed_selected_episodes": completed,
        "completed_episode_files_total": sum(
            1 for path in output_root.glob("*/*.json") if path.is_file()
        ),
        "failed_task_groups": [row for row in failures if "episode_id" not in row],
        "failed_episodes": [row for row in failures if "episode_id" in row],
        "complete": not failures and completed == len(selected),
        "output_root": str(output_root),
    }
    atomic_write_json(output_root / "summary.json", summary)
    if failures or completed != len(selected):
        print(
            "Simulator grounding finished with errors; resume retries missing labels",
            flush=True,
        )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
