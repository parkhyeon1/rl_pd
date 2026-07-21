"""Deterministic dummy split policy borrowed from observation dataset builds.

This is intentionally a thin wrapper around ``observation.split_policy`` so
the RL smoke path uses the same scripted action sequence as graph pretraining
data generation.
"""

from __future__ import annotations

import random
from typing import Sequence, Tuple

import numpy as np
import trimesh

from observation.split_policy import (
    cut_plane_for_part,
    part_aabb_diagonal,
    part_aabb_size,
    select_part_index,
)

DEFAULT_NUM_CUTS = 7
TARGET_PARTS_UP_TO = 8


def dummy_action_for_parts(
    meshes: Sequence[trimesh.Trimesh],
    rng: random.Random | None = None,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Return ``(part_index, origin, normal)`` for the scripted split policy."""
    if len(meshes) == 0:
        raise ValueError("dummy_action_for_parts requires at least one mesh")

    local_rng = rng if rng is not None else random.Random(0)
    part_index = select_part_index(meshes, local_rng)
    origin, normal = cut_plane_for_part(meshes[part_index])
    return int(part_index), origin, normal


__all__ = [
    "DEFAULT_NUM_CUTS",
    "TARGET_PARTS_UP_TO",
    "cut_plane_for_part",
    "dummy_action_for_parts",
    "part_aabb_diagonal",
    "part_aabb_size",
    "select_part_index",
]
