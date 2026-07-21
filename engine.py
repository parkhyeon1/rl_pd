"""
Thin wrapper around decomposition/decomposition/cut_face_subdivision.py.

Uses earcut-only preset (non-manifold tolerated; speed over watertight).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import trimesh

_DECOMP_DIR = Path(__file__).resolve().parents[1] / "decomposition" / "decomposition"
if str(_DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(_DECOMP_DIR))

from cut_face_subdivision import (  # noqa: E402
    DecompositionGeometryOptions,
    subdivide_crossing_faces,
    split_and_cap,
)

DEFAULT_GEOM_OPTS = DecompositionGeometryOptions.earcut_only_rl()


def split_mesh_plane(
    mesh: trimesh.Trimesh,
    origin,
    normal,
    geom_opts: DecompositionGeometryOptions | None = None,
) -> Tuple[List[trimesh.Trimesh], Dict[str, Any]]:
    """
    Single planar cut: subdivide → split_and_cap.

    Returns
    -------
    parts : list of Trimesh (may be 1 on failure)
    report : split_and_cap report dict (split_success, reason, ...)
    """
    opts = geom_opts if geom_opts is not None else DEFAULT_GEOM_OPTS
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n_norm = np.linalg.norm(n)
    if n_norm < 1e-12:
        raise ValueError("normal must be non-zero")
    n = n / n_norm

    sub_mesh, plane_edges = subdivide_crossing_faces(mesh, o, n, geom_opts=opts)
    parts, report = split_and_cap(sub_mesh, plane_edges, o, n, geom_opts=opts)
    return parts, report
