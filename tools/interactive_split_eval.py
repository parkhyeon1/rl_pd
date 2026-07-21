"""Interactive manual split-and-score tool.

This server deliberately does not load any trained policy. The user chooses a
model, split backend, plane point, and plane normal; each split is applied to
the current largest part. Final scoring reuses the common evaluator from the
binary/planar comparison script.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Sequence
from urllib.parse import urlparse

import numpy as np
import trimesh

from rl_pd.engine import DEFAULT_GEOM_OPTS, split_mesh_plane
from rl_pd.viz.assembled_parts_html import PALETTE


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_JSON = ROOT / "decomposition_test" / "batch_result_airplane_train5_minimal.json"
DEFAULT_OUTPUT_DIR = ROOT / "rl_pd" / "outputs" / "manual_interactive_split_eval"


@dataclass
class ManualSession:
    model_id: str = ""
    mesh_path: str = ""
    original_mesh: trimesh.Trimesh | None = None
    parts: List[trimesh.Trimesh] = field(default_factory=list)
    part_ids: List[str] = field(default_factory=list)
    target_part_id: str = ""
    steps: List[Dict[str, Any]] = field(default_factory=list)
    semantic_snapshots: List[Dict[str, Any]] = field(default_factory=list)
    undo_stack: List[
        tuple[
            List[trimesh.Trimesh],
            List[str],
            str,
            List[Dict[str, Any]],
            List[Dict[str, Any]],
        ]
    ] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S"))


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _copy_semantic_snapshots(snapshots: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    copied: List[Dict[str, Any]] = []
    for snapshot in snapshots:
        copied.append(
            {
                "split_index": int(snapshot.get("split_index", 0)),
                "step": int(snapshot.get("step", 0)),
                "part_count_delta": float(snapshot.get("part_count_delta", 0.0)),
                "n_parts": int(snapshot.get("n_parts", 0)),
                "parts": [part.copy() for part in snapshot.get("parts", [])],
                "part_ids": [str(part_id) for part_id in snapshot.get("part_ids", [])],
                "transform_history": {},
            }
        )
    return copied


def _load_mesh(path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(mesh)!r}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh: {path}")
    return mesh.copy()


def _load_models(dataset_json: Path, limit: int) -> List[Dict[str, str]]:
    data = json.loads(dataset_json.read_text(encoding="utf-8"))
    entries = (data.get("test_config") or {}).get("model_details") or []
    models: List[Dict[str, str]] = []
    for entry in entries:
        mesh_path = entry.get("path")
        if not mesh_path:
            continue
        model_id = entry.get("model_id") or Path(mesh_path).parent.name
        models.append({"model_id": str(model_id), "mesh_path": str(_resolve(mesh_path))})
        if len(models) >= limit:
            break
    if not models:
        raise RuntimeError(f"No model paths found in {dataset_json}")
    return models


def _part_diagonal(mesh: trimesh.Trimesh) -> float:
    bounds = mesh.bounds
    return float(np.linalg.norm(bounds[1] - bounds[0]))


def _largest_index(parts: Sequence[trimesh.Trimesh]) -> int:
    if not parts:
        return -1
    return int(np.argmax([_part_diagonal(part) for part in parts]))


def _target_index(session: ManualSession) -> int:
    if session.target_part_id in session.part_ids:
        return session.part_ids.index(session.target_part_id)
    return _largest_index(session.parts)


def _bounds_info(mesh: trimesh.Trimesh) -> Dict[str, Any]:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    return {
        "min": bounds[0].tolist(),
        "max": bounds[1].tolist(),
        "size": (bounds[1] - bounds[0]).tolist(),
        "center": ((bounds[0] + bounds[1]) * 0.5).tolist(),
        "diagonal": _part_diagonal(mesh),
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "volume": float(abs(mesh.volume)),
    }


def _safe_normal(values: Sequence[float]) -> np.ndarray:
    normal = np.asarray(values, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-10 or not np.all(np.isfinite(normal)):
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return normal / norm


def _origin_from_relative(mesh: trimesh.Trimesh, origin_rel: Sequence[float]) -> np.ndarray:
    rel = np.clip(np.asarray(origin_rel, dtype=np.float64).reshape(3), 0.0, 1.0)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    size = bounds[1] - bounds[0]
    return bounds[0] + rel * size


def _repair_light(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    with contextlib.suppress(Exception):
        mesh.update_faces(mesh.unique_faces())
    with contextlib.suppress(Exception):
        mesh.update_faces(mesh.nondegenerate_faces())
    with contextlib.suppress(Exception):
        mesh.merge_vertices()
    with contextlib.suppress(Exception):
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
    with contextlib.suppress(Exception):
        mesh.remove_unreferenced_vertices()
    return mesh


def _valid_part(mesh: trimesh.Trimesh, min_faces: int) -> bool:
    if not isinstance(mesh, trimesh.Trimesh):
        return False
    if len(mesh.vertices) < 4 or len(mesh.faces) < min_faces:
        return False
    if not np.all(np.isfinite(mesh.bounds)):
        return False
    size = mesh.bounds[1] - mesh.bounds[0]
    if float(np.min(size)) < 1e-8:
        return False
    if abs(float(mesh.volume)) < 1e-12:
        return False
    return True


def _valid_component_count(mesh: trimesh.Trimesh, min_faces: int) -> int:
    repaired = _repair_light(mesh)
    components = repaired.split(only_watertight=False)
    return sum(1 for component in components if _valid_part(component, min_faces))


def _mesh_list(value: Any) -> List[trimesh.Trimesh]:
    if value is None:
        return []
    if isinstance(value, trimesh.Scene):
        value = value.dump(concatenate=True)
    if isinstance(value, trimesh.Trimesh):
        return [value]
    if isinstance(value, (list, tuple)):
        out: List[trimesh.Trimesh] = []
        for item in value:
            out.extend(_mesh_list(item))
        return out
    return []


def _split_planar(
    mesh: trimesh.Trimesh,
    origin: np.ndarray,
    normal: np.ndarray,
    *,
    mode: str,
    min_faces: int,
) -> tuple[List[trimesh.Trimesh], Dict[str, Any]]:
    sliced_meshes: List[trimesh.Trimesh] = []
    for signed_normal in (normal, -normal):
        with contextlib.suppress(Exception):
            sliced_meshes.extend(
                _mesh_list(
                    mesh.slice_plane(
                        plane_origin=origin,
                        plane_normal=signed_normal,
                        cap=True,
                    )
                )
            )

    candidates: List[trimesh.Trimesh] = []
    if mode == "planar_binary":
        candidates = [_repair_light(part) for part in sliced_meshes]
    else:
        for sliced in sliced_meshes:
            repaired = _repair_light(sliced)
            components = repaired.split(only_watertight=False)
            candidates.extend(_repair_light(component) for component in components)

    valid = [part for part in candidates if _valid_part(part, min_faces)]
    success = len(valid) == 2 if mode == "planar_binary" else len(valid) >= 2
    return valid, {
        "splitter": mode,
        "split_success": bool(success),
        "n_candidates": len(candidates),
        "n_valid_parts": len(valid),
        "reason": "" if success else "invalid_child_count",
    }


def _split_new_binary(
    mesh: trimesh.Trimesh,
    origin: np.ndarray,
    normal: np.ndarray,
    *,
    min_faces: int,
    allow_open_edges: bool = False,
    splitter_name: str = "new_binary",
) -> tuple[List[trimesh.Trimesh], Dict[str, Any]]:
    with contextlib.redirect_stdout(io.StringIO()):
        parts, report = split_mesh_plane(mesh, origin, normal, geom_opts=DEFAULT_GEOM_OPTS)
    # The new binary splitter already returns capped parts and reports whether
    # they are watertight. Running the generic trimesh repair pass here can
    # remove tiny cap triangles and introduce open edges in otherwise valid
    # children, which then poisons the next recursive split.
    valid = [part.copy() for part in parts if _valid_part(part, min_faces)]
    report = {**report, "splitter": splitter_name, "n_valid_parts": len(valid)}
    component_counts = [_valid_component_count(part, min_faces) for part in valid]
    report["valid_part_component_counts"] = component_counts
    open_edges = [int(v) for v in report.get("parts_open_edges") or []]
    watertight = [bool(v) for v in report.get("parts_watertight") or []]
    has_open_edges = (
        str(report.get("reason") or "") == "open_edges_remain"
        or any(v > 0 for v in open_edges)
        or any(not v for v in watertight)
    )
    if has_open_edges and not allow_open_edges:
        raise RuntimeError(
            "new_binary rejected open edges: "
            f"reason={report.get('reason') or 'open_edges_detected'}, "
            f"parts_open_edges={open_edges}, "
            f"parts_watertight={watertight}"
        )
    connected_binary = len(valid) == 2 and all(count == 1 for count in component_counts)
    strict_success = bool(report.get("split_success")) and connected_binary
    manual_accept = (
        allow_open_edges
        and connected_binary
        and str(report.get("reason") or "") == "open_edges_remain"
    )
    success = strict_success or manual_accept
    report["strict_split_success"] = bool(strict_success)
    if manual_accept:
        report["accepted_for_manual_view"] = True
        report["manual_accept_reason"] = "two valid children produced, but cap still has open edges"
    report["split_success"] = bool(success)
    if len(valid) == 2 and not connected_binary:
        report["reason"] = "disconnected_child_components"
    if not success and not report.get("reason"):
        report["reason"] = "invalid_child_count"
    return valid, report


def _url_for_file(path: str | Path) -> str:
    file_path = Path(path).resolve()
    try:
        return "/" + file_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return file_path.as_posix()


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = default
    if not np.isfinite(value):
        value = default
    return float(max(0.0, min(1.0, value)))


def _convex_volume(mesh: trimesh.Trimesh) -> float:
    try:
        from scipy.spatial import ConvexHull

        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if vertices.shape[0] < 4:
            return abs(float(mesh.volume))
        return max(float(ConvexHull(vertices).volume), abs(float(mesh.volume)))
    except Exception:
        with contextlib.suppress(Exception):
            return max(float(mesh.convex_hull.volume), abs(float(mesh.volume)))
        return abs(float(mesh.volume))


def _orientation_infos(parts: Sequence[trimesh.Trimesh]) -> List[Dict[str, Any]]:
    legacy_root = ROOT / "pointmae" / "pointmae" / "pointmae"
    legacy_dir = legacy_root / "reinforcement_pd"
    if str(legacy_dir) not in sys.path:
        sys.path.insert(0, str(legacy_dir))
    cwd = Path.cwd()
    try:
        os.chdir(legacy_root)
        from orientation_wrapper import Tweaker3Orienter

        orienter = Tweaker3Orienter(extended_mode=False, verbose=False)
        _, infos = orienter.orient_parts_batch([part.copy() for part in parts])
        return [dict(info) for info in infos]
    except Exception as exc:
        print(f"[WARN] Tweaker3 per-part orientation failed: {exc}")
        return []
    finally:
        with contextlib.suppress(Exception):
            os.chdir(cwd)


def _part_quality_details(parts: Sequence[trimesh.Trimesh]) -> List[Dict[str, Any]]:
    infos = _orientation_infos(parts)
    details: List[Dict[str, Any]] = []
    for idx, part in enumerate(parts):
        volume = abs(float(part.volume))
        hull_volume = max(_convex_volume(part), 1e-12)
        concavity_raw = max(0.0, min(1.0, (hull_volume - volume) / hull_volume))
        concavity_score = max(0.0, (1.0 - concavity_raw) * 2.0)

        info = infos[idx] if idx < len(infos) else {}
        total_area = max(float(info.get("total_area", 0.0)), 1e-12)
        overhang_raw = float(info.get("overhang_value", 0.0)) / total_area
        roughness_raw = float(info.get("roughness_value", 0.0)) / total_area
        overhang_raw = _clamp01(overhang_raw)
        roughness_raw = _clamp01(roughness_raw)
        overhang_score = max(0.0, (1.0 - overhang_raw) * 2.0)
        roughness_score = max(0.0, (1.0 - roughness_raw) * 2.0)
        am_total = concavity_score + overhang_score + roughness_score
        details.append(
            {
                "quality_ratio": _clamp01(am_total / 6.0),
                "quality_score_10": _clamp01(am_total / 6.0) * 10.0,
                "am_total": float(am_total),
                "concavity_raw": float(concavity_raw),
                "concavity_score": float(concavity_score),
                "concavity_score_10": _clamp01(concavity_score / 2.0) * 10.0,
                "overhang_raw": float(overhang_raw),
                "overhang_score": float(overhang_score),
                "overhang_score_10": _clamp01(overhang_score / 2.0) * 10.0,
                "roughness_raw": float(roughness_raw),
                "roughness_score": float(roughness_score),
                "roughness_score_10": _clamp01(roughness_score / 2.0) * 10.0,
                "orientation_info": _jsonable(info),
            }
        )
    return details


def _extract_score(value: Any, key: str = "score", default: float = 0.0) -> float:
    if isinstance(value, dict):
        for candidate in (key, "score", "part_score", "semantic_score", "value"):
            if candidate in value:
                return _clamp01(value.get(candidate), default)
        return default
    return _clamp01(value, default)


def _part_semantic_details(metrics: Dict[str, Any], n_parts: int) -> List[Dict[str, Any]]:
    semantic = metrics.get("semantic", {})
    part_scores = semantic.get("part_scores") or []
    distributions = semantic.get("part_distributions") or []
    fallback_part = _clamp01(semantic.get("part_semantic", 0.0))
    global_label = _clamp01(semantic.get("label_semantic", 0.0))
    details: List[Dict[str, Any]] = []
    for idx in range(n_parts):
        part_score = (
            _extract_score(part_scores[idx], default=fallback_part)
            if idx < len(part_scores)
            else fallback_part
        )
        score = 0.5 * (part_score + global_label)
        distribution = distributions[idx] if idx < len(distributions) else {}
        details.append(
            {
                "score": float(score),
                "score_10": float(score * 10.0),
                "part_score": float(part_score),
                "part_score_10": float(part_score * 10.0),
                "label_score": float(global_label),
                "label_score_10": float(global_label * 10.0),
                "label_score_scope": "global",
                "label_distribution": _jsonable(distribution),
            }
        )
    return details


def _score_scene(parts: Sequence[trimesh.Trimesh]) -> Dict[str, Any]:
    bounds = np.array([part.bounds for part in parts if len(part.vertices) > 0], dtype=np.float64)
    if bounds.size == 0:
        return {"aspectmode": "cube", "bgcolor": "rgba(0,0,0,0)"}
    lo = bounds[:, 0, :].min(axis=0)
    hi = bounds[:, 1, :].max(axis=0)
    center = (lo + hi) * 0.5
    half = max(float(np.max(hi - lo)) * 0.55, 1e-6)
    return {
        "xaxis": _hidden_scene_axis(center[0] - half, center[0] + half),
        "yaxis": _hidden_scene_axis(center[1] - half, center[1] + half),
        "zaxis": _hidden_scene_axis(center[2] - half, center[2] + half),
        "aspectmode": "cube",
        "camera": {"eye": {"x": 1.5, "y": 1.5, "z": 1.2}},
        "bgcolor": "rgba(0,0,0,0)",
    }


def _interactive_scene(parts: Sequence[trimesh.Trimesh]) -> Dict[str, Any]:
    bounds = np.array([part.bounds for part in parts if len(part.vertices) > 0], dtype=np.float64)
    if bounds.size == 0:
        return {"aspectmode": "cube", "bgcolor": "rgba(0,0,0,0)"}
    lo = bounds[:, 0, :].min(axis=0)
    hi = bounds[:, 1, :].max(axis=0)
    center = (lo + hi) * 0.5
    max_extent = float(np.max(hi - lo))
    max_diag = max((_part_diagonal(part) for part in parts), default=max_extent)
    half = max(max_extent * 0.55, max_diag * 0.65, 1e-6)
    return {
        "xaxis": _hidden_scene_axis(center[0] - half, center[0] + half),
        "yaxis": _hidden_scene_axis(center[1] - half, center[1] + half),
        "zaxis": _hidden_scene_axis(center[2] - half, center[2] + half),
        "aspectmode": "cube",
        "camera": {"eye": {"x": 1.5, "y": 1.5, "z": 1.2}},
        "bgcolor": "rgba(0,0,0,0)",
    }


def _hidden_scene_axis(lo: float, hi: float) -> Dict[str, Any]:
    return {
        "range": [lo, hi],
        "visible": False,
        "showgrid": False,
        "zeroline": False,
        "showline": False,
        "showticklabels": False,
        "ticks": "",
        "backgroundcolor": "rgba(0,0,0,0)",
    }


def _main_label_text(distribution: Any) -> str:
    if not isinstance(distribution, dict) or not distribution:
        return "N/A"
    best_label = None
    best_ratio = -1.0
    for label, item in distribution.items():
        ratio = item.get("ratio", 0.0) if isinstance(item, dict) else item
        ratio = _clamp01(ratio)
        if ratio > best_ratio:
            best_label = label
            best_ratio = ratio
    return "N/A" if best_label is None else f"Label {best_label} ({best_ratio:.0%})"


def _write_score_heatmap_html(
    *,
    parts: Sequence[trimesh.Trimesh],
    part_ids: Sequence[str],
    scores: Sequence[float],
    label_prefix: str,
    channel: str,
    title: str,
    output_path: Path,
    semantic_details: Sequence[Dict[str, Any]] | None = None,
) -> None:
    import plotly.graph_objects as go

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = go.Figure()
    for idx, part in enumerate(parts):
        score = _clamp01(scores[idx] if idx < len(scores) else 0.0)
        score_10 = score * 10.0
        intensity = int(255 * (1.0 - score))
        if channel == "red":
            color = f"rgb(255, {intensity}, {intensity})"
            colorbar_color = "red"
            hover_extra = "AM"
        elif channel == "blue":
            color = f"rgb({intensity}, {intensity}, 255)"
            colorbar_color = "blue"
            hover_extra = "SEM"
        else:
            raise ValueError(f"Unsupported heatmap channel: {channel}")

        v = np.asarray(part.vertices)
        f = np.asarray(part.faces)
        part_name = part_ids[idx] if idx < len(part_ids) else f"Part_{idx}"
        label_info = ""
        if semantic_details is not None and idx < len(semantic_details):
            detail = semantic_details[idx]
            label_info = (
                f"<br>part sem: {detail.get('part_score_10', 0.0):.2f}/10"
                f"<br>label sem: {detail.get('label_score_10', 0.0):.2f}/10"
                f"<br>{_main_label_text(detail.get('label_distribution', {}))}"
            )
        fig.add_trace(
            go.Mesh3d(
                x=v[:, 0],
                y=v[:, 1],
                z=v[:, 2],
                i=f[:, 0],
                j=f[:, 1],
                k=f[:, 2],
                color=color,
                opacity=1.0,
                name=f"{part_name} ({label_prefix}:{score_10:.2f}/10)",
                hovertemplate=(
                    f"<b>{part_name}</b><br>{hover_extra}: {score_10:.2f}/10"
                    f"{label_info}<extra></extra>"
                ),
            )
        )

    if parts:
        all_vertices = np.vstack([np.asarray(part.vertices) for part in parts if len(part.vertices) > 0])
        center = all_vertices.mean(axis=0) if len(all_vertices) else np.zeros(3)
    else:
        center = np.zeros(3)
    fig.add_trace(
        go.Scatter3d(
            x=[center[0], center[0]],
            y=[center[1], center[1]],
            z=[center[2], center[2]],
            mode="markers",
            marker=dict(
                size=0.1,
                color=[0.0, 10.0],
                cmin=0.0,
                cmax=10.0,
                colorscale=[[0, "white"], [1, colorbar_color]],
                showscale=True,
                colorbar=dict(
                    title=f"{label_prefix}<br>Score",
                    tickvals=[0, 2.5, 5, 7.5, 10],
                    ticktext=["0", "2.5", "5", "7.5", "10"],
                ),
            ),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=title,
        scene=_score_scene(parts),
        height=800,
        width=1200,
        showlegend=True,
        margin=dict(l=0, r=0, t=48, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def _figure_json(session: ManualSession, max_faces_per_part: int | None) -> Dict[str, Any]:
    import plotly.graph_objects as go

    fig = go.Figure()
    largest_idx = _largest_index(session.parts)
    target_idx = _target_index(session)
    loaded_meshes: List[trimesh.Trimesh] = []

    for idx, mesh in enumerate(session.parts):
        display_mesh = mesh
        if max_faces_per_part and len(mesh.faces) > max_faces_per_part:
            face_idx = np.linspace(0, len(mesh.faces) - 1, max_faces_per_part, dtype=np.int64)
            display_mesh = mesh.submesh([face_idx], append=True, repair=False)
        loaded_meshes.append(display_mesh)

        vertices = np.asarray(display_mesh.vertices)
        faces = np.asarray(display_mesh.faces)
        name = session.part_ids[idx] if idx < len(session.part_ids) else f"part_{idx}"
        flags = []
        if idx == target_idx:
            flags.append("target")
        if idx == largest_idx:
            flags.append("largest")
        if flags:
            name = f"{name} ({', '.join(flags)})"
        fig.add_trace(
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                name=name,
                color=PALETTE[idx % len(PALETTE)],
                opacity=1.0,
            )
        )

    scene = (
        _interactive_scene(session.parts)
        if loaded_meshes
        else {"aspectmode": "cube", "bgcolor": "rgba(0,0,0,0)"}
    )

    fig.update_layout(
        title=f"{session.model_id} manual split ({len(session.parts)} parts)",
        scene=scene,
        margin=dict(l=0, r=0, t=44, b=0),
        legend=dict(itemsizing="constant", font=dict(size=10)),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=800,
    )
    return json.loads(fig.to_json())


class ManualSplitApp:
    def __init__(
        self,
        *,
        models: List[Dict[str, str]],
        output_dir: Path,
        semantic_cache_dir: Path | None,
        semantic_category: str,
        semantic_weight: float,
        device: str,
        max_faces_per_part: int | None,
        min_child_faces: int,
    ) -> None:
        self.models = models
        self.output_dir = output_dir
        self.semantic_cache_dir = semantic_cache_dir
        self.semantic_category = semantic_category
        self.semantic_weight = semantic_weight
        self.device = device
        self.max_faces_per_part = max_faces_per_part
        self.min_child_faces = min_child_faces
        self.session = ManualSession()
        self.evaluator = None
        self.reset(models[0]["model_id"])

    def reset(self, model_id: str) -> Dict[str, Any]:
        model = next((item for item in self.models if item["model_id"] == model_id), None)
        if model is None:
            raise ValueError(f"Unknown model_id: {model_id}")
        mesh = _load_mesh(model["mesh_path"])
        self.session = ManualSession(
            model_id=model["model_id"],
            mesh_path=model["mesh_path"],
            original_mesh=mesh.copy(),
            parts=[mesh.copy()],
            part_ids=["Part_0"],
            target_part_id="Part_0",
        )
        return self.state()

    def state(self) -> Dict[str, Any]:
        session = self.session
        largest_idx = _largest_index(session.parts)
        target_idx = _target_index(session)
        largest = session.parts[largest_idx] if largest_idx >= 0 else None
        target = session.parts[target_idx] if target_idx >= 0 else None
        target_id = session.part_ids[target_idx] if target_idx >= 0 else ""
        session.target_part_id = target_id
        return {
            "model_id": session.model_id,
            "mesh_path": session.mesh_path,
            "n_parts": len(session.parts),
            "n_steps": len(session.steps),
            "largest_index": largest_idx,
            "largest_part_id": session.part_ids[largest_idx] if largest_idx >= 0 else "",
            "largest_bounds": _bounds_info(largest) if largest is not None else None,
            "target_index": target_idx,
            "target_part_id": target_id,
            "target_bounds": _bounds_info(target) if target is not None else None,
            "parts": [
                {"id": pid, **_bounds_info(part)}
                for pid, part in zip(session.part_ids, session.parts)
            ],
            "steps": _jsonable(session.steps),
            "figure": _figure_json(session, self.max_faces_per_part),
        }

    def split(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        session = self.session
        target_part_id = str(payload.get("target_part_id") or session.target_part_id or "")
        if target_part_id and target_part_id in session.part_ids:
            target_idx = session.part_ids.index(target_part_id)
        else:
            target_idx = _largest_index(session.parts)
        if target_idx < 0:
            raise RuntimeError("No parts to split")
        parent = session.parts[target_idx]
        parent_id = session.part_ids[target_idx]
        session.target_part_id = parent_id
        origin_rel = payload.get("origin_rel", [0.5, 0.5, 0.5])
        normal = _safe_normal(payload.get("normal", [1.0, 0.0, 0.0]))
        origin = _origin_from_relative(parent, origin_rel)
        mode = str(payload.get("splitter", "new_binary"))

        if mode in {"new_binary", "new_binary_unsafe"}:
            child_parts, report = _split_new_binary(
                parent,
                origin,
                normal,
                min_faces=self.min_child_faces,
                allow_open_edges=(mode == "new_binary_unsafe"),
                splitter_name=mode,
            )
        elif mode in {"planar_multi", "planar_binary"}:
            child_parts, report = _split_planar(
                parent,
                origin,
                normal,
                mode=mode,
                min_faces=self.min_child_faces,
            )
        else:
            raise ValueError(f"Unknown splitter: {mode}")

        success = bool(report.get("split_success")) and len(child_parts) >= 2
        step = {
            "step": len(session.steps) + 1,
            "splitter": mode,
            "parent_id": parent_id,
            "parent_index": target_idx,
            "origin": origin.tolist(),
            "origin_rel": np.asarray(origin_rel, dtype=np.float64).tolist(),
            "normal": normal.tolist(),
            "split_success": success,
            "n_output_parts": len(child_parts),
            "previous_num_parts": len(session.parts),
            "num_parts": len(session.parts),
            "part_count_delta": max(0, len(child_parts) - 1) if success else 0,
            "report": _jsonable(report),
        }

        if success:
            session.undo_stack.append(
                (
                    [part.copy() for part in session.parts],
                    list(session.part_ids),
                    session.target_part_id,
                    [dict(item) for item in session.steps],
                    _copy_semantic_snapshots(session.semantic_snapshots),
                )
            )
            child_ids = [f"{parent_id}_{i}" for i in range(len(child_parts))]
            session.parts = (
                session.parts[:target_idx]
                + session.parts[target_idx + 1 :]
                + [part.copy() for part in child_parts]
            )
            session.part_ids = (
                session.part_ids[:target_idx]
                + session.part_ids[target_idx + 1 :]
                + child_ids
            )
            next_target = _largest_index(session.parts)
            session.target_part_id = session.part_ids[next_target] if next_target >= 0 else ""
            step["num_parts"] = len(session.parts)
            session.semantic_snapshots.append(
                {
                    "split_index": len(session.semantic_snapshots) + 1,
                    "step": step["step"],
                    "part_count_delta": step["part_count_delta"],
                    "n_parts": len(session.parts),
                    "parts": [part.copy() for part in session.parts],
                    "part_ids": list(session.part_ids),
                    "transform_history": {},
                }
            )

        session.steps.append(step)
        response = self.state()
        response["last_step"] = _jsonable(step)
        return response

    def undo(self) -> Dict[str, Any]:
        if not self.session.undo_stack:
            return self.state()
        parts, part_ids, target_part_id, steps, semantic_snapshots = self.session.undo_stack.pop()
        self.session.parts = [part.copy() for part in parts]
        self.session.part_ids = list(part_ids)
        self.session.target_part_id = target_part_id
        self.session.steps = [dict(item) for item in steps]
        self.session.semantic_snapshots = _copy_semantic_snapshots(semantic_snapshots)
        return self.state()

    def finish(self) -> Dict[str, Any]:
        if self.session.original_mesh is None:
            raise RuntimeError("No active session")
        if self.evaluator is None:
            from rl_pd.eval.compare_binary_planar_common_eval import CommonEvaluator

            self.evaluator = CommonEvaluator(
                category=self.semantic_category,
                semantic_weight=self.semantic_weight,
                semantic_cache_dir=self.semantic_cache_dir,
                device=self.device,
            )

        from rl_pd.eval.compare_binary_planar_common_eval import (
            DecompositionResult,
            export_parts,
            write_semantic_progress_csv,
            write_algorithm_assembled_html,
        )

        result = DecompositionResult(
            algorithm="manual",
            model_id=self.session.model_id,
            mesh_path=self.session.mesh_path,
            original_mesh=self.session.original_mesh.copy(),
            parts=[part.copy() for part in self.session.parts],
            part_ids=list(self.session.part_ids),
            transform_history={},
            steps=[dict(item) for item in self.session.steps],
            terminated=True,
            truncated=False,
            part_snapshots=_copy_semantic_snapshots(self.session.semantic_snapshots),
        )
        metrics = self.evaluator.evaluate(result)

        case_dir = self.output_dir / f"{self.session.model_id}_{self.session.created_at}" / "manual"
        if case_dir.exists():
            shutil.rmtree(case_dir)
        part_files = export_parts(result, case_dir)
        semantic_progress_csv = write_semantic_progress_csv(
            result=result,
            evaluator=self.evaluator,
            output_path=case_dir / "manual_semantic_by_split.csv",
        )
        viz_summary = write_algorithm_assembled_html(
            case_dir=case_dir,
            algorithm="manual",
            plotlyjs="cdn",
            max_faces_per_part=None,
            include_original=False,
            original_opacity=0.18,
            part_opacity=1.0,
        )
        quality_details = _part_quality_details(result.parts)
        semantic_details = _part_semantic_details(metrics, len(result.parts))
        part_details = {
            "model_id": result.model_id,
            "algorithm": result.algorithm,
            "parts": [
                {
                    "id": result.part_ids[idx] if idx < len(result.part_ids) else f"Part_{idx}",
                    "stl": part_files[idx] if idx < len(part_files) else "",
                    "quality": quality_details[idx] if idx < len(quality_details) else {},
                    "semantic": semantic_details[idx] if idx < len(semantic_details) else {},
                }
                for idx in range(len(result.parts))
            ],
        }
        part_details_path = case_dir / "part_details.json"
        part_details_path.write_text(
            json.dumps(_jsonable(part_details), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        am_heatmap_path = case_dir / "manual_am_heatmap.html"
        semantic_heatmap_path = case_dir / "manual_semantic_heatmap.html"
        _write_score_heatmap_html(
            parts=result.parts,
            part_ids=result.part_ids,
            scores=[item.get("quality_ratio", 0.0) for item in quality_details],
            label_prefix="AM",
            channel="red",
            title=f"{result.model_id} manual split AM heatmap",
            output_path=am_heatmap_path,
        )
        _write_score_heatmap_html(
            parts=result.parts,
            part_ids=result.part_ids,
            scores=[item.get("score", 0.0) for item in semantic_details],
            label_prefix="SEM",
            channel="blue",
            title=f"{result.model_id} manual split semantic heatmap",
            output_path=semantic_heatmap_path,
            semantic_details=semantic_details,
        )
        metrics["part_files"] = part_files
        metrics["semantic_progress_csv"] = semantic_progress_csv
        metrics["assembled_html"] = viz_summary["output_html"]
        metrics["part_details_json"] = str(part_details_path.resolve())
        metrics["am_heatmap_html"] = str(am_heatmap_path.resolve())
        metrics["semantic_heatmap_html"] = str(semantic_heatmap_path.resolve())
        metrics["part_details"] = _jsonable(part_details)
        metrics["manual_steps"] = _jsonable(self.session.steps)
        metrics_path = case_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(_jsonable(metrics), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "metrics": _jsonable(metrics),
            "case_dir": str(case_dir.resolve()),
            "metrics_json": str(metrics_path.resolve()),
            "assembled_html": viz_summary["output_html"],
            "assembled_html_url": _url_for_file(viz_summary["output_html"]),
            "am_heatmap_html": str(am_heatmap_path.resolve()),
            "am_heatmap_url": _url_for_file(am_heatmap_path),
            "semantic_heatmap_html": str(semantic_heatmap_path.resolve()),
            "semantic_heatmap_url": _url_for_file(semantic_heatmap_path),
            "semantic_progress_csv": semantic_progress_csv,
            "semantic_progress_csv_url": _url_for_file(semantic_progress_csv),
            "part_details_json": str(part_details_path.resolve()),
            "part_count": len(part_files),
            "parts_dir": str((case_dir / "parts").resolve()),
        }


INDEX_HTML = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Manual Split Eval</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root { color-scheme: light; }
    body { margin: 0; font-family: Arial, sans-serif; color: #1f2933; background: #f5f7fa; }
    header { height: 54px; display: flex; align-items: center; gap: 12px; padding: 0 18px; background: #ffffff; border-bottom: 1px solid #d9e2ec; }
    main { display: grid; grid-template-columns: minmax(360px, 430px) minmax(720px, 1fr); min-height: calc(100vh - 55px); }
    aside { padding: 16px; overflow: auto; border-right: 1px solid #d9e2ec; background: #ffffff; }
    #plot { min-height: calc(100vh - 55px); background: #ffffff; }
    label { display: block; font-size: 12px; color: #52606d; margin: 12px 0 5px; }
    select, input, button { font: inherit; }
    select, input[type="number"] { width: 100%; box-sizing: border-box; padding: 7px 8px; border: 1px solid #bcccdc; border-radius: 6px; background: #fff; }
    input[type="range"] { width: 100%; }
    .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
    .buttons { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 14px; }
    button { border: 1px solid #9fb3c8; border-radius: 6px; padding: 8px 10px; background: #ffffff; cursor: pointer; }
    button.primary { background: #1769aa; border-color: #1769aa; color: white; }
    button.warn { background: #b42318; border-color: #b42318; color: white; }
    .panel { border: 1px solid #d9e2ec; border-radius: 8px; padding: 12px; margin-top: 14px; background: #fbfcfe; }
    .metric { display: grid; grid-template-columns: 160px 1fr; gap: 8px; font-size: 13px; margin: 5px 0; }
    .muted { color: #627d98; font-size: 12px; }
    .preset { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; background: #102a43; color: #d9e2ec; border-radius: 8px; padding: 10px; max-height: 240px; overflow: auto; }
    a { color: #1769aa; }
  </style>
</head>
<body>
  <header>
    <strong>Manual Split Eval</strong>
    <span class="muted">Click a mesh part to choose the split target and plane point.</span>
  </header>
  <main>
    <aside>
      <label>Model</label>
      <select id="model"></select>
      <div class="buttons">
        <button id="reset">Reset</button>
        <button id="undo">Undo</button>
      </div>

      <label>Split backend</label>
      <select id="splitter">
        <option value="planar_multi" selected>planar slice_plane(cap=True), 3+ allowed</option>
        <option value="planar_binary">planar slice_plane(cap=True), two sides only</option>
        <option value="new_binary">new binary splitter, strict watertight</option>
        <option value="new_binary_unsafe">new binary debug, accept open caps</option>
      </select>

      <label>View scale</label>
      <select id="scaleMode">
        <option value="cube" selected>cube, balanced view</option>
        <option value="data">data, true axis ratio</option>
      </select>

      <div class="panel">
        <div class="metric"><span>Parts</span><strong id="nParts">-</strong></div>
        <div class="metric"><span>Steps</span><strong id="nSteps">-</strong></div>
        <div class="metric"><span>Target</span><strong id="targetId">-</strong></div>
        <div class="metric"><span>Largest</span><strong id="largestId">-</strong></div>
        <div class="metric"><span>Target diagonal</span><strong id="targetDiag">-</strong></div>
      </div>

      <label>Plane point in target-part AABB</label>
      <div class="row">
        <div><label>X</label><input id="ox" type="range" min="0" max="1" step="0.001" value="0.5"><input id="oxn" type="number" min="0" max="1" step="0.001" value="0.5"></div>
        <div><label>Y</label><input id="oy" type="range" min="0" max="1" step="0.001" value="0.5"><input id="oyn" type="number" min="0" max="1" step="0.001" value="0.5"></div>
        <div><label>Z</label><input id="oz" type="range" min="0" max="1" step="0.001" value="0.5"><input id="ozn" type="number" min="0" max="1" step="0.001" value="0.5"></div>
      </div>

      <label>Plane normal</label>
      <div class="row">
        <div><label>NX</label><input id="nx" type="range" min="-1" max="1" step="0.001" value="1"><input id="nxn" type="number" min="-1" max="1" step="0.001" value="1"></div>
        <div><label>NY</label><input id="ny" type="range" min="-1" max="1" step="0.001" value="0"><input id="nyn" type="number" min="-1" max="1" step="0.001" value="0"></div>
        <div><label>NZ</label><input id="nz" type="range" min="-1" max="1" step="0.001" value="0"><input id="nzn" type="number" min="-1" max="1" step="0.001" value="0"></div>
      </div>

      <label>Normal presets</label>
      <div class="preset">
        <button data-normal="1,0,0">X</button>
        <button data-normal="0,1,0">Y</button>
        <button data-normal="0,0,1">Z</button>
      </div>

      <label>Plane preview</label>
      <div class="panel">
        <label><input id="planeVisible" type="checkbox" checked> Show split plane</label>
        <label>Scale</label>
        <input id="planeScale" type="range" min="0.25" max="1.75" step="0.01" value="1.05">
      </div>

      <div class="buttons">
        <button id="split" class="primary">Split Largest</button>
        <button id="finish" class="warn">Finish & Score</button>
      </div>

      <div class="panel" id="scorePanel">
        <strong>Scores</strong>
        <div id="scores" class="muted">No final score yet.</div>
      </div>

      <label>Log</label>
      <pre id="log"></pre>
    </aside>
    <section id="plot"></section>
  </main>
  <script>
    const $ = (id) => document.getElementById(id);
    let currentState = null;
    let previewScheduled = false;
    let activeTargetIndex = -1;
    let lastClickSignature = '';
    let lastClickAt = 0;

    async function api(path, body) {
      const opts = body === undefined ? {} : {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
      };
      const response = await fetch(path, opts);
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || response.statusText);
      return payload;
    }

    function logLine(text) {
      const now = new Date().toLocaleTimeString();
      $('log').textContent = `[${now}] ${text}\n` + $('log').textContent;
    }

    function bindPair(rangeId, numberId) {
      const r = $(rangeId);
      const n = $(numberId);
      r.addEventListener('input', () => { n.value = r.value; schedulePlanePreview(); });
      n.addEventListener('input', () => { r.value = n.value; schedulePlanePreview(); });
    }

    ['ox','oy','oz','nx','ny','nz'].forEach((id) => bindPair(id, id + 'n'));

    function values() {
      const target = activeTarget();
      return {
        origin_rel: [Number($('ox').value), Number($('oy').value), Number($('oz').value)],
        normal: [Number($('nx').value), Number($('ny').value), Number($('nz').value)],
        splitter: $('splitter').value,
        target_part_id: target ? target.id : '',
      };
    }

    function setOrigin(rel) {
      ['ox','oy','oz'].forEach((id, i) => {
        const value = Math.max(0, Math.min(1, rel[i]));
        $(id).value = value.toFixed(3);
        $(id + 'n').value = value.toFixed(3);
      });
      schedulePlanePreview();
    }

    function setNormal(vec) {
      ['nx','ny','nz'].forEach((id, i) => {
        $(id).value = vec[i];
        $(id + 'n').value = vec[i];
      });
      schedulePlanePreview();
    }

    function updateStats(state) {
      $('nParts').textContent = state.n_parts;
      $('nSteps').textContent = state.n_steps;
      $('targetId').textContent = state.target_part_id || '-';
      $('largestId').textContent = state.largest_part_id || '-';
      $('targetDiag').textContent = state.target_bounds ? state.target_bounds.diagonal.toFixed(4) : '-';
    }

    function activeTarget() {
      if (!currentState || !currentState.parts || !currentState.parts.length) return null;
      if (activeTargetIndex >= 0 && activeTargetIndex < currentState.parts.length) {
        return currentState.parts[activeTargetIndex];
      }
      const idx = Number.isInteger(currentState.target_index) ? currentState.target_index : currentState.largest_index;
      if (idx >= 0 && idx < currentState.parts.length) {
        activeTargetIndex = idx;
        return currentState.parts[idx];
      }
      return null;
    }

    function setActiveTarget(index) {
      if (!currentState || index < 0 || index >= currentState.parts.length) return;
      activeTargetIndex = index;
      currentState.target_index = index;
      currentState.target_part_id = currentState.parts[index].id;
      currentState.target_bounds = currentState.parts[index];
      updateStats(currentState);
    }

    function normalize(vec, fallback = [1, 0, 0]) {
      const len = Math.hypot(vec[0], vec[1], vec[2]);
      if (!Number.isFinite(len) || len < 1e-9) return fallback.slice();
      return [vec[0] / len, vec[1] / len, vec[2] / len];
    }

    function cross(a, b) {
      return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
      ];
    }

    function add(a, b) {
      return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
    }

    function scale(a, s) {
      return [a[0] * s, a[1] * s, a[2] * s];
    }

    function planePreviewTraces() {
      const target = activeTarget();
      if (!currentState || !$('planeVisible').checked || !target) return [];
      const b = target;
      const originRel = values().origin_rel;
      const origin = [
        b.min[0] + originRel[0] * b.size[0],
        b.min[1] + originRel[1] * b.size[1],
        b.min[2] + originRel[2] * b.size[2],
      ];
      const normal = normalize(values().normal);
      const helper = Math.abs(normal[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
      const u = normalize(cross(normal, helper), [1, 0, 0]);
      const v = normalize(cross(normal, u), [0, 1, 0]);
      const span = Math.max(b.diagonal, 1e-6) * Number($('planeScale').value) * 0.55;
      const corners = [
        add(add(origin, scale(u, -span)), scale(v, -span)),
        add(add(origin, scale(u, span)), scale(v, -span)),
        add(add(origin, scale(u, span)), scale(v, span)),
        add(add(origin, scale(u, -span)), scale(v, span)),
      ];
      const outline = corners.concat([corners[0]]);
      const arrowEnd = add(origin, scale(normal, Math.max(b.diagonal, 1e-6) * 0.28));
      return [
        {
          type: 'mesh3d',
          x: corners.map(p => p[0]),
          y: corners.map(p => p[1]),
          z: corners.map(p => p[2]),
          i: [0, 0],
          j: [1, 2],
          k: [2, 3],
          color: '#00B8D9',
          opacity: 0.36,
          name: 'split plane preview',
          hoverinfo: 'skip',
          showscale: false,
        },
        {
          type: 'scatter3d',
          mode: 'lines',
          x: outline.map(p => p[0]),
          y: outline.map(p => p[1]),
          z: outline.map(p => p[2]),
          line: {color: '#006D75', width: 6},
          name: 'plane boundary',
          hoverinfo: 'skip',
          showlegend: false,
        },
        {
          type: 'scatter3d',
          mode: 'lines+markers',
          x: [origin[0], arrowEnd[0]],
          y: [origin[1], arrowEnd[1]],
          z: [origin[2], arrowEnd[2]],
          line: {color: '#D64545', width: 8},
          marker: {color: ['#D64545', '#D64545'], size: [5, 8]},
          name: 'plane normal',
          hoverinfo: 'skip',
          showlegend: false,
        },
      ];
    }

    async function updatePlanePreview() {
      if (!currentState) return;
      const layout = JSON.parse(JSON.stringify(currentState.figure.layout));
      layout.scene = layout.scene || {};
      layout.scene.aspectmode = $('scaleMode').value;
      await Plotly.react(
        'plot',
        currentState.figure.data.concat(planePreviewTraces()),
        layout,
        {responsive: true}
      );
    }

    function schedulePlanePreview() {
      if (!currentState || previewScheduled) return;
      previewScheduled = true;
      requestAnimationFrame(() => {
        previewScheduled = false;
        updatePlanePreview();
      });
    }

    function handlePlotClick(event) {
      if (!currentState || !event.points.length) return;
      const point = event.points[0];
      const meshTraceCount = currentState.figure && currentState.figure.data ? currentState.figure.data.length : 0;
      if (point.curveNumber >= meshTraceCount) {
        logLine('ignored preview click');
        return;
      }
      if (!currentState.parts || point.curveNumber < 0 || point.curveNumber >= currentState.parts.length) {
        return;
      }
      const clicked = currentState.parts[point.curveNumber];
      const clickSignature = `${point.curveNumber}:${Number(point.x).toFixed(6)}:${Number(point.y).toFixed(6)}:${Number(point.z).toFixed(6)}`;
      const now = performance.now();
      if (clickSignature === lastClickSignature && now - lastClickAt < 250) return;
      lastClickSignature = clickSignature;
      lastClickAt = now;
      setActiveTarget(point.curveNumber);
      const b = clicked;
      const rel = [
        (point.x - b.min[0]) / Math.max(b.size[0], 1e-12),
        (point.y - b.min[1]) / Math.max(b.size[1], 1e-12),
        (point.z - b.min[2]) / Math.max(b.size[2], 1e-12),
      ].map(v => Math.max(0, Math.min(1, v)));
      setOrigin(rel);
      logLine(`target ${clicked.id}; point ${rel.map(v => v.toFixed(3)).join(', ')}`);
    }

    function bindPlotClick() {
      const plot = $('plot');
      if (!plot.on) return;
      if (plot.removeAllListeners) plot.removeAllListeners('plotly_click');
      else if (plot.removeListener) plot.removeListener('plotly_click', handlePlotClick);
      plot.on('plotly_click', handlePlotClick);
    }

    async function render(state) {
      currentState = state;
      activeTargetIndex = Number.isInteger(state.target_index) ? state.target_index : state.largest_index;
      updateStats(state);
      await updatePlanePreview();
      bindPlotClick();
    }

    async function refresh() {
      const state = await api('/api/state');
      await render(state);
    }

    async function loadModels() {
      const payload = await api('/api/models');
      $('model').innerHTML = payload.models.map(
        m => `<option value="${m.model_id}">${m.model_id}</option>`
      ).join('');
      await refresh();
    }

    $('reset').addEventListener('click', async () => {
      const state = await api('/api/reset', {model_id: $('model').value});
      $('scores').textContent = 'No final score yet.';
      await render(state);
      logLine(`reset ${state.model_id}`);
    });

    $('undo').addEventListener('click', async () => {
      const state = await api('/api/undo', {});
      await render(state);
      logLine('undo');
    });

    $('split').addEventListener('click', async () => {
      try {
        const state = await api('/api/split', values());
        await render(state);
        const step = state.last_step;
        const accepted = step.report && step.report.accepted_for_manual_view ? ' (open-edge accepted)' : '';
        const reason = step.report && step.report.reason ? ` reason=${step.report.reason}` : '';
        logLine(`${step.splitter}: ${step.split_success ? 'success' : 'failed'}${accepted} parent=${step.parent_id} children=${step.n_output_parts} parts=${step.num_parts}${reason}`);
      } catch (err) {
        logLine(`split error: ${err.message}`);
      }
    });

    $('finish').addEventListener('click', async () => {
      $('scores').textContent = 'Scoring...';
      try {
        const result = await api('/api/finish', {});
        const m = result.metrics;
        const pickNumber = (value, fallback) => {
          const number = Number(value);
          return Number.isFinite(number) ? number : fallback;
        };
        const am10 = pickNumber(m.am.am_score_10, pickNumber(m.am.am_total, 0) / 6 * 10);
        const concavity10 = pickNumber(m.am.concavity_score_10, pickNumber(m.am.concavity_score, 0) / 2 * 10);
        const overhang10 = pickNumber(m.am.overhang_score_10, pickNumber(m.am.overhang_score, 0) / 2 * 10);
        const roughness10 = pickNumber(m.am.roughness_score_10, pickNumber(m.am.roughness_score, 0) / 2 * 10);
        const sem10 = pickNumber(m.semantic.semantic_score_10, pickNumber(m.semantic.semantic_total, 0) * 10);
        const partSem10 = pickNumber(m.semantic.part_semantic_score_10, pickNumber(m.semantic.part_semantic, 0) * 10);
        const labelSem10 = pickNumber(m.semantic.label_semantic_score_10, pickNumber(m.semantic.label_semantic, 0) * 10);
        $('scores').innerHTML = `
          <div class="metric"><span>AM / 10</span><strong>${am10.toFixed(4)}</strong></div>
          <div class="metric"><span>Concavity / 10</span><strong>${concavity10.toFixed(4)}</strong></div>
          <div class="metric"><span>Overhang / 10</span><strong>${overhang10.toFixed(4)}</strong></div>
          <div class="metric"><span>Roughness / 10</span><strong>${roughness10.toFixed(4)}</strong></div>
          <div class="metric"><span>SEM / 10</span><strong>${sem10.toFixed(4)}</strong></div>
          <div class="metric"><span>Part sem / 10</span><strong>${partSem10.toFixed(4)}</strong></div>
          <div class="metric"><span>Label sem / 10</span><strong>${labelSem10.toFixed(4)}</strong></div>
          <div class="metric"><span>Saved STLs</span><strong>${result.part_count}</strong></div>
          <p><a href="${result.assembled_html_url || result.assembled_html}" target="_blank">assembled HTML</a></p>
          <p><a href="${result.am_heatmap_url || result.am_heatmap_html}" target="_blank">AM red heatmap</a></p>
          <p><a href="${result.semantic_heatmap_url || result.semantic_heatmap_html}" target="_blank">semantic blue heatmap</a></p>
          <p><a href="${result.semantic_progress_csv_url || result.semantic_progress_csv}" target="_blank">semantic by split CSV</a></p>
          <p class="muted">${result.case_dir}</p>
          <p class="muted">STL parts: ${result.parts_dir}</p>
        `;
        logLine(`scored AM=${am10.toFixed(3)}/10 SEM=${sem10.toFixed(3)}/10`);
      } catch (err) {
        $('scores').textContent = `Score error: ${err.message}`;
        logLine(`score error: ${err.message}`);
      }
    });

    document.querySelectorAll('[data-normal]').forEach((button) => {
      button.addEventListener('click', () => setNormal(button.dataset.normal.split(',').map(Number)));
    });

    $('planeVisible').addEventListener('change', schedulePlanePreview);
    $('planeScale').addEventListener('input', schedulePlanePreview);
    $('scaleMode').addEventListener('change', schedulePlanePreview);

    loadModels().catch((err) => logLine(err.message));
  </script>
</body>
</html>
"""


def make_handler(app: ManualSplitApp):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: Any, content_type: str = "application/json") -> None:
            if isinstance(payload, (dict, list)):
                data = json.dumps(_jsonable(payload), ensure_ascii=False).encode("utf-8")
            elif isinstance(payload, str):
                data = payload.encode("utf-8")
            else:
                data = bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/":
                    self._send(200, INDEX_HTML, "text/html")
                elif path == "/api/models":
                    self._send(200, {"models": app.models})
                elif path == "/api/state":
                    self._send(200, app.state())
                elif path.startswith("/rl_pd/outputs/"):
                    file_path = (ROOT / path.lstrip("/")).resolve()
                    if not str(file_path).startswith(str(ROOT.resolve())) or not file_path.is_file():
                        self._send(404, {"error": "file not found"})
                        return
                    self._send(200, file_path.read_bytes(), "text/html")
                else:
                    self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(500, {"error": str(exc)})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                payload = self._json_body()
                if path == "/api/reset":
                    self._send(200, app.reset(str(payload.get("model_id", app.models[0]["model_id"]))))
                elif path == "/api/split":
                    self._send(200, app.split(payload))
                elif path == "/api/undo":
                    self._send(200, app.undo())
                elif path == "/api/finish":
                    self._send(200, app.finish())
                else:
                    self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(500, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.address_string()} - {fmt % args}")

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", default=str(DEFAULT_DATASET_JSON))
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--semantic-cache-dir", default=str(ROOT / "rl_pd" / "semantic_cache_airplane5_new"))
    parser.add_argument("--semantic-category", default="Airplane")
    parser.add_argument("--semantic-weight", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-faces-per-part", type=int, default=None)
    parser.add_argument("--min-child-faces", type=int, default=8)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    semantic_cache_dir = _resolve(args.semantic_cache_dir) if args.semantic_cache_dir else None
    models = _load_models(_resolve(args.dataset_json), args.num_models)
    app = ManualSplitApp(
        models=models,
        output_dir=output_dir,
        semantic_cache_dir=semantic_cache_dir,
        semantic_category=args.semantic_category,
        semantic_weight=args.semantic_weight,
        device=args.device,
        max_faces_per_part=args.max_faces_per_part,
        min_child_faces=args.min_child_faces,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"Manual split eval running at http://{args.host}:{args.port}")
    print(f"Output dir: {output_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
