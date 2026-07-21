#!/usr/bin/env python3
"""Visualize one manual split sequence as original/step/final HTML files."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import plotly.graph_objects as go
import trimesh

from rl_pd.tools.interactive_split_eval import _split_new_binary, _split_planar


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ID = "103c9e43cdf6501c62b600da24e0965"
DEFAULT_MANUAL_ROOT = ROOT / "rl_pd" / "outputs" / "manual_interactive_split_eval"
DEFAULT_OUTPUT_ROOT = ROOT / "rl_pd" / "outputs" / "manual_split_sequence_views"

PALETTE = [
    "#FF5733",
    "#33FF57",
    "#3357FF",
    "#FF33F5",
    "#33FFF5",
    "#F5FF33",
    "#FF8C33",
    "#8C33FF",
    "#33FF8C",
    "#FF3333",
    "#33FFFF",
    "#FFFF33",
    "#FF33A5",
    "#A533FF",
    "#33FFA5",
    "#FFA533",
]


def _host_path(path: str | Path) -> Path:
    raw = str(path)
    if os.name == "nt":
        normalized = raw.replace("\\", "/")
        if (
            normalized.startswith("/mnt/")
            and len(normalized) > 6
            and normalized[5].isalpha()
            and normalized[6] == "/"
        ):
            return Path(f"{normalized[5].upper()}:{normalized[6:]}")
    return Path(path)


def _resolve(path: str | Path) -> Path:
    path = _host_path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _load_mesh(path: str | Path) -> trimesh.Trimesh:
    path = _host_path(path)
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(mesh)!r}")
    return mesh.copy()


def _latest_metrics(model_id: str, manual_root: Path) -> Path:
    candidates = []
    for case_dir in manual_root.glob(f"{model_id}_*"):
        metrics = case_dir / "manual" / "metrics.json"
        if metrics.is_file():
            candidates.append(metrics)
    if not candidates:
        raise FileNotFoundError(f"No manual metrics found for model {model_id} under {manual_root}")
    return sorted(candidates)[-1]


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


def _limit_faces(mesh: trimesh.Trimesh, max_faces: int | None) -> trimesh.Trimesh:
    if not max_faces or len(mesh.faces) <= max_faces:
        return mesh
    face_idx = np.linspace(0, len(mesh.faces) - 1, max_faces, dtype=np.int64)
    return mesh.submesh([face_idx], append=True, repair=False)


def _mesh_trace(
    mesh: trimesh.Trimesh,
    *,
    name: str,
    color: str,
    opacity: float = 1.0,
    max_faces: int | None = None,
) -> go.Mesh3d:
    mesh = _limit_faces(mesh, max_faces)
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    return go.Mesh3d(
        x=v[:, 0],
        y=v[:, 1],
        z=v[:, 2],
        i=f[:, 0],
        j=f[:, 1],
        k=f[:, 2],
        name=name,
        color=color,
        opacity=opacity,
        flatshading=False,
    )


def _translated(mesh: trimesh.Trimesh, offset: Sequence[float]) -> trimesh.Trimesh:
    moved = mesh.copy()
    moved.apply_translation(np.asarray(offset, dtype=np.float64))
    return moved


def _bounds(meshes: Sequence[trimesh.Trimesh]) -> tuple[np.ndarray, np.ndarray]:
    bounds = [mesh.bounds for mesh in meshes if len(mesh.vertices) > 0]
    if not bounds:
        return np.zeros(3), np.ones(3)
    arr = np.asarray(bounds, dtype=np.float64)
    return arr[:, 0, :].min(axis=0), arr[:, 1, :].max(axis=0)


def _scene_for(meshes: Sequence[trimesh.Trimesh]) -> dict[str, Any]:
    lo, hi = _bounds(meshes)
    center = (lo + hi) * 0.5
    half = max(float(np.max(hi - lo)) * 0.58, 1e-6)
    axis = lambda idx: dict(
        range=[float(center[idx] - half), float(center[idx] + half)],
        visible=False,
        showgrid=False,
        zeroline=False,
        showline=False,
        showticklabels=False,
        ticks="",
        backgroundcolor="rgba(0,0,0,0)",
    )
    return dict(
        xaxis=axis(0),
        yaxis=axis(1),
        zaxis=axis(2),
        aspectmode="cube",
        camera=dict(eye=dict(x=1.55, y=1.45, z=1.18)),
        bgcolor="rgba(0,0,0,0)",
    )


def _basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        n = np.array([1.0, 0.0, 0.0])
    else:
        n = n / norm
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, helper)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(n, u)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    return n, u, v


def _plane_traces(origin: np.ndarray, normal: np.ndarray, span: float) -> list[Any]:
    _, u, v = _basis(normal)
    corners = np.asarray(
        [
            origin - span * u - span * v,
            origin + span * u - span * v,
            origin + span * u + span * v,
            origin - span * u + span * v,
        ],
        dtype=np.float64,
    )
    plane = go.Mesh3d(
        x=corners[:, 0],
        y=corners[:, 1],
        z=corners[:, 2],
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="rgb(92, 202, 255)",
        opacity=0.34,
        name="split plane",
        hoverinfo="skip",
    )
    closed = np.vstack([corners, corners[0]])
    boundary = go.Scatter3d(
        x=closed[:, 0],
        y=closed[:, 1],
        z=closed[:, 2],
        mode="lines",
        line=dict(color="rgb(20, 140, 180)", width=5),
        name="plane boundary",
        hoverinfo="skip",
    )
    origin_dot = go.Scatter3d(
        x=[origin[0]],
        y=[origin[1]],
        z=[origin[2]],
        mode="markers",
        marker=dict(size=7, color="red", opacity=1.0),
        name="plane origin",
        hovertemplate="plane origin<extra></extra>",
    )
    return [plane, boundary, origin_dot]


def _write_html(fig: go.Figure, path: Path) -> None:
    fig.update_layout(
        margin=dict(l=0, r=0, t=48, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(itemsizing="constant", font=dict(size=10)),
        height=860,
        width=1300,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn", full_html=True)


def _assembly_figure(parts: Sequence[trimesh.Trimesh], part_ids: Sequence[str], title: str, max_faces: int | None) -> go.Figure:
    fig = go.Figure()
    meshes = []
    for idx, part in enumerate(parts):
        meshes.append(part)
        fig.add_trace(
            _mesh_trace(
                part,
                name=part_ids[idx] if idx < len(part_ids) else f"Part_{idx}",
                color=PALETTE[idx % len(PALETTE)],
                opacity=1.0,
                max_faces=max_faces,
            )
        )
    fig.update_layout(title=title, scene=_scene_for(meshes), showlegend=True)
    return fig


def _original_figure(mesh: trimesh.Trimesh, title: str, max_faces: int | None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(_mesh_trace(mesh, name="original", color="rgb(170, 178, 188)", opacity=1.0, max_faces=max_faces))
    fig.update_layout(title=title, scene=_scene_for([mesh]), showlegend=True)
    return fig


def _step_figure(
    *,
    step: dict[str, Any],
    before_parts: Sequence[trimesh.Trimesh],
    before_ids: Sequence[str],
    after_parts: Sequence[trimesh.Trimesh],
    after_ids: Sequence[str],
    parent_mesh: trimesh.Trimesh,
    child_parts: Sequence[trimesh.Trimesh],
    child_ids: Sequence[str],
    max_faces: int | None,
) -> go.Figure:
    fig = go.Figure()
    display_meshes: list[trimesh.Trimesh] = []

    for idx, part in enumerate(after_parts):
        display_meshes.append(part)
        fig.add_trace(
            _mesh_trace(
                part,
                name=f"assembly/{after_ids[idx] if idx < len(after_ids) else idx}",
                color=PALETTE[idx % len(PALETTE)],
                opacity=1.0,
                max_faces=max_faces,
            )
        )

    lo, hi = _bounds(list(before_parts) + [parent_mesh] + list(child_parts))
    extent = hi - lo
    diag = max(float(np.linalg.norm(extent)), 1e-6)
    x_offset = np.array([max(float(extent[0]), diag * 0.45) + diag * 0.65, 0.0, 0.0])
    parent_offset = x_offset
    child_offset = x_offset * 2.0

    parent_display = _translated(parent_mesh, parent_offset)
    display_meshes.append(parent_display)
    fig.add_trace(
        _mesh_trace(
            parent_display,
            name=f"target before/{step.get('parent_id', '')}",
            color="rgb(150, 150, 150)",
            opacity=0.22,
            max_faces=max_faces,
        )
    )

    normal = np.asarray(step["normal"], dtype=np.float64)
    n, _, _ = _basis(normal)
    spread = diag * 0.10
    count = max(1, len(child_parts))
    for idx, child in enumerate(child_parts):
        centered_idx = idx - (count - 1) * 0.5
        moved = _translated(child, child_offset + n * spread * centered_idx)
        display_meshes.append(moved)
        fig.add_trace(
            _mesh_trace(
                moved,
                name=f"cut result/{child_ids[idx] if idx < len(child_ids) else idx}",
                color=PALETTE[(idx + 7) % len(PALETTE)],
                opacity=1.0,
                max_faces=max_faces,
            )
        )

    origin = np.asarray(step["origin"], dtype=np.float64)
    plane_origin = origin + child_offset
    plane_span = max(float(np.max(parent_mesh.extents)) * 0.55, diag * 0.12)
    for trace in _plane_traces(plane_origin, normal, plane_span):
        fig.add_trace(trace)

    title = (
        f"Step {step.get('step')}: assembly after split, target part, and offset cut result "
        f"({step.get('parent_id')} -> {len(child_parts)} parts)"
    )
    fig.update_layout(title=title, scene=_scene_for(display_meshes), showlegend=True)
    return fig


def _step_assembly_plane_figure(
    *,
    step: dict[str, Any],
    before_parts: Sequence[trimesh.Trimesh],
    before_ids: Sequence[str],
    parent_mesh: trimesh.Trimesh,
    max_faces: int | None,
) -> go.Figure:
    fig = go.Figure()
    display_meshes: list[trimesh.Trimesh] = []
    parent_id = str(step.get("parent_id", ""))

    for idx, part in enumerate(before_parts):
        display_meshes.append(part)
        part_id = before_ids[idx] if idx < len(before_ids) else f"Part_{idx}"
        fig.add_trace(
            _mesh_trace(
                part,
                name=f"assembly/{part_id}",
                color=PALETTE[idx % len(PALETTE)],
                opacity=1.0,
                max_faces=max_faces,
            )
        )

    lo, hi = _bounds(list(before_parts) + [parent_mesh])
    diag = max(float(np.linalg.norm(hi - lo)), 1e-6)
    origin = np.asarray(step["origin"], dtype=np.float64)
    normal = np.asarray(step["normal"], dtype=np.float64)
    plane_span = max(float(np.max(parent_mesh.extents)) * 0.75, diag * 0.14)
    for trace in _plane_traces(origin, normal, plane_span):
        fig.add_trace(trace)

    title = f"Step {step.get('step')}: assembly before split with plane ({parent_id})"
    fig.update_layout(title=title, scene=_scene_for(display_meshes), showlegend=True)
    return fig


def _step_assembly_figure(
    *,
    step: dict[str, Any],
    parts: Sequence[trimesh.Trimesh],
    part_ids: Sequence[str],
    max_faces: int | None,
    split_success: bool = True,
) -> go.Figure:
    status = "after split" if split_success else "split failed"
    title = f"Step {step.get('step')}: assembly {status} ({step.get('parent_id')})"
    return _assembly_figure(parts, part_ids, title, max_faces)


def _grid_figure(parts: Sequence[trimesh.Trimesh], part_ids: Sequence[str], max_faces: int | None) -> go.Figure:
    fig = go.Figure()
    n_parts = len(parts)
    cols = int(math.ceil(math.sqrt(max(1, n_parts))))
    lo, hi = _bounds(parts)
    cell = max(float(np.max(hi - lo)), max((float(np.max(part.extents)) for part in parts), default=1.0), 1e-6) * 1.25
    display_meshes = []
    for idx, part in enumerate(parts):
        row = idx // cols
        col = idx % cols
        center = part.bounds.mean(axis=0)
        target = np.array([col * cell, -row * cell, 0.0], dtype=np.float64)
        moved = _translated(part, target - center)
        display_meshes.append(moved)
        part_id = part_ids[idx] if idx < len(part_ids) else f"Part_{idx}"
        fig.add_trace(
            _mesh_trace(
                moved,
                name=part_id,
                color=PALETTE[idx % len(PALETTE)],
                opacity=1.0,
                max_faces=max_faces,
            )
        )
        label_pos = moved.bounds[1] + np.array([0.0, 0.0, cell * 0.08])
        fig.add_trace(
            go.Scatter3d(
                x=[label_pos[0]],
                y=[label_pos[1]],
                z=[label_pos[2]],
                mode="text",
                text=[part_id],
                textfont=dict(size=12, color="#1f2933"),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.update_layout(title="Final parts grid", scene=_scene_for(display_meshes), showlegend=True)
    return fig


def _split(step: dict[str, Any], parent: trimesh.Trimesh) -> tuple[list[trimesh.Trimesh], dict[str, Any]]:
    origin = np.asarray(step["origin"], dtype=np.float64)
    normal = np.asarray(step["normal"], dtype=np.float64)
    splitter = str(step.get("splitter", "new_binary"))
    if splitter in {"new_binary", "new_binary_unsafe"}:
        return _split_new_binary(
            parent,
            origin,
            normal,
            min_faces=8,
            allow_open_edges=(
                splitter == "new_binary_unsafe"
                or bool((step.get("report") or {}).get("accepted_for_manual_view"))
            ),
            splitter_name=splitter,
        )
    if splitter in {"planar_multi", "planar_binary"}:
        return _split_planar(parent, origin, normal, mode=splitter, min_faces=8)
    raise ValueError(f"Unsupported splitter: {splitter}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--manual-root", default=str(DEFAULT_MANUAL_ROOT))
    parser.add_argument("--metrics-json", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-faces-per-mesh", type=int, default=None)
    parser.add_argument("--max-splits", type=int, default=None)
    parser.add_argument(
        "--override-splitter",
        choices=("new_binary", "new_binary_unsafe", "planar_multi", "planar_binary"),
        default=None,
        help="Replay recorded origins/normals with a different splitter.",
    )
    parser.add_argument("--export-final-parts", action="store_true")
    parser.add_argument(
        "--step-layout",
        choices=("offset", "assembly-plane", "assembly"),
        default="offset",
        help="Use offset cut-result views or assembly-only plane overlays for each split step.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics_path = _resolve(args.metrics_json) if args.metrics_json else _latest_metrics(args.model_id, _resolve(args.manual_root))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model_id = str(metrics["model_id"])
    session_id = metrics_path.parents[1].name.replace(f"{model_id}_", "")
    output_dir = _resolve(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_ROOT / f"{model_id}_{session_id}"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original = _load_mesh(metrics["mesh_path"])
    parts = [original.copy()]
    part_ids = ["Part_0"]

    html_files = []
    original_html = output_dir / "00_original.html"
    _write_html(_original_figure(original, f"{model_id} original", args.max_faces_per_mesh), original_html)
    html_files.append(original_html)

    replay_summary = []
    attempted_steps = 0
    for raw_step in metrics.get("manual_steps", []):
        if args.max_splits is not None and attempted_steps >= args.max_splits:
            break
        step = dict(raw_step)
        if args.override_splitter:
            step["splitter"] = args.override_splitter
        if not step.get("split_success"):
            continue
        attempted_steps += 1
        parent_id = str(step["parent_id"])
        if parent_id not in part_ids:
            print(f"[WARN] Missing parent {parent_id}; skipping step {step.get('step')}")
            continue
        parent_idx = part_ids.index(parent_id)
        parent_mesh = parts[parent_idx].copy()
        child_parts, report = _split(step, parent_mesh)
        step_html = output_dir / f"step_{int(step['step']):02d}_{parent_id}_cut.html"
        if not bool(report.get("split_success")) or len(child_parts) < 2:
            warn_report = {
                "split_success": report.get("split_success"),
                "reason": report.get("reason"),
                "n_valid_parts": report.get("n_valid_parts"),
                "valid_part_component_counts": report.get("valid_part_component_counts"),
                "n_components": report.get("n_components"),
                "n_loops_found": report.get("n_loops_found"),
            }
            print(f"[WARN] Replayed split failed at step {step.get('step')}: {warn_report}")
            if args.step_layout == "assembly":
                failed_fig = _step_assembly_figure(
                    step=step,
                    parts=parts,
                    part_ids=part_ids,
                    max_faces=args.max_faces_per_mesh,
                    split_success=False,
                )
            else:
                failed_fig = _step_assembly_plane_figure(
                    step=step,
                    before_parts=parts,
                    before_ids=part_ids,
                    parent_mesh=parent_mesh,
                    max_faces=args.max_faces_per_mesh,
                )
            _write_html(
                failed_fig,
                step_html,
            )
            html_files.append(step_html)
            replay_summary.append(
                {
                    "step": int(step["step"]),
                    "splitter": step.get("splitter"),
                    "parent_id": parent_id,
                    "child_ids": [],
                    "num_parts": len(parts),
                    "report": _jsonable(
                        {
                            "split_success": report.get("split_success"),
                            "reason": report.get("reason"),
                            "n_valid_parts": report.get("n_valid_parts"),
                            "valid_part_component_counts": report.get("valid_part_component_counts"),
                            "n_components": report.get("n_components"),
                            "n_loops_found": report.get("n_loops_found"),
                        }
                    ),
                    "html": str(step_html.resolve()),
                }
            )
            break

        child_ids = [f"{parent_id}_{idx}" for idx in range(len(child_parts))]
        before_parts = [part.copy() for part in parts]
        before_ids = list(part_ids)
        parts = parts[:parent_idx] + parts[parent_idx + 1 :] + [part.copy() for part in child_parts]
        part_ids = part_ids[:parent_idx] + part_ids[parent_idx + 1 :] + child_ids

        if args.step_layout == "assembly-plane":
            step_fig = _step_assembly_plane_figure(
                step=step,
                before_parts=before_parts,
                before_ids=before_ids,
                parent_mesh=parent_mesh,
                max_faces=args.max_faces_per_mesh,
            )
        elif args.step_layout == "assembly":
            step_fig = _step_assembly_figure(
                step=step,
                parts=parts,
                part_ids=part_ids,
                max_faces=args.max_faces_per_mesh,
            )
        else:
            step_fig = _step_figure(
                step=step,
                before_parts=before_parts,
                before_ids=before_ids,
                after_parts=parts,
                after_ids=part_ids,
                parent_mesh=parent_mesh,
                child_parts=child_parts,
                child_ids=child_ids,
                max_faces=args.max_faces_per_mesh,
            )
        _write_html(
            step_fig,
            step_html,
        )
        html_files.append(step_html)
        replay_summary.append(
            {
                "step": int(step["step"]),
                "splitter": step.get("splitter"),
                "parent_id": parent_id,
                "child_ids": child_ids,
                "num_parts": len(parts),
                "report": _jsonable(
                    {
                        "split_success": report.get("split_success"),
                        "reason": report.get("reason"),
                        "n_valid_parts": report.get("n_valid_parts"),
                        "valid_part_component_counts": report.get("valid_part_component_counts"),
                        "n_components": report.get("n_components"),
                        "n_loops_found": report.get("n_loops_found"),
                    }
                ),
                "html": str(step_html.resolve()),
            }
        )

    final_grid = output_dir / "final_parts_grid.html"
    final_assembly = output_dir / "final_assembly.html"
    _write_html(_grid_figure(parts, part_ids, args.max_faces_per_mesh), final_grid)
    _write_html(_assembly_figure(parts, part_ids, "Final assembly", args.max_faces_per_mesh), final_assembly)
    html_files.extend([final_grid, final_assembly])

    part_files: list[str] = []
    if args.export_final_parts:
        parts_dir = output_dir / "parts_stl"
        parts_dir.mkdir(parents=True, exist_ok=True)
        for idx, part in enumerate(parts):
            part_id = part_ids[idx] if idx < len(part_ids) else f"Part_{idx}"
            part_path = parts_dir / f"{idx:02d}_{part_id}.stl"
            part.export(str(part_path))
            part_files.append(str(part_path.resolve()))

    links = "\n".join(
        f'<li><a href="{path.name}">{path.stem}</a></li>'
        for path in html_files
    )
    index_html = output_dir / "index.html"
    index_html.write_text(
        f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{model_id} manual split sequence</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2933; }}
    li {{ margin: 7px 0; }}
  </style>
</head>
<body>
  <h1>{model_id}</h1>
  <p>Manual session: {session_id}</p>
  <ul>{links}</ul>
</body>
</html>
""",
        encoding="utf-8",
    )

    summary = {
        "model_id": model_id,
        "session_id": session_id,
        "metrics_json": str(metrics_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "index_html": str(index_html.resolve()),
        "final_part_ids": part_ids,
        "final_part_files": part_files,
        "steps": replay_summary,
    }
    (output_dir / "sequence_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
