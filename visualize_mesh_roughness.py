#!/usr/bin/env python
"""Visualize reward-style roughness or overhang per mesh face.

Roughness is computed with the same local term used in the reward code:

    E_SR(f) = |cos(theta_f)|, if 0 < theta_f < pi, else 0
    roughness_value = sum_f E_SR(f) * area(f)

For roughness visualization, each face is colored by E_SR(f):
    good/low roughness  -> blue
    middle              -> yellow/green
    bad/high roughness  -> red

For overhang visualization, faces that need support are red and the rest are
blue. The overhang term follows the existing reward code:

    E_OV(f) = |cos(theta_f)|, if theta_f <= tau_ov, else 0
    theta_f is measured from -build_direction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import trimesh


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MESH = (
    ROOT
    / "ShapeNetCore_single_component"
    / "02691156"
    / "10155655850468db78d106ce0a280f87"
    / "model_watertight.obj"
)


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_trimesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No Trimesh geometry found in scene: {path}")
        mesh = trimesh.util.concatenate(meshes)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh, got {type(mesh)!r}: {path}")
    if len(mesh.faces) == 0:
        raise ValueError(f"Mesh has no faces: {path}")
    return mesh


def normalize_vec3(values: list[float]) -> np.ndarray:
    vec = np.asarray(values, dtype=np.float64)
    if vec.shape != (3,):
        raise ValueError("build direction must be three numbers")
    norm = np.linalg.norm(vec)
    if norm <= 1e-12:
        raise ValueError("build direction must be non-zero")
    return vec / norm


def compute_face_roughness(
    mesh: trimesh.Trimesh,
    build_direction: np.ndarray,
) -> tuple[np.ndarray, dict]:
    normals = mesh.face_normals
    face_areas = mesh.area_faces

    dots = np.clip(normals @ build_direction, -1.0, 1.0)
    angles = np.arccos(dots)
    face_badness = np.where(
        (angles > 0.0) & (angles < np.pi),
        np.abs(np.cos(angles)),
        0.0,
    )

    total_area = float(np.sum(face_areas))
    roughness_value = float(np.sum(face_badness * face_areas))
    normalized_roughness = roughness_value / total_area if total_area > 0.0 else 0.0
    roughness_score = max(0.0, (1.0 - min(1.0, normalized_roughness)) * 2.0)

    stats = {
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "total_area": total_area,
        "roughness_value": roughness_value,
        "normalized_roughness": float(normalized_roughness),
        "roughness_score_0_to_2": float(roughness_score),
        "face_badness_min": float(np.min(face_badness)),
        "face_badness_mean": float(np.mean(face_badness)),
        "face_badness_max": float(np.max(face_badness)),
    }
    return face_badness, stats


def compute_face_overhang(
    mesh: trimesh.Trimesh,
    build_direction: np.ndarray,
    threshold_degrees: float,
) -> tuple[np.ndarray, dict]:
    normals = mesh.face_normals
    face_areas = mesh.area_faces
    base_normal = -build_direction

    dots = np.clip(normals @ base_normal, -1.0, 1.0)
    angles = np.arccos(dots)
    threshold = np.deg2rad(threshold_degrees)
    e_ov = np.where(
        (angles >= 0.0) & (angles <= threshold),
        np.abs(np.cos(angles)),
        0.0,
    )
    needs_support = (e_ov > 0.0).astype(np.float64)

    total_area = float(np.sum(face_areas))
    support_area = float(np.sum(face_areas[needs_support > 0.0]))
    overhang_value = float(np.sum(e_ov * face_areas))
    overhang_area_ratio = support_area / total_area if total_area > 0.0 else 0.0
    normalized_overhang = overhang_value / total_area if total_area > 0.0 else 0.0
    overhang_score = max(0.0, (1.0 - min(1.0, normalized_overhang)) * 2.0)

    stats = {
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "total_area": total_area,
        "overhang_value": overhang_value,
        "support_area": support_area,
        "support_area_ratio": float(overhang_area_ratio),
        "normalized_overhang": float(normalized_overhang),
        "overhang_score_0_to_2": float(overhang_score),
        "support_faces": int(np.count_nonzero(needs_support)),
        "threshold_degrees": float(threshold_degrees),
    }
    return needs_support, stats


def hidden_axis() -> dict:
    return dict(
        visible=False,
        showgrid=False,
        showbackground=False,
        showticklabels=False,
        zeroline=False,
        title="",
    )


def clean_scene(camera: dict | None = None) -> dict:
    return dict(
        aspectmode="data",
        camera=camera or dict(eye=dict(x=1.7, y=1.5, z=1.1)),
        xaxis=hidden_axis(),
        yaxis=hidden_axis(),
        zaxis=hidden_axis(),
    )


def write_metric_html(
    mesh: trimesh.Trimesh,
    face_values: np.ndarray,
    stats: dict,
    output_path: Path,
    title: str,
    metric: str,
) -> None:
    if metric == "roughness":
        colorscale = [
            [0.0, "#1f5eff"],   # good: blue
            [0.35, "#00b37a"],  # middle-low: green
            [0.65, "#f2c94c"],  # middle-high: yellow
            [1.0, "#d7191c"],   # bad: red
        ]
        colorbar = dict(
            title="Roughness<br>E_SR(f)",
            tickvals=[0.0, 0.35, 0.65, 1.0],
            ticktext=["Good", "Mid-low", "Mid-high", "Bad"],
        )
        subtitle = (
            f"normalized={stats['normalized_roughness']:.4f}, "
            f"score={stats['roughness_score_0_to_2']:.4f}, "
            f"faces={stats['faces']}"
        )
        hover = "roughness=%{intensity:.4f}<extra></extra>"
    elif metric == "overhang":
        colorscale = [
            [0.0, "#1f5eff"],
            [0.499, "#1f5eff"],
            [0.5, "#d7191c"],
            [1.0, "#d7191c"],
        ]
        colorbar = dict(
            title="Overhang<br>Support",
            tickvals=[0.0, 1.0],
            ticktext=["No support", "Support needed"],
        )
        subtitle = (
            f"support_area={stats['support_area_ratio']:.2%}, "
            f"score={stats['overhang_score_0_to_2']:.4f}, "
            f"faces={stats['faces']}"
        )
        hover = "support_needed=%{intensity}<extra></extra>"
    else:
        raise ValueError(f"Unknown metric: {metric}")

    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=mesh.vertices[:, 0],
                y=mesh.vertices[:, 1],
                z=mesh.vertices[:, 2],
                i=mesh.faces[:, 0],
                j=mesh.faces[:, 1],
                k=mesh.faces[:, 2],
                intensity=face_values,
                intensitymode="cell",
                cmin=0.0,
                cmax=1.0,
                colorscale=colorscale,
                showscale=True,
                colorbar=colorbar,
                lighting=dict(ambient=0.55, diffuse=0.8, specular=0.15, roughness=0.8),
                hovertemplate=hover,
            )
        ]
    )

    fig.update_layout(
        title=f"{title}<br>{subtitle}",
        height=850,
        scene=clean_scene(),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=0, r=0, t=80, b=0),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize per-face roughness or overhang on one mesh.")
    parser.add_argument(
        "--mesh",
        default=str(DEFAULT_MESH),
        help="Input mesh path. Relative paths are resolved from the repository root.",
    )
    parser.add_argument(
        "--output",
        default="rl_pd/outputs/airplane_roughness_face_heatmap.html",
        help="Output HTML path.",
    )
    parser.add_argument(
        "--metric",
        choices=["roughness", "overhang"],
        default="roughness",
        help="Metric to visualize. Default: roughness.",
    )
    parser.add_argument(
        "--overhang-threshold-deg",
        type=float,
        default=45.0,
        help="Overhang threshold in degrees. Default: 45.",
    )
    parser.add_argument(
        "--build-direction",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 1.0],
        metavar=("X", "Y", "Z"),
        help="Build direction for face-angle roughness. Default: 0 0 1.",
    )
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    mesh_path = resolve_repo_path(args.mesh)
    output_path = resolve_repo_path(args.output)
    build_direction = normalize_vec3(args.build_direction)

    mesh = load_trimesh(mesh_path)
    if args.metric == "roughness":
        face_values, stats = compute_face_roughness(mesh, build_direction)
        title = args.title or "Airplane Roughness Face Heatmap"
    else:
        face_values, stats = compute_face_overhang(mesh, build_direction, args.overhang_threshold_deg)
        title = args.title or "Airplane Overhang Support Heatmap"

    write_metric_html(mesh, face_values, stats, output_path, title, args.metric)

    print(f"Saved: {output_path}")
    print(f"Metric: {args.metric}")
    print(f"Mesh: {mesh_path}")
    print(f"Build direction: {build_direction.tolist()}")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
