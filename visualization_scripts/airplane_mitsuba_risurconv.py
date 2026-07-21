#!/usr/bin/env python3
"""Render original-vertex airplane point clouds and RISurConv labels.

This script intentionally uses mesh vertices, not surface resampling:
mesh vertices -> random point removal -> normalization -> RISurConv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import trimesh


REPO_ROOT = Path(__file__).resolve().parents[2]
RISURCONV_DIR = REPO_ROOT / "pointmae" / "pointmae" / "RISurConv"
RISURCONV_MODELS = RISURCONV_DIR / "models"
DEFAULT_MESH = (
    REPO_ROOT
    / "ShapeNetCore_single_component"
    / "02691156"
    / "10155655850468db78d106ce0a280f87"
    / "model_watertight.obj"
)
DEFAULT_CKPT = (
    RISURCONV_DIR
    / "log"
    / "partseg"
    / "pretrained"
    / "checkpoints"
    / "best_model.pth"
)

SEG_CLASSES: Dict[str, Iterable[int]] = {
    "Airplane": [0, 1, 2, 3],
    "Chair": [12, 13, 14, 15],
    "Car": [8, 9, 10, 11],
    "Lamp": [24, 25, 26, 27],
    "Table": [47, 48, 49],
}

CAT_TO_LABEL = {
    "Airplane": 0,
    "Bag": 1,
    "Cap": 2,
    "Car": 3,
    "Chair": 4,
    "Earphone": 5,
    "Guitar": 6,
    "Knife": 7,
    "Lamp": 8,
    "Laptop": 9,
    "Motorbike": 10,
    "Mug": 11,
    "Pistol": 12,
    "Rocket": 13,
    "Skateboard": 14,
    "Table": 15,
}

LABEL_COLORS = {
    0: (0.46, 0.52, 0.60),  # Airplane body
    1: (0.95, 0.48, 0.18),  # wing
    2: (0.16, 0.56, 0.95),  # tail
    3: (0.86, 0.20, 0.28),  # engine
    8: (0.16, 0.16, 0.16),
    9: (0.62, 0.62, 0.62),
    10: (0.90, 0.24, 0.24),
    11: (0.20, 0.32, 0.90),
    12: (0.78, 0.32, 0.32),
    13: (0.26, 0.70, 0.32),
    14: (0.24, 0.35, 0.86),
    15: (0.88, 0.76, 0.22),
    24: (0.78, 0.30, 0.72),
    25: (0.22, 0.66, 0.74),
    26: (0.93, 0.60, 0.18),
    27: (0.40, 0.42, 0.84),
    47: (0.64, 0.46, 0.27),
    48: (0.36, 0.25, 0.18),
    49: (0.82, 0.65, 0.40),
}

NEUTRAL_COLOR = (0.23, 0.48, 0.84)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Original-vertex point cloud -> RISurConv -> Mitsuba render"
    )
    parser.add_argument(
        "--mesh",
        default=str(DEFAULT_MESH),
        help="Cleaned mesh path. Relative paths are resolved from the repository root.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CKPT),
        help="RISurConv part segmentation checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "rl_pd" / "outputs" / "mitsuba_airplane_semantic"),
        help="Output directory.",
    )
    parser.add_argument(
        "--category",
        default="Airplane",
        choices=sorted(SEG_CLASSES),
        help="ShapeNet part category.",
    )
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--radius", type=float, default=0.012)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--fov", type=float, default=35.0)
    parser.add_argument("--camera-distance", type=float, default=1.0)
    parser.add_argument(
        "--render-frame",
        choices=["z-up", "raw"],
        default="z-up",
        help="Display frame for Mitsuba/HTML renders. z-up rotates ShapeNet-style Y-up points to Z-up.",
    )
    parser.add_argument(
        "--skip-mitsuba",
        action="store_true",
        help="Generate point/label files but skip Mitsuba rendering.",
    )
    parser.add_argument(
        "--plotlyjs",
        choices=["embed", "cdn"],
        default="cdn",
        help="How to include Plotly in the HTML point-cloud visualization.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def as_mesh(loaded) -> trimesh.Trimesh:
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("No mesh geometry found in scene.")
        return trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(loaded)!r}")
    return loaded


def load_mesh_vertices(mesh_path: Path) -> Tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    mesh = as_mesh(trimesh.load(mesh_path, force="mesh", process=False))
    if len(mesh.vertices) == 0:
        raise ValueError(f"Mesh has no vertices: {mesh_path}")

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    if normals.shape != vertices.shape or not np.isfinite(normals).all():
        normals = np.zeros_like(vertices, dtype=np.float32)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-8)
    return mesh, vertices, normals


def select_vertices(
    vertices: np.ndarray,
    normals: np.ndarray,
    num_points: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    rng = np.random.default_rng(seed)
    replace = len(vertices) < num_points
    indices = rng.choice(len(vertices), size=num_points, replace=replace)
    return vertices[indices], normals[indices], indices.astype(np.int64), replace


def normalize_points(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    center = points.mean(axis=0)
    centered = points - center
    scale = float(np.linalg.norm(centered, axis=1).max())
    if scale <= 0:
        scale = 1.0
    return (centered / scale).astype(np.float32), center.astype(np.float32), scale


def points_for_render(points: np.ndarray, render_frame: str) -> np.ndarray:
    if render_frame == "raw":
        return np.asarray(points, dtype=np.float32)
    if render_frame == "z-up":
        pts = np.asarray(points, dtype=np.float32)
        # These ShapeNet airplane meshes are Y-up. Rotate visualization into a
        # Z-up frame while leaving RISurConv inference coordinates unchanged.
        # The final 180-degree yaw makes the airplane face the expected side.
        return np.column_stack((-pts[:, 0], pts[:, 2], pts[:, 1])).astype(np.float32)
    raise ValueError(f"Unsupported render frame: {render_frame}")


def color_array(color: Tuple[float, float, float], n: int) -> np.ndarray:
    return np.tile(np.asarray(color, dtype=np.float32), (n, 1))


def colors_for_labels(labels: np.ndarray) -> np.ndarray:
    colors = np.zeros((len(labels), 3), dtype=np.float32)
    fallback = np.asarray((0.50, 0.50, 0.50), dtype=np.float32)
    for label in np.unique(labels):
        colors[labels == label] = np.asarray(LABEL_COLORS.get(int(label), fallback))
    return colors


def write_ascii_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if colors is None:
        colors_u8 = np.full((len(points), 3), 180, dtype=np.uint8)
    else:
        colors_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)

    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for point, color in zip(points, colors_u8):
            f.write(
                f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def load_risurconv_model(checkpoint_path: Path, device: str):
    prepare_cuda_jit_env(device)
    if str(RISURCONV_MODELS) not in sys.path:
        sys.path.insert(0, str(RISURCONV_MODELS))
    if str(RISURCONV_DIR) not in sys.path:
        sys.path.insert(0, str(RISURCONV_DIR))

    from risurconv_part_seg import get_model

    model = get_model(50, normal_channel=True).to(device)
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def prepare_cuda_jit_env(device: str) -> None:
    """Keep RISurConv CUDA extensions on the local GPU architecture."""
    os.environ.setdefault("MAX_JOBS", "8")
    if not device.startswith("cuda"):
        return

    if torch.cuda.is_available():
        if ":" in device:
            torch.cuda.set_device(int(device.split(":", 1)[1]))
        caps = sorted(
            {
                torch.cuda.get_device_capability(index)
                for index in range(torch.cuda.device_count())
            }
        )
        arch_list = ";".join(f"{major}.{minor}" for major, minor in caps)
        if arch_list:
            os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
            return

    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"


def run_risurconv(
    points_normalized: np.ndarray,
    normals: np.ndarray,
    category: str,
    checkpoint_path: Path,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    if device == "cpu":
        raise RuntimeError("This RISurConv model calls .cuda() internally; use --device cuda.")

    model = load_risurconv_model(checkpoint_path, device)

    points_with_normals = np.hstack([points_normalized, normals]).astype(np.float32)
    input_tensor = torch.from_numpy(points_with_normals).unsqueeze(0).to(device)
    cat_label = CAT_TO_LABEL[category]
    label_one_hot = torch.zeros(1, 16, dtype=torch.float32, device=device)
    label_one_hot[0, cat_label] = 1.0

    with torch.no_grad():
        seg_pred, _ = model(input_tensor, label_one_hot)
        if seg_pred.shape[1] == 50:
            seg_pred = seg_pred.transpose(1, 2)
        category_parts = list(SEG_CLASSES[category])
        logits = seg_pred[0][:, category_parts].detach().cpu().numpy()
        labels = np.argmax(logits, axis=1).astype(np.int64) + category_parts[0]
    return labels, logits


def render_with_mitsuba(
    points: np.ndarray,
    colors: np.ndarray,
    output_path: Path,
    radius: float,
    width: int,
    height: int,
    spp: int,
    fov: float,
    camera_distance: float,
) -> bool:
    try:
        import mitsuba as mi
    except Exception as exc:
        print(f"[WARN] Mitsuba import failed, skipping render: {exc}")
        return False

    mi.set_variant("scalar_rgb")

    scene = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 6},
        "sensor": {
            "type": "perspective",
            "fov": fov,
            "to_world": mi.ScalarTransform4f().look_at(
                origin=[
                    2.2 * camera_distance,
                    -2.6 * camera_distance,
                    1.4 * camera_distance,
                ],
                target=[0.0, 0.0, 0.0],
                up=[0.0, 0.0, 1.0],
            ),
            "film": {
                "type": "hdrfilm",
                "width": width,
                "height": height,
                "rfilter": {"type": "gaussian"},
            },
            "sampler": {"type": "independent", "sample_count": spp},
        },
        "env": {"type": "constant", "radiance": {"type": "rgb", "value": [1.0, 1.0, 1.0]}},
        "key_light": {
            "type": "point",
            "position": [3.0, -4.0, 3.0],
            "intensity": {"type": "rgb", "value": [42.0, 42.0, 42.0]},
        },
        "fill_light": {
            "type": "point",
            "position": [-3.0, 3.0, 2.0],
            "intensity": {"type": "rgb", "value": [18.0, 18.0, 18.0]},
        },
    }

    for i, (point, color) in enumerate(zip(points, colors)):
        scene[f"point_{i:04d}"] = {
            "type": "sphere",
            "center": point.tolist(),
            "radius": radius,
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": color.tolist()},
            },
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = mi.render(mi.load_dict(scene), spp=spp)
    mi.util.write_bitmap(str(output_path), image)
    return True


def write_plotly_html(
    path: Path,
    points: np.ndarray,
    labels: np.ndarray,
    colors: np.ndarray,
    *,
    include_plotlyjs,
) -> None:
    import plotly.graph_objects as go

    fig = go.Figure()
    for label in sorted(np.unique(labels).tolist()):
        mask = labels == label
        pts = points[mask]
        color = np.clip(colors[mask][0] * 255.0, 0, 255).astype(np.uint8)
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                name=f"Label {int(label)} ({int(mask.sum())})",
                marker=dict(
                    size=3.2,
                    color=f"rgb({int(color[0])},{int(color[1])},{int(color[2])})",
                    opacity=0.9,
                ),
            )
        )

    center = points.mean(axis=0)
    half = max(float(np.max(np.ptp(points, axis=0))) * 0.56, 1e-6)
    fig.update_layout(
        title="RISurConv Semantic Labels - Original Mesh Vertices",
        scene=dict(
            xaxis=dict(range=[center[0] - half, center[0] + half], visible=False),
            yaxis=dict(range=[center[1] - half, center[1] + half], visible=False),
            zaxis=dict(range=[center[2] - half, center[2] + half], visible=False),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.65, y=1.55, z=1.25)),
        ),
        margin=dict(l=0, r=0, t=48, b=0),
        legend=dict(itemsizing="constant"),
        paper_bgcolor="white",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs=include_plotlyjs, full_html=True)


def label_distribution(labels: np.ndarray) -> Dict[str, Dict[str, float]]:
    total = float(len(labels))
    dist = {}
    for label in sorted(np.unique(labels)):
        count = int(np.sum(labels == label))
        dist[str(int(label))] = {"count": count, "ratio": count / total}
    return dist


def main() -> None:
    args = parse_args()
    mesh_path = resolve_repo_path(args.mesh)
    checkpoint_path = resolve_repo_path(args.checkpoint)
    output_dir = resolve_repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not mesh_path.exists():
        raise FileNotFoundError(mesh_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    print("[1/5] Loading mesh vertices")
    mesh, vertices, normals = load_mesh_vertices(mesh_path)
    print(f"  mesh vertices={len(vertices):,} faces={len(mesh.faces):,}")

    print("[2/5] Random vertex removal and normalization")
    raw_points, selected_normals, indices, used_replacement = select_vertices(
        vertices, normals, args.num_points, args.seed
    )
    points_normalized, center, scale = normalize_points(raw_points)

    neutral_colors = color_array(NEUTRAL_COLOR, len(points_normalized))
    write_ascii_ply(output_dir / "airplane_selected_points_raw.ply", raw_points, neutral_colors)
    write_ascii_ply(
        output_dir / "airplane_selected_points_normalized.ply",
        points_normalized,
        neutral_colors,
    )
    np.savez_compressed(
        output_dir / "airplane_selected_points_data.npz",
        raw_points=raw_points,
        normalized_points=points_normalized,
        normals=selected_normals,
        vertex_indices=indices,
        center=center,
        scale=np.asarray([scale], dtype=np.float32),
    )

    print("[3/5] Running RISurConv")
    labels, logits = run_risurconv(
        points_normalized,
        selected_normals,
        args.category,
        checkpoint_path,
        args.device,
    )
    label_colors = colors_for_labels(labels)
    render_points = points_for_render(points_normalized, args.render_frame)
    np.save(output_dir / "airplane_risurconv_semantic_labels.npy", labels)
    np.save(output_dir / "airplane_risurconv_category_logits.npy", logits)
    write_ascii_ply(
        output_dir / "airplane_risurconv_semantic_colored.ply",
        points_normalized,
        label_colors,
    )
    semantic_html = output_dir / "airplane_risurconv_semantic_colored.html"
    write_plotly_html(
        semantic_html,
        render_points,
        labels,
        label_colors,
        include_plotlyjs=True if args.plotlyjs == "embed" else "cdn",
    )

    print("[4/5] Rendering with Mitsuba")
    neutral_rendered = False
    semantic_rendered = False
    neutral_png = output_dir / "airplane_mitsuba_neutral.png"
    semantic_png = output_dir / "airplane_mitsuba_risurconv_labels.png"
    if not args.skip_mitsuba:
        neutral_rendered = render_with_mitsuba(
            render_points,
            neutral_colors,
            neutral_png,
            args.radius,
            args.width,
            args.height,
            args.spp,
            args.fov,
            args.camera_distance,
        )
        semantic_rendered = render_with_mitsuba(
            render_points,
            label_colors,
            semantic_png,
            args.radius,
            args.width,
            args.height,
            args.spp,
            args.fov,
            args.camera_distance,
        )

    summary = {
        "mesh": str(mesh_path),
        "checkpoint": str(checkpoint_path),
        "category": args.category,
        "mesh_vertices": int(len(vertices)),
        "mesh_faces": int(len(mesh.faces)),
        "num_points": int(args.num_points),
        "seed": int(args.seed),
        "used_replacement": bool(used_replacement),
        "render_frame": args.render_frame,
        "render_frame_transform": "x,y,z -> -x,z,y" if args.render_frame == "z-up" else "identity",
        "fov": float(args.fov),
        "camera_distance": float(args.camera_distance),
        "normalization_center": center.tolist(),
        "normalization_scale": float(scale),
        "labels": label_distribution(labels),
        "mitsuba_available": bool(neutral_rendered and semantic_rendered),
        "neutral_rendered": bool(neutral_rendered),
        "semantic_rendered": bool(semantic_rendered),
        "outputs": {
            "raw_ply": str(output_dir / "airplane_selected_points_raw.ply"),
            "normalized_ply": str(output_dir / "airplane_selected_points_normalized.ply"),
            "semantic_ply": str(output_dir / "airplane_risurconv_semantic_colored.ply"),
            "semantic_html": str(semantic_html),
            "labels_npy": str(output_dir / "airplane_risurconv_semantic_labels.npy"),
            "neutral_png": str(neutral_png) if neutral_rendered else None,
            "semantic_png": str(semantic_png) if semantic_rendered else None,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[5/5] Done")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
