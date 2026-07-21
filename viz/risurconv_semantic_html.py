"""Run RISurConv semantic segmentation on one mesh and export HTML."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[2]
RISURCONV_DIR = ROOT / "pointmae" / "pointmae" / "RISurConv"
DEFAULT_CKPT = RISURCONV_DIR / "log" / "partseg" / "pretrained" / "checkpoints" / "best_model.pth"
DEFAULT_MESH = (
    ROOT
    / "ShapeNetCore_single_component"
    / "02691156"
    / "10155655850468db78d106ce0a280f87"
    / "model_watertight.obj"
)

SEG_CLASSES = {
    "Airplane": [0, 1, 2, 3],
    "Chair": [12, 13, 14, 15],
    "Car": [8, 9, 10, 11],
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
    0: "#D94E41",
    1: "#3A86C8",
    2: "#4E9F50",
    3: "#E6A23C",
    4: "#B45AC9",
    5: "#16A6A6",
    6: "#C44E88",
    7: "#6C8E2D",
}


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(mesh)!r}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh: {path}")
    return mesh


def sample_for_risurconv(
    mesh: trimesh.Trimesh,
    *,
    n_points: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    np.random.seed(seed)
    points, face_indices = mesh.sample(n_points, return_index=True)
    normals = mesh.face_normals[face_indices]
    centroid = np.mean(points, axis=0)
    normalized = points - centroid
    max_dist = float(np.max(np.linalg.norm(normalized, axis=1)))
    if max_dist > 0:
        normalized = normalized / max_dist
    points_with_normals = np.hstack([normalized, normals]).astype(np.float32)
    return (
        points.astype(np.float32),
        normalized.astype(np.float32),
        normals.astype(np.float32),
        points_with_normals,
        face_indices.astype(np.int64),
        max_dist,
    )


def prepare_cuda_jit_env(device: str) -> None:
    """Keep RISurConv pointops JIT from inheriting stale unsupported arch values."""
    os.environ.setdefault("MAX_JOBS", "8")
    if not device.startswith("cuda"):
        return

    try:
        import torch

        if not torch.cuda.is_available():
            return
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
    except Exception:
        pass

    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"


def load_risurconv(checkpoint_path: Path, device: str):
    prepare_cuda_jit_env(device)

    import torch

    if str(RISURCONV_DIR) not in sys.path:
        sys.path.insert(0, str(RISURCONV_DIR))
    models_dir = RISURCONV_DIR / "models"
    if str(models_dir) not in sys.path:
        sys.path.insert(0, str(models_dir))

    if device.startswith("cuda") and torch.cuda.is_available():
        if ":" in device:
            torch.cuda.set_device(int(device.split(":", 1)[1]))
    from risurconv_part_seg import get_model

    model = get_model(50, normal_channel=True).to(device)
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def segment_points(
    points_with_normals: np.ndarray,
    *,
    category: str,
    checkpoint_path: Path,
    device: str,
) -> np.ndarray:
    import torch

    if category not in CAT_TO_LABEL:
        raise ValueError(f"Unsupported category: {category}")
    model = load_risurconv(checkpoint_path, device)
    cat_label = CAT_TO_LABEL[category]
    label_one_hot = torch.zeros(1, 16, device=device)
    label_one_hot[0, cat_label] = 1
    tensor = torch.from_numpy(points_with_normals).unsqueeze(0).to(device)

    with torch.no_grad():
        seg_pred, _ = model(tensor, label_one_hot)
        if seg_pred.shape[1] == 50:
            seg_pred = seg_pred.transpose(1, 2)
        part_ids = SEG_CLASSES.get(category, [0, 1, 2, 3])
        category_pred = seg_pred[0][:, part_ids].detach().cpu().numpy()
        labels = np.argmax(category_pred, axis=1) + part_ids[0]
    return labels.astype(np.int64)


def label_distribution(labels: np.ndarray) -> Dict[str, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(unique, counts)}


def write_colored_ply(path: Path, points: np.ndarray, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, label in zip(points, labels):
            color = LABEL_COLORS.get(int(label), "#888888").lstrip("#")
            rgb = tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))
            f.write(
                f"{p[0]} {p[1]} {p[2]} {rgb[0]} {rgb[1]} {rgb[2]}\n"
            )


def _mesh_trace(mesh: trimesh.Trimesh, opacity: float, max_faces: int | None):
    import plotly.graph_objects as go

    if max_faces and len(mesh.faces) > max_faces:
        idx = np.linspace(0, len(mesh.faces) - 1, max_faces, dtype=np.int64)
        mesh = mesh.submesh([idx], append=True, repair=False)
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    return go.Mesh3d(
        x=v[:, 0],
        y=v[:, 1],
        z=v[:, 2],
        i=f[:, 0],
        j=f[:, 1],
        k=f[:, 2],
        name="mesh",
        color="rgba(170,170,170,0.25)",
        opacity=opacity,
        flatshading=True,
        showscale=False,
    )


def export_html(
    *,
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    labels: np.ndarray,
    output_html: Path,
    title: str,
    mesh_opacity: float,
    point_size: float,
    max_mesh_faces: int | None,
    include_plotlyjs,
) -> None:
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(_mesh_trace(mesh, mesh_opacity, max_mesh_faces))

    for label in sorted(np.unique(labels).tolist()):
        mask = labels == label
        pts = points[mask]
        count = int(mask.sum())
        color = LABEL_COLORS.get(int(label), "#888888")
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                marker=dict(size=point_size, color=color, opacity=0.9),
                name=f"Label {int(label)} ({count})",
            )
        )

    bounds = mesh.bounds
    center = bounds.mean(axis=0)
    half = max(float(np.max(bounds[1] - bounds[0])) * 0.56, 1e-6)
    fig.update_layout(
        title=title,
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
    output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_html), include_plotlyjs=include_plotlyjs, full_html=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=str(DEFAULT_MESH))
    parser.add_argument("--category", default="Airplane")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--n-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--mesh-opacity", type=float, default=0.22)
    parser.add_argument("--point-size", type=float, default=3.2)
    parser.add_argument("--max-mesh-faces", type=int, default=50000)
    parser.add_argument("--plotlyjs", choices=["embed", "cdn"], default="cdn")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mesh_path = _resolve(args.mesh)
    checkpoint_path = _resolve(args.checkpoint)
    if args.output_dir:
        output_dir = _resolve(args.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = ROOT / "rl_pd" / "outputs" / f"risurconv_semantic_check_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = load_mesh(mesh_path)
    points, normalized, normals, points_with_normals, face_indices, max_dist = sample_for_risurconv(
        mesh,
        n_points=args.n_points,
        seed=args.seed,
    )
    labels = segment_points(
        points_with_normals,
        category=args.category,
        checkpoint_path=checkpoint_path,
        device=args.device,
    )

    np.savez_compressed(
        output_dir / "risurconv_semantic_points.npz",
        points=points,
        normalized_points=normalized,
        normals=normals,
        labels=labels,
        face_indices=face_indices,
    )
    write_colored_ply(output_dir / "risurconv_semantic_points.ply", points, labels)

    html_path = output_dir / "risurconv_semantic_overlay.html"
    export_html(
        mesh=mesh,
        points=points,
        labels=labels,
        output_html=html_path,
        title=f"RISurConv Semantic Segmentation - {mesh_path.parent.name}",
        mesh_opacity=args.mesh_opacity,
        point_size=args.point_size,
        max_mesh_faces=args.max_mesh_faces,
        include_plotlyjs=True if args.plotlyjs == "embed" else "cdn",
    )

    summary = {
        "mesh": str(mesh_path),
        "category": args.category,
        "checkpoint": str(checkpoint_path),
        "device": args.device,
        "n_points": args.n_points,
        "seed": args.seed,
        "max_dist": max_dist,
        "label_counts": label_distribution(labels),
        "html": str(html_path.resolve()),
        "ply": str((output_dir / "risurconv_semantic_points.ply").resolve()),
        "npz": str((output_dir / "risurconv_semantic_points.npz").resolve()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("RISurConv semantic visualization complete")
    print(f"  html: {html_path.resolve()}")
    print(f"  labels: {summary['label_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
