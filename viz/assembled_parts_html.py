"""Export colored assembled-part Plotly HTML from STL/OBJ part files."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[2]

# Matches the assembled mesh palette used by the legacy visualization scripts
# such as visualize_existing_results.py and visualize_episode.py.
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


@dataclass
class VizCase:
    name: str
    parts_dir: Path
    output_html: Path
    original_mesh: Path | None = None


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def _load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type from {path}: {type(mesh)!r}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh: {path}")
    return mesh


def _part_files(parts_dir: Path) -> List[Path]:
    files: List[Path] = []
    for pattern in ("*.stl", "*.obj", "*.ply"):
        files.extend(parts_dir.glob(pattern))
    return sorted(files)


def _find_cases(input_path: Path, output_dir: Path | None, output: Path | None) -> List[VizCase]:
    if input_path.is_file():
        parts = [input_path]
        case_dir = input_path.parent
        name = input_path.stem
        parts_dir = case_dir
    elif (input_path / "parts").is_dir():
        parts = _part_files(input_path / "parts")
        case_dir = input_path
        name = input_path.name
        parts_dir = input_path / "parts"
    elif _part_files(input_path):
        parts = _part_files(input_path)
        parts_dir = input_path
        case_dir = input_path.parent if input_path.name == "parts" else input_path
        name = case_dir.name
    else:
        parts = []
        parts_dir = input_path

    if parts:
        if output is not None:
            output_html = output
        else:
            base = output_dir or case_dir
            output_html = base / f"{name}_assembled.html"
        original = case_dir / "original.stl"
        return [
            VizCase(
                name=name,
                parts_dir=parts_dir,
                output_html=output_html,
                original_mesh=original if original.is_file() else None,
            )
        ]

    cases: List[VizCase] = []
    for child in sorted(input_path.iterdir()):
        if not child.is_dir() or not (child / "parts").is_dir():
            continue
        if not _part_files(child / "parts"):
            continue
        base = output_dir or child
        original = child / "original.stl"
        cases.append(
            VizCase(
                name=child.name,
                parts_dir=child / "parts",
                output_html=base / f"{child.name}_assembled.html",
                original_mesh=original if original.is_file() else None,
            )
        )
    if not cases:
        raise FileNotFoundError(
            f"No part files found. Expected a parts directory or run directory: {input_path}"
        )
    return cases


def _limit_faces(mesh: trimesh.Trimesh, max_faces: int | None) -> trimesh.Trimesh:
    if not max_faces or len(mesh.faces) <= max_faces:
        return mesh
    # Deterministic visual-only sampling. The exported STL parts remain untouched.
    idx = np.linspace(0, len(mesh.faces) - 1, max_faces, dtype=np.int64)
    return mesh.submesh([idx], append=True, repair=False)


def _mesh_trace(mesh: trimesh.Trimesh, *, name: str, color: str, opacity: float):
    import plotly.graph_objects as go

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        name=name,
        color=color,
        opacity=opacity,
    )


def _axis_limits(meshes: Sequence[trimesh.Trimesh]) -> dict:
    bounds = np.array([mesh.bounds for mesh in meshes if len(mesh.vertices) > 0])
    lo = bounds[:, 0, :].min(axis=0)
    hi = bounds[:, 1, :].max(axis=0)
    center = (lo + hi) * 0.5
    half = max(float(np.max(hi - lo)) * 0.55, 1e-6)
    return {
        "xaxis": _hidden_axis(center[0] - half, center[0] + half),
        "yaxis": _hidden_axis(center[1] - half, center[1] + half),
        "zaxis": _hidden_axis(center[2] - half, center[2] + half),
    }


def _hidden_axis(lo: float, hi: float) -> dict:
    return dict(
        range=[lo, hi],
        visible=False,
        showgrid=False,
        zeroline=False,
        showline=False,
        showticklabels=False,
        ticks="",
        backgroundcolor="rgba(0,0,0,0)",
    )


def export_case(
    case: VizCase,
    *,
    include_original: bool,
    original_opacity: float,
    part_opacity: float,
    max_faces_per_part: int | None,
    include_plotlyjs,
) -> dict:
    import plotly.graph_objects as go

    part_paths = _part_files(case.parts_dir)
    if not part_paths:
        raise FileNotFoundError(f"No part files in {case.parts_dir}")

    fig = go.Figure()
    loaded_meshes: List[trimesh.Trimesh] = []

    if include_original and case.original_mesh and case.original_mesh.is_file():
        original = _limit_faces(_load_mesh(case.original_mesh), max_faces_per_part)
        loaded_meshes.append(original)
        fig.add_trace(
            _mesh_trace(
                original,
                name="original",
                color="rgba(145,145,145,0.22)",
                opacity=original_opacity,
            )
        )

    part_infos = []
    for idx, path in enumerate(part_paths):
        mesh = _limit_faces(_load_mesh(path), max_faces_per_part)
        loaded_meshes.append(mesh)
        color = PALETTE[idx % len(PALETTE)]
        label = path.stem
        fig.add_trace(
            _mesh_trace(
                mesh,
                name=label,
                color=color,
                opacity=part_opacity,
            )
        )
        size = mesh.bounds[1] - mesh.bounds[0]
        part_infos.append(
            {
                "file": str(path.resolve()),
                "faces": int(len(mesh.faces)),
                "vertices": int(len(mesh.vertices)),
                "diagonal": float(np.linalg.norm(size)),
                "color": color,
            }
        )

    scene = _axis_limits(loaded_meshes)
    scene.update(
        aspectmode="cube",
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        title=f"{case.name} assembled parts ({len(part_paths)} parts)",
        scene=scene,
        margin=dict(l=0, r=0, t=48, b=0),
        legend=dict(itemsizing="constant", font=dict(size=10)),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=800,
        width=1200,
    )

    case.output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(case.output_html), include_plotlyjs=include_plotlyjs, full_html=True)

    summary = {
        "name": case.name,
        "parts_dir": str(case.parts_dir.resolve()),
        "output_html": str(case.output_html.resolve()),
        "n_parts": len(part_paths),
        "parts": part_infos,
    }
    return summary


def write_index(output_dir: Path, summaries: Iterable[dict]) -> None:
    rows = []
    for item in summaries:
        html = Path(item["output_html"])
        rel = html.name if html.parent == output_dir else str(html)
        rows.append(
            f"<li><a href=\"{rel}\">{item['name']}</a> "
            f"({item['n_parts']} parts)</li>"
        )
    body = "\n".join(rows)
    html = (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        "<title>rl_pd assembled part views</title></head>"
        "<body><h1>rl_pd assembled part views</h1><ul>"
        f"{body}</ul></body></html>"
    )
    (output_dir / "index.html").write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        help=(
            "Part STL/OBJ file, a model directory containing parts/, "
            "a parts/ directory, or a dummy export run directory."
        ),
    )
    parser.add_argument("--output", default=None, help="Output HTML for a single case.")
    parser.add_argument("--output-dir", default=None, help="Directory for generated HTML files.")
    parser.add_argument("--include-original", action="store_true")
    parser.add_argument("--original-opacity", type=float, default=0.18)
    parser.add_argument("--part-opacity", type=float, default=0.92)
    parser.add_argument(
        "--max-faces-per-part",
        type=int,
        default=None,
        help="Optional visual-only deterministic face cap per part.",
    )
    parser.add_argument(
        "--plotlyjs",
        choices=["embed", "cdn"],
        default="embed",
        help="embed makes standalone HTML; cdn makes smaller files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = _resolve(args.input)
    output = _resolve(args.output) if args.output else None
    output_dir = _resolve(args.output_dir) if args.output_dir else None
    include_plotlyjs = True if args.plotlyjs == "embed" else "cdn"

    cases = _find_cases(input_path, output_dir, output)
    if output is not None and len(cases) > 1:
        raise ValueError("--output can only be used for a single case")

    summaries = [
        export_case(
            case,
            include_original=args.include_original,
            original_opacity=args.original_opacity,
            part_opacity=args.part_opacity,
            max_faces_per_part=args.max_faces_per_part,
            include_plotlyjs=include_plotlyjs,
        )
        for case in cases
    ]

    summary_dir = output_dir or cases[0].output_html.parent
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "assembled_html_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if len(summaries) > 1:
        write_index(summary_dir, summaries)

    print(f"Generated {len(summaries)} HTML view(s)")
    for item in summaries:
        print(f"  {item['output_html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
