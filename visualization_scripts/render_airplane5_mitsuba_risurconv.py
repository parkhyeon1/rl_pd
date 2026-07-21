#!/usr/bin/env python3
"""Batch RISurConv semantic Mitsuba renders for the five airplane meshes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "decomposition_test" / "batch_result_airplane_train5_minimal.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "rl_pd" / "outputs" / "mitsuba_airplane_semantic_5models"
RENDER_SCRIPT = REPO_ROOT / "rl_pd" / "visualization_scripts" / "airplane_mitsuba_risurconv.py"


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def load_model_entries(dataset_json: Path) -> list[dict[str, Any]]:
    data = json.loads(dataset_json.read_text(encoding="utf-8"))
    entries = data.get("test_config", {}).get("model_details", [])
    if not entries:
        raise ValueError(f"No model entries found in {dataset_json}")
    return entries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render RISurConv semantic Mitsuba PNGs for all five airplane meshes."
    )
    parser.add_argument(
        "--dataset-json",
        default=str(DEFAULT_DATASET),
        help="Airplane catalog JSON. Relative paths are resolved from the repository root.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Batch output root. Each model gets its own subdirectory.",
    )
    parser.add_argument("--category", default="Airplane")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--radius", type=float, default=0.012)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--render-frame", choices=["z-up", "raw"], default="z-up")
    parser.add_argument("--plotlyjs", choices=["embed", "cdn"], default="cdn")
    parser.add_argument("--skip-mitsuba", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_json = resolve_repo_path(args.dataset_json)
    output_root = resolve_repo_path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if not RENDER_SCRIPT.exists():
        raise FileNotFoundError(RENDER_SCRIPT)

    entries = load_model_entries(dataset_json)
    batch_summary: list[dict[str, Any]] = []

    for index, entry in enumerate(entries, start=1):
        model_id = entry.get("model_id") or Path(entry["path"]).parts[-2]
        mesh_path = resolve_repo_path(entry["path"])
        model_output_dir = output_root / model_id
        model_output_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(RENDER_SCRIPT),
            "--mesh",
            str(mesh_path),
            "--output-dir",
            str(model_output_dir),
            "--category",
            args.category,
            "--num-points",
            str(args.num_points),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--radius",
            str(args.radius),
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--spp",
            str(args.spp),
            "--render-frame",
            args.render_frame,
            "--plotlyjs",
            args.plotlyjs,
        ]
        if args.checkpoint:
            cmd.extend(["--checkpoint", str(resolve_repo_path(args.checkpoint))])
        if args.skip_mitsuba:
            cmd.append("--skip-mitsuba")

        print(f"\n=== [{index}/{len(entries)}] {model_id} ===", flush=True)
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

        summary_path = model_output_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["model_id"] = model_id
        batch_summary.append(summary)

    batch_path = output_root / "batch_summary.json"
    batch_path.write_text(json.dumps(batch_summary, indent=2), encoding="utf-8")
    print(f"\nBatch summary: {batch_path}")
    print(f"Output root: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
