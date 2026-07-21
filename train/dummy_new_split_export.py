"""Run deterministic bbox-halving splits with the new env and export STLs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from observation.split_policy import cut_plane_for_part
from rl_pd.envs import PartDecompositionEnv
from rl_pd.train.train_new_decomposition import ROOT, resolve_mesh_paths


def _jsonable(value: Any):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="dummy_new_split")
    parser.add_argument("--dataset-json", default="decomposition_test/batch_result_airplane_train5_minimal.json")
    parser.add_argument("--category-dataset", default="airplane")
    parser.add_argument("--num-models", type=int, default=1)
    parser.add_argument("--max-cuts", type=int, default=3)
    parser.add_argument("--target-parts", type=int, default=16)
    parser.add_argument("--min-child-faces", type=int, default=10)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--show-decomposition-logs", action="store_true")
    return parser.parse_args()


def run_one(mesh_path: str, out_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    env = PartDecompositionEnv(
        [mesh_path],
        max_episode_steps=args.max_cuts,
        target_parts=args.target_parts,
        action_mode="normal",
        min_child_faces=args.min_child_faces,
        quality_weight=0.0,
        enable_semantic=False,
        use_point_m2ae=False,
        use_build_orientation=False,
        gnn_checkpoint_path=None,
        suppress_decomposition_logs=not args.show_decomposition_logs,
    )
    obs, reset_info = env.reset(seed=0, options={"mesh_index": 0})
    model_dir = out_dir / reset_info["model_id"]
    parts_dir = model_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    steps: List[Dict[str, Any]] = []
    for step in range(args.max_cuts):
        selected = env.parts[env._select_part_index()]
        _, normal = cut_plane_for_part(selected.mesh)
        action = normal.astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        steps.append(
            {
                "step": step + 1,
                "selected_part_id": selected.part_id,
                "normal": normal.tolist(),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": _jsonable(info),
            }
        )
        if terminated or truncated:
            break

    original_path = model_dir / "original.stl"
    if env.original_mesh is not None:
        env.original_mesh.export(original_path)
    part_files = []
    for i, entry in enumerate(env.parts):
        part_path = parts_dir / f"part_{i:03d}_{entry.part_id}.stl"
        entry.mesh.export(part_path)
        part_files.append(str(part_path.resolve()))

    summary = {
        "mesh_path": mesh_path,
        "model_id": reset_info["model_id"],
        "observation_shape": list(obs.shape),
        "n_parts": len(env.parts),
        "part_files": part_files,
        "steps": steps,
    }
    (model_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    args = parse_args()
    mesh_paths = resolve_mesh_paths(args)
    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "rl_pd" / "outputs" / f"{args.run_name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = [run_one(mesh_path, out_dir, args) for mesh_path in mesh_paths]
    (out_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved dummy split STLs: {out_dir}")
    for row in summaries:
        print(f"  {row['model_id']}: {row['n_parts']} parts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
