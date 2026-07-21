"""Run detailed split diagnostics for a trained decomposition SAC checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from stable_baselines3 import SAC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_pd.envs import PartDecompositionEnv
from rl_pd.engine import DEFAULT_GEOM_OPTS, split_mesh_plane
from observation.split_policy import part_aabb_diagonal
from rl_pd.train.visualize_checkpoint_rollout import (
    _jsonable,
    load_run_config,
    load_sac_model,
    make_env_kwargs,
    resolve_checkpoint,
    resolve_config,
)
from rl_pd.train.train_new_decomposition import ROOT, _as_abs


def plane_diagnostics(mesh, origin: np.ndarray, normal: np.ndarray) -> Dict[str, Any]:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    size = np.maximum(bounds[1] - bounds[0], 1e-12)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    distances = (vertices - origin.reshape(1, 3)) @ normal.reshape(3)

    face_cross_count = 0
    if len(faces) > 0:
        face_distances = distances[faces]
        face_cross_count = int(
            np.count_nonzero(
                (face_distances.min(axis=1) < 0.0)
                & (face_distances.max(axis=1) > 0.0)
            )
        )

    return {
        "origin_local_x": float((origin[0] - bounds[0, 0]) / size[0]),
        "origin_local_y": float((origin[1] - bounds[0, 1]) / size[1]),
        "origin_local_z": float((origin[2] - bounds[0, 2]) / size[2]),
        "signed_distance_min": float(np.min(distances)) if len(distances) else 0.0,
        "signed_distance_max": float(np.max(distances)) if len(distances) else 0.0,
        "signed_distance_mean": float(np.mean(distances)) if len(distances) else 0.0,
        "positive_vertex_ratio": float(np.mean(distances > 0.0)) if len(distances) else 0.0,
        "negative_vertex_ratio": float(np.mean(distances < 0.0)) if len(distances) else 0.0,
        "near_plane_vertex_count": int(
            np.count_nonzero(np.abs(distances) <= 1e-6 * max(float(np.linalg.norm(size)), 1e-8))
        ),
        "face_cross_count": face_cross_count,
        "face_cross_ratio": float(face_cross_count / max(1, len(faces))),
        "selected_faces": int(len(faces)),
        "selected_vertices": int(len(vertices)),
        "selected_diag": float(np.linalg.norm(size)),
    }


def try_split_report(mesh, origin: np.ndarray, normal: np.ndarray) -> Dict[str, Any]:
    try:
        parts, report = split_mesh_plane(mesh, origin, normal, geom_opts=DEFAULT_GEOM_OPTS)
        return {
            "probe_error": "",
            "probe_parts": int(len(parts)),
            "probe_split_success": float(bool(report.get("split_success"))),
            "probe_reason": str(report.get("reason") or ""),
            "probe_report": _jsonable(report),
        }
    except Exception as exc:
        return {
            "probe_error": f"{type(exc).__name__}: {exc}",
            "probe_parts": 0,
            "probe_split_success": 0.0,
            "probe_reason": type(exc).__name__,
            "probe_report": {},
        }


def run_episode(
    model: SAC,
    mesh_path: str,
    env_kwargs: Dict[str, Any],
    *,
    seed: int,
    rollout_index: int,
    max_steps: int,
    stochastic: bool,
    probe_split: bool,
) -> Dict[str, Any]:
    env = PartDecompositionEnv([mesh_path], rank=0, **env_kwargs)
    obs, reset_info = env.reset(seed=seed, options={"mesh_index": 0})
    rows: List[Dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    for step_idx in range(1, max_steps + 1):
        part_diags = np.array([part_aabb_diagonal(entry.mesh) for entry in env.parts], dtype=np.float64)
        selected_index = env._select_part_index()
        selected = env.parts[selected_index]
        selected_id = selected.part_id
        selected_part_diag = float(part_diags[selected_index])
        max_part_diag = float(np.max(part_diags))
        action, _ = model.predict(obs, deterministic=not stochastic)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        origin, normal = env._action_to_plane(action, selected.mesh)

        row: Dict[str, Any] = {
            "rollout": rollout_index,
            "seed": seed,
            "model_id": reset_info["model_id"],
            "mesh_path": mesh_path,
            "step": step_idx,
            "selected_part_id": selected_id,
            "selected_part_index": int(selected_index),
            "selected_part_diag": selected_part_diag,
            "max_part_diag": max_part_diag,
            "selected_is_largest": float(abs(selected_part_diag - max_part_diag) <= 1e-9 * max(1.0, max_part_diag)),
            "pre_num_parts": len(env.parts),
            "action_min": float(np.min(action)),
            "action_max": float(np.max(action)),
            "action_abs_max": float(np.max(np.abs(action))),
            "action_origin_x": float(action[0]) if action.size >= 3 else 0.0,
            "action_origin_y": float(action[1]) if action.size >= 3 else 0.0,
            "action_origin_z": float(action[2]) if action.size >= 3 else 0.0,
            "action_normal_x": float(action[3]) if action.size >= 6 else float(action[0]),
            "action_normal_y": float(action[4]) if action.size >= 6 else float(action[1]),
            "action_normal_z": float(action[5]) if action.size >= 6 else float(action[2]),
            "origin_x": float(origin[0]),
            "origin_y": float(origin[1]),
            "origin_z": float(origin[2]),
            "normal_x": float(normal[0]),
            "normal_y": float(normal[1]),
            "normal_z": float(normal[2]),
        }
        row.update(plane_diagnostics(selected.mesh, origin, normal))
        if probe_split:
            row.update(try_split_report(selected.mesh, origin, normal))

        obs, reward, terminated, truncated, info = env.step(action)
        reason = str(info.get("split_reason") or "split_success")
        reason_counts[reason] += 1
        row.update(
            {
                "reward": float(reward),
                "split_success": float(info.get("split_success", 0.0)),
                "split_reason": reason,
                "n_output_parts": int(info.get("n_output_parts", 0)),
                "post_num_parts": int(info.get("num_parts", len(env.parts))),
                "part_count_delta": int(info.get("part_count_delta", 0)),
                "printable_ratio": float(info.get("printable_ratio", 0.0)),
                "printable_soft_ratio": float(info.get("printable_soft_ratio", 0.0)),
                "terminal_reason": str(info.get("terminal_reason", "")),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
        rows.append(row)
        if terminated or truncated:
            break

    summary = {
        "rollout": rollout_index,
        "seed": seed,
        "model_id": reset_info["model_id"],
        "mesh_path": mesh_path,
        "steps": len(rows),
        "final_num_parts": len(env.parts),
        "split_success_count": sum(1 for row in rows if row["split_success"] > 0.5),
        "split_failure_count": sum(1 for row in rows if row["split_success"] <= 0.5),
        "reason_counts": dict(reason_counts),
        "final_reward": float(env.episode_reward),
        "rows": rows,
    }
    env.close()
    return summary


def write_outputs(out_dir: Path, episodes: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "debug_summary.json").write_text(
        json.dumps(_jsonable(episodes), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rows = [row for episode in episodes for row in episode["rows"]]
    if rows:
        fieldnames = sorted({key for row in rows for key in row.keys() if key != "probe_report"})
        with (out_dir / "debug_steps.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(_jsonable(rows))

    flat_summary = []
    for episode in episodes:
        flat_summary.append(
            {
                "rollout": episode["rollout"],
                "seed": episode["seed"],
                "model_id": episode["model_id"],
                "steps": episode["steps"],
                "final_num_parts": episode["final_num_parts"],
                "split_success_count": episode["split_success_count"],
                "split_failure_count": episode["split_failure_count"],
                "reason_counts": json.dumps(episode["reason_counts"], ensure_ascii=False),
                "final_reward": episode["final_reward"],
            }
        )
    with (out_dir / "debug_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "rollout",
            "seed",
            "model_id",
            "steps",
            "final_num_parts",
            "split_success_count",
            "split_failure_count",
            "reason_counts",
            "final_reward",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_summary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--mesh-index", type=int, default=None)
    parser.add_argument("--rollouts", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-stride", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--env-cuda-devices", default=None)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--fast", action="store_true", default=True)
    parser.add_argument("--full-reward", dest="fast", action="store_false")
    parser.add_argument("--probe-split", action="store_true", help="Run split_mesh_plane before env.step for extra report fields")
    parser.add_argument("--show-decomposition-logs", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = resolve_checkpoint(args.checkpoint)
    config_path = resolve_config(checkpoint, args.config)
    config = load_run_config(config_path)
    env_kwargs = make_env_kwargs(config, args)
    args.max_steps = int(args.max_steps or env_kwargs.get("max_episode_steps", 18))

    training = dict(config.get("training", {}))
    device = args.device or training.get("policy_device") or "cuda"
    model = load_sac_model(checkpoint, config, device)

    mesh_paths = list(config["mesh_paths"])
    if args.mesh_index is not None:
        mesh_paths = [mesh_paths[int(args.mesh_index)]]
    elif args.num_models > 0:
        mesh_paths = mesh_paths[: args.num_models]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(_as_abs(args.output_dir))
        if args.output_dir
        else ROOT
        / "rl_pd"
        / "outputs"
        / "checkpoint_debug"
        / f"{checkpoint.parent.parent.name}_{checkpoint.stem}_{stamp}"
    )

    print("Checkpoint rollout debug")
    print(f"  checkpoint: {checkpoint}")
    print(f"  config: {config_path}")
    print(f"  output: {out_dir}")
    print(f"  meshes: {len(mesh_paths)}")
    print(f"  rollouts/model: {args.rollouts}")
    print(f"  stochastic: {args.stochastic}")
    print(f"  probe_split: {args.probe_split}")

    episodes: List[Dict[str, Any]] = []
    rollout_index = 0
    for mesh_path in mesh_paths:
        for rollout_local in range(args.rollouts):
            rollout_index += 1
            seed = args.seed + rollout_local * args.seed_stride
            episode = run_episode(
                model,
                mesh_path,
                env_kwargs,
                seed=seed,
                rollout_index=rollout_index,
                max_steps=args.max_steps,
                stochastic=args.stochastic,
                probe_split=args.probe_split,
            )
            episodes.append(episode)
            print(
                f"  {episode['model_id']} r{rollout_local}: "
                f"parts={episode['final_num_parts']} "
                f"ok={episode['split_success_count']} "
                f"fail={episode['split_failure_count']} "
                f"reasons={episode['reason_counts']}"
            )

    write_outputs(out_dir, episodes)
    print("\nSaved debug outputs:")
    print(f"  {out_dir / 'debug_episodes.csv'}")
    print(f"  {out_dir / 'debug_steps.csv'}")
    print(f"  {out_dir / 'debug_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
