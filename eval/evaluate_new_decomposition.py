"""Evaluate a trained new-decomposition SAC model and save best cases."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

os.environ.setdefault("MAX_JOBS", "8")
_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
if not _arch or "10.1" in _arch or "10.0" in _arch:
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"

from stable_baselines3 import SAC

from rl_pd.envs import PartDecompositionEnv
from rl_pd.viz.assembled_parts_html import VizCase, export_case, write_index


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "rl_pd" / "outputs" / "airplane_new_decomp_5090x2_env20_100k_20260528_014025"
DEFAULT_MODEL = DEFAULT_RUN / "models" / "final_model.zip"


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


def _infer_run_config(model_path: Path, run_config: str | Path | None) -> Path:
    if run_config:
        return _resolve(run_config)
    for parent in model_path.parents:
        candidate = parent / "run_config.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "run_config.json was not found near the model; pass --run-config explicitly"
    )


def _load_run_config(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "mesh_paths" not in data or "env" not in data:
        raise ValueError(f"Invalid run_config: {path}")
    return data


def _episode_plan(num_meshes: int, episodes: int, episodes_per_model: int | None) -> List[int]:
    if episodes_per_model is not None:
        return [
            mesh_index
            for mesh_index in range(num_meshes)
            for _ in range(max(1, int(episodes_per_model)))
        ]
    return [episode % num_meshes for episode in range(max(1, int(episodes)))]


def _case_dir_name(prefix: str, episode: int, model_id: str, reward: float) -> str:
    safe_model = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in model_id)
    return f"{prefix}_ep{episode:03d}_{safe_model}_reward_{reward:.3f}".replace("-", "m")


def _export_episode_case(
    env: PartDecompositionEnv,
    *,
    output_dir: Path,
    episode: int,
    total_reward: float,
    steps: List[Dict[str, Any]],
    final_info: Dict[str, Any],
    prefix: str,
) -> Dict[str, Any]:
    case_dir = output_dir / _case_dir_name(prefix, episode, env.current_model_id, total_reward)
    if case_dir.exists():
        shutil.rmtree(case_dir)
    parts_dir = case_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    original_path = case_dir / "original.stl"
    if env.original_mesh is not None:
        env.original_mesh.export(original_path)

    part_files = []
    for i, entry in enumerate(env.parts):
        path = parts_dir / f"part_{i:03d}_{entry.part_id}.stl"
        entry.mesh.export(path)
        part_files.append(str(path.resolve()))

    summary = {
        "episode": episode,
        "model_id": env.current_model_id,
        "mesh_path": env.current_mesh_path,
        "total_reward": float(total_reward),
        "n_parts": len(env.parts),
        "part_files": part_files,
        "steps": _jsonable(steps),
        "final_info": _jsonable(final_info),
    }
    (case_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "case_dir": str(case_dir.resolve()),
        **summary,
    }


def _make_html(case_dir: Path, *, include_original: bool, plotlyjs: str) -> Dict[str, Any]:
    return export_case(
        VizCase(
            name=case_dir.name,
            parts_dir=case_dir / "parts",
            output_html=case_dir / f"{case_dir.name}_assembled.html",
            original_mesh=case_dir / "original.stl" if (case_dir / "original.stl").is_file() else None,
        ),
        include_original=include_original,
        original_opacity=0.18,
        part_opacity=0.92,
        max_faces_per_part=None,
        include_plotlyjs=True if plotlyjs == "embed" else "cdn",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--run-config", default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--episodes-per-model",
        type=int,
        default=None,
        help="If set, overrides --episodes and runs this many episodes for each model.",
    )
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--plotlyjs", choices=("embed", "cdn"), default="cdn")
    parser.add_argument("--no-html", action="store_true")
    parser.add_argument("--show-decomposition-logs", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = _resolve(args.model_path)
    run_config_path = _infer_run_config(model_path, args.run_config)
    run_config = _load_run_config(run_config_path)

    mesh_paths = [str(_resolve(path)) for path in run_config["mesh_paths"][: args.num_models]]
    if not mesh_paths:
        raise RuntimeError("No mesh paths to evaluate")

    env_kwargs = dict(run_config["env"])
    env_kwargs["suppress_decomposition_logs"] = not args.show_decomposition_logs
    env_kwargs["env_cuda_devices"] = env_kwargs.get("env_cuda_devices") or ["0"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        _resolve(args.output_dir)
        if args.output_dir
        else ROOT / "rl_pd" / "outputs" / f"eval_new_binary_best_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model = SAC.load(str(model_path), device=args.device)
    env = PartDecompositionEnv(mesh_paths, rank=0, **env_kwargs)
    plan = _episode_plan(len(mesh_paths), args.episodes, args.episodes_per_model)

    print("Evaluating trained binary new-decomposition model")
    print(f"  model: {model_path}")
    print(f"  run_config: {run_config_path}")
    print(f"  output: {output_dir}")
    print(f"  episodes: {len(plan)} over {len(mesh_paths)} model(s)", flush=True)

    episodes: List[Dict[str, Any]] = []
    best_global: Dict[str, Any] | None = None
    best_by_model: Dict[str, Dict[str, Any]] = {}

    try:
        for ep_index, mesh_index in enumerate(plan, start=1):
            print(f"  ep {ep_index:02d}/{len(plan)} reset mesh_index={mesh_index}", flush=True)
            obs, reset_info = env.reset(
                seed=args.seed + ep_index,
                options={"mesh_index": mesh_index},
            )
            print(
                f"  ep {ep_index:02d}/{len(plan)} start model={reset_info.get('model_id', env.current_model_id)}",
                flush=True,
            )
            total_reward = 0.0
            steps: List[Dict[str, Any]] = []
            final_info: Dict[str, Any] = {}

            for step in range(env.max_episode_steps):
                selected_id = env.parts[env._select_part_index()].part_id if env.parts else ""
                print(
                    f"    step {step + 1:02d}/{env.max_episode_steps} selected={selected_id}",
                    flush=True,
                )
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                final_info = dict(info)
                steps.append(
                    {
                        "step": step + 1,
                        "selected_part_id": selected_id,
                        "action": np.asarray(action).tolist(),
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "info": _jsonable(info),
                    }
                )
                print(
                    f"      reward={float(reward):.3f} parts={len(env.parts)} "
                    f"term={bool(terminated)} trunc={bool(truncated)}",
                    flush=True,
                )
                if terminated or truncated:
                    break

            row = {
                "episode": ep_index,
                "mesh_index": mesh_index,
                "model_id": str(reset_info.get("model_id", env.current_model_id)),
                "mesh_path": env.current_mesh_path,
                "total_reward": float(total_reward),
                "n_parts": len(env.parts),
                "steps": len(steps),
                "terminated": bool(final_info.get("is_success", 0.0)),
                "truncated": bool(final_info.get("TimeLimit.truncated", 0.0)),
                "final_info": _jsonable(final_info),
            }
            episodes.append(row)
            print(
                f"  ep {ep_index:02d}/{len(plan)} | model={row['model_id']} "
                f"reward={total_reward:.3f} parts={len(env.parts)} steps={len(steps)}"
                ,
                flush=True,
            )

            if best_global is None or total_reward > float(best_global["total_reward"]):
                best_global = _export_episode_case(
                    env,
                    output_dir=output_dir / "best_cases",
                    episode=ep_index,
                    total_reward=total_reward,
                    steps=steps,
                    final_info=final_info,
                    prefix="global_best",
                )

            model_id = row["model_id"]
            if model_id not in best_by_model or total_reward > float(best_by_model[model_id]["total_reward"]):
                best_by_model[model_id] = _export_episode_case(
                    env,
                    output_dir=output_dir / "best_cases" / "by_model",
                    episode=ep_index,
                    total_reward=total_reward,
                    steps=steps,
                    final_info=final_info,
                    prefix="best",
                )
    finally:
        env.close()

    html_summaries = []
    if not args.no_html:
        case_dirs = []
        if best_global:
            case_dirs.append(Path(best_global["case_dir"]))
        case_dirs.extend(Path(item["case_dir"]) for item in best_by_model.values())
        seen = set()
        for case_dir in case_dirs:
            key = str(case_dir.resolve())
            if key in seen:
                continue
            seen.add(key)
            html_summaries.append(
                _make_html(case_dir, include_original=True, plotlyjs=args.plotlyjs)
            )
        if html_summaries:
            write_index(output_dir / "best_cases", html_summaries)

    summary = {
        "model_path": str(model_path),
        "run_config": str(run_config_path),
        "mesh_paths": mesh_paths,
        "episodes": episodes,
        "best_global": best_global,
        "best_by_model": best_by_model,
        "html": html_summaries,
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nEvaluation complete")
    if best_global:
        print(
            f"  global best: reward={best_global['total_reward']:.3f} "
            f"model={best_global['model_id']}"
        )
        print(f"  saved: {best_global['case_dir']}")
    print(f"  summary: {output_dir / 'evaluation_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
