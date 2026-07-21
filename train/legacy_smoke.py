"""Smoke-test the legacy Env through rl_pd paths."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

from rl_pd.actions.dummy_policy import dummy_action_for_parts
from rl_pd.train.legacy_train_from_config import DEFAULT_DATASET_JSON, LEGACY_DIR, prepare_config


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _dummy_env_action(env, rng: random.Random) -> np.ndarray:
    meshes = env.decomposer.all_parts
    part_index, origin, normal = dummy_action_for_parts(meshes, rng)
    part = meshes[part_index]
    bounds = part.bounds
    part_min = bounds[0]
    part_size = np.maximum(bounds[1] - bounds[0], 1e-8)
    origin_normalized = np.clip((origin - part_min) / part_size, 0.0, 1.0)
    action = np.concatenate([origin_normalized, np.clip(normal, 0.0, 1.0)])
    return action.astype(np.float32)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Smoke-test legacy Env reset/step")
    parser.add_argument("--config", type=Path, default=LEGACY_DIR / "config_default.yaml")
    parser.add_argument("--run-name", type=str, default="legacy_smoke")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fast", action="store_true", help="Disable Point-M2AE and semantic reward for quick plumbing checks")
    parser.add_argument("--use-multi-model", action="store_true")
    parser.add_argument("--category-dataset", type=str, default=None)
    parser.add_argument("--num-models", type=int, default=30)
    parser.add_argument("--dataset-json", type=Path, default=DEFAULT_DATASET_JSON)
    parser.add_argument(
        "--mesh-source",
        choices=("decomposition_test_processed",),
        default="decomposition_test_processed",
    )
    parser.add_argument("--split-mode", choices=("binary", "multi_component"), default="binary")
    parser.add_argument("--no-gnn-observation", action="store_true")
    args = parser.parse_args()

    prepared = prepare_config(
        args.config,
        run_name=args.run_name,
        n_envs=1,
        total_timesteps=10,
        use_multi_model=args.use_multi_model,
        use_gnn_observation=not args.no_gnn_observation,
        split_mode=args.split_mode,
        category_dataset=args.category_dataset,
        num_models=args.num_models,
        dataset_json=args.dataset_json,
        mesh_source=args.mesh_source,
    )
    config = _load_yaml(prepared)

    if args.fast:
        config["environment"]["use_point_m2ae"] = False
        config["environment"]["use_build_orientation"] = False
        config["environment"]["use_gnn_observation"] = False
        config["reward"]["enable_semantic"] = False

    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))

    old_cwd = Path.cwd()
    try:
        os.chdir(LEGACY_DIR)
        from rl_environment_simple import SimplePartDecompositionEnv

        env_cfg = config["environment"]
        reward_cfg = config["reward"]
        env = SimplePartDecompositionEnv(
            mesh_path=env_cfg["mesh_path"],
            max_parts=env_cfg["max_parts"],
            max_episode_steps=env_cfg["max_episode_steps"],
            normalize=env_cfg["normalize"],
            use_point_m2ae=env_cfg["use_point_m2ae"],
            use_build_orientation=env_cfg["use_build_orientation"],
            track_transformations=env_cfg["track_transformations"],
            use_semantic_reward=reward_cfg["enable_semantic"],
            semantic_category=env_cfg["semantic_category"],
            semantic_weight=reward_cfg["semantic_weight"],
            quality_weight=reward_cfg["quality_weight"],
            use_gnn_observation=env_cfg.get("use_gnn_observation", False),
            gnn_checkpoint_path=env_cfg.get("gnn_checkpoint_path", None),
            gnn_device=env_cfg.get("gnn_device", None),
            force_binary_split=env_cfg.get("force_binary_split", True),
            tensorboard_log_dir=None,
            save_parts_dir=None,
        )

        rng = random.Random(args.seed)
        obs, info = env.reset(seed=args.seed)
        print(f"[smoke] prepared_config={prepared}")
        print(f"[smoke] reset_obs_shape={tuple(obs.shape)} info_keys={sorted(info.keys())}")

        for step in range(max(1, args.steps)):
            action = _dummy_env_action(env, rng)
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                "[smoke] "
                f"step={step + 1} obs_shape={tuple(obs.shape)} reward={float(reward):.4f} "
                f"terminated={terminated} truncated={truncated} parts={info.get('num_parts')} "
                f"quality_reward={info.get('quality_reward')} semantic_reward={info.get('semantic_reward')}"
            )
            if terminated or truncated:
                break

        env.close()
    finally:
        os.chdir(old_cwd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
