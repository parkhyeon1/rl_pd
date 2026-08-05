"""Train SAC on the new rl_pd decomposition environment."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_cuda_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
if not _cuda_arch or "10.1" in _cuda_arch:
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from torch.utils.tensorboard import SummaryWriter

from observation.gnn.model import PartDecompGNN
from observation.spec import EMBEDDING_DIM
from rl_pd.envs import PartDecompositionEnv


DEFAULT_GNN_CHECKPOINT = (
    ROOT
    / "observation"
    / "outputs"
    / "gnn_checkpoints_full_v2"
    / "part_decomp_gnn_epoch_050.pt"
)
AIRPLANE_SYNSET = "02691156"


def _from_wsl_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    if os.name == "nt" and len(normalized) > 7 and normalized.startswith("/mnt/") and normalized[5].isalpha() and normalized[6] == "/":
        drive = normalized[5].upper()
        rest = normalized[7:].replace("/", "\\")
        return f"{drive}:\\{rest}"
    if os.name != "nt" and len(normalized) > 2 and normalized[1] == ":" and normalized[0].isalpha():
        drive = normalized[0].lower()
        rest = normalized[2:].lstrip("/")
        return f"/mnt/{drive}/{rest}"
    return path


def _as_abs(path: str | Path) -> str:
    normalized = _from_wsl_path(str(path))
    p = Path(normalized)
    return str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())


def _parse_devices(value: str | Sequence[str] | None) -> List[str]:
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_net_arch(value: str | Sequence[int | str]) -> List[int]:
    if isinstance(value, str):
        return [int(item) for item in value.split(",") if item.strip()]
    return [int(item) for item in value]


def _normalize_config_key(key: str) -> str:
    return key.strip().replace("-", "_")


_CONFIG_DESTS = {
    "run_name",
    "dataset_json",
    "category_dataset",
    "num_models",
    "mesh_paths",
    "n_envs",
    "timesteps",
    "seed",
    "max_episode_steps",
    "target_parts",
    "action_mode",
    "observation_mode",
    "min_child_faces",
    "target_diagonal_ratio",
    "enable_split_reward",
    "split_success_reward",
    "split_failure_penalty",
    "enable_no_split_penalty",
    "no_split_penalty",
    "enable_time_penalty",
    "time_penalty",
    "enable_size_progress_reward",
    "size_progress_reward_weight",
    "min_size_progress_for_reward",
    "enable_printability_reward",
    "printability_weight",
    "enable_am_reward",
    "am_weight",
    "enable_am_overhang",
    "enable_am_concavity",
    "enable_am_roughness",
    "enable_semantic_reward",
    "semantic_weight",
    "enable_terminal_result_reward",
    "success_bonus",
    "failure_terminal_penalty",
    "enable_origin_reward",
    "success_min_parts",
    "success_max_parts",
    "success_min_quality",
    "success_min_semantic",
    "no_semantic",
    "semantic_category",
    "semantic_weight",
    "semantic_cache_dir",
    "use_point_m2ae",
    "no_build_orientation",
    "no_gnn",
    "gnn_checkpoint",
    "gnn_device",
    "gnn_hidden",
    "gnn_layers",
    "env_cuda_devices",
    "policy_device",
    "learning_rate",
    "batch_size",
    "buffer_size",
    "learning_starts",
    "train_freq",
    "gradient_steps",
    "tau",
    "gamma",
    "net_arch",
    "save_freq",
    "resume_from",
    "resume_replay_buffer",
    "new_run_on_resume",
    "no_load_replay_buffer",
    "save_replay_buffer",
    "subproc_start_method",
    "no_worker_logs",
    "show_decomposition_logs",
    "curriculum_stage",
    "curriculum_target_successful_splits",
    "curriculum_max_attempts",
    "curriculum_max_consecutive_failures",
    "origin_inside_reward",
    "outside_distance_weight",
}

_CONFIG_ALIASES = {
    "gnn_checkpoint_path": "gnn_checkpoint",
}

_CONFIG_INVERTED_BOOLEANS = {
    "enable_semantic": "no_semantic",
    "use_build_orientation": "no_build_orientation",
    "suppress_decomposition_logs": "show_decomposition_logs",
    "resume_in_place": "new_run_on_resume",
}


def _load_training_config(path_value: str | Path) -> Dict[str, Any]:
    path = Path(_as_abs(path_value))
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except Exception as exc:
            raise RuntimeError("PyYAML is required to read YAML training configs") from exc
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported training config extension: {path.suffix}")

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Training config must be a JSON/YAML object: {path}")
    return data


def _assign_config_default(
    defaults: Dict[str, Any],
    *,
    source: str,
    key: str,
    value: Any,
) -> None:
    normalized = _normalize_config_key(key)
    if normalized in _CONFIG_INVERTED_BOOLEANS:
        defaults[_CONFIG_INVERTED_BOOLEANS[normalized]] = not bool(value)
        return
    dest = _CONFIG_ALIASES.get(normalized, normalized)
    if dest not in _CONFIG_DESTS:
        raise ValueError(f"Unsupported training config key '{source}.{key}'")
    defaults[dest] = value


def _defaults_from_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {}
    nested_sections = {"run", "data", "env", "reward", "semantic", "gnn", "training", "runtime"}
    metadata_keys = {"source_config"}
    for key, value in config.items():
        normalized = _normalize_config_key(key)
        if normalized in metadata_keys:
            continue
        if normalized in nested_sections:
            if not isinstance(value, dict):
                raise ValueError(f"Training config section '{key}' must be an object")
            for child_key, child_value in value.items():
                _assign_config_default(defaults, source=key, key=child_key, value=child_value)
            continue
        _assign_config_default(defaults, source="top", key=key, value=value)
    return defaults


def _resolve_resume_checkpoint(value: str | None) -> str | None:
    if not value:
        return None
    if value.lower() == "latest":
        candidates = list((ROOT / "rl_pd" / "outputs").glob("**/models/*.zip"))
        if not candidates:
            raise FileNotFoundError("No checkpoint zip files found under rl_pd/outputs")
        return str(max(candidates, key=lambda p: p.stat().st_mtime).resolve())

    path = Path(_as_abs(value))
    if path.is_dir():
        candidates = list(path.glob("*.zip"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint zip files found in {path}")
        return str(max(candidates, key=lambda p: p.stat().st_mtime).resolve())
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return str(path.resolve())


def _resolve_replay_buffer_path(
    checkpoint_path: str | None,
    explicit_path: str | None,
    *,
    auto: bool,
) -> str | None:
    if explicit_path:
        path = Path(_as_abs(explicit_path))
        if not path.is_file():
            raise FileNotFoundError(f"Replay buffer not found: {path}")
        return str(path.resolve())
    if not checkpoint_path or not auto:
        return None

    checkpoint = Path(checkpoint_path)
    model_dir = checkpoint.parent
    candidates: List[Path] = []
    stem = checkpoint.stem
    prefix = "new_decomp_sac_"
    if stem.startswith(prefix):
        suffix = stem[len(prefix) :]
        candidates.append(model_dir / f"new_decomp_sac_replay_buffer_{suffix}.pkl")
    candidates.extend(sorted(model_dir.glob("*replay_buffer*.pkl")))
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        return None
    return str(max(existing, key=lambda p: p.stat().st_mtime).resolve())


def _latest_tensorboard_step(log_dir: Path, tags: Sequence[str]) -> int:
    if not log_dir.exists():
        return 0
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
        accumulator.Reload()
        scalar_tags = set(accumulator.Tags().get("scalars", []))
        latest = 0
        for tag in tags:
            if tag not in scalar_tags:
                continue
            for event in accumulator.Scalars(tag):
                latest = max(latest, int(event.step))
        return latest
    except Exception:
        return 0


def _load_paths_from_json(dataset_json: str | None, num_models: int) -> List[str]:
    if not dataset_json:
        return []
    path = Path(_as_abs(dataset_json))
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        details = data
    else:
        details = (
            data.get("test_config", {}).get("model_details")
            or data.get("model_details")
            or data.get("models")
            or []
        )
    paths: List[str] = []
    for row in details:
        mesh_path = (
            row.get("path")
            or row.get("mesh")
            or row.get("mesh_path")
            if isinstance(row, dict)
            else row
        )
        if not mesh_path:
            continue
        paths.append(_as_abs(mesh_path))
    return paths[:num_models] if num_models > 0 else paths


def _scan_category(category_dataset: str | None, num_models: int) -> List[str]:
    if category_dataset not in {None, "airplane", "Airplane"}:
        raise ValueError(f"Unsupported category dataset: {category_dataset}")
    root = ROOT / "ShapeNetCore_single_component" / AIRPLANE_SYNSET
    paths = sorted(root.glob("*/model_watertight.obj"))
    if num_models > 0:
        paths = paths[:num_models]
    return [str(path.resolve()) for path in paths]


def resolve_mesh_paths(args: argparse.Namespace) -> List[str]:
    config_mesh_paths = getattr(args, "mesh_paths", None)
    if config_mesh_paths:
        paths = [_as_abs(path) for path in config_mesh_paths]
    else:
        paths = _load_paths_from_json(args.dataset_json, args.num_models)
    if not paths:
        paths = _scan_category(args.category_dataset, args.num_models)
    existing = [path for path in paths if Path(path).is_file()]
    missing = sorted(set(paths) - set(existing))
    if missing:
        raise FileNotFoundError(f"Missing mesh paths: {missing[:3]}")
    if not existing:
        raise FileNotFoundError("No training meshes found")
    return existing


def _redirect_worker_output(log_dir: str | None, rank: int) -> None:
    if not log_dir:
        return
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / f"env_{rank}.log"
    handle = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
    sys.stdout = handle
    sys.stderr = handle
    sys._rl_pd_worker_log = handle  # type: ignore[attr-defined]


def make_env_fn(
    rank: int,
    mesh_paths: Sequence[str],
    env_kwargs: Dict[str, Any],
    worker_log_dir: str | None,
):
    def _init():
        _redirect_worker_output(worker_log_dir, rank)
        return PartDecompositionEnv(mesh_paths, rank=rank, **env_kwargs)

    return _init


def _legacy_reinforcement_path() -> Path:
    return ROOT / "pointmae" / "pointmae" / "pointmae" / "reinforcement_pd"


def precompute_semantic_cache(
    mesh_paths: Sequence[str],
    *,
    cache_dir: str | None,
    category: str,
    semantic_weight: float,
) -> None:
    if not cache_dir:
        return
    legacy_dir = _legacy_reinforcement_path()
    if str(legacy_dir) not in sys.path:
        sys.path.insert(0, str(legacy_dir))
    try:
        import torch
        from semantic_reward_integration import SemanticRewardManager
    except Exception as exc:
        raise RuntimeError("semantic cache precompute setup failed") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    manager = SemanticRewardManager(
        category=category,
        device=device,
        semantic_weight=semantic_weight,
        cache_dir=cache_dir,
    )
    print(f"\nSemantic cache precompute: {cache_dir}")
    for i, mesh_path in enumerate(mesh_paths, start=1):
        print(f"  [{i}/{len(mesh_paths)}] {mesh_path}")
        try:
            mesh = trimesh.load(mesh_path, process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            manager.initialize_episode(mesh, seed=0, mesh_id=mesh_path)
        except Exception as exc:
            raise RuntimeError(f"semantic cache failed for {mesh_path}") from exc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class GraphFeatureExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        *,
        gnn_hidden: int = 256,
        gnn_layers: int = 3,
    ):
        global_dim = int(observation_space["global_features"].shape[0])
        super().__init__(observation_space, features_dim=2 * EMBEDDING_DIM + global_dim)
        self.gnn = PartDecompGNN(hidden=gnn_hidden, num_layers=gnn_layers)
        self.global_dim = global_dim

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        node_features = observations["node_features"].float()
        node_mask = observations["node_mask"].float() > 0.5
        edge_index = observations["edge_index"].long()
        edge_attr = observations["edge_attr"].float()
        edge_mask = observations["edge_mask"].float() > 0.5
        selected = observations["selected_node_index"].long().view(-1)
        global_features = observations["global_features"].float()

        batch_features: List[torch.Tensor] = []
        batch_size = int(node_features.shape[0])
        for batch_idx in range(batch_size):
            n_nodes = int(node_mask[batch_idx].sum().item())
            if n_nodes <= 0:
                zero = node_features.new_zeros(EMBEDDING_DIM)
                batch_features.append(torch.cat([zero, zero, global_features[batch_idx]], dim=-1))
                continue

            x = node_features[batch_idx, :n_nodes]
            valid_edges = edge_mask[batch_idx]
            if bool(valid_edges.any()):
                ei = edge_index[batch_idx, :, valid_edges]
                ea = edge_attr[batch_idx, valid_edges]
                in_range = (ei[0] < n_nodes) & (ei[1] < n_nodes)
                ei = ei[:, in_range]
                ea = ea[in_range]
            else:
                ei = torch.zeros((2, 0), dtype=torch.long, device=x.device)
                ea = torch.zeros((0, 6), dtype=x.dtype, device=x.device)

            h = self.gnn(x, ei, ea)
            selected_idx = int(torch.clamp(selected[batch_idx], 0, n_nodes - 1).item())
            selected_raw = x[selected_idx]
            graph_h = h.max(dim=0).values
            batch_features.append(torch.cat([selected_raw, graph_h, global_features[batch_idx]], dim=-1))

        return torch.stack(batch_features, dim=0)


class EpisodeMetricsCallback(BaseCallback):
    def __init__(
        self,
        episode_log_dir: str | Path | None = None,
        *,
        episode_start: int = 0,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.episode_count = int(episode_start)
        self.episode_log_dir = Path(episode_log_dir) if episode_log_dir else None
        self.episode_writer: SummaryWriter | None = None

    def _on_training_start(self) -> None:
        if self.episode_log_dir is not None:
            self.episode_log_dir.mkdir(parents=True, exist_ok=True)
            self.episode_writer = SummaryWriter(log_dir=str(self.episode_log_dir))

    def _write_episode_scalar(self, tag: str, value: Any) -> None:
        if self.episode_writer is None:
            return
        scalar = float(value)
        if np.isfinite(scalar):
            self.episode_writer.add_scalar(tag, scalar, self.episode_count)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for info, done in zip(infos, dones):
            if not done:
                continue
            self.episode_count += 1
            for key, tag in {
                "episode_reward": "episode/reward_total",
                "success": "episode/success",
                "failure": "episode/failure",
                "num_parts": "episode/num_parts",
                "step": "episode/num_steps",
                "terminated_by_time": "episode/terminated_by_time",
                "terminated_by_success": "episode/terminated_by_success",
                "missing_splits": "episode/missing_splits",
                "split_efficiency": "episode/split_efficiency",
                "episode_split_success_count": "split/success_count",
                "episode_effective_split_success_count": "split/effective_success_count",
                "episode_split_failure_count": "split/failure_count",
                "episode_reward_split": "reward/split_total",
                "episode_reward_no_split": "reward/no_split_total",
                "episode_reward_time": "reward/time_total",
                "episode_reward_size_progress": "reward/size_progress_total",
                "episode_reward_terminal": "reward/terminal_total",
                "reward_printability": "reward/P_printability",
                "reward_am": "reward/A_am",
                "reward_semantic": "reward/S_sem",
                "reward_terminal_raw": "reward/terminal_raw",
                "reward_final": "reward/final_step",
                "reward_no_split": "reward/no_split",
                "reward_size_progress": "reward/size_progress",
                "effective_split_success": "split/effective_success",
                "physical_split_success": "split/physical_success",
                "reward_success_bonus": "reward/success_bonus",
                "reward_part_count": "reward/part_count",
                "hit_printability_threshold": "episode/hit_printability_threshold",
                "hit_printability_success": "episode/hit_printability_success",
                "selected_part_diag": "split/selected_part_diag",
                "max_part_diag": "split/max_part_diag",
                "selected_is_largest": "split/selected_is_largest",
                "size_progress": "split/size_progress",
                "size_progress_before": "split/size_progress_before",
                "size_progress_after": "split/size_progress_after",
                "size_progress_threshold": "split/size_progress_threshold",
                "size_progress_meets_threshold": "split/size_progress_meets_threshold",
                "printable_ratio": "printability/printable_ratio",
                "am_score": "am/total",
                "am_overhang_score": "am/overhang",
                "am_concavity_score": "am/concavity",
                "am_roughness_score": "am/roughness",
                "am_overhang_raw": "am/overhang_raw",
                "am_concavity_raw": "am/concavity_raw",
                "am_roughness_raw": "am/roughness_raw",
                "am_orientation_success": "am/orientation_success",
                "semantic_score": "sem/total",
                "semantic_part_score": "sem/part",
                "semantic_label_score": "sem/label",
                "reward_origin": "reward/origin",
                "origin_is_valid": "origin/is_valid",
                "origin_outside_distance": "origin/outside_distance",
                "origin_outside_distance_normalized": "origin/outside_distance_normalized",
                "curriculum_successful_splits": "curriculum/successful_splits",
                "curriculum_remaining_successful_splits": "curriculum/remaining_successful_splits",
                "curriculum_target_successful_splits": "curriculum/target_successful_splits",
                "curriculum_max_attempts": "curriculum/max_attempts",
                "curriculum_consecutive_failures": "curriculum/consecutive_failures",
            }.items():
                if key in info:
                    self.logger.record(tag, float(info[key]))
                    self._write_episode_scalar(tag, info[key])
            self.logger.record("episode/count", float(self.episode_count))
            self._write_episode_scalar("episode/count", self.episode_count)
            self._write_episode_scalar("episode/global_timestep", self.num_timesteps)
            self.logger.dump(self.num_timesteps)
        return True

    def _on_training_end(self) -> None:
        if self.episode_writer is not None:
            self.episode_writer.flush()
            self.episode_writer.close()
            self.episode_writer = None


def build_model(args: argparse.Namespace, envs) -> SAC:
    net_arch = _parse_net_arch(args.net_arch)
    policy_kwargs: Dict[str, Any] = {"net_arch": net_arch}
    policy_name = "MlpPolicy"
    if args.observation_mode == "graph_e2e":
        policy_name = "MultiInputPolicy"
        policy_kwargs.update(
            {
                "features_extractor_class": GraphFeatureExtractor,
                "features_extractor_kwargs": {
                    "gnn_hidden": args.gnn_hidden,
                    "gnn_layers": args.gnn_layers,
                },
            }
        )
    return SAC(
        policy_name,
        envs,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        tau=args.tau,
        gamma=args.gamma,
        train_freq=(args.train_freq, "step"),
        gradient_steps=args.gradient_steps,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(args.output_dir / "tensorboard"),
        verbose=1,
        seed=args.seed,
        device=args.policy_device,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dataset-json", default=None)
    parser.add_argument("--category-dataset", default="airplane")
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--n-envs", type=int, default=10)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-episode-steps", type=int, default=18)
    parser.add_argument("--target-parts", type=int, default=19)
    parser.add_argument("--action-mode", choices=["normal", "origin_normal"], default="origin_normal")
    parser.add_argument("--observation-mode", choices=["flat", "graph_e2e"], default="graph_e2e")
    parser.add_argument("--min-child-faces", type=int, default=10)
    parser.add_argument("--target-diagonal-ratio", type=float, default=0.5)
    parser.add_argument("--enable-split-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--split-success-reward", type=float, default=0.0)
    parser.add_argument("--split-failure-penalty", type=float, default=-0.2)
    parser.add_argument("--enable-no-split-penalty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-split-penalty", type=float, default=-0.3)
    parser.add_argument("--enable-time-penalty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--time-penalty", type=float, default=0.01)
    parser.add_argument("--enable-size-progress-reward", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--size-progress-reward-weight", type=float, default=0.0)
    parser.add_argument("--min-size-progress-for-reward", type=float, default=0.0)
    parser.add_argument("--enable-printability-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--printability-weight", type=float, default=10.0)
    parser.add_argument("--enable-am-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--am-weight", type=float, default=10.0)
    parser.add_argument("--enable-am-overhang", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-am-concavity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-am-roughness", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-semantic-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-terminal-result-reward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--success-bonus", type=float, default=10.0)
    parser.add_argument("--failure-terminal-penalty", type=float, default=-10.0)
    parser.add_argument("--success-min-parts", type=int, default=2)
    parser.add_argument("--success-max-parts", type=int, default=None)
    parser.add_argument("--success-min-quality", type=float, default=0.0)
    parser.add_argument("--success-min-semantic", type=float, default=0.0)
    parser.add_argument("--no-semantic", action="store_true")
    parser.add_argument("--semantic-category", default="Chair")
    parser.add_argument("--semantic-weight", type=float, default=10.0)
    parser.add_argument("--semantic-cache-dir", default=str(ROOT / "rl_pd" / "semantic_cache_chair5"))
    parser.add_argument("--use-point-m2ae", dest="use_point_m2ae", action="store_true", default=True)
    parser.add_argument("--no-point-m2ae", dest="use_point_m2ae", action="store_false")
    parser.add_argument("--no-build-orientation", action="store_true")
    parser.add_argument("--no-gnn", action="store_true")
    parser.add_argument("--gnn-checkpoint", default=str(DEFAULT_GNN_CHECKPOINT))
    parser.add_argument("--gnn-device", default=None)
    parser.add_argument("--gnn-hidden", type=int, default=256)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--env-cuda-devices", default=None)
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--train-freq", type=int, default=1)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--net-arch", default="512,512,256")
    parser.add_argument("--save-freq", type=int, default=5_000)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--resume-replay-buffer", default=None)
    parser.add_argument("--new-run-on-resume", action="store_true")
    parser.add_argument("--no-load-replay-buffer", action="store_true")
    parser.add_argument("--save-replay-buffer", action="store_true")
    parser.add_argument("--subproc-start-method", default="spawn")
    parser.add_argument("--no-worker-logs", action="store_true")
    parser.add_argument("--show-decomposition-logs", action="store_true")
    parser.add_argument(
        "--curriculum-stage",
        choices=["split_validity", "full"],
        default="full",
    )
    parser.add_argument("--curriculum-target-successful-splits", type=int, default=3)
    parser.add_argument("--curriculum-max-attempts", type=int, default=10)
    parser.add_argument("--curriculum-max-consecutive-failures", type=int, default=5)
    parser.add_argument("--origin-inside-reward", type=float, default=0.2)
    parser.add_argument("--outside-distance-weight", type=float, default=1.0)
    parser.add_argument("--enable-origin-reward", action=argparse.BooleanOptionalAction, default=True)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)

    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=None)
    config_args, _ = config_parser.parse_known_args(argv)

    config_defaults: Dict[str, Any] = {}
    if config_args.config:
        config = _load_training_config(config_args.config)
        config_defaults = _defaults_from_training_config(config)

    parser = _build_parser()
    if config_defaults:
        parser.set_defaults(**config_defaults)
    args = parser.parse_args(argv)
    if args.config:
        args.config = str(Path(_as_abs(args.config)).resolve())
    if not args.run_name:
        parser.error("--run-name is required unless it is provided by --config")
    if not hasattr(args, "mesh_paths"):
        args.mesh_paths = None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.run_timestamp = timestamp
    args.output_dir = ROOT / "rl_pd" / "outputs" / f"{args.run_name}_{timestamp}"
    return args


def main() -> int:
    args = parse_args()
    mesh_paths = resolve_mesh_paths(args)
    resume_checkpoint = _resolve_resume_checkpoint(args.resume_from)
    if resume_checkpoint and not args.new_run_on_resume:
        args.output_dir = Path(resume_checkpoint).resolve().parent.parent
    resume_replay_buffer = _resolve_replay_buffer_path(
        resume_checkpoint,
        args.resume_replay_buffer,
        auto=not args.no_load_replay_buffer,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    worker_log_dir = None if args.no_worker_logs else str(args.output_dir / "worker_logs")
    if worker_log_dir:
        Path(worker_log_dir).mkdir(parents=True, exist_ok=True)

    semantic_enabled = (
        not args.no_semantic
        and args.enable_semantic_reward
        and args.curriculum_stage != "split_validity"
    )
    semantic_cache_dir = _as_abs(args.semantic_cache_dir) if args.semantic_cache_dir else None
    if semantic_enabled and semantic_cache_dir:
        precompute_semantic_cache(
            mesh_paths,
            cache_dir=semantic_cache_dir,
            category=args.semantic_category,
            semantic_weight=args.semantic_weight,
        )

    gnn_checkpoint = None
    if args.observation_mode != "graph_e2e" and not args.no_gnn and args.gnn_checkpoint:
        gnn_checkpoint = _as_abs(args.gnn_checkpoint)
        if not Path(gnn_checkpoint).is_file():
            raise FileNotFoundError(f"GNN checkpoint missing: {gnn_checkpoint}")

    env_kwargs: Dict[str, Any] = {
        "max_episode_steps": args.max_episode_steps,
        "target_parts": args.target_parts,
        "action_mode": args.action_mode,
        "observation_mode": args.observation_mode,
        "min_child_faces": args.min_child_faces,
        "target_diagonal_ratio": args.target_diagonal_ratio,
        "enable_split_reward": args.enable_split_reward,
        "split_success_reward": args.split_success_reward,
        "split_failure_penalty": args.split_failure_penalty,
        "enable_no_split_penalty": args.enable_no_split_penalty,
        "no_split_penalty": args.no_split_penalty,
        "enable_time_penalty": args.enable_time_penalty,
        "time_penalty": args.time_penalty,
        "enable_size_progress_reward": args.enable_size_progress_reward,
        "size_progress_reward_weight": args.size_progress_reward_weight,
        "min_size_progress_for_reward": args.min_size_progress_for_reward,
        "enable_printability_reward": args.enable_printability_reward,
        "printability_weight": args.printability_weight,
        "enable_am_reward": args.enable_am_reward,
        "am_weight": args.am_weight,
        "enable_am_overhang": args.enable_am_overhang,
        "enable_am_concavity": args.enable_am_concavity,
        "enable_am_roughness": args.enable_am_roughness,
        "enable_semantic_reward": args.enable_semantic_reward,
        "enable_terminal_result_reward": args.enable_terminal_result_reward,
        "success_bonus": args.success_bonus,
        "failure_terminal_penalty": args.failure_terminal_penalty,
        "success_min_parts": args.success_min_parts,
        "success_max_parts": args.success_max_parts,
        "success_min_quality": args.success_min_quality,
        "success_min_semantic": args.success_min_semantic,
        "enable_semantic": semantic_enabled,
        "semantic_category": args.semantic_category,
        "semantic_weight": args.semantic_weight,
        "semantic_cache_dir": semantic_cache_dir,
        "use_point_m2ae": args.use_point_m2ae,
        "use_build_orientation": not args.no_build_orientation,
        "gnn_checkpoint_path": gnn_checkpoint,
        "gnn_device": args.gnn_device,
        "env_cuda_devices": _parse_devices(args.env_cuda_devices),
        "suppress_decomposition_logs": not args.show_decomposition_logs,
        "curriculum_stage": args.curriculum_stage,
        "curriculum_target_successful_splits": args.curriculum_target_successful_splits,
        "curriculum_max_attempts": args.curriculum_max_attempts,
        "curriculum_max_consecutive_failures": args.curriculum_max_consecutive_failures,
        "origin_inside_reward": args.origin_inside_reward,
        "outside_distance_weight": args.outside_distance_weight,
        "enable_origin_reward": args.enable_origin_reward,
    }

    run_config = {
        "source_config": args.config,
        "run_name": args.run_name,
        "mesh_paths": mesh_paths,
        "env": env_kwargs,
        "training": {
            "n_envs": args.n_envs,
            "timesteps": args.timesteps,
            "seed": args.seed,
            "save_freq": args.save_freq,
            "batch_size": args.batch_size,
            "buffer_size": args.buffer_size,
            "learning_starts": args.learning_starts,
            "learning_rate": args.learning_rate,
            "train_freq": args.train_freq,
            "gradient_steps": args.gradient_steps,
            "tau": args.tau,
            "gamma": args.gamma,
            "policy_device": args.policy_device,
            "net_arch": args.net_arch,
            "observation_mode": args.observation_mode,
            "gnn_hidden": args.gnn_hidden,
            "gnn_layers": args.gnn_layers,
            "resume_from": resume_checkpoint,
            "resume_replay_buffer": resume_replay_buffer,
            "resume_in_place": bool(resume_checkpoint and not args.new_run_on_resume),
            "save_replay_buffer": args.save_replay_buffer,
            "subproc_start_method": args.subproc_start_method,
            "no_worker_logs": args.no_worker_logs,
            "show_decomposition_logs": args.show_decomposition_logs,
        },
    }
    config_name = (
        f"run_config_resume_{args.run_timestamp}.json"
        if resume_checkpoint and not args.new_run_on_resume
        else "run_config.json"
    )
    (args.output_dir / config_name).write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    print("\nNew decomposition SAC training")
    print(f"  output: {args.output_dir}")
    print(f"  meshes: {len(mesh_paths)}")
    print(f"  envs: {args.n_envs} ({'SubprocVecEnv' if args.n_envs > 1 else 'DummyVecEnv'})")
    print(f"  action_mode: {args.action_mode}")
    print(f"  observation_mode: {args.observation_mode}")
    print(f"  semantic: {semantic_enabled}, cache={semantic_cache_dir}")
    print(f"  build_orientation_terminal_only: {not args.no_build_orientation}")
    print(f"  point_m2ae: {args.use_point_m2ae}")
    if resume_checkpoint:
        print(f"  resume_from: {resume_checkpoint}")
        print(f"  resume_replay_buffer: {resume_replay_buffer or 'not found'}")
    print(
        "  gnn: "
        + (
            f"policy-side trainable hidden={args.gnn_hidden} layers={args.gnn_layers}"
            if args.observation_mode == "graph_e2e"
            else f"env-side checkpoint={gnn_checkpoint}"
        )
    )

    env_fns = [
        make_env_fn(i, mesh_paths, env_kwargs, worker_log_dir)
        for i in range(args.n_envs)
    ]
    if args.n_envs > 1:
        envs = SubprocVecEnv(env_fns, start_method=args.subproc_start_method)
    else:
        envs = DummyVecEnv(env_fns)

    checkpoint = CheckpointCallback(
        save_freq=max(1, args.save_freq // max(1, args.n_envs)),
        save_path=str(model_dir),
        name_prefix="new_decomp_sac",
        save_replay_buffer=args.save_replay_buffer,
    )
    episode_log_dir = args.output_dir / "tensorboard" / "EPISODE_1"
    episode_start = (
        _latest_tensorboard_step(episode_log_dir, ["episode/count", "episode/reward_total"])
        if resume_checkpoint and not args.new_run_on_resume
        else 0
    )
    callbacks = CallbackList(
        [
            checkpoint,
            EpisodeMetricsCallback(episode_log_dir, episode_start=episode_start),
        ]
    )
    if resume_checkpoint:
        model = SAC.load(
            resume_checkpoint,
            env=envs,
            device=args.policy_device,
            tensorboard_log=str(args.output_dir / "tensorboard"),
        )
        model.verbose = 1
        if resume_replay_buffer:
            model.load_replay_buffer(resume_replay_buffer)
            model.learning_starts = 0
        else:
            model.learning_starts = args.learning_starts
        print(f"  loaded_timesteps: {model.num_timesteps}")
        print(f"  loaded_episode_count: {episode_start}")
        print(f"  replay_buffer_loaded: {bool(resume_replay_buffer)}")
    else:
        model = build_model(args, envs)

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=10,
            progress_bar=True,
            reset_num_timesteps=resume_checkpoint is None,
        )
        model.save(str(model_dir / "final_model"))
        print(f"\nSaved final model: {model_dir / 'final_model.zip'}")
    except KeyboardInterrupt:
        interrupted = model_dir / "interrupted_model"
        model.save(str(interrupted))
        print(f"\nInterrupted. Saved model: {interrupted.with_suffix('.zip')}")
        return 130
    finally:
        with contextlib.suppress(Exception):
            envs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
