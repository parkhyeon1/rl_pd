"""Gymnasium environment for the new rl_pd decomposition backend."""

from __future__ import annotations

import contextlib
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
import trimesh
from gymnasium import spaces

from observation import PartGraphState, build_compact_observation
from observation.spec import EMBEDDING_DIM, OBSERVATION_DIM
from observation.split_policy import part_aabb_diagonal
from rl_pd.engine import DEFAULT_GEOM_OPTS, split_mesh_plane


GnnForward = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
SEMANTIC_LABEL_COUNTS = {
    "Airplane": 4,
    "Chair": 4,
    "Car": 4,
    "Table": 3,
}


@dataclass
class PartEntry:
    part_id: str
    mesh: trimesh.Trimesh


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_mesh(path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type from {path!s}: {type(mesh)!r}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh: {path!s}")
    return mesh.copy()


def _valid_child_mesh(mesh: trimesh.Trimesh, min_faces: int) -> bool:
    if len(mesh.faces) < min_faces:
        return False
    if not np.all(np.isfinite(mesh.bounds)):
        return False
    return True


def _valid_component_count(mesh: trimesh.Trimesh, min_faces: int) -> int:
    candidate = mesh.copy()
    with contextlib.suppress(Exception):
        candidate.merge_vertices()
    with contextlib.suppress(Exception):
        candidate.remove_unreferenced_vertices()
    components = candidate.split(only_watertight=False)
    return sum(1 for component in components if _valid_child_mesh(component, min_faces))


def _safe_unit(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    out = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(out))
    if norm < 1e-8 or not np.isfinite(norm):
        out = np.asarray(fallback, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(out))
    return out / max(norm, 1e-8)


def _longest_axis_normal(mesh: trimesh.Trimesh) -> np.ndarray:
    size = mesh.bounds[1] - mesh.bounds[0]
    normal = np.zeros(3, dtype=np.float64)
    normal[int(np.argmax(size))] = 1.0
    return normal


def _convex_volume(mesh: trimesh.Trimesh) -> float:
    try:
        from scipy.spatial import ConvexHull

        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if vertices.shape[0] < 4:
            return abs(float(mesh.volume))
        return max(float(ConvexHull(vertices).volume), abs(float(mesh.volume)))
    except Exception:
        try:
            return max(float(mesh.convex_hull.volume), abs(float(mesh.volume)))
        except Exception:
            return abs(float(mesh.volume))


class PartDecompositionEnv(gym.Env):
    """
    RL environment using ``rl_pd.engine.split_mesh_plane``.

    In ``origin_normal`` mode the policy controls the plane origin as a
    normalized position in the selected part AABB, plus the plane normal.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        mesh_paths: Sequence[str | Path],
        *,
        max_episode_steps: int = 15,
        target_parts: int = 16,
        action_mode: str = "normal",
        min_child_faces: int = 10,
        target_diagonal_ratio: float = 0.5,
        split_success_reward: float = 0.0,
        split_failure_penalty: float = -0.2,
        no_split_penalty: float = -0.3,
        time_penalty: float = 0.01,
        size_progress_reward_weight: float = 0.0,
        min_size_progress_for_reward: float = 0.0,
        size_deviation_reward_weight: float = 0.0,
        terminal_missing_part_penalty: float = 0.0,
        success_bonus: float = 10.0,
        step_efficiency_multiplier: float = 0.5,
        reward_separation_margin: float = 1.0,
        failure_terminal_penalty: float | None = None,
        quality_weight: float = 0.0,
        enable_semantic: bool = True,
        semantic_category: str = "Airplane",
        semantic_weight: float = 10.0,
        success_min_parts: int = 2,
        success_max_parts: int | None = None,
        success_min_quality: float = 0.0,
        success_min_semantic: float = 0.0,
        terminal_over_split_penalty: float = 0.75,
        semantic_cache_dir: str | Path | None = None,
        use_point_m2ae: bool = False,
        use_build_orientation: bool = True,
        observation_mode: str = "flat",
        gnn_checkpoint_path: str | Path | None = None,
        gnn_device: str | None = None,
        env_cuda_devices: Sequence[str | int] | None = None,
        rank: int = 0,
        suppress_decomposition_logs: bool = True,
    ) -> None:
        super().__init__()
        if not mesh_paths:
            raise ValueError("PartDecompositionEnv requires at least one mesh path")
        if action_mode not in {"normal", "origin_normal"}:
            raise ValueError("action_mode must be 'normal' or 'origin_normal'")
        if observation_mode not in {"flat", "graph_e2e"}:
            raise ValueError("observation_mode must be 'flat' or 'graph_e2e'")

        self.mesh_paths = [str(Path(p).resolve()) for p in mesh_paths]
        self.max_episode_steps = int(max_episode_steps)
        self.target_parts = int(target_parts)
        self.action_mode = action_mode
        self.min_child_faces = int(min_child_faces)
        self.target_diagonal_ratio = float(target_diagonal_ratio)
        self.split_success_reward = float(split_success_reward)
        self.split_failure_penalty = float(split_failure_penalty)
        self.no_split_penalty = float(no_split_penalty)
        self.time_penalty = float(time_penalty)
        self.size_progress_reward_weight = float(size_progress_reward_weight)
        self.min_size_progress_for_reward = float(min_size_progress_for_reward)
        self.size_deviation_reward_weight = float(size_deviation_reward_weight)
        self.terminal_missing_part_penalty = float(terminal_missing_part_penalty)
        self.success_bonus = float(success_bonus)
        self.step_efficiency_multiplier = float(step_efficiency_multiplier)
        self.reward_separation_margin = float(reward_separation_margin)
        self.failure_terminal_penalty = (
            float(failure_terminal_penalty)
            if failure_terminal_penalty is not None
            else None
        )
        self.quality_weight = float(quality_weight)
        self.enable_semantic = bool(enable_semantic)
        self.semantic_category = semantic_category
        self.semantic_weight = float(semantic_weight)
        self.success_min_parts = int(success_min_parts)
        self.success_max_parts = (
            int(success_max_parts)
            if success_max_parts is not None
            else None
        )
        self.success_min_quality = float(success_min_quality)
        self.success_min_semantic = float(success_min_semantic)
        self.terminal_over_split_penalty = float(terminal_over_split_penalty)
        self.semantic_cache_dir = str(semantic_cache_dir) if semantic_cache_dir else None
        self.use_point_m2ae = bool(use_point_m2ae)
        self.use_build_orientation = bool(use_build_orientation)
        self.observation_mode = observation_mode
        self.rank = int(rank)
        self.suppress_decomposition_logs = bool(suppress_decomposition_logs)
        self.max_graph_parts = self.max_episode_steps + 1
        self.max_graph_edges = self.max_graph_parts * (self.max_graph_parts - 1)
        self.global_feature_dim = 5

        if action_mode == "normal":
            self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        else:
            low = np.array([0.0, 0.0, 0.0, -1.0, -1.0, -1.0], dtype=np.float32)
            high = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
            self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        if self.observation_mode == "flat":
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(OBSERVATION_DIM,),
                dtype=np.float32,
            )
        else:
            self.observation_space = spaces.Dict(
                {
                    "node_features": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self.max_graph_parts, EMBEDDING_DIM),
                        dtype=np.float32,
                    ),
                    "node_mask": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(self.max_graph_parts,),
                        dtype=np.float32,
                    ),
                    "edge_index": spaces.Box(
                        low=0,
                        high=max(0, self.max_graph_parts - 1),
                        shape=(2, self.max_graph_edges),
                        dtype=np.int64,
                    ),
                    "edge_attr": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self.max_graph_edges, 6),
                        dtype=np.float32,
                    ),
                    "edge_mask": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(self.max_graph_edges,),
                        dtype=np.float32,
                    ),
                    "selected_node_index": spaces.Box(
                        low=0,
                        high=max(0, self.max_graph_parts - 1),
                        shape=(1,),
                        dtype=np.int64,
                    ),
                    "global_features": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self.global_feature_dim,),
                        dtype=np.float32,
                    ),
                }
            )

        self._set_cuda_device(env_cuda_devices)
        self.gnn_forward = self._load_gnn_forward(gnn_checkpoint_path, gnn_device)
        self.semantic_manager = self._build_semantic_manager()

        self.episode_index = 0
        self.step_count = 0
        self.current_mesh_path = ""
        self.current_model_id = ""
        self.original_mesh: Optional[trimesh.Trimesh] = None
        self.original_diagonal = 1.0
        self.original_volume = 1.0
        self.original_area = 1.0
        self.original_faces = 1
        self.original_vertices = 1
        self.model_center = np.zeros(3, dtype=np.float32)
        self.model_extent = 1.0
        self.parts: List[PartEntry] = []
        self.graph = PartGraphState()
        self.episode_reward = 0.0
        self.episode_reward_split = 0.0
        self.episode_reward_no_split = 0.0
        self.episode_reward_time = 0.0
        self.episode_reward_size_progress = 0.0
        self.episode_reward_size_deviation = 0.0
        self.episode_reward_terminal = 0.0
        self.episode_split_success_count = 0
        self.episode_effective_split_success_count = 0
        self.episode_split_failure_count = 0
        self._validate_reward_bounds()

    @staticmethod
    def _default_success_max_parts(category: str) -> int | None:
        label_count = SEMANTIC_LABEL_COUNTS.get(category)
        if label_count is None:
            return None
        return label_count * 2

    def _set_cuda_device(self, env_cuda_devices: Sequence[str | int] | None) -> None:
        if not env_cuda_devices:
            return
        try:
            import torch

            devices = [str(d).replace("cuda:", "").strip() for d in env_cuda_devices]
            devices = [d for d in devices if d]
            if not devices:
                raise ValueError("env_cuda_devices was provided but no valid device ids were parsed")
            if not torch.cuda.is_available():
                raise RuntimeError("env_cuda_devices was provided but CUDA is unavailable")
            device = int(devices[self.rank % len(devices)])
            torch.cuda.set_device(device)
            os.environ["RL_PD_ENV_CUDA_DEVICE"] = str(device)
        except Exception as exc:  # pragma: no cover - optional CUDA path
            raise RuntimeError(f"env rank {self.rank}: failed to set CUDA device") from exc

    def _load_gnn_forward(
        self,
        checkpoint_path: str | Path | None,
        device: str | None,
    ) -> Optional[GnnForward]:
        if not checkpoint_path:
            return None
        try:
            from observation.gnn.checkpoint import load_gnn_forward

            return load_gnn_forward(checkpoint_path, device=device)
        except Exception as exc:
            raise RuntimeError(f"GNN checkpoint load failed in env rank {self.rank}") from exc

    def _build_semantic_manager(self):
        if not self.enable_semantic:
            return None
        try:
            legacy_dir = (
                _project_root()
                / "pointmae"
                / "pointmae"
                / "pointmae"
                / "reinforcement_pd"
            )
            if str(legacy_dir) not in sys.path:
                sys.path.insert(0, str(legacy_dir))
            from semantic_reward_integration import SemanticRewardManager

            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
            return SemanticRewardManager(
                category=self.semantic_category,
                device=device,
                semantic_weight=self.semantic_weight,
                cache_dir=self.semantic_cache_dir,
            )
        except Exception as exc:
            raise RuntimeError(f"semantic reward initialization failed in env rank {self.rank}") from exc

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        if "mesh_index" in options:
            mesh_index = int(options["mesh_index"]) % len(self.mesh_paths)
        else:
            mesh_index = (self.rank + self.episode_index) % len(self.mesh_paths)
        self.episode_index += 1

        self.current_mesh_path = self.mesh_paths[mesh_index]
        path = Path(self.current_mesh_path)
        self.current_model_id = path.parent.name if path.name.startswith("model") else path.stem
        self.original_mesh = _load_mesh(path)
        bounds = self.original_mesh.bounds
        size = bounds[1] - bounds[0]
        self.model_center = ((bounds[0] + bounds[1]) * 0.5).astype(np.float32)
        self.model_extent = max(float(np.max(size)), 1e-8)
        self.original_diagonal = max(float(np.linalg.norm(size)), 1e-8)
        self.original_volume = max(abs(float(self.original_mesh.volume)), 1e-12)
        self.original_area = max(float(self.original_mesh.area), 1e-12)
        self.original_faces = max(int(len(self.original_mesh.faces)), 1)
        self.original_vertices = max(int(len(self.original_mesh.vertices)), 1)

        self.step_count = 0
        self.episode_reward = 0.0
        self.episode_reward_split = 0.0
        self.episode_reward_no_split = 0.0
        self.episode_reward_time = 0.0
        self.episode_reward_size_progress = 0.0
        self.episode_reward_size_deviation = 0.0
        self.episode_reward_terminal = 0.0
        self.episode_split_success_count = 0
        self.episode_effective_split_success_count = 0
        self.episode_split_failure_count = 0
        self.parts = [PartEntry("Part_0", self.original_mesh.copy())]
        self.graph = PartGraphState()
        self.graph.reset_single_part("Part_0")
        self.graph.set_model_frame(self.model_center, self.model_extent)
        self._set_part_embedding("Part_0", self.parts[0].mesh)

        if self.semantic_manager is not None:
            try:
                self.semantic_manager.initialize_episode(
                    self.original_mesh,
                    seed=int(seed or 0),
                    mesh_id=self.current_mesh_path,
                )
            except Exception as exc:
                raise RuntimeError(f"semantic init failed in env rank {self.rank}") from exc

        obs = self._build_observation()
        info = {
            "model_id": self.current_model_id,
            "mesh_path": self.current_mesh_path,
            "num_parts": len(self.parts),
        }
        return obs, info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        self.step_count += 1
        previous_part_count = len(self.parts)

        split_success = False
        split_reason = "no_parts"
        report: Dict[str, Any] = {}
        selected_id = ""
        selected_part_diag = 0.0
        max_part_diag = 0.0
        selected_is_largest = 0.0
        size_progress = 0.0
        size_progress_before = 0.0
        size_progress_after = 0.0
        n_output_parts = 0

        if self.parts:
            self._assert_part_graph_sync()
            part_diags = np.array([part_aabb_diagonal(entry.mesh) for entry in self.parts], dtype=np.float64)
            selected_idx = int(np.argmax(part_diags))
            selected_part_diag = float(part_diags[selected_idx])
            max_part_diag = float(np.max(part_diags))
            selected_is_largest = float(abs(selected_part_diag - max_part_diag) <= 1e-9 * max(1.0, max_part_diag))
            threshold = max(self.original_diagonal * self.target_diagonal_ratio, 1e-8)
            size_progress_before = selected_part_diag / threshold
            size_progress_after = size_progress_before
            parent = self.parts[selected_idx]
            selected_id = parent.part_id
            origin, normal = self._action_to_plane(action, parent.mesh)
            try:
                out_parts, report = self._split(parent.mesh, origin, normal)
                n_output_parts = len(out_parts)
                valid_parts = [
                    part.copy()
                    for part in out_parts
                    if _valid_child_mesh(part, self.min_child_faces)
                ]
                component_counts = [
                    _valid_component_count(part, self.min_child_faces)
                    for part in valid_parts
                ]
                report["valid_part_component_counts"] = component_counts
                connected_binary = len(valid_parts) == 2 and all(count == 1 for count in component_counts)
                split_success = bool(report.get("split_success")) and connected_binary
                split_reason = str(report.get("reason") or "")
                if len(valid_parts) == 2 and not connected_binary:
                    split_reason = "disconnected_child_components"
                    report["reason"] = split_reason
                if split_success:
                    child_diags = [part_aabb_diagonal(part) for part in valid_parts]
                    if child_diags:
                        size_progress_after = max(float(diag) for diag in child_diags) / threshold
                        size_progress = max(0.0, size_progress_before - size_progress_after)
                    child_ids = [f"{parent.part_id}_{i}" for i in range(len(valid_parts))]
                    children = [
                        PartEntry(child_id, child_mesh)
                        for child_id, child_mesh in zip(child_ids, valid_parts)
                    ]
                    self.parts = self.parts[:selected_idx] + self.parts[selected_idx + 1 :] + children
                    self.graph.embeddings.pop(parent.part_id, None)
                    self.graph.register_split(parent.part_id, child_ids, origin, normal)
                    for child in children:
                        self._set_part_embedding(child.part_id, child.mesh)
                elif not split_reason:
                    split_reason = "invalid_child_count"
            except Exception as exc:
                split_success = False
                split_reason = type(exc).__name__
                report = {"status": "error", "reason": split_reason, "detail": str(exc)}

        part_count = len(self.parts)
        hit_part_cap = (
            self.success_max_parts is not None
            and part_count > self.success_max_parts
        )
        hit_printability_threshold = self._printable_ratio() >= 1.0 - 1e-8 and part_count > 1
        hit_time_limit = self.step_count >= self.max_episode_steps
        hit_min_parts = part_count >= self.success_min_parts
        hit_max_parts = self.success_max_parts is None or part_count <= self.success_max_parts
        hit_printability_success = (
            hit_printability_threshold
            and hit_min_parts
            and hit_max_parts
        )
        terminal = hit_printability_success or hit_time_limit or hit_part_cap
        terminal_reason = (
            "success_threshold"
            if hit_printability_success
            else "over_split"
            if hit_part_cap
            else "time_limit" if hit_time_limit else ""
        )
        reward_info = self._reward_info(
            split_success=split_success,
            previous_part_count=previous_part_count,
            terminal=terminal,
            hit_part_cap=hit_part_cap,
            hit_printability_success=hit_printability_success,
            size_progress=size_progress,
        )
        reward = float(reward_info["step_reward"])
        self.episode_reward += reward
        is_success = bool(reward_info.get("is_success", 0.0))
        terminated = bool(terminal and is_success)
        truncated = bool(terminal and not is_success)

        info: Dict[str, Any] = {
            "model_id": self.current_model_id,
            "mesh_path": self.current_mesh_path,
            "step": self.step_count,
            "selected_part_id": selected_id,
            "split_success": float(split_success),
            "split_reason": split_reason,
            "n_output_parts": n_output_parts,
            "num_parts": len(self.parts),
            "previous_part_count": previous_part_count,
            "part_count_delta": len(self.parts) - previous_part_count,
            "selected_part_diag": float(selected_part_diag),
            "max_part_diag": float(max_part_diag),
            "selected_is_largest": float(selected_is_largest),
            "size_progress": float(size_progress),
            "size_progress_before": float(size_progress_before),
            "size_progress_after": float(size_progress_after),
            "terminal_reason": terminal_reason,
            "hit_part_cap": float(hit_part_cap),
            "hit_printability_threshold": float(hit_printability_threshold),
            "hit_printability_success": float(hit_printability_success),
            "hit_time_limit": float(hit_time_limit),
            **reward_info,
        }
        info["success"] = float(is_success)
        info["failure"] = float(terminal and not is_success)
        info["terminated_by_success"] = float(terminal and is_success)
        info["terminated_by_time"] = float(terminal and hit_time_limit and not is_success)
        if terminal:
            info["episode_reward"] = float(self.episode_reward)
            info["TimeLimit.truncated"] = float(truncated and not terminated)

        obs = self._build_observation()
        return obs, reward, terminated, truncated, info

    def _max_positive_step_return(self) -> float:
        split_return = self.max_episode_steps * max(
            self.split_success_reward - self.time_penalty,
            0.0,
        )
        max_progress_per_step = 1.0 / max(self.target_diagonal_ratio, 1e-8)
        size_progress_return = (
            self.max_episode_steps
            * max(self.size_progress_reward_weight, 0.0)
            * max_progress_per_step
        )
        size_deviation_return = (
            self.max_episode_steps
            * max(self.size_deviation_reward_weight, 0.0)
        )
        return split_return + size_progress_return + size_deviation_return

    def _max_failure_episode_return(self) -> float:
        if self.failure_terminal_penalty is not None:
            return self.failure_terminal_penalty
        return -self.reward_separation_margin

    def _min_step_return(self) -> float:
        valid_split_return = self.split_success_reward - self.time_penalty
        failed_split_return = self.split_failure_penalty + self.no_split_penalty - self.time_penalty
        return min(valid_split_return, failed_split_return, 0.0)

    def _min_success_episode_return(self) -> float:
        return self.success_bonus + self.max_episode_steps * self._min_step_return()

    def _validate_reward_bounds(self) -> None:
        if self.step_efficiency_multiplier < 0.0:
            raise ValueError("step_efficiency_multiplier must be non-negative")
        if self.size_progress_reward_weight < 0.0:
            raise ValueError("size_progress_reward_weight must be non-negative")
        if self.min_size_progress_for_reward < 0.0:
            raise ValueError("min_size_progress_for_reward must be non-negative")
        if self.size_deviation_reward_weight < 0.0:
            raise ValueError("size_deviation_reward_weight must be non-negative")
        if self.failure_terminal_penalty is not None and self.failure_terminal_penalty > 0.0:
            raise ValueError("failure_terminal_penalty must be non-positive")
        if self.reward_separation_margin <= 0.0:
            raise ValueError("reward_separation_margin must be positive")
        min_success = self._min_success_episode_return()
        if min_success <= 0.0:
            raise ValueError(
                "Reward bounds invalid: worst successful episode can be non-positive. "
                f"success_bonus={self.success_bonus}, max_episode_steps={self.max_episode_steps}, "
                f"min_step_return={self._min_step_return():.6f}, "
                f"min_success_episode_return={min_success:.6f}"
            )

    def _split(
        self,
        mesh: trimesh.Trimesh,
        origin: np.ndarray,
        normal: np.ndarray,
    ) -> Tuple[List[trimesh.Trimesh], Dict[str, Any]]:
        if not self.suppress_decomposition_logs:
            return split_mesh_plane(mesh, origin, normal, geom_opts=DEFAULT_GEOM_OPTS)
        with contextlib.redirect_stdout(io.StringIO()):
            return split_mesh_plane(mesh, origin, normal, geom_opts=DEFAULT_GEOM_OPTS)

    def _select_part_index(self) -> int:
        self._assert_part_graph_sync()
        diags = np.array([part_aabb_diagonal(entry.mesh) for entry in self.parts], dtype=np.float64)
        return int(np.argmax(diags))

    def _assert_part_graph_sync(self) -> None:
        part_ids = [entry.part_id for entry in self.parts]
        graph_ids = list(self.graph.part_ids)
        if part_ids != graph_ids:
            raise RuntimeError(
                "Part list and graph node ids are out of sync: "
                f"parts={part_ids}, graph={graph_ids}"
            )

    def _action_to_plane(
        self,
        action: np.ndarray,
        mesh: trimesh.Trimesh,
    ) -> Tuple[np.ndarray, np.ndarray]:
        bounds = mesh.bounds
        center = ((bounds[0] + bounds[1]) * 0.5).astype(np.float64)
        fallback = _longest_axis_normal(mesh)

        if self.action_mode == "normal":
            origin = center
            normal_action = action[:3]
        else:
            size = (bounds[1] - bounds[0]).astype(np.float64)
            origin_normalized = np.clip(action[:3], 0.0, 1.0).astype(np.float64)
            origin = bounds[0].astype(np.float64) + origin_normalized * size
            normal_action = action[3:6]

        normal = _safe_unit(normal_action, fallback)
        return origin.astype(np.float64), normal.astype(np.float64)

    def _reward_info(
        self,
        *,
        split_success: bool,
        previous_part_count: int,
        terminal: bool,
        hit_part_cap: bool,
        hit_printability_success: bool,
        size_progress: float,
    ) -> Dict[str, Any]:
        printable_ratio = self._printable_ratio()
        printable_soft_ratio = self._soft_printable_ratio()
        avg_size_deviation = self._avg_size_deviation()
        size_deviation_score = self._size_deviation_score()
        size_progress_value = max(0.0, float(size_progress))
        size_progress_meets_threshold = (
            True
            if self.min_size_progress_for_reward <= 0.0
            else size_progress_value > self.min_size_progress_for_reward
        )
        physical_split_success = split_success and len(self.parts) > previous_part_count
        effective_split_success = physical_split_success and size_progress_meets_threshold
        reward_split = self.split_success_reward if split_success else self.split_failure_penalty
        reward_no_split = 0.0 if effective_split_success else self.no_split_penalty
        reward_time = -self.time_penalty
        reward_size_progress = (
            self.size_progress_reward_weight * size_progress_value
            if effective_split_success
            else 0.0
        )
        reward_size_deviation = (
            self.size_deviation_reward_weight * size_deviation_score
            if physical_split_success
            else 0.0
        )
        reward = (
            reward_split
            + reward_no_split
            + reward_time
            + reward_size_progress
            + reward_size_deviation
        )

        self.episode_reward_split += float(reward_split)
        self.episode_reward_no_split += float(reward_no_split)
        self.episode_reward_time += float(reward_time)
        self.episode_reward_size_progress += float(reward_size_progress)
        self.episode_reward_size_deviation += float(reward_size_deviation)
        if split_success:
            self.episode_split_success_count += 1
        else:
            self.episode_split_failure_count += 1
        if effective_split_success:
            self.episode_effective_split_success_count += 1

        remaining_part_capacity = max(0, self.target_parts - len(self.parts))
        over_split_parts = (
            max(0, len(self.parts) - self.success_max_parts)
            if self.success_max_parts is not None
            else 0
        )
        reward_part_count = 0.0
        is_success = bool(hit_printability_success)
        reward_printability = 0.0
        reward_printability_hard = 0.0
        reward_am = 0.0
        reward_semantic = 0.0
        reward_success_bonus = 0.0
        reward_step_efficiency = 0.0
        reward_over_split = 0.0
        reward_terminal = 0.0
        reward_terminal_raw = 0.0
        reward_terminal_offset = 0.0
        am_info: Dict[str, Any] = {
            "am_score": 0.0,
            "am_overhang_score": 0.0,
            "am_concavity_score": 0.0,
            "am_roughness_score": 0.0,
            "am_overhang_raw": 0.0,
            "am_concavity_raw": 0.0,
            "am_roughness_raw": 0.0,
            "am_orientation_success": 0.0,
        }
        semantic_info: Dict[str, Any] = {}

        if terminal:
            reward_printability = 10.0 * printable_soft_ratio
            reward_printability_hard = 10.0 * printable_ratio
            am_info = self._terminal_am_info()
            reward_am = float(am_info["am_score"])
            semantic_info = self._semantic_reward_info()
            reward_semantic = float(semantic_info.get("reward_semantic", 0.0))
            reward_success_bonus = self.success_bonus if is_success else 0.0
            reward_over_split = -self.terminal_over_split_penalty * over_split_parts
            if is_success:
                steps_saved = max(0, self.max_episode_steps - self.step_count)
                reward_step_efficiency = steps_saved * self.step_efficiency_multiplier
            reward_terminal_raw = reward_printability + reward_am + reward_semantic
            if is_success:
                # Success already guarantees P=10. Subtract only that floor so
                # the explicit success bonus remains a real success objective.
                reward_terminal_offset = 10.0
                reward_terminal = (
                    reward_terminal_raw
                    + reward_success_bonus
                    + reward_step_efficiency
                    + reward_over_split
                    - reward_terminal_offset
                )
            else:
                # P + AM + SEM is bounded by 30. Subtract that raw upper bound
                # and the maximum positive step accumulation so a terminal
                # failure cannot become positive just by making many cuts.
                max_positive_step_return = self._max_positive_step_return()
                if self.failure_terminal_penalty is None:
                    reward_terminal_offset = (
                        30.0
                        + max_positive_step_return
                        + self.reward_separation_margin
                    )
                else:
                    reward_terminal_offset = (
                        30.0
                        + max_positive_step_return
                        - self.failure_terminal_penalty
                    )
                reward_terminal = reward_terminal_raw + reward_over_split - reward_terminal_offset
            self.episode_reward_terminal += float(reward_terminal)
            reward += reward_terminal

        return {
            "step_reward": float(reward),
            "reward_split": float(reward_split),
            "reward_no_split": float(reward_no_split),
            "reward_time": float(reward_time),
            "reward_size_progress": float(reward_size_progress),
            "reward_size_deviation": float(reward_size_deviation),
            "reward_printability": float(reward_printability),
            "reward_printability_hard": float(reward_printability_hard),
            "reward_am": float(reward_am),
            "reward_semantic": float(reward_semantic),
            "reward_terminal": float(reward_terminal),
            "reward_terminal_raw": float(reward_terminal_raw),
            "reward_terminal_offset": float(reward_terminal_offset),
            "reward_final": float(reward),
            "avg_size_deviation": float(avg_size_deviation),
            "size_deviation_score": float(size_deviation_score),
            "printable_ratio": float(printable_ratio),
            "printable_soft_ratio": float(printable_soft_ratio),
            "reward_step_efficiency": float(reward_step_efficiency),
            "reward_success_bonus": float(reward_success_bonus),
            "reward_over_split": float(reward_over_split),
            "reward_separation_margin": float(self.reward_separation_margin),
            "reward_min_success_episode": float(self._min_success_episode_return()),
            "reward_max_failure_episode": float(self._max_failure_episode_return()),
            "reward_part_count": float(reward_part_count),
            "over_split_parts": float(over_split_parts),
            "success_max_parts": float(self.success_max_parts) if self.success_max_parts is not None else -1.0,
            "missing_splits": float(remaining_part_capacity),
            "remaining_part_capacity": float(remaining_part_capacity),
            "target_parts": float(self.target_parts),
            "hit_part_cap": float(hit_part_cap),
            "hit_printability_success": float(hit_printability_success),
            "effective_split_success": float(effective_split_success),
            "physical_split_success": float(physical_split_success),
            "size_progress_threshold": float(self.min_size_progress_for_reward),
            "size_progress_meets_threshold": float(size_progress_meets_threshold),
            "split_efficiency": float((len(self.parts) - 1) / max(1, self.step_count)),
            "is_success": float(is_success),
            "episode_reward_split": float(self.episode_reward_split),
            "episode_reward_no_split": float(self.episode_reward_no_split),
            "episode_reward_time": float(self.episode_reward_time),
            "episode_reward_size_progress": float(self.episode_reward_size_progress),
            "episode_reward_size_deviation": float(self.episode_reward_size_deviation),
            "episode_reward_terminal": float(self.episode_reward_terminal),
            "episode_split_success_count": float(self.episode_split_success_count),
            "episode_effective_split_success_count": float(self.episode_effective_split_success_count),
            "episode_split_failure_count": float(self.episode_split_failure_count),
            **am_info,
            **semantic_info,
        }

    def _printable_ratio(self) -> float:
        if not self.parts:
            return 0.0
        threshold = self.original_diagonal * self.target_diagonal_ratio
        printable = 0
        for entry in self.parts:
            if part_aabb_diagonal(entry.mesh) <= threshold:
                printable += 1
        return printable / len(self.parts)

    def _soft_printable_ratio(self) -> float:
        if not self.parts:
            return 0.0
        threshold = max(self.original_diagonal * self.target_diagonal_ratio, 1e-8)
        scores = []
        for entry in self.parts:
            diag = max(part_aabb_diagonal(entry.mesh), 1e-8)
            scores.append(min(1.0, threshold / diag))
        return float(np.mean(scores))

    def _avg_size_deviation(self) -> float:
        if not self.parts:
            return 1.0
        deviations = []
        for entry in self.parts:
            ratio = part_aabb_diagonal(entry.mesh) / self.original_diagonal
            deviations.append(abs(ratio - self.target_diagonal_ratio))
        return float(np.mean(deviations))

    def _size_deviation_score(self) -> float:
        if not self.parts:
            return 0.0
        target = max(self.target_diagonal_ratio, 1e-8)
        scores = []
        for entry in self.parts:
            ratio = part_aabb_diagonal(entry.mesh) / self.original_diagonal
            deviation = abs(ratio - self.target_diagonal_ratio)
            scores.append(1.0 - min(1.0, deviation / target))
        return float(np.mean(scores))

    def _current_concavity(self) -> float:
        if not self.parts:
            return 1.0
        vals = []
        for entry in self.parts:
            vol = abs(float(entry.mesh.volume))
            hull = max(_convex_volume(entry.mesh), 1e-12)
            vals.append(max(0.0, min(1.0, (hull - vol) / hull)))
        return float(np.mean(vals))

    def _terminal_am_info(self) -> Dict[str, float]:
        concavity_raw = max(0.0, min(1.0, self._current_concavity()))
        orientation_infos = self._terminal_orientation_infos()

        overhang_score = 0.0
        concavity_score = (10.0 / 3.0) * (1.0 - concavity_raw)
        roughness_score = 0.0
        overhang_raw = 0.0
        roughness_raw = 0.0
        orientation_success = 0.0
        if orientation_infos:
            total_area = sum(float(info.get("total_area", 0.0)) for info in orientation_infos)
            total_area = max(total_area, 1e-12)
            if total_area > 1e-12:
                orientation_success = 1.0
                overhang_raw = sum(float(info.get("overhang_value", 0.0)) for info in orientation_infos) / total_area
                roughness_raw = sum(float(info.get("roughness_value", 0.0)) for info in orientation_infos) / total_area
                overhang_raw = max(0.0, min(1.0, overhang_raw))
                roughness_raw = max(0.0, min(1.0, roughness_raw))
                overhang_score = (10.0 / 3.0) * (1.0 - overhang_raw)
                roughness_score = (10.0 / 3.0) * (1.0 - roughness_raw)

        am_score = concavity_score + overhang_score + roughness_score
        return {
            "am_score": float(am_score),
            "am_overhang_score": float(overhang_score),
            "am_concavity_score": float(concavity_score),
            "am_roughness_score": float(roughness_score),
            "am_overhang_raw": float(overhang_raw),
            "am_concavity_raw": float(concavity_raw),
            "am_roughness_raw": float(roughness_raw),
            "am_orientation_success": float(orientation_success),
        }

    def _terminal_orientation_infos(self) -> List[Dict[str, Any]]:
        if not self.use_build_orientation:
            return []
        legacy_root = _project_root() / "pointmae" / "pointmae" / "pointmae"
        legacy_dir = legacy_root / "reinforcement_pd"
        if str(legacy_dir) not in sys.path:
            sys.path.insert(0, str(legacy_dir))
        cwd = Path.cwd()
        try:
            os.chdir(legacy_root)
            from orientation_wrapper import Tweaker3Orienter

            orienter = Tweaker3Orienter(extended_mode=False, verbose=False)
            _, infos = orienter.orient_parts_batch([entry.mesh for entry in self.parts])
            return list(infos)
        except Exception as exc:
            raise RuntimeError(f"terminal Tweaker3 orientation failed in env rank {self.rank}") from exc
        finally:
            with contextlib.suppress(Exception):
                os.chdir(cwd)

    def _semantic_reward_info(self) -> Dict[str, Any]:
        if self.semantic_manager is None:
            if self.enable_semantic:
                raise RuntimeError("semantic manager is missing while semantic reward is enabled")
            return {
                "reward_semantic": 0.0,
                "semantic_score": 0.0,
                "semantic_part_score": 0.0,
                "semantic_label_score": 0.0,
                "semantic_penalty": 1.0,
            }
        try:
            part_ids = [entry.part_id for entry in self.parts]
            sem = self.semantic_manager.calculate_semantic_reward(
                [entry.mesh for entry in self.parts],
                {},
                part_ids,
            )
            return {
                "reward_semantic": float(sem.get("semantic_reward", 0.0)),
                "semantic_score": float(sem.get("avg_score", sem.get("avg_consistency", 0.0))),
                "semantic_part_score": float(sem.get("part_avg_score", 0.0)),
                "semantic_label_score": float(sem.get("label_avg_score", 0.0)),
                "semantic_penalty": float(sem.get("avg_penalty", 1.0)),
            }
        except Exception as exc:
            raise RuntimeError(f"semantic reward failed in env rank {self.rank}") from exc

    def _build_observation(self) -> np.ndarray:
        if not self.parts:
            if self.observation_mode == "graph_e2e":
                return self._build_graph_observation()
            return np.zeros(OBSERVATION_DIM, dtype=np.float32)
        self._assert_part_graph_sync()
        selected = self.parts[self._select_part_index()]
        for entry in self.parts:
            if entry.part_id not in self.graph.embeddings:
                self._set_part_embedding(entry.part_id, entry.mesh)
        if self.observation_mode == "graph_e2e":
            return self._build_graph_observation(selected.part_id)
        obs = build_compact_observation(
            self.graph,
            selected.part_id,
            gnn_forward=self.gnn_forward,
        )
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)

    def _build_graph_observation(self, selected_part_id: str | None = None) -> Dict[str, np.ndarray]:
        X = self.graph.node_feature_matrix()
        edge_index, edge_attr = self.graph.edge_index_and_attr()

        node_features = np.zeros((self.max_graph_parts, EMBEDDING_DIM), dtype=np.float32)
        node_mask = np.zeros((self.max_graph_parts,), dtype=np.float32)
        n_nodes = min(int(X.shape[0]), self.max_graph_parts)
        if n_nodes > 0:
            node_features[:n_nodes] = X[:n_nodes]
            node_mask[:n_nodes] = 1.0

        padded_edge_index = np.zeros((2, self.max_graph_edges), dtype=np.int64)
        padded_edge_attr = np.zeros((self.max_graph_edges, 6), dtype=np.float32)
        edge_mask = np.zeros((self.max_graph_edges,), dtype=np.float32)
        if edge_index.size > 0 and self.max_graph_edges > 0:
            valid = (edge_index[0] < self.max_graph_parts) & (edge_index[1] < self.max_graph_parts)
            valid_indices = np.where(valid)[0][: self.max_graph_edges]
            n_edges = int(len(valid_indices))
            if n_edges > 0:
                padded_edge_index[:, :n_edges] = edge_index[:, valid_indices]
                padded_edge_attr[:n_edges] = edge_attr[valid_indices]
                edge_mask[:n_edges] = 1.0

        selected_idx = 0
        if selected_part_id is not None:
            if selected_part_id not in self.graph.part_ids:
                raise RuntimeError(
                    f"Selected part id is missing from graph nodes: {selected_part_id}"
                )
            selected_idx = min(self.graph.part_ids.index(selected_part_id), self.max_graph_parts - 1)

        global_features = np.array(
            [
                self.step_count / max(1, self.max_episode_steps),
                len(self.parts) / max(1, self.max_graph_parts),
                self.target_diagonal_ratio,
                self.original_diagonal,
                self.model_extent,
            ],
            dtype=np.float32,
        )
        return {
            "node_features": np.nan_to_num(node_features, nan=0.0, posinf=1e6, neginf=-1e6),
            "node_mask": node_mask,
            "edge_index": padded_edge_index,
            "edge_attr": np.nan_to_num(padded_edge_attr, nan=0.0, posinf=1e6, neginf=-1e6),
            "edge_mask": edge_mask,
            "selected_node_index": np.array([selected_idx], dtype=np.int64),
            "global_features": np.nan_to_num(global_features, nan=0.0, posinf=1e6, neginf=-1e6),
        }

    def _set_part_embedding(self, part_id: str, mesh: trimesh.Trimesh) -> None:
        self.graph.embeddings[part_id] = self._encode_part(mesh)

    def _encode_part(self, mesh: trimesh.Trimesh) -> np.ndarray:
        if self.use_point_m2ae:
            from observation.encoders import encode_mesh_strict

            arr = np.asarray(encode_mesh_strict(mesh), dtype=np.float32).reshape(-1)[:EMBEDDING_DIM]
            if arr.size != EMBEDDING_DIM:
                raise RuntimeError(f"Point-M2AE embedding has invalid size: {arr.size}")
            return arr
        return self._geometry_embedding(mesh)

    def _geometry_embedding(self, mesh: trimesh.Trimesh) -> np.ndarray:
        bounds = mesh.bounds
        size = (bounds[1] - bounds[0]).astype(np.float64)
        center = ((bounds[0] + bounds[1]) * 0.5).astype(np.float64)
        diag = max(float(np.linalg.norm(size)), 1e-8)
        volume = abs(float(mesh.volume))
        area = max(float(mesh.area), 1e-12)
        sorted_size = np.sort(size / self.model_extent)
        base = np.array(
            [
                *((center - self.model_center) / self.model_extent),
                *(size / self.model_extent),
                diag / self.original_diagonal,
                volume / self.original_volume,
                area / self.original_area,
                np.log1p(len(mesh.faces)) / np.log1p(self.original_faces),
                np.log1p(len(mesh.vertices)) / np.log1p(self.original_vertices),
                float(mesh.is_watertight),
                float(getattr(mesh, "euler_number", 0)) / 10.0,
                *sorted_size,
                sorted_size[-1] / max(sorted_size[0], 1e-8),
                self.step_count / max(1, self.max_episode_steps),
                len(self.parts) / max(1, self.target_parts),
            ],
            dtype=np.float32,
        )
        base = np.nan_to_num(base, nan=0.0, posinf=10.0, neginf=-10.0)
        base = np.clip(base, -10.0, 10.0)
        out = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        n = min(len(base), EMBEDDING_DIM)
        out[:n] = base[:n]
        if 2 * n <= EMBEDDING_DIM:
            out[n : 2 * n] = base[:n] * base[:n]
        if 3 * n <= EMBEDDING_DIM:
            out[2 * n : 3 * n] = np.sign(base[:n]) * np.sqrt(np.abs(base[:n]))
        return out
