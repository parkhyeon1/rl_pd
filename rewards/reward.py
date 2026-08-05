"""Central reward configuration and calculation for ``rl_pd``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Sequence

import numpy as np
import trimesh

MeshDiagonal = Callable[[trimesh.Trimesh], float]


@dataclass(frozen=True)
class RewardConfig:
    enable_split_reward: bool = True
    split_success_reward: float = 0.0
    split_failure_penalty: float = -0.2
    enable_no_split_penalty: bool = True
    no_split_penalty: float = -0.3
    enable_time_penalty: bool = True
    time_penalty: float = 0.01
    enable_size_progress_reward: bool = False
    size_progress_reward_weight: float = 0.0
    min_size_progress_for_reward: float = 0.0
    enable_printability_reward: bool = True
    printability_weight: float = 10.0
    enable_am_reward: bool = True
    am_weight: float = 10.0
    enable_am_overhang: bool = True
    enable_am_concavity: bool = True
    enable_am_roughness: bool = True
    enable_semantic_reward: bool = True
    semantic_weight: float = 10.0
    enable_terminal_result_reward: bool = True
    success_bonus: float = 10.0
    failure_terminal_penalty: float = -10.0
    enable_origin_reward: bool = True
    origin_inside_reward: float = 0.2
    outside_distance_weight: float = 1.0

    def validate(self) -> None:
        for name in (
            "size_progress_reward_weight", "min_size_progress_for_reward",
            "printability_weight", "am_weight", "semantic_weight",
            "origin_inside_reward", "outside_distance_weight",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.failure_terminal_penalty > 0.0:
            raise ValueError("failure_terminal_penalty must be non-positive")


class RewardCalculator:
    """Own all reward formulas and episode component counters."""

    def __init__(self, config: RewardConfig, mesh_diagonal: MeshDiagonal) -> None:
        config.validate()
        self.config = config
        self.mesh_diagonal = mesh_diagonal
        self.reset_episode()

    def reset_episode(self) -> None:
        self.episode_reward_split = 0.0
        self.episode_reward_no_split = 0.0
        self.episode_reward_time = 0.0
        self.episode_reward_size_progress = 0.0
        self.episode_reward_terminal = 0.0
        self.episode_split_success_count = 0
        self.episode_effective_split_success_count = 0
        self.episode_split_failure_count = 0

    def printable_ratio(self, parts, original_diagonal, target_diagonal_ratio) -> float:
        if not parts:
            return 0.0
        threshold = original_diagonal * target_diagonal_ratio
        return float(sum(self.mesh_diagonal(p) <= threshold for p in parts) / len(parts))

    def average_size_deviation(self, parts, original_diagonal, target_diagonal_ratio) -> float:
        """Diagnostic only; never added to the reward."""
        if not parts:
            return 1.0
        return float(np.mean([
            abs(self.mesh_diagonal(p) / original_diagonal - target_diagonal_ratio)
            for p in parts
        ]))

    @staticmethod
    def _convex_volume(mesh) -> float:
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

    def _concavity(self, parts) -> float:
        if not parts:
            return 1.0
        values = []
        for mesh in parts:
            volume = abs(float(mesh.volume))
            hull = max(self._convex_volume(mesh), 1e-12)
            values.append(max(0.0, min(1.0, (hull - volume) / hull)))
        return float(np.mean(values))

    @staticmethod
    def empty_am_info() -> Dict[str, float]:
        return {key: 0.0 for key in (
            "am_score", "am_overhang_score", "am_concavity_score",
            "am_roughness_score", "am_overhang_raw", "am_concavity_raw",
            "am_roughness_raw", "am_orientation_success",
        )}

    def am_info(self, parts, orientation_infos) -> Dict[str, float]:
        cfg = self.config
        concavity_raw = max(0.0, min(1.0, self._concavity(parts)))
        overhang_raw = roughness_raw = orientation_success = 0.0
        if orientation_infos:
            total_area = max(sum(float(i.get("total_area", 0.0)) for i in orientation_infos), 1e-12)
            orientation_success = 1.0
            overhang_raw = max(0.0, min(1.0, sum(float(i.get("overhang_value", 0.0)) for i in orientation_infos) / total_area))
            roughness_raw = max(0.0, min(1.0, sum(float(i.get("roughness_value", 0.0)) for i in orientation_infos) / total_area))
        active_count = sum((cfg.enable_am_overhang, cfg.enable_am_concavity, cfg.enable_am_roughness))
        weight = cfg.am_weight / active_count if active_count else 0.0
        scores = {
            "am_overhang_score": weight * (1.0 - overhang_raw) if cfg.enable_am_overhang else 0.0,
            "am_concavity_score": weight * (1.0 - concavity_raw) if cfg.enable_am_concavity else 0.0,
            "am_roughness_score": weight * (1.0 - roughness_raw) if cfg.enable_am_roughness else 0.0,
        }
        if not cfg.enable_am_reward:
            scores = {key: 0.0 for key in scores}
        return {
            "am_score": float(sum(scores.values())), **{k: float(v) for k, v in scores.items()},
            "am_overhang_raw": float(overhang_raw), "am_concavity_raw": float(concavity_raw),
            "am_roughness_raw": float(roughness_raw), "am_orientation_success": float(orientation_success),
        }

    @staticmethod
    def empty_semantic_info() -> Dict[str, float]:
        return {"reward_semantic": 0.0, "semantic_score": 0.0,
                "semantic_part_score": 0.0, "semantic_label_score": 0.0,
                "semantic_penalty": 1.0}

    def semantic_info(self, semantic_manager, parts, part_ids) -> Dict[str, float]:
        if not self.config.enable_semantic_reward:
            return self.empty_semantic_info()
        if semantic_manager is None:
            raise RuntimeError("semantic manager is missing while semantic reward is enabled")
        sem = semantic_manager.calculate_semantic_reward(list(parts), {}, list(part_ids))
        score = float(sem.get("avg_score", sem.get("avg_consistency", 0.0)))
        return {"reward_semantic": self.config.semantic_weight * score,
                "semantic_score": score,
                "semantic_part_score": float(sem.get("part_avg_score", 0.0)),
                "semantic_label_score": float(sem.get("label_avg_score", 0.0)),
                "semantic_penalty": float(sem.get("avg_penalty", 1.0 - score))}

    def calculate_split_validity(self, *, split_success, origin_is_valid,
                                 origin_outside_distance, origin_outside_distance_normalized,
                                 terminal, is_success, target_successful_splits,
                                 step_count, printable_ratio) -> Dict[str, Any]:
        cfg = self.config
        reward_origin = 0.0 if not cfg.enable_origin_reward else (
            cfg.origin_inside_reward if origin_is_valid
            else -cfg.outside_distance_weight * origin_outside_distance_normalized)
        reward_split = 0.0 if not cfg.enable_split_reward else (
            cfg.split_success_reward if split_success else cfg.split_failure_penalty)
        reward_time = -cfg.time_penalty if cfg.enable_time_penalty else 0.0
        reward = reward_origin + reward_split + reward_time
        self.episode_reward_split += reward_split
        self.episode_reward_time += reward_time
        if split_success:
            self.episode_split_success_count += 1
            self.episode_effective_split_success_count += 1
        else:
            self.episode_split_failure_count += 1
        remaining = max(0, target_successful_splits - self.episode_split_success_count)
        return {"step_reward": float(reward), "reward_origin": float(reward_origin),
                "reward_split": float(reward_split), "reward_time": float(reward_time),
                "reward_no_split": 0.0, "reward_size_progress": 0.0,
                "reward_printability": 0.0, "reward_am": 0.0, "reward_semantic": 0.0,
                "reward_terminal": 0.0, "reward_terminal_raw": 0.0,
                "reward_final": float(reward), "reward_success_bonus": 0.0,
                "reward_part_count": 0.0, "printable_ratio": float(printable_ratio),
                "effective_split_success": float(split_success),
                "physical_split_success": float(split_success), "is_success": float(is_success),
                "missing_splits": float(remaining), "remaining_part_capacity": float(remaining),
                "target_parts": float(target_successful_splits + 1),
                "split_efficiency": float(self.episode_split_success_count / max(1, step_count)),
                "origin_is_valid": float(origin_is_valid),
                "origin_outside_distance": float(origin_outside_distance),
                "origin_outside_distance_normalized": float(origin_outside_distance_normalized),
                "curriculum_successful_splits": float(self.episode_split_success_count),
                "curriculum_remaining_successful_splits": float(remaining),
                "curriculum_terminal": float(terminal), **self.episode_info()}

    def calculate_full(self, *, split_success, previous_part_count, parts, part_ids,
                       original_diagonal, target_diagonal_ratio, target_parts,
                       success_max_parts, terminal, hit_part_cap, is_success,
                       size_progress, step_count, orientation_infos,
                       semantic_manager) -> Dict[str, Any]:
        cfg = self.config
        printable_ratio = self.printable_ratio(parts, original_diagonal, target_diagonal_ratio)
        avg_deviation = self.average_size_deviation(parts, original_diagonal, target_diagonal_ratio)
        progress = max(0.0, float(size_progress))
        progress_ok = cfg.min_size_progress_for_reward <= 0.0 or progress > cfg.min_size_progress_for_reward
        physical_success = split_success and len(parts) > previous_part_count
        effective_success = physical_success and progress_ok
        reward_split = 0.0 if not cfg.enable_split_reward else (
            cfg.split_success_reward if split_success else cfg.split_failure_penalty)
        reward_no_split = cfg.no_split_penalty if cfg.enable_no_split_penalty and not effective_success else 0.0
        reward_time = -cfg.time_penalty if cfg.enable_time_penalty else 0.0
        reward_progress = cfg.size_progress_reward_weight * progress if cfg.enable_size_progress_reward and effective_success else 0.0
        reward = reward_split + reward_no_split + reward_time + reward_progress
        self.episode_reward_split += reward_split
        self.episode_reward_no_split += reward_no_split
        self.episode_reward_time += reward_time
        self.episode_reward_size_progress += reward_progress
        if split_success: self.episode_split_success_count += 1
        else: self.episode_split_failure_count += 1
        if effective_success: self.episode_effective_split_success_count += 1

        reward_p = reward_am = reward_sem = reward_bonus = reward_terminal = terminal_raw = 0.0
        am_info = self.am_info(parts, orientation_infos) if terminal else self.empty_am_info()
        sem_info = self.empty_semantic_info()
        if terminal:
            reward_p = cfg.printability_weight * printable_ratio if cfg.enable_printability_reward else 0.0
            reward_am = float(am_info["am_score"])
            sem_info = self.semantic_info(semantic_manager, parts, part_ids)
            reward_sem = float(sem_info["reward_semantic"])
            terminal_raw = reward_p + reward_am + reward_sem
            result = 0.0
            if cfg.enable_terminal_result_reward:
                reward_bonus = cfg.success_bonus if is_success else 0.0
                result = reward_bonus if is_success else cfg.failure_terminal_penalty
            reward_terminal = terminal_raw + result
            self.episode_reward_terminal += reward_terminal
            reward += reward_terminal
        remaining = max(0, target_parts - len(parts))
        return {"step_reward": float(reward), "reward_split": float(reward_split),
                "reward_no_split": float(reward_no_split), "reward_time": float(reward_time),
                "reward_size_progress": float(reward_progress), "reward_printability": float(reward_p),
                "reward_am": float(reward_am), "reward_semantic": float(reward_sem),
                "reward_terminal": float(reward_terminal), "reward_terminal_raw": float(terminal_raw),
                "reward_final": float(reward), "avg_size_deviation": float(avg_deviation),
                "printable_ratio": float(printable_ratio), "reward_success_bonus": float(reward_bonus),
                "reward_part_count": 0.0,
                "success_max_parts": float(success_max_parts) if success_max_parts is not None else -1.0,
                "missing_splits": float(remaining), "remaining_part_capacity": float(remaining),
                "target_parts": float(target_parts), "hit_part_cap": float(hit_part_cap),
                "hit_printability_success": float(is_success),
                "effective_split_success": float(effective_success),
                "physical_split_success": float(physical_success),
                "size_progress_threshold": float(cfg.min_size_progress_for_reward),
                "size_progress_meets_threshold": float(progress_ok),
                "split_efficiency": float((len(parts) - 1) / max(1, step_count)),
                "is_success": float(is_success), **self.episode_info(), **am_info, **sem_info}

    def episode_info(self) -> Dict[str, float]:
        return {"episode_reward_split": float(self.episode_reward_split),
                "episode_reward_no_split": float(self.episode_reward_no_split),
                "episode_reward_time": float(self.episode_reward_time),
                "episode_reward_size_progress": float(self.episode_reward_size_progress),
                "episode_reward_terminal": float(self.episode_reward_terminal),
                "episode_split_success_count": float(self.episode_split_success_count),
                "episode_effective_split_success_count": float(self.episode_effective_split_success_count),
                "episode_split_failure_count": float(self.episode_split_failure_count)}
