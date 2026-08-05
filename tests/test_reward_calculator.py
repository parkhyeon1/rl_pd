from __future__ import annotations

import numpy as np
import trimesh

from observation.split_policy import part_aabb_diagonal
from rl_pd.rewards import RewardCalculator, RewardConfig


def _calculate(config: RewardConfig, *, parts, split_success, previous_count, success):
    calculator = RewardCalculator(config, part_aabb_diagonal)
    original_diagonal = part_aabb_diagonal(trimesh.creation.box(extents=(1, 1, 1)))
    return calculator.calculate_full(
        split_success=split_success,
        previous_part_count=previous_count,
        parts=parts,
        part_ids=[f"Part_{i}" for i in range(len(parts))],
        original_diagonal=original_diagonal,
        target_diagonal_ratio=0.5,
        target_parts=19,
        success_max_parts=None,
        terminal=True,
        hit_part_cap=False,
        is_success=success,
        size_progress=0.0,
        step_count=1,
        orientation_infos=[],
        semantic_manager=None,
    )


def test_terminal_success_uses_simple_printable_ratio_and_fixed_bonus():
    config = RewardConfig(
        split_success_reward=1.0,
        time_penalty=0.1,
        enable_no_split_penalty=False,
        enable_am_reward=False,
        enable_semantic_reward=False,
        success_bonus=20.0,
    )
    small_parts = [trimesh.creation.box(extents=(0.2, 0.2, 0.2)) for _ in range(2)]
    info = _calculate(
        config,
        parts=small_parts,
        split_success=True,
        previous_count=1,
        success=True,
    )

    assert np.isclose(info["printable_ratio"], 1.0)
    assert np.isclose(info["reward_printability"], 10.0)
    assert np.isclose(info["reward_terminal"], 30.0)
    assert np.isclose(info["step_reward"], 30.9)


def test_reward_components_can_all_be_disabled():
    config = RewardConfig(
        enable_split_reward=False,
        enable_no_split_penalty=False,
        enable_time_penalty=False,
        enable_size_progress_reward=False,
        enable_printability_reward=False,
        enable_am_reward=False,
        enable_semantic_reward=False,
        enable_terminal_result_reward=False,
    )
    parts = [trimesh.creation.box(extents=(1.0, 1.0, 1.0))]
    info = _calculate(
        config,
        parts=parts,
        split_success=False,
        previous_count=1,
        success=False,
    )

    assert np.isclose(info["step_reward"], 0.0)
    assert np.isclose(info["reward_terminal"], 0.0)
