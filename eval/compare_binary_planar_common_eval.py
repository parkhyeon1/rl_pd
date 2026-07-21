"""Compare binary and planar decomposition with one common evaluator.

The trained environments may have used different reward shaping. This script
ignores those training rewards and evaluates only the final decomposed parts:

AM score     = concavity + overhang + roughness, each 0..2, displayed as 0..10
Semantic     = average(part semantic, label semantic), displayed as 0..10

It also exports assembly-state HTML views and a color-coded index.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import trimesh
import yaml

os.environ.setdefault("MAX_JOBS", "8")
_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
if not _arch or "10.1" in _arch or "10.0" in _arch:
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"

from stable_baselines3 import SAC

from rl_pd.envs import PartDecompositionEnv


ROOT = Path(__file__).resolve().parents[2]
LEGACY_DIR = ROOT / "pointmae" / "pointmae" / "pointmae" / "reinforcement_pd"
DEFAULT_DATASET_JSON = ROOT / "decomposition_test" / "batch_result_airplane_train5_minimal.json"
DEFAULT_BINARY_RUN = ROOT / "rl_pd" / "outputs" / "airplane_new_decomp_5090x2_env20_100k_20260528_014025"
DEFAULT_BINARY_MODEL = DEFAULT_BINARY_RUN / "models" / "final_model.zip"
DEFAULT_BINARY_RUN_CONFIG = DEFAULT_BINARY_RUN / "run_config.json"
DEFAULT_PLANAR_RUN = ROOT / "rl_pd" / "outputs" / "airplane_legacy_multi_gnn_terminal_quality_5090x2_env20_100k"
DEFAULT_PLANAR_MODEL = (
    DEFAULT_PLANAR_RUN
    / "models"
    / "config_prepared_20260528_112834"
    / "interrupted_model.zip"
)
DEFAULT_PLANAR_CONFIG = DEFAULT_PLANAR_RUN / "prepared_configs" / "config_prepared.yaml"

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
class DecompositionResult:
    algorithm: str
    model_id: str
    mesh_path: str
    original_mesh: trimesh.Trimesh
    parts: List[trimesh.Trimesh]
    part_ids: List[str]
    transform_history: Dict[str, Any]
    steps: List[Dict[str, Any]]
    terminated: bool
    truncated: bool
    part_snapshots: List[Dict[str, Any]] | None = None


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


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(number):
        return float(default)
    return float(max(0.0, min(1.0, number)))


def _score10_from_ratio(value: Any, default: float = 0.0) -> float:
    return _clamp01(value, default) * 10.0


def _score10_from_value(value: Any, max_value: float, default: float = 0.0) -> float:
    if max_value <= 0:
        return 0.0
    return _score10_from_ratio(float(value or default) / max_value)


def _load_mesh(path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Unsupported mesh type: {type(mesh)!r} from {path}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh: {path}")
    return mesh.copy()


def _load_dataset_meshes(path: Path, limit: int) -> List[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = (data.get("test_config") or {}).get("model_details") or []
    out: List[str] = []
    for entry in entries:
        raw = entry.get("path") or entry.get("model")
        if not raw:
            continue
        out.append(str(_resolve(raw)))
        if len(out) >= limit:
            break
    if not out:
        raise RuntimeError(f"No mesh paths found in {path}")
    return out


def _model_id(mesh_path: str | Path) -> str:
    path = Path(str(mesh_path))
    return path.parent.name if path.name.startswith("model") else path.stem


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


def _concavity_score(parts: Sequence[trimesh.Trimesh]) -> Dict[str, float]:
    vals = []
    for part in parts:
        vol = abs(float(part.volume))
        hull = max(_convex_volume(part), 1e-12)
        vals.append(max(0.0, min(1.0, (hull - vol) / hull)))
    raw = float(np.mean(vals)) if vals else 1.0
    return {
        "concavity_raw": raw,
        "concavity_score": max(0.0, (1.0 - raw) * 2.0),
    }


def _orientation_quality(parts: Sequence[trimesh.Trimesh]) -> Dict[str, float]:
    legacy_root = ROOT / "pointmae" / "pointmae" / "pointmae"
    legacy_dir = legacy_root / "reinforcement_pd"
    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(legacy_dir))
    cwd = Path.cwd()
    try:
        os.chdir(legacy_root)
        from orientation_wrapper import Tweaker3Orienter

        orienter = Tweaker3Orienter(extended_mode=False, verbose=False)
        _, infos = orienter.orient_parts_batch([part.copy() for part in parts])
    except Exception as exc:
        print(f"[WARN] Tweaker3 orientation failed: {exc}")
        infos = []
    finally:
        with contextlib.suppress(Exception):
            os.chdir(cwd)

    total_area = max(
        sum(float(info.get("total_area", 0.0)) for info in infos),
        1e-12,
    )
    overhang_raw = sum(float(info.get("overhang_value", 0.0)) for info in infos) / total_area
    roughness_raw = sum(float(info.get("roughness_value", 0.0)) for info in infos) / total_area
    return {
        "overhang_raw": float(overhang_raw),
        "roughness_raw": float(roughness_raw),
        "overhang_score": max(0.0, (1.0 - min(1.0, overhang_raw)) * 2.0),
        "roughness_score": max(0.0, (1.0 - min(1.0, roughness_raw)) * 2.0),
        "orientation_infos": _jsonable(infos),
    }


class CommonEvaluator:
    def __init__(
        self,
        *,
        category: str,
        semantic_weight: float,
        semantic_cache_dir: str | Path | None,
        device: str,
    ) -> None:
        if str(LEGACY_DIR) not in sys.path:
            sys.path.insert(0, str(LEGACY_DIR))
        from semantic_reward_integration import SemanticRewardManager

        self.semantic_manager = SemanticRewardManager(
            category=category,
            device=device,
            semantic_weight=semantic_weight,
            cache_dir=str(semantic_cache_dir) if semantic_cache_dir else None,
        )

    def evaluate(self, result: DecompositionResult) -> Dict[str, Any]:
        original_mesh = result.original_mesh.copy()
        self.semantic_manager.initialize_episode(
            original_mesh,
            seed=0,
            mesh_id=result.mesh_path,
        )
        sem = self.semantic_manager.calculate_semantic_reward(
            [part.copy() for part in result.parts],
            result.transform_history or {},
            result.part_ids,
        )

        am = {}
        am.update(_concavity_score(result.parts))
        am.update(_orientation_quality(result.parts))
        am_total = (
            am["concavity_score"]
            + am["overhang_score"]
            + am["roughness_score"]
        )
        am["am_total"] = float(am_total)
        am["am_normalized"] = float(am_total / 6.0)
        am["am_score_10"] = _score10_from_value(am_total, 6.0)
        am["concavity_score_10"] = _score10_from_value(am["concavity_score"], 2.0)
        am["overhang_score_10"] = _score10_from_value(am["overhang_score"], 2.0)
        am["roughness_score_10"] = _score10_from_value(am["roughness_score"], 2.0)

        part_semantic = _clamp01(sem.get("part_avg_score", 0.0))
        label_semantic = _clamp01(sem.get("label_avg_score", 0.0))
        semantic_total = 0.5 * (part_semantic + label_semantic)

        semantic = {
            "semantic_total": float(semantic_total),
            "semantic_avg_raw": float(sem.get("avg_score", semantic_total)),
            "semantic_reward": float(sem.get("semantic_reward", 0.0)),
            "part_semantic": float(part_semantic),
            "label_semantic": float(label_semantic),
            "semantic_score_10": _score10_from_ratio(semantic_total),
            "part_semantic_score_10": _score10_from_ratio(part_semantic),
            "label_semantic_score_10": _score10_from_ratio(label_semantic),
            "semantic_penalty": float(sem.get("avg_penalty", 1.0)),
            "part_scores": _jsonable(sem.get("part_scores", [])),
            "label_scores": _jsonable(sem.get("label_scores", [])),
            "part_distributions": _jsonable(sem.get("part_distributions", [])),
        }
        return {
            "algorithm": result.algorithm,
            "model_id": result.model_id,
            "mesh_path": result.mesh_path,
            "n_parts": len(result.parts),
            "n_steps": len(result.steps),
            "split_attempts": len(result.steps),
            "successful_splits": int(
                sum(1 for step in result.steps if float(step.get("part_count_delta", 0.0)) > 0.0)
            ),
            "failed_splits": int(
                sum(1 for step in result.steps if float(step.get("part_count_delta", 0.0)) <= 0.0)
            ),
            "terminated": bool(result.terminated),
            "truncated": bool(result.truncated),
            "am": am,
            "semantic": semantic,
            "steps": _jsonable(result.steps),
        }


def _load_binary_run_config(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "env" not in data:
        raise ValueError(f"Invalid binary run_config: {path}")
    return data


def _copy_transform_history(history: Dict[str, Any] | None) -> Dict[str, np.ndarray]:
    copied: Dict[str, np.ndarray] = {}
    for key, value in (history or {}).items():
        try:
            copied[str(key)] = np.asarray(value, dtype=np.float64).copy()
        except Exception:
            continue
    return copied


def _snapshot_parts(
    *,
    split_index: int,
    step: int,
    part_count_delta: float,
    parts: Sequence[trimesh.Trimesh],
    part_ids: Sequence[str],
    transform_history: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    return {
        "split_index": int(split_index),
        "step": int(step),
        "part_count_delta": float(part_count_delta),
        "n_parts": int(len(parts)),
        "parts": [part.copy() for part in parts],
        "part_ids": [str(part_id) for part_id in part_ids],
        "transform_history": _copy_transform_history(transform_history),
    }


def _planar_part_ids(decomposer: Any) -> List[str]:
    current_leaves = list(getattr(getattr(decomposer, "tracker", None), "current_leaves", []))
    part_ids = [str(part_id) for part_id in current_leaves]
    all_parts = list(getattr(decomposer, "all_parts", []))
    if len(part_ids) != len(all_parts):
        part_ids = [f"Part_{i}" for i in range(len(all_parts))]
    return part_ids


def run_binary_policy(
    *,
    model: SAC,
    mesh_path: str,
    mesh_index: int,
    run_config: Dict[str, Any],
    max_steps: int,
    stochastic: bool,
    stop_on_stall: int,
) -> DecompositionResult:
    env_kwargs = dict(run_config["env"])
    env_kwargs["max_episode_steps"] = max_steps
    env_kwargs["quality_weight"] = 0.0
    env_kwargs["enable_semantic"] = False
    env_kwargs["use_build_orientation"] = False
    env_kwargs["suppress_decomposition_logs"] = True
    env_kwargs["env_cuda_devices"] = env_kwargs.get("env_cuda_devices") or ["0"]
    env = PartDecompositionEnv([mesh_path], rank=0, **env_kwargs)

    obs, reset_info = env.reset(seed=1000 + mesh_index, options={"mesh_index": 0})
    steps: List[Dict[str, Any]] = []
    terminated = False
    truncated = False
    stall_count = 0
    previous_failed_action: np.ndarray | None = None
    part_snapshots: List[Dict[str, Any]] = []
    successful_split_index = 0
    for step_idx in range(max_steps):
        action, _ = model.predict(obs, deterministic=not stochastic)
        obs, _, terminated, truncated, info = env.step(action)
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        part_count_delta = float(info.get("part_count_delta", 0.0))
        if part_count_delta <= 0.0:
            same_failed_action = (
                previous_failed_action is not None
                and np.allclose(action_array, previous_failed_action, atol=1e-5, rtol=1e-5)
            )
            stall_count = stall_count + 1 if same_failed_action else 1
            previous_failed_action = action_array.copy()
        else:
            stall_count = 0
            previous_failed_action = None
        steps.append(
            {
                "step": step_idx + 1,
                "action": action_array.tolist(),
                "split_success": float(info.get("split_success", 0.0)),
                "split_reason": info.get("split_reason", ""),
                "part_count_delta": part_count_delta,
                "num_parts": int(info.get("num_parts", len(env.parts))),
                "stalled_repeated_failure": bool(stop_on_stall and stall_count >= stop_on_stall),
            }
        )
        if part_count_delta > 0.0:
            successful_split_index += 1
            part_snapshots.append(
                _snapshot_parts(
                    split_index=successful_split_index,
                    step=step_idx + 1,
                    part_count_delta=part_count_delta,
                    parts=[entry.mesh for entry in env.parts],
                    part_ids=[entry.part_id for entry in env.parts],
                    transform_history={},
                )
            )
        if stop_on_stall and stall_count >= stop_on_stall:
            truncated = True
            break
        if terminated or truncated:
            break

    result = DecompositionResult(
        algorithm="binary",
        model_id=str(reset_info.get("model_id", _model_id(mesh_path))),
        mesh_path=mesh_path,
        original_mesh=env.original_mesh.copy() if env.original_mesh is not None else _load_mesh(mesh_path),
        parts=[entry.mesh.copy() for entry in env.parts],
        part_ids=[entry.part_id for entry in env.parts],
        transform_history={},
        steps=steps,
        terminated=terminated,
        truncated=truncated,
        part_snapshots=part_snapshots,
    )
    with contextlib.suppress(Exception):
        env.close()
    return result


def _load_planar_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_planar_policy(
    *,
    model: SAC,
    mesh_path: str,
    config: Dict[str, Any],
    max_steps: int,
    stochastic: bool,
    force_binary_split: bool,
    stop_on_stall: int,
) -> DecompositionResult:
    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))
    from rl_environment_simple import SimplePartDecompositionEnv

    env_cfg = config.get("environment", {})
    env = SimplePartDecompositionEnv(
        mesh_path=mesh_path,
        max_parts=int(env_cfg.get("max_parts", 25)),
        max_episode_steps=max_steps,
        normalize=bool(env_cfg.get("normalize", True)),
        use_point_m2ae=bool(env_cfg.get("use_point_m2ae", True)),
        use_build_orientation=False,
        track_transformations=True,
        use_semantic_reward=False,
        semantic_category=str(env_cfg.get("semantic_category", "Airplane")),
        semantic_weight=10.0,
        quality_weight=0.0,
        use_gnn_observation=bool(env_cfg.get("use_gnn_observation", False)),
        gnn_checkpoint_path=env_cfg.get("gnn_checkpoint_path"),
        gnn_device=env_cfg.get("gnn_device"),
        force_binary_split=bool(force_binary_split),
        semantic_cache_dir=None,
        tensorboard_log_dir=None,
        save_parts_dir=None,
    )

    obs, _ = env.reset(seed=2000)
    steps: List[Dict[str, Any]] = []
    terminated = False
    truncated = False
    stall_count = 0
    previous_failed_action: np.ndarray | None = None
    part_snapshots: List[Dict[str, Any]] = []
    successful_split_index = 0
    for step_idx in range(max_steps):
        action, _ = model.predict(obs, deterministic=not stochastic)
        obs, _, terminated, truncated, info = env.step(action)
        action_array = np.asarray(action, dtype=np.float32).reshape(-1)
        part_count_delta = float(info.get("part_count_delta", 0.0))
        if part_count_delta <= 0.0:
            same_failed_action = (
                previous_failed_action is not None
                and np.allclose(action_array, previous_failed_action, atol=1e-5, rtol=1e-5)
            )
            stall_count = stall_count + 1 if same_failed_action else 1
            previous_failed_action = action_array.copy()
        else:
            stall_count = 0
            previous_failed_action = None
        steps.append(
            {
                "step": step_idx + 1,
                "action": action_array.tolist(),
                "split_success": float(info.get("effective_split_success", info.get("split_success_raw", 0.0))),
                "split_reason": "",
                "part_count_delta": part_count_delta,
                "num_parts": int(info.get("num_parts", len(env.decomposer.all_parts))),
                "stalled_repeated_failure": bool(stop_on_stall and stall_count >= stop_on_stall),
            }
        )
        if part_count_delta > 0.0:
            successful_split_index += 1
            part_snapshots.append(
                _snapshot_parts(
                    split_index=successful_split_index,
                    step=step_idx + 1,
                    part_count_delta=part_count_delta,
                    parts=[part.copy() for part in env.decomposer.all_parts],
                    part_ids=_planar_part_ids(env.decomposer),
                    transform_history=getattr(env.decomposer, "transformation_history", {}) or {},
                )
            )
        if stop_on_stall and stall_count >= stop_on_stall:
            truncated = True
            break
        if terminated or truncated:
            break

    part_ids = _planar_part_ids(env.decomposer)
    result = DecompositionResult(
        algorithm="planar",
        model_id=_model_id(mesh_path),
        mesh_path=mesh_path,
        original_mesh=env.decomposer.base_decomposer.original_mesh.copy(),
        parts=[part.copy() for part in env.decomposer.all_parts],
        part_ids=part_ids,
        transform_history=getattr(env.decomposer, "transformation_history", {}) or {},
        steps=steps,
        terminated=terminated,
        truncated=truncated,
        part_snapshots=part_snapshots,
    )
    with contextlib.suppress(Exception):
        env.close()
    return result


def _limit_faces(mesh: trimesh.Trimesh, max_faces: int | None) -> trimesh.Trimesh:
    if not max_faces or len(mesh.faces) <= max_faces:
        return mesh
    idx = np.linspace(0, len(mesh.faces) - 1, max_faces, dtype=np.int64)
    return mesh.submesh([idx], append=True, repair=False)


def _mesh_trace(mesh: trimesh.Trimesh, *, name: str, color: str, opacity: float):
    import plotly.graph_objects as go

    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    return go.Mesh3d(
        x=v[:, 0],
        y=v[:, 1],
        z=v[:, 2],
        i=f[:, 0],
        j=f[:, 1],
        k=f[:, 2],
        name=name,
        color=color,
        opacity=opacity,
    )


def _axis_limits(meshes: Sequence[trimesh.Trimesh]) -> Dict[str, Any]:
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


def _hidden_axis(lo: float, hi: float) -> Dict[str, Any]:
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


def _figure_for_result(result: DecompositionResult, max_faces_per_part: int | None):
    import plotly.graph_objects as go

    fig = go.Figure()
    meshes = []
    original = _limit_faces(result.original_mesh, max_faces_per_part)
    meshes.append(original)
    fig.add_trace(_mesh_trace(original, name="original", color="rgba(150,150,150,0.22)", opacity=0.18))
    for idx, part in enumerate(result.parts):
        mesh = _limit_faces(part, max_faces_per_part)
        meshes.append(mesh)
        fig.add_trace(
            _mesh_trace(
                mesh,
                name=f"part_{idx:02d}",
                color=PALETTE[idx % len(PALETTE)],
                opacity=0.92,
            )
        )
    scene = _axis_limits(meshes)
    scene.update(
        aspectmode="cube",
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        title=f"{result.algorithm} assembled ({len(result.parts)} parts)",
        scene=scene,
        margin=dict(l=0, r=0, t=46, b=0),
        legend=dict(itemsizing="constant", font=dict(size=10)),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=720,
    )
    return fig


def _extract_score(value: Any, key: str = "score", default: float = 0.0) -> float:
    if isinstance(value, dict):
        for candidate in (key, "score", "part_score", "semantic_score", "value"):
            if candidate in value:
                return _clamp01(value.get(candidate), default)
        return _clamp01(default)
    return _clamp01(value, default)


def _part_quality_details(
    parts: Sequence[trimesh.Trimesh],
    am_metrics: Dict[str, Any],
) -> List[Dict[str, Any]]:
    infos = am_metrics.get("orientation_infos") or []
    details: List[Dict[str, Any]] = []
    for idx, part in enumerate(parts):
        volume = abs(float(part.volume))
        hull_volume = max(_convex_volume(part), 1e-12)
        concavity_raw = _clamp01((hull_volume - volume) / hull_volume)
        concavity_score = max(0.0, (1.0 - concavity_raw) * 2.0)

        info = infos[idx] if idx < len(infos) and isinstance(infos[idx], dict) else {}
        total_area = max(float(info.get("total_area", 0.0)), 1e-12)
        overhang_raw = _clamp01(float(info.get("overhang_value", 0.0)) / total_area)
        roughness_raw = _clamp01(float(info.get("roughness_value", 0.0)) / total_area)
        overhang_score = max(0.0, (1.0 - overhang_raw) * 2.0)
        roughness_score = max(0.0, (1.0 - roughness_raw) * 2.0)
        am_total = concavity_score + overhang_score + roughness_score

        details.append(
            {
                "quality_ratio": _clamp01(am_total / 6.0),
                "quality_score_10": _score10_from_value(am_total, 6.0),
                "am_total": float(am_total),
                "concavity_raw": float(concavity_raw),
                "concavity_score": float(concavity_score),
                "concavity_score_10": _score10_from_value(concavity_score, 2.0),
                "overhang_raw": float(overhang_raw),
                "overhang_score": float(overhang_score),
                "overhang_score_10": _score10_from_value(overhang_score, 2.0),
                "roughness_raw": float(roughness_raw),
                "roughness_score": float(roughness_score),
                "roughness_score_10": _score10_from_value(roughness_score, 2.0),
                "orientation_info": _jsonable(info),
            }
        )
    return details


def _part_semantic_details(metrics: Dict[str, Any], n_parts: int) -> List[Dict[str, Any]]:
    semantic = metrics.get("semantic", {})
    part_scores = semantic.get("part_scores") or []
    distributions = semantic.get("part_distributions") or []
    fallback_part = _clamp01(semantic.get("part_semantic", 0.0))
    global_label = _clamp01(semantic.get("label_semantic", 0.0))
    details: List[Dict[str, Any]] = []

    for idx in range(n_parts):
        part_score = (
            _extract_score(part_scores[idx], default=fallback_part)
            if idx < len(part_scores)
            else fallback_part
        )
        score = 0.5 * (part_score + global_label)
        distribution = distributions[idx] if idx < len(distributions) else {}
        details.append(
            {
                "score": float(score),
                "score_10": _score10_from_ratio(score),
                "part_score": float(part_score),
                "part_score_10": _score10_from_ratio(part_score),
                "label_score": float(global_label),
                "label_score_10": _score10_from_ratio(global_label),
                "label_score_scope": "global",
                "label_distribution": _jsonable(distribution),
            }
        )
    return details


def write_semantic_progress_csv(
    *,
    result: DecompositionResult,
    evaluator: CommonEvaluator,
    output_path: Path,
) -> str:
    """Write one row per current part after each successful split.

    The CSV intentionally exposes only the final per-part semantic score used
    for SEM heatmap coloring. Part-semantic and label-semantic components stay
    internal so the table remains compact.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["split_index", "step", "part_index", "part_id", "semantic_score_10"]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        snapshots = result.part_snapshots or []
        if not snapshots:
            return str(output_path.resolve())

        with contextlib.redirect_stdout(io.StringIO()):
            evaluator.semantic_manager.initialize_episode(
                result.original_mesh.copy(),
                seed=0,
                mesh_id=result.mesh_path,
            )

        for snapshot in snapshots:
            parts = [part.copy() for part in snapshot.get("parts", [])]
            part_ids = [str(part_id) for part_id in snapshot.get("part_ids", [])]
            if len(part_ids) != len(parts):
                part_ids = [f"Part_{idx}" for idx in range(len(parts))]

            with contextlib.redirect_stdout(io.StringIO()):
                sem = evaluator.semantic_manager.calculate_semantic_reward(
                    parts,
                    snapshot.get("transform_history", {}) or {},
                    part_ids,
                )

            semantic = {
                "part_semantic": _clamp01(sem.get("part_avg_score", 0.0)),
                "label_semantic": _clamp01(sem.get("label_avg_score", 0.0)),
                "part_scores": _jsonable(sem.get("part_scores", [])),
                "part_distributions": _jsonable(sem.get("part_distributions", [])),
            }
            details = _part_semantic_details({"semantic": semantic}, len(parts))
            for part_index, detail in enumerate(details):
                writer.writerow(
                    {
                        "split_index": int(snapshot.get("split_index", 0)),
                        "step": int(snapshot.get("step", 0)),
                        "part_index": part_index,
                        "part_id": part_ids[part_index] if part_index < len(part_ids) else f"Part_{part_index}",
                        "semantic_score_10": f"{float(detail.get('score_10', 0.0)):.6f}",
                    }
                )

    return str(output_path.resolve())


def _main_label_text(distribution: Any) -> str:
    if not isinstance(distribution, dict) or not distribution:
        return "N/A"
    best_label = None
    best_ratio = -1.0
    for label, item in distribution.items():
        ratio = item.get("ratio", 0.0) if isinstance(item, dict) else item
        ratio = _clamp01(ratio)
        if ratio > best_ratio:
            best_label = label
            best_ratio = ratio
    return "N/A" if best_label is None else f"Label {best_label} ({best_ratio:.0%})"


def _write_score_heatmap_html(
    *,
    parts: Sequence[trimesh.Trimesh],
    part_ids: Sequence[str],
    scores: Sequence[float],
    label_prefix: str,
    channel: str,
    title: str,
    output_path: Path,
    semantic_details: Sequence[Dict[str, Any]] | None = None,
) -> None:
    import plotly.graph_objects as go

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = go.Figure()
    colorbar_color = "red" if channel == "red" else "blue"
    hover_label = "AM" if channel == "red" else "SEM"

    for idx, part in enumerate(parts):
        score = _clamp01(scores[idx] if idx < len(scores) else 0.0)
        score_10 = score * 10.0
        intensity = int(255 * (1.0 - score))
        if channel == "red":
            color = f"rgb(255, {intensity}, {intensity})"
        elif channel == "blue":
            color = f"rgb({intensity}, {intensity}, 255)"
        else:
            raise ValueError(f"Unsupported heatmap channel: {channel}")

        v = np.asarray(part.vertices)
        f = np.asarray(part.faces)
        part_name = part_ids[idx] if idx < len(part_ids) else f"Part_{idx}"
        semantic_extra = ""
        if semantic_details is not None and idx < len(semantic_details):
            detail = semantic_details[idx]
            semantic_extra = (
                f"<br>part sem: {detail.get('part_score_10', 0.0):.2f}/10"
                f"<br>label sem: {detail.get('label_score_10', 0.0):.2f}/10"
                f"<br>{_main_label_text(detail.get('label_distribution', {}))}"
            )

        fig.add_trace(
            go.Mesh3d(
                x=v[:, 0],
                y=v[:, 1],
                z=v[:, 2],
                i=f[:, 0],
                j=f[:, 1],
                k=f[:, 2],
                color=color,
                opacity=1.0,
                name=f"{part_name} ({label_prefix}:{score_10:.2f}/10)",
                hovertemplate=(
                    f"<b>{part_name}</b><br>{hover_label}: {score_10:.2f}/10"
                    f"{semantic_extra}<extra></extra>"
                ),
            )
        )

    if parts:
        vertices = [np.asarray(part.vertices) for part in parts if len(part.vertices) > 0]
        center = np.vstack(vertices).mean(axis=0) if vertices else np.zeros(3)
    else:
        center = np.zeros(3)
    fig.add_trace(
        go.Scatter3d(
            x=[center[0], center[0]],
            y=[center[1], center[1]],
            z=[center[2], center[2]],
            mode="markers",
            marker=dict(
                size=0.1,
                color=[0.0, 10.0],
                cmin=0.0,
                cmax=10.0,
                colorscale=[[0, "white"], [1, colorbar_color]],
                showscale=True,
                colorbar=dict(
                    title=f"{label_prefix}<br>Score",
                    tickvals=[0, 2.5, 5, 7.5, 10],
                    ticktext=["0", "2.5", "5", "7.5", "10"],
                ),
            ),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=title,
        scene={**_axis_limits(parts), "aspectmode": "cube", "camera": dict(eye=dict(x=1.5, y=1.5, z=1.2)), "bgcolor": "rgba(0,0,0,0)"},
        height=800,
        width=1200,
        showlegend=True,
        margin=dict(l=0, r=0, t=48, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def _score_color(value: float, max_value: float) -> str:
    ratio = 0.0 if max_value <= 0 else max(0.0, min(1.0, value / max_value))
    if ratio >= 0.72:
        return "#16803c"
    if ratio >= 0.52:
        return "#b7791f"
    return "#b42318"


def _badge(text: str, value: float, max_value: float) -> str:
    color = _score_color(value, max_value)
    return (
        f"<span class=\"badge\" style=\"background:{color};\">"
        f"{text}: {value:.2f}/10</span>"
    )


def _metrics_table(metrics: Dict[str, Any]) -> str:
    am = metrics["am"]
    sem = metrics["semantic"]
    rows = [
        ("parts", metrics["n_parts"]),
        ("steps", metrics["n_steps"]),
        ("successful_splits", metrics["successful_splits"]),
        ("failed_splits", metrics["failed_splits"]),
        ("AM / 10", f"{am['am_score_10']:.4f}"),
        ("concavity / 10", f"{am['concavity_score_10']:.4f}"),
        ("overhang / 10", f"{am['overhang_score_10']:.4f}"),
        ("roughness / 10", f"{am['roughness_score_10']:.4f}"),
        ("SEM / 10", f"{sem['semantic_score_10']:.4f}"),
        ("part semantic / 10", f"{sem['part_semantic_score_10']:.4f}"),
        ("label semantic / 10", f"{sem['label_semantic_score_10']:.4f}"),
        ("raw AM / 6", f"{am['am_total']:.4f}"),
        ("raw SEM / 1", f"{sem['semantic_total']:.4f}"),
    ]
    body = "\n".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f"<table>{body}</table>"


def export_parts(result: DecompositionResult, case_dir: Path) -> List[str]:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    parts_dir = case_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    result.original_mesh.export(case_dir / "original.stl")
    files = []
    for idx, part in enumerate(result.parts):
        path = parts_dir / f"part_{idx:03d}_{result.part_ids[idx] if idx < len(result.part_ids) else idx}.stl"
        part.export(path)
        files.append(str(path.resolve()))
    return files


def write_algorithm_assembled_html(
    *,
    case_dir: Path,
    algorithm: str,
    plotlyjs: str,
    max_faces_per_part: int | None,
    include_original: bool,
    original_opacity: float,
    part_opacity: float,
) -> Dict[str, Any]:
    from rl_pd.viz.assembled_parts_html import VizCase, export_case

    return export_case(
        VizCase(
            name=algorithm,
            parts_dir=case_dir / "parts",
            output_html=case_dir / f"{algorithm}_assembled.html",
            original_mesh=case_dir / "original.stl" if (case_dir / "original.stl").is_file() else None,
        ),
        include_original=include_original,
        original_opacity=original_opacity,
        part_opacity=part_opacity,
        max_faces_per_part=max_faces_per_part,
        include_plotlyjs=True if plotlyjs == "embed" else "cdn",
    )


def _relative_href(target: Path, base_dir: Path) -> str:
    target = target.resolve()
    base_dir = base_dir.resolve()
    try:
        return target.relative_to(base_dir).as_posix()
    except ValueError:
        return target.as_posix()


def write_model_compare_html(
    *,
    output_path: Path,
    model_id: str,
    metrics_by_algorithm: Dict[str, Dict[str, Any]],
    assembled_html_by_algorithm: Dict[str, Path],
) -> None:
    sections = []
    for algorithm in ("binary", "planar"):
        if algorithm not in metrics_by_algorithm:
            continue
        metrics = metrics_by_algorithm[algorithm]
        href = _relative_href(
            assembled_html_by_algorithm[algorithm],
            output_path.parent,
        )
        am_badge = _badge("AM", metrics["am"]["am_score_10"], 10.0)
        sem_badge = _badge("SEM", metrics["semantic"]["semantic_score_10"], 10.0)
        heatmap_links = []
        if "am_heatmap_html" in metrics:
            heatmap_links.append(
                f"<a href=\"{_relative_href(Path(metrics['am_heatmap_html']), output_path.parent)}\" target=\"_blank\">AM heatmap</a>"
            )
        if "semantic_heatmap_html" in metrics:
            heatmap_links.append(
                f"<a href=\"{_relative_href(Path(metrics['semantic_heatmap_html']), output_path.parent)}\" target=\"_blank\">SEM heatmap</a>"
            )
        if "semantic_progress_csv" in metrics:
            heatmap_links.append(
                f"<a href=\"{_relative_href(Path(metrics['semantic_progress_csv']), output_path.parent)}\" target=\"_blank\">SEM by split CSV</a>"
            )
        links_html = "" if not heatmap_links else f"<p class=\"links\">{' | '.join(heatmap_links)}</p>"
        sections.append(
            f"<section><h2>{algorithm} {am_badge} {sem_badge}</h2>"
            f"<iframe src=\"{href}\" title=\"{algorithm} assembled view\"></iframe>"
            f"{links_html}"
            f"{_metrics_table(metrics)}</section>"
        )
    body = "\n".join(sections)
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{model_id} binary vs planar</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2933; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 24px; }}
    section {{ border: 1px solid #d7dde5; border-radius: 8px; padding: 14px; }}
    iframe {{ border: 0; width: 100%; height: 760px; background: white; }}
    h1 {{ margin: 0 0 18px; }}
    h2 {{ margin: 0 0 10px; font-size: 18px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 12px; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #e5e9ef; padding: 6px 8px; text-align: left; }}
    th {{ width: 190px; color: #52606d; }}
    .badge {{ color: white; border-radius: 999px; padding: 4px 9px; font-size: 12px; margin-left: 8px; }}
    .links {{ margin: 8px 0 0; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>{model_id}</h1>
  <div class="grid">{body}</div>
</body>
</html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


def write_index(output_dir: Path, rows: Iterable[Dict[str, Any]]) -> None:
    tr = []
    for row in rows:
        rel = Path(row["html"]).relative_to(output_dir).as_posix()
        csv_rel = (
            Path(row["semantic_progress_csv"]).relative_to(output_dir).as_posix()
            if row.get("semantic_progress_csv")
            else ""
        )
        csv_link = f"<a href=\"{csv_rel}\">csv</a>" if csv_rel else ""
        tr.append(
            "<tr>"
            f"<td><a href=\"{rel}\">{row['model_id']}</a></td>"
            f"<td>{row['algorithm']}</td>"
            f"<td>{row['n_parts']}</td>"
            f"<td>{row['successful_splits']}/{row['split_attempts']}</td>"
            f"<td>{_badge('AM', row['am']['am_score_10'], 10.0)}</td>"
            f"<td>{row['am']['concavity_score_10']:.3f}</td>"
            f"<td>{row['am']['overhang_score_10']:.3f}</td>"
            f"<td>{row['am']['roughness_score_10']:.3f}</td>"
            f"<td>{_badge('SEM', row['semantic']['semantic_score_10'], 10.0)}</td>"
            f"<td>{row['semantic']['part_semantic_score_10']:.3f}</td>"
            f"<td>{row['semantic']['label_semantic_score_10']:.3f}</td>"
            f"<td>{csv_link}</td>"
            "</tr>"
        )
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Binary vs Planar Common Evaluation</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2933; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #e5e9ef; padding: 7px 8px; text-align: left; }}
    th {{ color: #52606d; }}
    .badge {{ color: white; border-radius: 999px; padding: 4px 9px; font-size: 12px; display: inline-block; }}
  </style>
</head>
<body>
  <h1>Binary vs Planar Common Evaluation</h1>
  <table>
    <thead>
      <tr>
        <th>model</th><th>algorithm</th><th>parts</th><th>splits</th>
        <th>AM / 10</th><th>concavity / 10</th><th>overhang / 10</th><th>roughness / 10</th>
        <th>SEM / 10</th><th>part sem / 10</th><th>label sem / 10</th><th>SEM CSV</th>
      </tr>
    </thead>
    <tbody>{''.join(tr)}</tbody>
  </table>
</body>
</html>"""
    (output_dir / "index.html").write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", default=str(DEFAULT_DATASET_JSON))
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--binary-model", default=str(DEFAULT_BINARY_MODEL))
    parser.add_argument("--binary-run-config", default=str(DEFAULT_BINARY_RUN_CONFIG))
    parser.add_argument("--planar-model", default=str(DEFAULT_PLANAR_MODEL))
    parser.add_argument("--planar-config", default=str(DEFAULT_PLANAR_CONFIG))
    parser.add_argument("--algorithms", default="binary,planar")
    parser.add_argument("--planar-force-binary", action="store_true")
    parser.add_argument("--semantic-cache-dir", default=str(ROOT / "rl_pd" / "semantic_cache_airplane5_new"))
    parser.add_argument("--semantic-category", default="Airplane")
    parser.add_argument("--semantic-weight", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--plotlyjs", choices=("cdn", "embed"), default="cdn")
    parser.add_argument("--max-faces-per-part", type=int, default=None)
    parser.add_argument("--include-original", action="store_true")
    parser.add_argument("--original-opacity", type=float, default=0.18)
    parser.add_argument("--part-opacity", type=float, default=1.0)
    parser.add_argument(
        "--stop-on-stall",
        type=int,
        default=2,
        help="Stop an episode after N repeated failed no-op actions. Set 0 to disable.",
    )
    parser.add_argument("--no-html", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    algorithms = {item.strip() for item in args.algorithms.split(",") if item.strip()}
    unknown = algorithms - {"binary", "planar"}
    if unknown:
        raise ValueError(f"Unknown algorithms: {sorted(unknown)}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = _resolve(args.output_dir) if args.output_dir else ROOT / "rl_pd" / "outputs" / f"compare_binary_planar_common_eval_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh_paths = _load_dataset_meshes(_resolve(args.dataset_json), args.num_models)
    evaluator = CommonEvaluator(
        category=args.semantic_category,
        semantic_weight=args.semantic_weight,
        semantic_cache_dir=_resolve(args.semantic_cache_dir) if args.semantic_cache_dir else None,
        device=args.device,
    )

    binary_model = None
    binary_run_config = None
    if "binary" in algorithms:
        binary_model_path = _resolve(args.binary_model)
        if not binary_model_path.is_file():
            raise FileNotFoundError(f"Binary model not found: {binary_model_path}")
        binary_model = SAC.load(str(binary_model_path), device=args.policy_device)
        binary_run_config = _load_binary_run_config(_resolve(args.binary_run_config))

    planar_model = None
    planar_config = None
    if "planar" in algorithms:
        planar_model_path = _resolve(args.planar_model)
        if not planar_model_path.is_file():
            raise FileNotFoundError(f"Planar model not found: {planar_model_path}")
        planar_model = SAC.load(str(planar_model_path), device=args.policy_device)
        planar_config = _load_planar_config(_resolve(args.planar_config))

    rows: List[Dict[str, Any]] = []
    results_by_model: Dict[str, Dict[str, DecompositionResult]] = {}
    metrics_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for mesh_index, mesh_path in enumerate(mesh_paths):
        model_id = _model_id(mesh_path)
        print(f"\n[{mesh_index + 1}/{len(mesh_paths)}] {model_id}")
        results_by_model[model_id] = {}
        metrics_by_model[model_id] = {}

        if "binary" in algorithms:
            assert binary_model is not None and binary_run_config is not None
            print("  binary policy")
            result = run_binary_policy(
                model=binary_model,
                mesh_path=mesh_path,
                mesh_index=mesh_index,
                run_config=binary_run_config,
                max_steps=args.max_steps,
                stochastic=args.stochastic,
                stop_on_stall=max(0, int(args.stop_on_stall)),
            )
            metrics = evaluator.evaluate(result)
            results_by_model[model_id]["binary"] = result
            metrics_by_model[model_id]["binary"] = metrics

        if "planar" in algorithms:
            assert planar_model is not None and planar_config is not None
            print("  planar policy")
            result = run_planar_policy(
                model=planar_model,
                mesh_path=mesh_path,
                config=planar_config,
                max_steps=args.max_steps,
                stochastic=args.stochastic,
                force_binary_split=args.planar_force_binary,
                stop_on_stall=max(0, int(args.stop_on_stall)),
            )
            metrics = evaluator.evaluate(result)
            results_by_model[model_id]["planar"] = result
            metrics_by_model[model_id]["planar"] = metrics

        model_dir = output_dir / model_id
        for algorithm, result in results_by_model[model_id].items():
            case_dir = model_dir / algorithm
            part_files = export_parts(result, case_dir)
            metrics = metrics_by_model[model_id][algorithm]
            metrics["part_files"] = part_files
            semantic_progress_csv = write_semantic_progress_csv(
                result=result,
                evaluator=evaluator,
                output_path=case_dir / f"{algorithm}_semantic_by_split.csv",
            )
            metrics["semantic_progress_csv"] = semantic_progress_csv
            if not args.no_html:
                viz_summary = write_algorithm_assembled_html(
                    case_dir=case_dir,
                    algorithm=algorithm,
                    plotlyjs=args.plotlyjs,
                    max_faces_per_part=args.max_faces_per_part,
                    include_original=args.include_original,
                    original_opacity=args.original_opacity,
                    part_opacity=args.part_opacity,
                )
                metrics["assembled_html"] = viz_summary["output_html"]
                quality_details = _part_quality_details(result.parts, metrics["am"])
                semantic_details = _part_semantic_details(metrics, len(result.parts))
                am_heatmap_path = case_dir / f"{algorithm}_am_heatmap.html"
                semantic_heatmap_path = case_dir / f"{algorithm}_semantic_heatmap.html"
                _write_score_heatmap_html(
                    parts=result.parts,
                    part_ids=result.part_ids,
                    scores=[item.get("quality_ratio", 0.0) for item in quality_details],
                    label_prefix="AM",
                    channel="red",
                    title=f"{model_id} {algorithm} AM heatmap",
                    output_path=am_heatmap_path,
                )
                _write_score_heatmap_html(
                    parts=result.parts,
                    part_ids=result.part_ids,
                    scores=[item.get("score", 0.0) for item in semantic_details],
                    label_prefix="SEM",
                    channel="blue",
                    title=f"{model_id} {algorithm} semantic heatmap",
                    output_path=semantic_heatmap_path,
                    semantic_details=semantic_details,
                )
                metrics["am_heatmap_html"] = str(am_heatmap_path.resolve())
                metrics["semantic_heatmap_html"] = str(semantic_heatmap_path.resolve())
                metrics["part_details"] = _jsonable(
                    [
                        {
                            "id": result.part_ids[idx] if idx < len(result.part_ids) else f"Part_{idx}",
                            "quality": quality_details[idx] if idx < len(quality_details) else {},
                            "semantic": semantic_details[idx] if idx < len(semantic_details) else {},
                        }
                        for idx in range(len(result.parts))
                    ]
                )
            (case_dir / "metrics.json").write_text(
                json.dumps(_jsonable(metrics), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            row = {
                **metrics,
                "html": str((model_dir / f"{model_id}_compare.html").resolve()),
            }
            rows.append(row)
            print(
                f"    {algorithm}: parts={metrics['n_parts']} "
                f"splits={metrics['successful_splits']}/{metrics['split_attempts']} "
                f"AM={metrics['am']['am_score_10']:.3f}/10 "
                f"SEM={metrics['semantic']['semantic_score_10']:.3f}/10 "
                f"(part={metrics['semantic']['part_semantic_score_10']:.3f}/10, "
                f"label={metrics['semantic']['label_semantic_score_10']:.3f}/10)"
            )

        if not args.no_html:
            write_model_compare_html(
                output_path=model_dir / f"{model_id}_compare.html",
                model_id=model_id,
                metrics_by_algorithm=metrics_by_model[model_id],
                assembled_html_by_algorithm={
                    algorithm: Path(metrics["assembled_html"])
                    for algorithm, metrics in metrics_by_model[model_id].items()
                    if "assembled_html" in metrics
                },
            )

    summary = {
        "output_dir": str(output_dir.resolve()),
        "dataset_json": str(_resolve(args.dataset_json)),
        "mesh_paths": mesh_paths,
        "algorithms": sorted(algorithms),
        "max_steps": args.max_steps,
        "rows": _jsonable(rows),
    }
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not args.no_html:
        write_index(output_dir, rows)

    print(f"\nSaved comparison: {output_dir}")
    if not args.no_html:
        print(f"Index HTML: {output_dir / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
