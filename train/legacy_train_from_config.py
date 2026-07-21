"""Run the legacy SAC trainer through an rl_pd wrapper.

The wrapper keeps the proven implementation in
``pointmae/pointmae/pointmae/reinforcement_pd/train_from_config.py`` intact,
but writes a prepared config with absolute mesh paths and outputs redirected
under ``rl_pd/outputs``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_DIR = PROJECT_ROOT / "pointmae" / "pointmae" / "pointmae" / "reinforcement_pd"
DEFAULT_LEGACY_CONFIG = LEGACY_DIR / "config_default.yaml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "rl_pd" / "outputs"
DEFAULT_DATASET_JSON = PROJECT_ROOT / "decomposition_test" / "batch_result_latest.json"
DEFAULT_ALL_MODELS_JSON = PROJECT_ROOT / "decomposition_test" / "all_models.json"
DEFAULT_GNN_CHECKPOINT = (
    PROJECT_ROOT
    / "observation"
    / "outputs"
    / "gnn_checkpoints_full_v2"
    / "part_decomp_gnn_epoch_050.pt"
)
SEMANTIC_CATEGORY_NAMES = {
    "airplane": "Airplane",
    "chair": "Chair",
    "table": "Table",
}
SHAPENET_CATEGORY_IDS = {
    "airplane": "02691156",
    "chair": "03001627",
    "table": "04379243",
}


def _resolve_legacy_path(value: str) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((LEGACY_DIR / path).resolve())


def _resolve_legacy_paths(values: list[str]) -> list[str]:
    return [_resolve_legacy_path(v) for v in values]


def _normalize_mesh_path_for_host(value: str) -> str:
    raw = str(value).strip()
    normalized = raw.replace("\\", "/")
    if os.name != "nt" and len(normalized) >= 2 and normalized[1] == ":":
        drive = normalized[0].lower()
        rest = normalized[2:].lstrip("/")
        return f"/mnt/{drive}/{rest}"
    path = Path(raw)
    if path.is_absolute():
        return str(path)
    alt = Path(normalized)
    if alt.is_absolute():
        return str(alt)
    return str((PROJECT_ROOT / path).resolve())


def _mesh_identity(path: str) -> str:
    normalized = path.replace("\\", "/")
    parent = Path(normalized).parent.name
    if parent == "models":
        return Path(normalized).parents[1].name
    return parent


def _append_unique_mesh(out: list[str], seen: set[str], raw: str) -> None:
    path = _normalize_mesh_path_for_host(raw)
    key = _mesh_identity(path)
    if key in seen:
        return
    seen.add(key)
    out.append(path)


def _load_category_meshes(
    dataset_json: Path,
    *,
    category: str,
    limit: int,
) -> list[str]:
    data = json.loads(dataset_json.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    tc = data.get("test_config") or {}
    entries.extend(tc.get("model_details") or [])
    entries.extend(data.get("results") or [])

    out: list[str] = []
    seen: set[str] = set()
    wanted = category.lower()
    for entry in entries:
        if str(entry.get("category", "")).lower() != wanted:
            continue
        raw = entry.get("path") or entry.get("model")
        if not raw:
            continue
        _append_unique_mesh(out, seen, str(raw))
        if len(out) >= int(limit):
            break
    if len(out) < int(limit):
        synset_id = SHAPENET_CATEGORY_IDS.get(wanted)
        if synset_id:
            for fallback in (
                DEFAULT_ALL_MODELS_JSON,
                PROJECT_ROOT / "ShapeNetCore_single_component" / synset_id,
                PROJECT_ROOT / "ShapeNetCore_watertight" / synset_id,
                PROJECT_ROOT / "ShapeNetCore_extracted" / synset_id,
            ):
                if len(out) >= int(limit) or not fallback.exists():
                    continue
                if fallback.is_file():
                    fallback_data = json.loads(fallback.read_text(encoding="utf-8"))
                    for raw in fallback_data.get("models", []):
                        if f"\\{synset_id}\\" not in raw and f"/{synset_id}/" not in raw:
                            continue
                        _append_unique_mesh(out, seen, str(raw))
                        if len(out) >= int(limit):
                            break
                else:
                    for mesh_file in sorted(fallback.rglob("*.obj")):
                        _append_unique_mesh(out, seen, str(mesh_file))
                        if len(out) >= int(limit):
                            break
        if len(out) < int(limit):
            print(
                f"[rl_pd] warning: requested {limit} meshes for category={category!r}, "
                f"but only found {len(out)} post-processed decomposition-test meshes; "
                f"continuing with available meshes."
            )
    if not out:
        raise RuntimeError(f"No meshes found for category={category!r} in {dataset_json}")
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_config(
    config_path: Path,
    *,
    run_name: str | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    mesh_path: str | None = None,
    total_timesteps: int | None = None,
    n_envs: int | None = None,
    use_multi_model: bool = False,
    use_gnn_observation: bool = True,
    gnn_checkpoint_path: str | None = None,
    split_mode: str = "binary",
    category_dataset: str | None = None,
    num_models: int = 30,
    dataset_json: Path = DEFAULT_DATASET_JSON,
    mesh_source: str = "decomposition_test_processed",
    save_freq: int | None = None,
    semantic_cache_dir: str | None = None,
    env_cuda_devices: str | None = None,
) -> Path:
    """Create a prepared config for legacy training and return its path."""
    config_path = config_path.resolve()
    config = _load_yaml(config_path)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = run_name or f"{config_path.stem}_{stamp}"
    run_root = (output_root / name).resolve()
    prepared_dir = run_root / "prepared_configs"
    prepared_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = config["environment"]
    train_cfg = config["training"]

    if category_dataset:
        category_key = category_dataset.lower()
        if mesh_source == "decomposition_test_processed":
            env_cfg["mesh_path"] = _load_category_meshes(
                dataset_json,
                category=category_key,
                limit=int(num_models),
            )
        else:
            raise ValueError("mesh_source must be 'decomposition_test_processed'")
        env_cfg["semantic_category"] = SEMANTIC_CATEGORY_NAMES.get(
            category_key,
            category_dataset,
        )
        config.setdefault("multi_model", {})
        config["multi_model"]["enabled"] = True
        config["multi_model"]["mesh_paths"] = env_cfg["mesh_path"]
    elif mesh_path:
        env_cfg["mesh_path"] = str(Path(mesh_path).resolve())
    elif use_multi_model and config.get("multi_model", {}).get("mesh_paths"):
        env_cfg["mesh_path"] = _resolve_legacy_paths(config["multi_model"]["mesh_paths"])
        config["multi_model"]["enabled"] = True
    else:
        env_cfg["mesh_path"] = _resolve_legacy_path(env_cfg["mesh_path"])
    
    split_mode = str(split_mode)
    if split_mode not in {"binary", "multi_component"}:
        raise ValueError("split_mode must be 'binary' or 'multi_component'")
    env_cfg["split_mode"] = split_mode
    env_cfg["force_binary_split"] = split_mode == "binary"
    
    env_cfg["use_gnn_observation"] = bool(use_gnn_observation)
    if use_gnn_observation:
        env_cfg["gnn_checkpoint_path"] = str(
            Path(gnn_checkpoint_path).resolve() if gnn_checkpoint_path else DEFAULT_GNN_CHECKPOINT.resolve()
        )
        env_cfg.setdefault("gnn_device", None)

    if total_timesteps is not None:
        train_cfg["total_timesteps"] = int(total_timesteps)
    if n_envs is not None:
        train_cfg["n_envs"] = int(n_envs)
    if save_freq is not None:
        train_cfg["save_freq"] = int(save_freq)
    if semantic_cache_dir is not None:
        cache_path = Path(semantic_cache_dir)
        if not cache_path.is_absolute():
            cache_path = run_root / cache_path
        env_cfg["semantic_cache_dir"] = str(cache_path.resolve())
    if env_cuda_devices:
        devices = [item.strip() for item in str(env_cuda_devices).split(",") if item.strip()]
        env_cfg["env_cuda_devices"] = devices
    env_cfg["worker_log_dir"] = str((run_root / "worker_logs").resolve())

    train_cfg["tensorboard_log_dir"] = str((run_root / "tensorboard").resolve())
    train_cfg["model_save_dir"] = str((run_root / "models").resolve())

    config.setdefault("rl_pd_wrapper", {})
    config["rl_pd_wrapper"].update(
        {
            "source_config": str(config_path),
            "legacy_dir": str(LEGACY_DIR),
            "output_root": str(run_root),
            "observation_mode": "legacy_point_m2ae_plus_gnn"
            if use_gnn_observation
            else "legacy_point_m2ae",
            "gnn_observation": bool(use_gnn_observation),
            "gnn_checkpoint_path": env_cfg.get("gnn_checkpoint_path"),
            "split_mode": split_mode,
            "force_binary_split": env_cfg["force_binary_split"],
            "category_dataset": category_dataset,
            "mesh_source": mesh_source,
            "num_models": len(env_cfg["mesh_path"]) if isinstance(env_cfg["mesh_path"], list) else 1,
            "semantic_cache_dir": env_cfg.get("semantic_cache_dir"),
            "env_cuda_devices": env_cfg.get("env_cuda_devices"),
            "dummy_action_reference": "rl_pd.actions.dummy_policy",
        }
    )

    out_path = prepared_dir / "config_prepared.yaml"
    with out_path.open("w", encoding="utf-8") as f:
        try:
            yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
        except TypeError:
            yaml.safe_dump(config, f, allow_unicode=True)
    return out_path


def run_legacy_training(config_path: Path, resume: str | None = None) -> None:
    """Import and run the legacy trainer after preparing ``sys.path``."""
    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))

    from train_from_config import train_from_config

    old_cwd = Path.cwd()
    try:
        os.chdir(LEGACY_DIR)
        train_from_config(str(config_path), resume)
    finally:
        os.chdir(old_cwd)


def main() -> int:
    parser = argparse.ArgumentParser(description="rl_pd wrapper for legacy SAC training")
    parser.add_argument("--config", type=Path, default=DEFAULT_LEGACY_CONFIG)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mesh-path", type=str, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--use-multi-model", action="store_true")
    parser.add_argument("--category-dataset", type=str, default=None)
    parser.add_argument("--num-models", type=int, default=30)
    parser.add_argument("--dataset-json", type=Path, default=DEFAULT_DATASET_JSON)
    parser.add_argument(
        "--mesh-source",
        choices=("decomposition_test_processed",),
        default="decomposition_test_processed",
        help="Use only post-processed clean meshes from decomposition_test catalogs",
    )
    parser.add_argument("--split-mode", choices=("binary", "multi_component"), default="binary")
    parser.add_argument("--no-gnn-observation", action="store_true")
    parser.add_argument("--gnn-checkpoint", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save-freq", type=int, default=None)
    parser.add_argument("--semantic-cache-dir", type=str, default=None)
    parser.add_argument("--env-cuda-devices", type=str, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    prepared = prepare_config(
        args.config,
        run_name=args.run_name,
        output_root=args.output_root,
        mesh_path=args.mesh_path,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        use_multi_model=args.use_multi_model,
        use_gnn_observation=not args.no_gnn_observation,
        gnn_checkpoint_path=args.gnn_checkpoint,
        split_mode=args.split_mode,
        category_dataset=args.category_dataset,
        num_models=args.num_models,
        dataset_json=args.dataset_json,
        mesh_source=args.mesh_source,
        save_freq=args.save_freq,
        semantic_cache_dir=args.semantic_cache_dir,
        env_cuda_devices=args.env_cuda_devices,
    )

    print(f"[rl_pd] prepared config: {prepared}")
    if args.prepare_only:
        return 0

    run_legacy_training(prepared, args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
