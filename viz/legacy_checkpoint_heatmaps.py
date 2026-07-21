"""Create legacy-style AM/SEM heatmaps from checkpoint rollout outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import trimesh

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_pd.eval.compare_binary_planar_common_eval import (  # noqa: E402
    CommonEvaluator,
    DecompositionResult,
    _jsonable,
    _part_quality_details,
    _part_semantic_details,
    _write_score_heatmap_html,
)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _part_id_from_file(path: Path) -> str:
    stem = path.stem
    parts = stem.split("_", 2)
    if len(parts) == 3 and parts[0] == "part":
        return parts[2]
    return stem


def _load_model_result(model_dir: Path) -> DecompositionResult:
    summary_path = model_dir / "summary.json"
    original_path = model_dir / "original.obj"
    parts_dir = model_dir / "final_parts"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary: {summary_path}")
    if not original_path.is_file():
        raise FileNotFoundError(f"Missing original mesh: {original_path}")
    if not parts_dir.is_dir():
        raise FileNotFoundError(f"Missing final parts directory: {parts_dir}")

    summary = _load_json(summary_path)
    part_files = sorted(parts_dir.glob("*.obj"))
    if not part_files:
        raise FileNotFoundError(f"No final part OBJ files in: {parts_dir}")

    parts = [trimesh.load_mesh(path, process=False) for path in part_files]
    part_ids = [_part_id_from_file(path) for path in part_files]
    original_mesh = trimesh.load_mesh(original_path, process=False)
    return DecompositionResult(
        algorithm="legacy_current_checkpoint",
        model_id=model_dir.name,
        mesh_path=str(summary.get("mesh_path") or original_path),
        original_mesh=original_mesh,
        parts=parts,
        part_ids=part_ids,
        transform_history={},
        steps=list(summary.get("steps") or []),
        terminated=bool(summary.get("terminated", False)),
        truncated=bool(summary.get("truncated", False)),
    )


def _write_index(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "<!doctype html><meta charset='utf-8'>",
        "<title>Legacy Checkpoint Heatmaps</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px}"
        "table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:8px}"
        "th{background:#f4f4f4}a{margin-right:10px}</style>",
        "<h1>Legacy Checkpoint Heatmaps</h1>",
        "<table>",
        "<tr><th>Model</th><th>Parts</th><th>AM</th><th>SEM</th><th>Links</th></tr>",
    ]
    for row in rows:
        am_rel = Path(row["am_heatmap_html"]).relative_to(output_dir).as_posix()
        sem_rel = Path(row["semantic_heatmap_html"]).relative_to(output_dir).as_posix()
        lines.append(
            "<tr>"
            f"<td>{row['model_id']}</td>"
            f"<td>{row['n_parts']}</td>"
            f"<td>{row['am_score_10']:.3f}/10</td>"
            f"<td>{row['semantic_score_10']:.3f}/10</td>"
            f"<td><a href='{am_rel}'>AM red heatmap</a>"
            f"<a href='{sem_rel}'>SEM blue heatmap</a></td>"
            "</tr>"
        )
    lines.extend(["</table>"])
    (output_dir / "legacy_heatmap_index.html").write_text("\n".join(lines), encoding="utf-8")


def build_heatmaps(
    rollout_dir: Path,
    *,
    semantic_category: str,
    semantic_weight: float,
    semantic_cache_dir: Path | None,
    device: str,
) -> Path:
    output_dir = rollout_dir / "legacy_score_heatmaps"
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluator = CommonEvaluator(
        category=semantic_category,
        semantic_weight=semantic_weight,
        semantic_cache_dir=semantic_cache_dir,
        device=device,
    )

    rows: list[dict[str, Any]] = []
    for model_dir in sorted(path for path in rollout_dir.iterdir() if path.is_dir()):
        if not (model_dir / "summary.json").is_file():
            continue
        result = _load_model_result(model_dir)
        metrics = evaluator.evaluate(result)
        quality_details = _part_quality_details(result.parts, metrics["am"])
        semantic_details = _part_semantic_details(metrics, len(result.parts))

        model_out = output_dir / result.model_id
        model_out.mkdir(parents=True, exist_ok=True)
        am_path = model_out / "am_red_heatmap.html"
        sem_path = model_out / "sem_blue_heatmap.html"
        _write_score_heatmap_html(
            parts=result.parts,
            part_ids=result.part_ids,
            scores=[item.get("quality_ratio", 0.0) for item in quality_details],
            label_prefix="AM",
            channel="red",
            title=f"{result.model_id} AM red heatmap",
            output_path=am_path,
        )
        _write_score_heatmap_html(
            parts=result.parts,
            part_ids=result.part_ids,
            scores=[item.get("score", 0.0) for item in semantic_details],
            label_prefix="SEM",
            channel="blue",
            title=f"{result.model_id} SEM blue heatmap",
            output_path=sem_path,
            semantic_details=semantic_details,
        )

        metrics["part_details"] = {
            "quality": quality_details,
            "semantic": semantic_details,
        }
        metrics["am_heatmap_html"] = str(am_path.resolve())
        metrics["semantic_heatmap_html"] = str(sem_path.resolve())
        (model_out / "metrics.json").write_text(
            json.dumps(_jsonable(metrics), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        rows.append(
            {
                "model_id": result.model_id,
                "n_parts": len(result.parts),
                "am_score_10": float(metrics["am"]["am_score_10"]),
                "semantic_score_10": float(metrics["semantic"]["semantic_score_10"]),
                "am_heatmap_html": str(am_path.resolve()),
                "semantic_heatmap_html": str(sem_path.resolve()),
            }
        )

    if not rows:
        raise RuntimeError(f"No model rollout summaries found in: {rollout_dir}")
    _write_index(output_dir, rows)
    (output_dir / "summary.json").write_text(
        json.dumps(_jsonable(rows), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-dir", required=True)
    parser.add_argument("--semantic-category", default="Chair")
    parser.add_argument("--semantic-weight", type=float, default=10.0)
    parser.add_argument("--semantic-cache-dir", default=str(ROOT / "rl_pd" / "semantic_cache_chair5"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out = build_heatmaps(
        _resolve(args.rollout_dir),
        semantic_category=args.semantic_category,
        semantic_weight=args.semantic_weight,
        semantic_cache_dir=_resolve(args.semantic_cache_dir) if args.semantic_cache_dir else None,
        device=args.device,
    )
    print(f"Legacy heatmaps written to: {out}")
    print(f"Index: {out / 'legacy_heatmap_index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
