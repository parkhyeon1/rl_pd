#!/usr/bin/env python3
"""Batch-generate manual split sequence HTML views."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANUAL_ROOT = ROOT / "rl_pd" / "outputs" / "manual_interactive_split_eval"
DEFAULT_OUTPUT_ROOT = ROOT / "rl_pd" / "outputs" / "manual_split_sequence_views_by_method"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _session_id(metrics_path: Path, model_id: str) -> str:
    return metrics_path.parents[1].name.replace(f"{model_id}_", "")


def _session_method(metrics: dict[str, Any]) -> str:
    methods = [str(step.get("splitter", "")) for step in metrics.get("manual_steps", []) if step.get("splitter")]
    unique = sorted(set(methods))
    return unique[0] if len(unique) == 1 else "mixed"


def _collect_latest(manual_root: Path, exclude_model_ids: set[str]) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for metrics_path in sorted(manual_root.glob("*_*/manual/metrics.json")):
        metrics = _load_json(metrics_path)
        model_id = str(metrics.get("model_id") or metrics_path.parents[1].name.split("_")[0])
        if model_id in exclude_model_ids:
            continue
        method = _session_method(metrics)
        if method == "mixed":
            continue
        session = _session_id(metrics_path, model_id)
        key = (model_id, method)
        item = {
            "model_id": model_id,
            "method": method,
            "session_id": session,
            "metrics_path": metrics_path,
            "metrics": metrics,
        }
        if key not in latest or session > str(latest[key]["session_id"]):
            latest[key] = item
    return sorted(latest.values(), key=lambda item: (str(item["model_id"]), str(item["method"])))


def _write_index(output_root: Path, summaries: list[dict[str, Any]]) -> Path:
    rows = []
    for summary in summaries:
        out_dir = Path(summary["output_dir"])
        rel_index = Path(summary["index_html"]).relative_to(output_root)
        steps = summary.get("steps", [])
        last = steps[-1] if steps else {}
        report = last.get("report", {})
        status = "ok" if all((step.get("report") or {}).get("split_success") for step in steps) else "stopped"
        rows.append(
            "<tr>"
            f"<td>{summary['model_id']}</td>"
            f"<td>{summary.get('method', '')}</td>"
            f"<td>{summary['session_id']}</td>"
            f"<td>{len(steps)}</td>"
            f"<td>{len(summary.get('final_part_ids', []))}</td>"
            f"<td>{status}</td>"
            f"<td>{report.get('reason') or ''}</td>"
            f'<td><a href="{rel_index.as_posix()}">open</a></td>'
            f'<td>{out_dir.name}</td>'
            "</tr>"
        )
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Manual split sequence views by method</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2933; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #d8dee9; padding: 8px 10px; text-align: left; }}
    th {{ background: #f5f7fa; }}
    code {{ font-size: 12px; }}
  </style>
</head>
<body>
  <h1>Manual split sequence views by method</h1>
  <table>
    <thead>
      <tr>
        <th>model</th><th>method</th><th>session</th><th>steps</th>
        <th>final parts</th><th>status</th><th>reason</th><th>index</th><th>folder</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    index_path = output_root / "index.html"
    index_path.write_text(html, encoding="utf-8")
    return index_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual-root", default=str(DEFAULT_MANUAL_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--exclude-model-id", action="append", default=[])
    parser.add_argument("--max-faces-per-mesh", type=int, default=None)
    parser.add_argument("--step-layout", choices=("offset", "assembly-plane"), default="assembly-plane")
    parser.add_argument("--export-final-parts", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manual_root = Path(args.manual_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    items = _collect_latest(manual_root, set(args.exclude_model_id))
    summaries: list[dict[str, Any]] = []

    for item in items:
        model_id = str(item["model_id"])
        method = str(item["method"])
        session_id = str(item["session_id"])
        out_dir = output_root / method / f"{model_id}_{session_id}"
        cmd = [
            sys.executable,
            "-B",
            "-m",
            "rl_pd.visualization_scripts.visualize_manual_split_sequence",
            "--metrics-json",
            str(item["metrics_path"]),
            "--output-dir",
            str(out_dir),
            "--step-layout",
            args.step_layout,
        ]
        if args.max_faces_per_mesh:
            cmd.extend(["--max-faces-per-mesh", str(args.max_faces_per_mesh)])
        if args.export_final_parts:
            cmd.append("--export-final-parts")
        print(f"[RUN] {model_id} {method} {session_id}")
        subprocess.run(cmd, cwd=str(ROOT), check=True)
        summary_path = out_dir / "sequence_summary.json"
        summary = _load_json(summary_path)
        summary["method"] = method
        summaries.append(summary)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    index_path = _write_index(output_root, summaries)
    batch_summary = {
        "output_root": str(output_root),
        "index_html": str(index_path),
        "count": len(summaries),
        "items": summaries,
    }
    (output_root / "batch_summary.json").write_text(
        json.dumps(batch_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"index_html": str(index_path), "count": len(summaries)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
