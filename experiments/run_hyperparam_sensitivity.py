"""
Hyperparameter sensitivity sweeps for HyperDistill's fixed-budget structured setting.

This script isolates the best current structured variant:
  scored_structured_best_adaptive_structured_prompt_light_answer_only_low_refusal

It runs two one-dimensional sweeps:
  1) anchor coverage weight w2 (keeping w3=0.20, w4=0.05, w1=0.75-w2)
  2) softmax tau

Each point is executed in a fresh subprocess so environment-based overrides are
picked up cleanly by my_config.py and downstream modules.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = "structured_prompt_light_answer_only_low_refusal"
DEFAULT_VARIANT_KEY = f"scored_structured_best_adaptive_{DEFAULT_TEMPLATE}"


def parse_args():
    parser = argparse.ArgumentParser(description="Run HyperDistill hyperparameter sensitivity sweeps")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], default="hotpotqa")
    parser.add_argument("--graph_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--best_template", default=DEFAULT_TEMPLATE)
    parser.add_argument(
        "--anchor_weights",
        default="0.25,0.35,0.45,0.55,0.65",
        help="Comma-separated anchor coverage weights (w2). w3=0.20, w4=0.05, w1=0.75-w2.",
    )
    parser.add_argument(
        "--taus",
        default="0.10,0.15,0.20,0.30,0.40",
        help="Comma-separated softmax tau values.",
    )
    return parser.parse_args()


def parse_float_list(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def run_setting(args, run_dir: Path, env_overrides: dict[str, str]) -> dict:
    env = os.environ.copy()
    env.update(env_overrides)

    cmd = [
        sys.executable,
        str(ROOT / "experiments" / "run_structured_interface_confirm.py"),
        "--dataset",
        args.dataset,
        "--graph_dir",
        args.graph_dir,
        "--output_dir",
        str(run_dir),
        "--max_queries",
        str(args.max_queries),
        "--concurrency",
        str(args.concurrency),
        "--adaptive_budget",
        "--best_template",
        args.best_template,
        "--variant_mode",
        "adaptive_only",
    ]

    t0 = time.time()
    completed = subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    wall_time = time.time() - t0
    if completed.returncode != 0:
        raise RuntimeError(f"Subprocess failed: {' '.join(cmd)}")

    comparison_path = run_dir / "comparison.json"
    summary = json.loads(comparison_path.read_text(encoding="utf-8"))
    variant_key = next(key for key in summary.keys() if key != "config")
    metrics = summary[variant_key]
    return {
        "variant_key": variant_key,
        "em": metrics["em"] * 100,
        "f1": metrics["f1"] * 100,
        "avg_prompt_tokens": metrics.get("avg_prompt_tokens", 0.0),
        "raw_evidence_coverage": metrics.get("raw_evidence_coverage", 0.0) * 100,
        "evidence_coverage": metrics.get("evidence_coverage", 0.0) * 100,
        "avg_total_latency": metrics.get("avg_total_latency", 0.0),
        "n_failed": metrics.get("n_failed", 0),
        "wall_time": wall_time,
        "budget_tier_distribution": metrics.get("budget_tier_distribution", {}),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, args, anchor_rows: list[dict], tau_rows: list[dict]) -> None:
    def _table(rows: list[dict], name: str) -> list[str]:
        lines = [f"## {name}", "", "| Setting | EM | F1 | Avg Tokens | Latency(s) | Failed |", "|---|---:|---:|---:|---:|---:|"]
        for row in rows:
            lines.append(
                f"| {row['setting']} | {row['em']:.2f} | {row['f1']:.2f} | "
                f"{row['avg_prompt_tokens']:.1f} | {row['avg_total_latency']:.2f} | {row['n_failed']} |"
            )
        lines.append("")
        return lines

    best_anchor = max(anchor_rows, key=lambda row: row["f1"])
    best_tau = max(tau_rows, key=lambda row: row["f1"])
    lines = [
        "# HyperDistill Hyperparameter Sensitivity",
        "",
        f"- Dataset: `{args.dataset}`",
        f"- Queries: `{args.max_queries}`",
        f"- Graph: `{args.graph_dir}`",
        f"- Template: `{args.best_template}`",
        f"- Variant: `{DEFAULT_VARIANT_KEY}`",
        "",
        "## 结论摘要",
        "",
        f"- 锚点权重 sweep 的最佳点：`{best_anchor['setting']}`，F1 `{best_anchor['f1']:.2f}`。",
        f"- Softmax tau sweep 的最佳点：`{best_tau['setting']}`，F1 `{best_tau['f1']:.2f}`。",
        "- 关注点不是单点最高值，而是参数变化下曲线是否平滑、是否在默认值附近保持稳定。",
        "",
    ]
    lines.extend(_table(anchor_rows, "锚点权重（w2）"))
    lines.extend(_table(tau_rows, "Softmax Tau"))
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    anchor_weights = parse_float_list(args.anchor_weights)
    taus = parse_float_list(args.taus)

    anchor_rows = []
    for weight in anchor_weights:
        query_weight = round(0.75 - weight, 4)
        setting = f"w2={weight:.2f}"
        run_dir = output_dir / "anchor_weight" / setting.replace("=", "_").replace(".", "_")
        env_overrides = {
            "ENTRO_QUERY_RELEVANCE_WEIGHT": f"{query_weight:.4f}",
            "ENTRO_ANCHOR_COVERAGE_WEIGHT": f"{weight:.4f}",
            "ENTRO_BRIDGE_CENTRALITY_WEIGHT": "0.2000",
            "ENTRO_ENTITY_DIVERSITY_WEIGHT": "0.0500",
        }
        metrics = run_setting(args, run_dir, env_overrides)
        metrics.update(
            {
                "setting": setting,
                "query_weight": query_weight,
                "anchor_weight": weight,
                "bridge_weight": 0.20,
                "diversity_weight": 0.05,
            }
        )
        anchor_rows.append(metrics)

    tau_rows = []
    for tau in taus:
        setting = f"tau={tau:.2f}"
        run_dir = output_dir / "softmax_tau" / setting.replace("=", "_").replace(".", "_")
        env_overrides = {
            "ENTRO_SOFTMAX_TAU": f"{tau:.4f}",
        }
        metrics = run_setting(args, run_dir, env_overrides)
        metrics.update({"setting": setting, "softmax_tau": tau})
        tau_rows.append(metrics)

    summary = {
        "config": {
            "dataset": args.dataset,
            "max_queries": args.max_queries,
            "graph_dir": args.graph_dir,
            "best_template": args.best_template,
            "variant_key": DEFAULT_VARIANT_KEY,
        },
        "anchor_weight_sweep": anchor_rows,
        "softmax_tau_sweep": tau_rows,
    }
    (output_dir / "sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_csv(
        output_dir / "anchor_weight_sweep.csv",
        anchor_rows,
        ["setting", "query_weight", "anchor_weight", "bridge_weight", "diversity_weight", "em", "f1", "avg_prompt_tokens", "avg_total_latency", "n_failed", "wall_time"],
    )
    write_csv(
        output_dir / "softmax_tau_sweep.csv",
        tau_rows,
        ["setting", "softmax_tau", "em", "f1", "avg_prompt_tokens", "avg_total_latency", "n_failed", "wall_time"],
    )
    write_markdown(output_dir / "sensitivity_summary.md", args, anchor_rows, tau_rows)


if __name__ == "__main__":
    main()
