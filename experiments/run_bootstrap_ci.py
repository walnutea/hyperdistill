#!/usr/bin/env python3
"""Bootstrap confidence intervals for official EM/F1 result files."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.official_eval.eval_wrapper import evaluate_single


def load_run(run_dir: Path) -> tuple[list[str], dict[str, dict[str, float]]]:
    predictions = json.loads((run_dir / "predictions.json").read_text(encoding="utf-8"))
    gold = json.loads((run_dir / "gold.json").read_text(encoding="utf-8"))
    qids = sorted(set(gold) & set(predictions))
    per_query = {qid: evaluate_single(predictions[qid], gold[qid]) for qid in qids}
    return qids, per_query


def mean_metric(qids: list[str], per_query: dict[str, dict[str, float]], metric: str) -> float:
    if not qids:
        return 0.0
    return sum(per_query[qid][metric] for qid in qids) / len(qids)


def bootstrap_ci(
    qids: list[str],
    per_query: dict[str, dict[str, float]],
    metric: str,
    trials: int,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    if not qids:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    samples = []
    n = len(qids)
    for _ in range(trials):
        picked = [qids[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(per_query[qid][metric] for qid in picked) / n)
    samples.sort()
    low_idx = int(0.025 * (trials - 1))
    high_idx = int(0.975 * (trials - 1))
    return {
        "mean": mean_metric(qids, per_query, metric),
        "ci_low": samples[low_idx],
        "ci_high": samples[high_idx],
    }


def paired_delta_ci(
    qids: list[str],
    left: dict[str, dict[str, float]],
    right: dict[str, dict[str, float]],
    metric: str,
    trials: int,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    if not qids:
        return {"delta_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    n = len(qids)
    deltas = []
    for _ in range(trials):
        picked = [qids[rng.randrange(n)] for _ in range(n)]
        left_mean = sum(left[qid][metric] for qid in picked) / n
        right_mean = sum(right[qid][metric] for qid in picked) / n
        deltas.append(right_mean - left_mean)
    deltas.sort()
    low_idx = int(0.025 * (trials - 1))
    high_idx = int(0.975 * (trials - 1))
    return {
        "delta_mean": mean_metric(qids, right, metric) - mean_metric(qids, left, metric),
        "ci_low": deltas[low_idx],
        "ci_high": deltas[high_idx],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap CI for official EM/F1 outputs.")
    parser.add_argument("--left_dir", required=True)
    parser.add_argument("--right_dir", required=True)
    parser.add_argument("--left_label", default="baseline")
    parser.add_argument("--right_label", default="variant")
    parser.add_argument("--trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    left_qids, left_scores = load_run(Path(args.left_dir))
    right_qids, right_scores = load_run(Path(args.right_dir))
    shared_qids = sorted(set(left_qids) & set(right_qids))

    summary = {
        "config": {
            "left_dir": args.left_dir,
            "right_dir": args.right_dir,
            "left_label": args.left_label,
            "right_label": args.right_label,
            "trials": args.trials,
            "seed": args.seed,
            "shared_qids": len(shared_qids),
        },
        args.left_label: {
            "em": bootstrap_ci(shared_qids, left_scores, "em", args.trials, args.seed),
            "f1": bootstrap_ci(shared_qids, left_scores, "f1", args.trials, args.seed + 1),
        },
        args.right_label: {
            "em": bootstrap_ci(shared_qids, right_scores, "em", args.trials, args.seed, ),
            "f1": bootstrap_ci(shared_qids, right_scores, "f1", args.trials, args.seed + 1),
        },
        "delta": {
            "em": paired_delta_ci(shared_qids, left_scores, right_scores, "em", args.trials, args.seed + 2),
            "f1": paired_delta_ci(shared_qids, left_scores, right_scores, "f1", args.trials, args.seed + 3),
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bootstrap_ci_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md = f"""# Bootstrap CI Summary

- shared_qids: {len(shared_qids)}
- trials: {args.trials}
- seed: {args.seed}

| run | metric | mean | 95% CI |
| --- | --- | ---: | ---: |
| {args.left_label} | EM | {summary[args.left_label]['em']['mean']*100:.2f}% | [{summary[args.left_label]['em']['ci_low']*100:.2f}, {summary[args.left_label]['em']['ci_high']*100:.2f}] |
| {args.left_label} | F1 | {summary[args.left_label]['f1']['mean']*100:.2f}% | [{summary[args.left_label]['f1']['ci_low']*100:.2f}, {summary[args.left_label]['f1']['ci_high']*100:.2f}] |
| {args.right_label} | EM | {summary[args.right_label]['em']['mean']*100:.2f}% | [{summary[args.right_label]['em']['ci_low']*100:.2f}, {summary[args.right_label]['em']['ci_high']*100:.2f}] |
| {args.right_label} | F1 | {summary[args.right_label]['f1']['mean']*100:.2f}% | [{summary[args.right_label]['f1']['ci_low']*100:.2f}, {summary[args.right_label]['f1']['ci_high']*100:.2f}] |
| delta ({args.right_label}-{args.left_label}) | EM | {summary['delta']['em']['delta_mean']*100:.2f}% | [{summary['delta']['em']['ci_low']*100:.2f}, {summary['delta']['em']['ci_high']*100:.2f}] |
| delta ({args.right_label}-{args.left_label}) | F1 | {summary['delta']['f1']['delta_mean']*100:.2f}% | [{summary['delta']['f1']['ci_low']*100:.2f}, {summary['delta']['f1']['ci_high']*100:.2f}] |
"""
    (output_dir / "bootstrap_ci_summary.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
