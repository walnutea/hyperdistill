"""
Benchmark Report Generator

Reads experiment outputs and generates a Markdown report.

Input files (from benchmark/results/):
  - experiment_metrics.json
  - entropy_ablation_summary.json
  - error_analysis.json

Output:
  benchmark/results/benchmark_report.md

Usage:
  python experiments/generate_benchmark_report.py
"""

import json
import argparse
from pathlib import Path
from datetime import datetime


def load_json(path: str, default=None):
    """Load JSON file, return default if not found."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"  Warning: {path} not found, skipping section")
        return default


def count_corpus(corpus_path: str) -> dict:
    """Count articles and chunks from corpus.jsonl."""
    try:
        articles = set()
        chunks = 0
        total_tokens = 0
        with open(corpus_path, "r") as f:
            for line in f:
                if line.strip():
                    c = json.loads(line)
                    articles.add(c.get("title", ""))
                    chunks += 1
                    total_tokens += len(c.get("text", "").split())
        return {
            "articles": len(articles),
            "chunks": chunks,
            "avg_tokens": total_tokens / max(chunks, 1)
        }
    except FileNotFoundError:
        return {"articles": "N/A", "chunks": "N/A", "avg_tokens": "N/A"}


def generate_report(args):
    results_dir = Path(args.results_dir)

    # Load data
    metrics = load_json(results_dir / "experiment_metrics.json", {})
    ablation = load_json(results_dir / "entropy_ablation_summary.json", {})
    errors = load_json(results_dir / "error_analysis.json", {})
    corpus_stats = count_corpus(args.corpus)

    # Count queries
    queries_path = Path(args.queries)
    query_count = 0
    if queries_path.exists():
        with open(queries_path) as f:
            query_count = sum(1 for line in f if line.strip())

    # Build report
    lines = []

    # ── Header ──────────────────────────────────────────────────
    lines.append("# HyperDistill HotpotQA Benchmark Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # ── 1. Dataset Summary ──────────────────────────────────────
    lines.append("## 1. Dataset Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Dataset | HotpotQA dev_fullwiki |")
    lines.append(f"| Total Queries | {query_count} |")
    lines.append(f"| Articles | {corpus_stats['articles']} |")
    lines.append(f"| Chunks | {corpus_stats['chunks']} |")
    lines.append(f"| Avg Chunk Length | {corpus_stats['avg_tokens']:.1f} tokens |" if isinstance(corpus_stats['avg_tokens'], float) else f"| Avg Chunk Length | {corpus_stats['avg_tokens']} |")
    lines.append("")

    # ── 2. Retrieval Metrics ────────────────────────────────────
    if metrics:
        lines.append("## 2. Retrieval & Generation Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Queries Evaluated | {metrics.get('queries_count', 'N/A')} |")
        lines.append(f"| Exact Match | {metrics.get('exact_match', 0)*100:.1f}% |")
        lines.append(f"| Avg Prompt Tokens | {metrics.get('avg_prompt_tokens', 0):.0f} |")
        lines.append(f"| Avg Path Entropy | {metrics.get('avg_path_entropy', 0):.3f} |")
        lines.append(f"| Avg Entities Retrieved | {metrics.get('avg_entities_retrieved', 0):.1f} |")
        lines.append(f"| Avg Relations Retrieved | {metrics.get('avg_relations_retrieved', 0):.1f} |")
        lines.append(f"| Avg Sources Retrieved | {metrics.get('avg_sources_retrieved', 0):.1f} |")
        lines.append("")

    # ── 3. Performance ──────────────────────────────────────────
    if metrics:
        lines.append("## 3. Performance Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Avg Retrieval Latency | {metrics.get('avg_retrieval_latency', 0):.2f}s |")
        lines.append(f"| Avg Total Latency | {metrics.get('avg_total_latency', 0):.2f}s |")
        lines.append("")

    # ── 4. Entropy Ablation ─────────────────────────────────────
    if ablation:
        lines.append("## 4. Entropy Ablation Results")
        lines.append("")

        on = ablation.get("entropy_on", {})
        off = ablation.get("entropy_off", {})
        delta = ablation.get("delta", {})

        lines.append("| Metric | Entropy ON | Entropy OFF | Delta |")
        lines.append("|--------|-----------|------------|-------|")

        for key, label, fmt, scale in [
            ("exact_match", "Exact Match", ".1f", 100),
            ("avg_prompt_tokens", "Avg Prompt Tokens", ".0f", 1),
            ("avg_path_entropy", "Avg Path Entropy", ".3f", 1),
            ("avg_path_count", "Avg Path Count", ".1f", 1),
            ("avg_total_latency", "Avg Latency (s)", ".2f", 1),
        ]:
            v_on = on.get(key, 0) * scale
            v_off = off.get(key, 0) * scale
            v_d = delta.get(key, 0) * scale
            suffix = "%" if scale == 100 else ""
            lines.append(f"| {label} | {v_on:{fmt}}{suffix} | {v_off:{fmt}}{suffix} | {v_d:+{fmt}}{suffix} |")

        lines.append("")

    # ── 5. Error Analysis ───────────────────────────────────────
    if errors:
        summary = errors.get("summary", {})
        lines.append("## 5. Error Analysis")
        lines.append("")
        lines.append(f"- **Total Queries**: {summary.get('total_queries', 'N/A')}")
        lines.append(f"- **Correct**: {summary.get('correct_queries', 'N/A')}")
        lines.append(f"- **Failed**: {summary.get('failed_queries', 'N/A')}")
        lines.append("")

        dist = summary.get("error_type_distribution", {})
        if dist:
            lines.append("### Error Distribution")
            lines.append("")
            lines.append("| Error Type | Count | % |")
            lines.append("|-----------|-------|---|")
            total_failed = summary.get("failed_queries", 1)
            for etype, count in sorted(dist.items(), key=lambda x: -x[1]):
                pct = count / max(total_failed, 1) * 100
                lines.append(f"| {etype} | {count} | {pct:.1f}% |")
            lines.append("")

        lines.append(f"- **Avg Entropy (failed)**: {summary.get('avg_entropy_failed', 0):.3f}")
        lines.append(f"- **Avg Prompt Tokens (failed)**: {summary.get('avg_prompt_tokens_failed', 0):.0f}")
        lines.append("")

    # ── Footer ──────────────────────────────────────────────────
    lines.append("---")
    lines.append("")
    lines.append("*Report generated by `generate_benchmark_report.py`*")

    # Write report
    report_path = results_dir / "benchmark_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Report saved to {report_path}")
    print(f"  Sections: Dataset, Metrics, Performance, Ablation, Errors")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark report")
    parser.add_argument("--results_dir", default="benchmark/results")
    parser.add_argument("--corpus", default="benchmark/hotpotqa/corpus.jsonl")
    parser.add_argument("--queries", default="benchmark/hotpotqa/queries.jsonl")
    args = parser.parse_args()
    generate_report(args)


if __name__ == "__main__":
    main()
