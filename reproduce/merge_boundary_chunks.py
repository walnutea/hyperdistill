import json
import sys
from pathlib import Path


def weighted_mean(rows, key, weight_key="n_valid"):
    num = 0.0
    den = 0.0
    for row in rows:
        w = float(row.get(weight_key, 0) or 0)
        num += float(row.get(key, 0) or 0) * w
        den += w
    return num / den if den else 0.0


def merge_variant(chunk_dirs, variant):
    metrics = []
    for chunk_dir in chunk_dirs:
        metrics_path = chunk_dir / variant / "metrics.json"
        if metrics_path.exists():
            metrics.append(json.loads(metrics_path.read_text()))
    if not metrics:
        return None
    return {
        "variant": variant,
        "chunks": [str((d / variant / "metrics.json")) for d in chunk_dirs if (d / variant / "metrics.json").exists()],
        "n_chunks": len(metrics),
        "n_valid": int(sum(m.get("n_valid", 0) for m in metrics)),
        "n_failed": int(sum(m.get("n_failed", 0) for m in metrics)),
        "em": weighted_mean(metrics, "em"),
        "f1": weighted_mean(metrics, "f1"),
        "prec": weighted_mean(metrics, "prec"),
        "recall": weighted_mean(metrics, "recall"),
        "raw_ev_cov": weighted_mean(metrics, "raw_ev_cov"),
        "ev_cov": weighted_mean(metrics, "ev_cov"),
        "avg_tokens": weighted_mean(metrics, "avg_tokens"),
        "avg_latency": weighted_mean(metrics, "avg_latency"),
        "avg_entities": weighted_mean(metrics, "avg_entities"),
        "avg_sources": weighted_mean(metrics, "avg_sources"),
    }


def main():
    if len(sys.argv) != 2:
        print("Usage: python reproduce/merge_boundary_chunks.py <chunk_root>")
        sys.exit(1)
    root = Path(sys.argv[1])
    chunk_dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("chunk_")])
    summary = {}
    for variant in ["baseline", "entrorag"]:
        merged = merge_variant(chunk_dirs, variant)
        if merged:
            summary[variant] = merged
    out = root / "merged_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(out)


if __name__ == "__main__":
    main()
