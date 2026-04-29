#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

VARIANTS = [
    "V1_rank_plain",
    "V2_rank_structured",
    "V3_scored_plain",
    "V4_scored_structured",
]
FIELDS = [
    "em",
    "f1",
    "prec",
    "recall",
    "avg_prompt_tokens",
    "avg_compression_ratio",
    "raw_evidence_coverage",
    "evidence_coverage",
    "avg_total_latency",
    "avg_entities",
    "avg_hyperedges",
    "avg_sources",
    "wall_time",
]


def merge_variant(chunks: list[dict], variant: str) -> dict:
    items = [chunk[variant] for chunk in chunks if variant in chunk]
    total_n = sum(item.get("n_valid", 0) for item in items)
    merged = {
        "variant": variant,
        "n_chunks": len(items),
        "n_valid": total_n,
        "n_failed": sum(item.get("n_failed", 0) for item in items),
    }
    weights = [item.get("n_valid", 0) for item in items]
    denom = sum(weights) or len(items) or 1
    for field in FIELDS:
        vals = [item[field] for item in items if field in item]
        if not vals:
            continue
        merged[field] = sum(v * w for v, w in zip(vals, weights)) / denom
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    root = Path(args.root)
    chunk_paths = sorted(root.glob("ablation_*/module_ablation_summary.json"))
    if not chunk_paths:
        raise SystemExit(f"no ablation chunks found under {root}")

    chunks = [json.loads(path.read_text()) for path in chunk_paths]
    merged = {
        "chunks": [str(path.parent) for path in chunk_paths],
        "n_chunks": len(chunk_paths),
        "variants": {variant: merge_variant(chunks, variant) for variant in VARIANTS},
    }

    out = Path(args.out) if args.out else (root / "module_ablation_merged_summary.json")
    out.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    print(out)
    print(json.dumps(merged, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
