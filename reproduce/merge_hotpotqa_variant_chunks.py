#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

FIELDS = ['em','f1','prec','recall','RawEv','EvCov','Tokens','Compression','Latency','Entities','Sources']


def load_chunk(path, variant):
    data = json.loads(path.read_text())
    return data[variant]


def merge_variant(root: Path, variant: str):
    paths = sorted(root.glob(f'{variant}_*/comparison.json'))
    if not paths:
        return None
    chunks = [load_chunk(p, variant) for p in paths]
    total_n = sum(c.get('n_valid', c.get('n', 0)) for c in chunks)
    total_failed = sum(c.get('n_failed', 0) for c in chunks)
    merged = {
        'variant': variant,
        'chunks': [str(p.parent) for p in paths],
        'n_chunks': len(paths),
        'n_valid': total_n,
        'n_failed': total_failed,
    }
    for field in FIELDS:
        vals = [c[field] for c in chunks if field in c]
        if not vals:
            continue
        weights = [c.get('n_valid', c.get('n', 0)) for c in chunks]
        denom = sum(weights) or len(vals)
        merged[field] = sum(v*w for v, w in zip(vals, weights)) / denom
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    root = Path(args.root)
    merged = merge_variant(root, args.variant)
    if merged is None:
        raise SystemExit(f'no chunks found for {args.variant} under {root}')

    out = Path(args.out) if args.out else (root / f'{args.variant}_merged_summary.json')
    out.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    print(out)
    print(json.dumps(merged, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
