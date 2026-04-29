"""
Confirmation run for the best structured-interface candidate on 200 queries.

Compares:
  1) rank_structured_light
  2) scored_plain
  3) scored_structured_best (default: answer_only_low_refusal)
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import time

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from experiments.evaluation import build_run_metadata, get_dataset_config, persist_official_outputs
from experiments.run_module_ablation import (
    CONCURRENCY,
    EMB_DIM,
    FIXED_BUDGET,
    embedding_func,
    llm_model_func,
    run_single_query_variant,
)


async def load_queries(query_path: Path):
    queries = []
    with open(query_path, "r", encoding="utf-8") as handle:
        for line in handle:
            queries.append(json.loads(line))
    return queries


async def run_variant(rag, queries, param, variant, output_dir, concurrency):
    semaphore = asyncio.Semaphore(concurrency)
    log_dir = output_dir / "entropy_logs" / variant["name"]
    log_dir.mkdir(parents=True, exist_ok=True)

    async def _wrapped(idx, query):
        async with semaphore:
            prefix = f"[{variant['name']} {idx}/{len(queries)}]"
            try:
                result = await run_single_query_variant(
                    rag=rag,
                    query_record=query,
                    param=param,
                    use_path_scoring=variant["use_path_scoring"],
                    use_structured_prompt=variant["use_structured_prompt"],
                    log_dir=str(log_dir),
                    structured_template_name=variant.get("structured_template_name", "structured_prompt"),
                    adaptive_budget=variant.get("adaptive_budget", False),
                )
                print(
                    f"{prefix} OK ({result['total_latency']:.1f}s, cov={result['evidence_coverage']:.0%}) | "
                    f"{query['question'][:60]}"
                )
                return result
            except Exception as exc:
                print(f"{prefix} ERR: {exc} | {query['question'][:60]}")
                return {
                    "error": str(exc),
                    "query_id": query["query_id"],
                    "question": query["question"],
                    "ground_truth_answer": query["answer"],
                }

    t0 = time.time()
    results = await asyncio.gather(*(_wrapped(i, q) for i, q in enumerate(queries, 1)))
    valid = [r for r in results if "error" not in r]
    tier_counts = {}
    for row in valid:
        tier = row.get("budget_tier", "fixed")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    return persist_official_outputs(
        results,
        output_dir,
        label=variant["name"],
        metadata=build_run_metadata(
            dataset=variant["dataset"],
            sample_count=len(results),
            overrides={
                "retrieval_configuration": {
                    "mode": "hyper",
                    "budget": FIXED_BUDGET,
                    "variant": variant["name"],
                    "use_path_scoring": variant["use_path_scoring"],
                    "use_structured_prompt": variant["use_structured_prompt"],
                    "structured_template_name": variant.get("structured_template_name", "structured_prompt"),
                    "adaptive_budget": variant.get("adaptive_budget", False),
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics={
            "queries_count": len(results),
            "n_valid": len(valid),
            "n_failed": len(results) - len(valid),
            "raw_evidence_coverage": (sum(r["raw_evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "evidence_coverage": (sum(r["evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_prompt_tokens": (sum(r["prompt_tokens"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_compression_ratio": (sum(r["compression_ratio"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_total_latency": (sum(r["total_latency"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_entities": (sum(r["entity_count"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_hyperedges": (sum(r["hyperedge_count"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_sources": (sum(r["source_count"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_budget_anchor_count": (sum(r.get("budget_anchor_count", 0) for r in valid) / len(valid)) if valid else 0.0,
            "avg_budget_path_count": (sum(r.get("budget_path_count", 0) for r in valid) / len(valid)) if valid else 0.0,
            "budget_tier_distribution": tier_counts,
            "wall_time": time.time() - t0,
        },
    )


async def main(args):
    dataset_cfg = get_dataset_config(args.dataset)
    queries = await load_queries(Path(args.queries or dataset_cfg["queries"]))
    if args.max_queries > 0:
        queries = queries[: args.max_queries]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rag = HyperRAG(
        working_dir=Path(args.graph_dir or dataset_cfg["graph_dir"]),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM,
            max_token_size=8192,
            func=embedding_func,
        ),
    )
    param = QueryParam(mode="hyper", top_k=10)

    if args.adaptive_budget:
        variants = [
            {
                "name": "rank_structured_light",
                "dataset": args.dataset,
                "use_path_scoring": False,
                "use_structured_prompt": True,
                "structured_template_name": "structured_prompt_light",
                "adaptive_budget": False,
            },
            {
                "name": f"scored_structured_best_fixed_{args.best_template}",
                "dataset": args.dataset,
                "use_path_scoring": True,
                "use_structured_prompt": True,
                "structured_template_name": args.best_template,
                "adaptive_budget": False,
            },
            {
                "name": f"scored_structured_best_adaptive_{args.best_template}",
                "dataset": args.dataset,
                "use_path_scoring": True,
                "use_structured_prompt": True,
                "structured_template_name": args.best_template,
                "adaptive_budget": True,
            },
        ]
        if args.variant_mode == "adaptive_only":
            variants = [variants[-1]]
        elif args.variant_mode == "adaptive_pair":
            variants = variants[1:]
    else:
        variants = [
            {
                "name": "rank_structured_light",
                "dataset": args.dataset,
                "use_path_scoring": False,
                "use_structured_prompt": True,
                "structured_template_name": "structured_prompt_light",
            },
            {
                "name": "scored_plain",
                "dataset": args.dataset,
                "use_path_scoring": True,
                "use_structured_prompt": False,
            },
            {
                "name": f"scored_structured_best_{args.best_template}",
                "dataset": args.dataset,
                "use_path_scoring": True,
                "use_structured_prompt": True,
                "structured_template_name": args.best_template,
            },
        ]
        if args.variant_mode == "scored_only":
            variants = variants[1:]

    summary = {
        "config": {
            "dataset": args.dataset,
            "sample_count": len(queries),
            "budget": FIXED_BUDGET,
            "best_template": args.best_template,
            "adaptive_budget": args.adaptive_budget,
        }
    }

    print("=" * 90)
    print("STRUCTURED INTERFACE CONFIRMATION")
    print(f"Dataset:   {args.dataset}")
    print(f"Queries:   {len(queries)}")
    print(f"Output:    {output_dir}")
    print(f"BestTpl:   {args.best_template}")
    print(f"Adaptive:  {args.adaptive_budget}")
    print(f"Mode:      {args.variant_mode}")
    print("=" * 90)

    for variant in variants:
        print("-" * 90)
        print(f"Running: {variant['name']}")
        summary[variant["name"]] = await run_variant(
            rag=rag,
            queries=queries,
            param=param,
            variant=variant,
            output_dir=output_dir,
            concurrency=args.concurrency,
        )

    with open(output_dir / "comparison.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("=" * 90)
    for variant in variants:
        metrics = summary[variant["name"]]
        print(
            f"{variant['name']:34s} "
            f"EM={metrics['em']*100:5.2f}% "
            f"F1={metrics['f1']*100:5.2f}% "
            f"Tokens={metrics.get('avg_prompt_tokens', 0):7.1f}"
        )
    print(f"Saved to: {output_dir}")
    print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Structured interface confirmation")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], default="hotpotqa")
    parser.add_argument("--queries", default=None)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default="benchmark/results_structured_interface_confirm")
    parser.add_argument("--best_template", default="structured_prompt_light_answer_only_low_refusal")
    parser.add_argument("--max_queries", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument("--adaptive_budget", action="store_true")
    parser.add_argument(
        "--variant_mode",
        choices=["default", "adaptive_only", "adaptive_pair", "scored_only"],
        default="default",
    )
    asyncio.run(main(parser.parse_args()))
