"""
Focused probe for explaining the full-pipeline negative result.

Runs three controlled variants on the same retrieval stack:
  - plain_plain: no path entropy, plain prompt
  - entropy_plain: path entropy on, plain prompt
  - entropy_structured: path entropy on, structured prompt

This isolates whether the current full-pipeline drop is more likely caused by
the distillation policy or by the structured answer interface.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import time

from hyperrag import HyperRAG, QueryParam
from hyperrag.distill import DistillConfig
from hyperrag.utils import EmbeddingFunc
from experiments.evaluation import build_run_metadata, persist_official_outputs
from experiments.run_full_pipeline_sweep import (
    BUDGET_PROFILES,
    DATASET_PRESETS,
    HYBRID_PROFILES,
    embedding_func,
    load_queries,
    llm_model_func,
    run_single_query,
)
from my_config import CONCURRENCY, EMB_DIM, EMB_MODEL, LLM_MODEL


async def run_variant(
    rag,
    queries,
    variant_name,
    dataset,
    budget_name,
    hybrid_name,
    use_decompose,
    use_path_entropy,
    use_structured_prompt,
    output_dir,
    concurrency,
):
    budget_cfg = BUDGET_PROFILES[budget_name]
    hybrid_cfg = HYBRID_PROFILES[hybrid_name]
    distill_config = DistillConfig(
        use_path_entropy=use_path_entropy,
        min_entity_rank=3.0,
        min_hyperedge_rank=2.0,
        top_k_hyperedges=budget_cfg["top_k_hyperedges"] if use_path_entropy else 0,
        max_entities=budget_cfg["max_entities"],
        max_relationships=budget_cfg["max_relationships"],
        max_source_texts=budget_cfg["max_source_texts"],
    )
    param = QueryParam(mode="hyper", top_k=10)
    semaphore = asyncio.Semaphore(concurrency)

    async def _wrapped(idx, query):
        async with semaphore:
            prefix = f"[{variant_name} {idx}/{len(queries)}]"
            try:
                result = await run_single_query(
                    rag,
                    query,
                    param,
                    distill_config,
                    use_decompose=use_decompose,
                    use_hybrid=hybrid_cfg["use_hybrid"],
                    hybrid_top_k=hybrid_cfg["hybrid_top_k"],
                    embed_func=embedding_func,
                    use_adaptive_budget=False,
                    use_structured_prompt=use_structured_prompt,
                )
                print(f"{prefix} OK ({result['total_latency']:.1f}s) | {query['question'][:50]}")
                return result
            except Exception as exc:
                print(f"{prefix} ERR: {exc} | {query['question'][:50]}")
                return {
                    "error": str(exc),
                    "query_id": query["query_id"],
                    "question": query["question"],
                    "ground_truth_answer": query["answer"],
                }

    t0 = time.time()
    results = await asyncio.gather(*(_wrapped(i, q) for i, q in enumerate(queries, 1)))
    valid = [r for r in results if "error" not in r]
    return persist_official_outputs(
        results,
        output_dir,
        label=variant_name,
        metadata=build_run_metadata(
            dataset=dataset,
            sample_count=len(results),
            overrides={
                "model_name_and_version": LLM_MODEL,
                "embedding_model_and_version": EMB_MODEL,
                "retrieval_configuration": {
                    "mode": "hyper",
                    "budget": budget_name,
                    "budget_config": budget_cfg,
                    "hybrid": hybrid_name,
                    "hybrid_config": hybrid_cfg,
                    "decompose": use_decompose,
                    "use_path_entropy": use_path_entropy,
                    "use_structured_prompt": use_structured_prompt,
                    "top_k_hyperedges": distill_config.top_k_hyperedges,
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics={
            "queries_count": len(results),
            "n_valid": len(valid),
            "n_failed": len(results) - len(valid),
            "RawEv": (sum(r["raw_evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "EvCov": (sum(r["evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "Tokens": (sum(r["prompt_tokens"] for r in valid) / len(valid)) if valid else 0.0,
            "Compression": (sum(r["compression_ratio"] for r in valid) / len(valid)) if valid else 0.0,
            "Latency": (sum(r["total_latency"] for r in valid) / len(valid)) if valid else 0.0,
            "Entities": (sum(r["entity_count"] for r in valid) / len(valid)) if valid else 0.0,
            "Sources": (sum(r["source_count"] for r in valid) / len(valid)) if valid else 0.0,
            "wall_time": time.time() - t0,
        },
    )


async def main(args):
    preset = DATASET_PRESETS[args.dataset]
    queries = load_queries(preset["queries"])
    if args.max_queries > 0:
        queries = queries[: args.max_queries]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rag = HyperRAG(
        working_dir=Path(args.graph_dir or preset["graph_dir"]),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM,
            max_token_size=8192,
            func=embedding_func,
        ),
    )

    variants = [
        ("plain_plain", False, False),
        ("entropy_plain", True, False),
        ("entropy_structured", True, True),
    ]
    summary = {
        "config": {
            "dataset": args.dataset,
            "sample_count": len(queries),
            "budget": args.budget,
            "hybrid": args.hybrid,
            "decompose": args.decompose,
            "model_name_and_version": LLM_MODEL,
            "embedding_model_and_version": EMB_MODEL,
        }
    }

    print("=" * 80)
    print("FULL PIPELINE INTERFACE PROBE")
    print(f"Dataset:      {args.dataset}")
    print(f"Budget:       {args.budget}")
    print(f"Hybrid:       {args.hybrid}")
    print(f"Decompose:    {'ON' if args.decompose else 'OFF'}")
    print(f"Queries:      {len(queries)}")
    print(f"Output:       {output_dir}")
    print("=" * 80)

    for name, use_path_entropy, use_structured_prompt in variants:
        summary[name] = await run_variant(
            rag=rag,
            queries=queries,
            variant_name=name,
            dataset=args.dataset,
            budget_name=args.budget,
            hybrid_name=args.hybrid,
            use_decompose=args.decompose,
            use_path_entropy=use_path_entropy,
            use_structured_prompt=use_structured_prompt,
            output_dir=output_dir,
            concurrency=args.concurrency,
        )

    with open(output_dir / "comparison.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("=" * 80)
    for name, _, _ in variants:
        metrics = summary[name]
        print(f"{name:18s} EM={metrics['em']*100:5.2f}% F1={metrics['f1']*100:5.2f}%")
    print(f"Saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full pipeline interface probe")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki"], default="hotpotqa")
    parser.add_argument("--budget", choices=list(BUDGET_PROFILES.keys()), default="medium")
    parser.add_argument("--hybrid", choices=list(HYBRID_PROFILES.keys()), default="top10")
    parser.add_argument("--decompose", action="store_true", default=True)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default="benchmark/results_full_interface_probe")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    asyncio.run(main(parser.parse_args()))
