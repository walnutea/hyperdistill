"""
Full-pipeline control experiment for the paper's rich-context boundary table.

Compares the same full pipeline configuration with HyperDistill OFF vs ON:
  - FullPipe-Plain: plain topological distillation + plain prompt
  - FullPipe-HyperDistill: structural distillation + structured prompt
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
from experiments.evaluation import (
    build_run_metadata,
    persist_official_outputs,
)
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
    use_entrorag,
    output_dir,
    concurrency,
):
    budget_cfg = BUDGET_PROFILES[budget_name]
    hybrid_cfg = HYBRID_PROFILES[hybrid_name]
    distill_config = DistillConfig(
        use_path_entropy=use_entrorag,
        min_entity_rank=3.0,
        min_hyperedge_rank=2.0,
        top_k_hyperedges=budget_cfg["top_k_hyperedges"] if use_entrorag else 0,
        max_entities=budget_cfg["max_entities"],
        max_relationships=budget_cfg["max_relationships"],
        max_source_texts=budget_cfg["max_source_texts"],
    )
    param = QueryParam(mode="hyper", top_k=10)
    semaphore = asyncio.Semaphore(concurrency)

    async def _wrapped(idx, query):
        async with semaphore:
            q_short = query["question"][:50]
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
                    use_structured_prompt=use_entrorag,
                )
                print(f"{prefix} OK ({result['total_latency']:.1f}s) | {q_short}")
                return result
            except Exception as exc:
                print(f"{prefix} ERR: {exc} | {q_short}")
                return {
                    "error": str(exc),
                    "query_id": query["query_id"],
                    "question": query["question"],
                    "ground_truth_answer": query["answer"],
                }

    t0 = time.time()
    results = await asyncio.gather(*(_wrapped(i, q) for i, q in enumerate(queries, 1)))
    valid = [r for r in results if "error" not in r]
    detail_path = output_dir / variant_name / "results_detail.json"
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    with open(detail_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    metrics = persist_official_outputs(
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
                    "entrorag_enabled": use_entrorag,
                    "use_path_entropy": use_entrorag,
                    "use_structured_prompt": use_entrorag,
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
    return metrics


async def main(args):
    preset = DATASET_PRESETS[args.dataset]
    queries = load_queries(preset["queries"])
    if args.max_queries > 0:
        queries = queries[:args.max_queries]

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

    print("=" * 80)
    print("FULL PIPELINE CONTROL")
    print(f"Dataset:      {args.dataset}")
    print(f"Budget:       {args.budget}")
    print(f"Hybrid:       {args.hybrid}")
    print(f"Decompose:    {'ON' if args.decompose else 'OFF'}")
    print(f"Queries:      {len(queries)}")
    print(f"Output:       {output_dir}")
    print("=" * 80)

    plain_metrics = await run_variant(
        rag=rag,
        queries=queries,
        variant_name="fullpipe_plain",
        dataset=args.dataset,
        budget_name=args.budget,
        hybrid_name=args.hybrid,
        use_decompose=args.decompose,
        use_entrorag=False,
        output_dir=output_dir,
        concurrency=args.concurrency,
    )
    entrorag_metrics = await run_variant(
        rag=rag,
        queries=queries,
        variant_name="fullpipe_entrorag",
        dataset=args.dataset,
        budget_name=args.budget,
        hybrid_name=args.hybrid,
        use_decompose=args.decompose,
        use_entrorag=True,
        output_dir=output_dir,
        concurrency=args.concurrency,
    )

    comparison = {
        "config": {
            "dataset": args.dataset,
            "sample_count": len(queries),
            "budget": args.budget,
            "hybrid": args.hybrid,
            "decompose": args.decompose,
            "model_name_and_version": LLM_MODEL,
            "embedding_model_and_version": EMB_MODEL,
        },
        "fullpipe_plain": plain_metrics,
        "fullpipe_entrorag": entrorag_metrics,
        "delta": {
            "em": entrorag_metrics["em"] - plain_metrics["em"],
            "f1": entrorag_metrics["f1"] - plain_metrics["f1"],
            "RawEv": entrorag_metrics["RawEv"] - plain_metrics["RawEv"],
            "EvCov": entrorag_metrics["EvCov"] - plain_metrics["EvCov"],
            "Tokens": entrorag_metrics["Tokens"] - plain_metrics["Tokens"],
            "Latency": entrorag_metrics["Latency"] - plain_metrics["Latency"],
        },
    }

    with open(output_dir / "comparison.json", "w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, ensure_ascii=False)

    print("=" * 80)
    print(f"FullPipe-Plain:     EM={plain_metrics['em']*100:.2f}% F1={plain_metrics['f1']*100:.2f}%")
    print(f"FullPipe-HyperDistill:  EM={entrorag_metrics['em']*100:.2f}% F1={entrorag_metrics['f1']*100:.2f}%")
    print(
        f"Delta:              EM={(comparison['delta']['em']*100):+.2f}% "
        f"F1={(comparison['delta']['f1']*100):+.2f}%"
    )
    print(f"Saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full pipeline control experiment")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], default="hotpotqa")
    parser.add_argument("--budget", choices=list(BUDGET_PROFILES.keys()), default="medium")
    parser.add_argument("--hybrid", choices=list(HYBRID_PROFILES.keys()), default="top10")
    parser.add_argument("--decompose", action="store_true", default=True)
    parser.add_argument("--max_queries", type=int, default=300)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default="benchmark/results_full_control")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    asyncio.run(main(parser.parse_args()))
