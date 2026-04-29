"""
Hybrid Retrieval Ablation — Automated A/B comparison

Runs the same queries with hybrid ON vs OFF, then prints a comparison table.

Usage:
    python experiments/run_hybrid_ablation.py --max_queries 100
    python experiments/run_hybrid_ablation.py --max_queries 20 --hybrid_top_k 10
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import time
import asyncio
import argparse
import numpy as np

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache
from hyperrag.distill import DistillConfig
from experiments.evaluation import (
    build_run_metadata,
    get_dataset_config,
    persist_official_outputs,
)

from experiments.run_hotpotqa_experiment import (
    run_single_query,
    load_queries,
)

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM, CONCURRENCY


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    return await openai_complete_if_cache(
        LLM_MODEL, prompt,
        system_prompt=system_prompt, history_messages=history_messages,
        api_key=LLM_API_KEY, base_url=LLM_BASE_URL, **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL,
    )


async def run_config(rag, queries, label, use_hybrid, hybrid_top_k, use_decompose, concurrency):
    """Run all queries with a specific config and return metrics."""
    param = QueryParam(mode="hyper", top_k=10)
    distill_config = DistillConfig(
        use_path_entropy=True,
        min_entity_rank=3.0,
        min_hyperedge_rank=2.0,
        top_k_hyperedges=10,
        max_entities=30,          # Relaxed from 10 to let Hybrid shine
        max_relationships=40,     # Relaxed from 20
        max_source_texts=15,      # Relaxed from 8
    )

    results = [None] * len(queries)
    t_start = time.time()
    print(f"\n{'─'*60}")
    print(f"  Running: {label}")
    print(f"    decompose={use_decompose}, hybrid={use_hybrid}, hybrid_top_k={hybrid_top_k}")
    print(f"    concurrency={concurrency}")
    print(f"{'─'*60}")
    semaphore = asyncio.Semaphore(concurrency)

    async def _run_wrapped(idx, q):
        async with semaphore:
            prefix = f"  [{idx}/{len(queries)}]"
            q_short = q["question"][:55]
            if concurrency == 1:
                print(f"{prefix} {q_short}...", end=" ", flush=True)
            try:
                r = await run_single_query(
                    rag, q, param, distill_config,
                    entropy_log_dir="",
                    use_decomposition=use_decompose,
                    use_hybrid=use_hybrid,
                    hybrid_top_k=hybrid_top_k,
                )
                if concurrency == 1:
                    print(f"OK ({r['total_latency']:.1f}s)")
                else:
                    print(f"{prefix} OK ({r['total_latency']:.1f}s) | {q_short}")
                return r
            except Exception as e:
                if concurrency == 1:
                    print(f"ERR: {e}")
                else:
                    print(f"{prefix} ERR: {e} | {q_short}")
                return {
                    "query_id": q["query_id"], "question": q["question"],
                    "ground_truth_answer": q["answer"], "llm_answer": f"ERROR: {e}",
                    "error": str(e), "retrieved_entities": [],
                    "retrieved_relations": 0, "retrieved_sources": 0,
                    "entropy_paths_count": 0, "mean_path_entropy": 0.0,
                    "max_path_entropy": 0.0, "prompt_tokens": 0,
                    "retrieval_latency": 0.0, "total_latency": 0.0,
                }

    tasks = [_run_wrapped(i, q) for i, q in enumerate(queries, 1)]
    results = await asyncio.gather(*tasks)

    wall_time = time.time() - t_start
    valid = [r for r in results if "error" not in r]
    n = len(valid)
    extra_metrics = {
        "queries_count": len(results),
        "n_valid": n,
        "n_failed": len(results) - n,
        "avg_prompt_tokens": (sum(r["prompt_tokens"] for r in valid) / n) if n else 0.0,
        "avg_path_entropy": (sum(r["mean_path_entropy"] for r in valid) / n) if n else 0.0,
        "avg_path_count": (sum(r["entropy_paths_count"] for r in valid) / n) if n else 0.0,
        "avg_entities_retrieved": (sum(len(r["retrieved_entities"]) for r in valid) / n) if n else 0.0,
        "avg_relations_retrieved": (sum(r["retrieved_relations"] for r in valid) / n) if n else 0.0,
        "avg_sources_retrieved": (sum(r["retrieved_sources"] for r in valid) / n) if n else 0.0,
        "raw_evidence_coverage": (sum(r.get("raw_evidence_coverage", 0.0) for r in valid) / n) if n else 0.0,
        "evidence_coverage": (sum(r.get("evidence_coverage", 0.0) for r in valid) / n) if n else 0.0,
        "avg_total_latency": (sum(r["total_latency"] for r in valid) / n) if n else 0.0,
        "wall_time": wall_time,
        "label": label,
    }
    return extra_metrics, results


def print_comparison(m_on, m_off):
    """Print a side-by-side comparison table."""
    def val(m, k, pct=False):
        v = m.get(k, 0)
        return f"{v*100:.1f}%" if pct else f"{v:.2f}" if isinstance(v, float) else str(v)

    rows = [
        ("Exact Match", "em", True),
        ("F1 Score", "f1", True),
        ("Raw Evidence Cov", "raw_evidence_coverage", True),
        ("Distilled EvCov", "evidence_coverage", True),
        ("Avg Prompt Tokens", "avg_prompt_tokens", False),
        ("Avg Path Entropy", "avg_path_entropy", False),
        ("Avg Path Count", "avg_path_count", False),
        ("Avg Entities", "avg_entities_retrieved", False),
        ("Avg Relations", "avg_relations_retrieved", False),
        ("Avg Sources", "avg_sources_retrieved", False),
        ("Avg Latency", "avg_total_latency", False),
        ("Wall Time", "wall_time", False),
    ]

    print(f"\n{'='*60}")
    print(f"Hybrid Retrieval Ablation Summary")
    print(f"{'='*60}")
    print(f"\n  {m_on['label']}:")
    for name, key, pct in rows:
        print(f"    {name:20s} {val(m_on, key, pct):>10s}")

    print(f"\n  {m_off['label']}:")
    for name, key, pct in rows:
        print(f"    {name:20s} {val(m_off, key, pct):>10s}")

    # Delta
    print(f"\n  Delta ({m_on['label']} - {m_off['label']}):")
    for name, key, pct in [("Exact Match", "em", True), ("F1 Score", "f1", True), ("Raw Evidence Cov", "raw_evidence_coverage", True), ("Distilled EvCov", "evidence_coverage", True), ("Avg Prompt Tokens", "avg_prompt_tokens", False)]:
        v_on = m_on.get(key, 0)
        v_off = m_off.get(key, 0)
        delta = v_on - v_off
        if pct:
            print(f"    {name:20s} {delta*100:>+.1f}%")
        else:
            print(f"    {name:20s} {delta:>+.0f}")
    print(f"{'='*60}")


async def main(args):
    queries = load_queries(args.queries)
    print(f"Loaded {len(queries)} queries")
    if args.max_queries > 0:
        queries = queries[:args.max_queries]
        print(f"  Limited to {len(queries)} queries")

    graph_dir = Path(args.graph_dir)
    if not graph_dir.exists():
        print(f"ERROR: Graph directory '{graph_dir}' not found.")
        return

    rag = HyperRAG(
        working_dir=graph_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    # Run Hybrid ON
    aux_on, r_on = await run_config(
        rag, queries, label="Hybrid ON",
        use_hybrid=True, hybrid_top_k=args.hybrid_top_k,
        use_decompose=args.decompose,
        concurrency=args.concurrency,
    )

    # Run Hybrid OFF
    aux_off, r_off = await run_config(
        rag, queries, label="Hybrid OFF",
        use_hybrid=False, hybrid_top_k=0,
        use_decompose=args.decompose,
        concurrency=args.concurrency,
    )

    m_on = persist_official_outputs(
        r_on,
        args.output_dir,
        label="hybrid_on",
        metadata=build_run_metadata(
            dataset="hotpotqa",
            sample_count=len(r_on),
            overrides={
                "model_name_and_version": LLM_MODEL,
                "embedding_model_and_version": EMB_MODEL,
                "retrieval_configuration": {
                    "mode": "hyper",
                    "decompose": args.decompose,
                    "hybrid": True,
                    "hybrid_top_k": args.hybrid_top_k,
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics=aux_on,
    )
    m_off = persist_official_outputs(
        r_off,
        args.output_dir,
        label="hybrid_off",
        metadata=build_run_metadata(
            dataset="hotpotqa",
            sample_count=len(r_off),
            overrides={
                "model_name_and_version": LLM_MODEL,
                "embedding_model_and_version": EMB_MODEL,
                "retrieval_configuration": {
                    "mode": "hyper",
                    "decompose": args.decompose,
                    "hybrid": False,
                    "hybrid_top_k": 0,
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics=aux_off,
    )

    # Print comparison
    print_comparison(m_on, m_off)

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "results_hybrid_on.json", "w") as f:
        json.dump(r_on, f, indent=2, ensure_ascii=False)
    with open(output_dir / "results_hybrid_off.json", "w") as f:
        json.dump(r_off, f, indent=2, ensure_ascii=False)
    with open(output_dir / "ablation_metrics.json", "w") as f:
        json.dump({"hybrid_on": m_on, "hybrid_off": m_off}, f, indent=2)
    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Retrieval Ablation")
    hotpot_cfg = get_dataset_config("hotpotqa")
    parser.add_argument("--queries", default=hotpot_cfg.get("queries", "benchmark/hotpotqa_distractor/queries.jsonl"))
    parser.add_argument("--graph_dir", default=hotpot_cfg.get("graph_dir", "data/hotpotqa_distractor_hypergraph"))
    parser.add_argument("--output_dir", default="benchmark/results_hybrid_ablation")
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--hybrid_top_k", type=int, default=5)
    parser.add_argument("--decompose", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    args = parser.parse_args()
    asyncio.run(main(args))
