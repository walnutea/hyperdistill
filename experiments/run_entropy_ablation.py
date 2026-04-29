"""
Entropy Ablation Experiment

Runs the same queries twice:
  Mode A: use_path_entropy = True
  Mode B: use_path_entropy = False

Saves separate results and a comparison summary.

Usage:
  python experiments/run_entropy_ablation.py --max_queries 100 --concurrency 5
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

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM
from my_config import CONCURRENCY
from experiments.evaluation import (
    build_run_metadata,
    get_dataset_config,
    persist_official_outputs,
)

# Reuse from existing experiment
from run_hotpotqa_experiment import (
    llm_model_func,
    embedding_func,
    load_queries,
    run_single_query,
)


def make_error_result(q):
    return {
        "query_id": q["query_id"], "question": q["question"],
        "ground_truth_answer": q["answer"], "llm_answer": "",
        "error": "failed", "retrieved_entities": [],
        "retrieved_relations": 0, "retrieved_sources": 0,
        "entropy_paths_count": 0, "mean_path_entropy": 0.0,
        "max_path_entropy": 0.0, "prompt_tokens": 0,
        "retrieval_latency": 0.0, "total_latency": 0.0,
    }


def compute_auxiliary_metrics(results: list[dict]) -> dict:
    """Compute non-official aggregate metrics for a batch of results."""
    valid = [r for r in results if "error" not in r]
    n = len(valid)
    if n == 0:
        return {
            "queries_count": len(results),
            "n_valid": 0,
            "n_failed": len(results),
        }

    return {
        "queries_count": len(results),
        "n_valid": n,
        "n_failed": len(results) - n,
        "avg_prompt_tokens": sum(r["prompt_tokens"] for r in valid) / n,
        "avg_path_entropy": sum(r["mean_path_entropy"] for r in valid) / n,
        "avg_path_count": sum(r["entropy_paths_count"] for r in valid) / n,
        "avg_retrieval_latency": sum(r["retrieval_latency"] for r in valid) / n,
        "avg_total_latency": sum(r["total_latency"] for r in valid) / n,
        "avg_entities": sum(len(r["retrieved_entities"]) for r in valid) / n,
        "avg_relations": sum(r["retrieved_relations"] for r in valid) / n,
        "avg_sources": sum(r["retrieved_sources"] for r in valid) / n,
        "error_count": len(results) - n,
    }


async def run_batch_concurrent(
    rag, queries, param, config, entropy_log_dir, concurrency, label
):
    """Run a batch of queries with concurrency control."""
    sem = asyncio.Semaphore(concurrency)
    results = [None] * len(queries)
    completed = 0

    async def run_one(idx, q):
        nonlocal completed
        async with sem:
            try:
                r = await run_single_query(rag, q, param, config, entropy_log_dir)
                results[idx] = r
                completed += 1
                print(f"  [{completed}/{len(queries)}] {q['question'][:50]}... OK ({r['total_latency']:.1f}s)")
            except Exception as e:
                err = make_error_result(q)
                err["error"] = str(e)
                results[idx] = err
                completed += 1
                print(f"  [{completed}/{len(queries)}] {q['question'][:50]}... ERR: {e}")

    print(f"\n{'='*60}")
    print(f"{label} (concurrency={concurrency})")
    print(f"{'='*60}")

    tasks = [asyncio.create_task(run_one(i, q)) for i, q in enumerate(queries)]
    await asyncio.gather(*tasks)

    return results


async def run_ablation(args):
    # Load queries
    queries = load_queries(args.queries)
    if args.max_queries > 0:
        queries = queries[:args.max_queries]
    print(f"Loaded {len(queries)} queries (concurrency={args.concurrency})")

    # Init HyperRAG
    graph_dir = Path(args.graph_dir)
    if not graph_dir.exists():
        print(f"ERROR: Graph directory '{graph_dir}' not found.")
        print(f"  Run first: python experiments/build_hotpotqa_graph.py")
        return

    rag = HyperRAG(
        working_dir=graph_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    param = QueryParam(mode="hyper", top_k=10)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Mode A: Entropy ON ──────────────────────────────────────

    config_on = DistillConfig(
        use_path_entropy=True,
        min_entity_rank=3.0,
        min_hyperedge_rank=2.0,
        top_k_hyperedges=5,
        max_entities=10,
        max_relationships=20,
        max_source_texts=8,
    )

    t_start = time.time()
    results_on = await run_batch_concurrent(
        rag, queries, param, config_on,
        str(output_dir / "entropy_logs_on"),
        args.concurrency, "Mode A: Entropy ON"
    )
    t_on = time.time() - t_start

    # ── Mode B: Entropy OFF ─────────────────────────────────────

    config_off = DistillConfig(
        use_path_entropy=False,
        min_entity_rank=3.0,
        min_hyperedge_rank=2.0,
        top_k_hyperedges=5,
        max_entities=10,
        max_relationships=20,
        max_source_texts=8,
    )

    t_start = time.time()
    results_off = await run_batch_concurrent(
        rag, queries, param, config_off,
        str(output_dir / "entropy_logs_off"),
        args.concurrency, "Mode B: Entropy OFF"
    )
    t_off = time.time() - t_start

    # ── Save results ────────────────────────────────────────────

    with open(output_dir / "results_entropy_on.json", "w", encoding="utf-8") as f:
        json.dump(results_on, f, indent=2, ensure_ascii=False)

    with open(output_dir / "results_entropy_off.json", "w", encoding="utf-8") as f:
        json.dump(results_off, f, indent=2, ensure_ascii=False)

    # ── Comparison ──────────────────────────────────────────────

    base_metadata = {
        "model_name_and_version": LLM_MODEL,
        "embedding_model_and_version": EMB_MODEL,
        "runs_per_config": 1,
    }
    metrics_on = persist_official_outputs(
        results_on,
        output_dir,
        label="entropy_on",
        metadata=build_run_metadata(
            dataset="hotpotqa",
            sample_count=len(results_on),
            overrides={
                **base_metadata,
                "retrieval_configuration": {
                    "mode": "hyper",
                    "entropy_enabled": True,
                    "budget": {
                        "max_entities": 10,
                        "max_relationships": 20,
                        "max_source_texts": 8,
                    },
                },
            },
        ),
        extra_metrics={**compute_auxiliary_metrics(results_on), "wall_time": t_on},
    )
    metrics_off = persist_official_outputs(
        results_off,
        output_dir,
        label="entropy_off",
        metadata=build_run_metadata(
            dataset="hotpotqa",
            sample_count=len(results_off),
            overrides={
                **base_metadata,
                "retrieval_configuration": {
                    "mode": "hyper",
                    "entropy_enabled": False,
                    "budget": {
                        "max_entities": 10,
                        "max_relationships": 20,
                        "max_source_texts": 8,
                    },
                },
            },
        ),
        extra_metrics={**compute_auxiliary_metrics(results_off), "wall_time": t_off},
    )

    summary = {
        "entropy_on": metrics_on,
        "entropy_off": metrics_off,
        "delta": {
            k: metrics_on.get(k, 0) - metrics_off.get(k, 0)
            for k in metrics_on if isinstance(metrics_on.get(k), (int, float))
        },
        "wall_time_on": t_on,
        "wall_time_off": t_off,
    }

    with open(output_dir / "entropy_ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ── Print ───────────────────────────────────────────────────

    print(f"\n{'='*60}")
    print("Entropy Ablation Summary")
    print(f"{'='*60}")
    for label, m, wt in [("Entropy ON", metrics_on, t_on), ("Entropy OFF", metrics_off, t_off)]:
        print(f"\n  {label}:")
        print(f"    Exact Match:       {m.get('em', 0)*100:.1f}%")
        print(f"    F1 Score:          {m.get('f1', 0)*100:.1f}%")
        print(f"    Avg Prompt Tokens: {m.get('avg_prompt_tokens', 0):.0f}")
        print(f"    Avg Path Entropy:  {m.get('avg_path_entropy', 0):.3f}")
        print(f"    Avg Path Count:    {m.get('avg_path_count', 0):.1f}")
        print(f"    Avg Latency:       {m.get('avg_total_latency', 0):.2f}s")
        print(f"    Wall Time:         {wt:.1f}s")

    delta = summary["delta"]
    print(f"\n  Delta (ON - OFF):")
    print(f"    Exact Match:       {delta.get('em', 0)*100:+.1f}%")
    print(f"    F1 Score:          {delta.get('f1', 0)*100:+.1f}%")
    print(f"    Avg Prompt Tokens: {delta.get('avg_prompt_tokens', 0):+.0f}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Entropy ablation experiment")
    hotpot_cfg = get_dataset_config("hotpotqa")
    parser.add_argument("--queries", default=hotpot_cfg.get("queries", "benchmark/hotpotqa_distractor/queries.jsonl"))
    parser.add_argument("--graph_dir", default=hotpot_cfg.get("graph_dir", "data/hotpotqa_distractor_hypergraph"))
    parser.add_argument("--output_dir", default="benchmark/results")
    parser.add_argument("--max_queries", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY, help="Number of concurrent queries")
    args = parser.parse_args()
    asyncio.run(run_ablation(args))


if __name__ == "__main__":
    main()
