"""
Paper baseline harness for built-in HyperRAG query modes.

This script standardizes official evaluation for the repository's reusable
library modes without introducing new retrieval algorithms:

- llm   : pure LLM, no retrieval
- naive : dense chunk retrieval baseline
- graph : pairwise-graph retrieval baseline

It is intended as a thin paper-eval harness around existing library modes,
not as a replacement for the dedicated HyperDistill or full-pipeline scripts.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import time

import numpy as np

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_complete_if_cache, openai_embedding
from experiments.evaluation import (
    build_run_metadata,
    extract_final_answer,
    get_dataset_config,
    get_generation_config,
    persist_official_outputs,
)
from my_config import (
    API_PROVIDER,
    CONCURRENCY,
    EMB_API_KEY,
    EMB_BASE_URL,
    EMB_DIM,
    EMB_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)


GENERATION_CONFIG = get_generation_config()

MODE_DESCRIPTIONS = {
    "llm": "Pure LLM without retrieval",
    "naive": "Dense chunk retrieval baseline",
    "graph": "Pairwise graph retrieval baseline",
}


def load_queries(path: str) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            query_id = record.get("_id", record.get("id", f"q_{len(queries)}"))
            queries.append(
                {
                    "query_id": str(query_id),
                    "question": record["question"],
                    "answer": record["answer"],
                }
            )
    return queries


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=GENERATION_CONFIG.get("temperature", 0.0),
        **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts,
        model=EMB_MODEL,
        api_key=EMB_API_KEY,
        base_url=EMB_BASE_URL,
    )


async def run_single_query(rag: HyperRAG, query_record: dict, mode: str, top_k: int) -> dict:
    t0 = time.time()
    raw_answer = await rag.aquery(
        query_record["question"],
        QueryParam(mode=mode, top_k=top_k),
    )
    answer = extract_final_answer(str(raw_answer))
    return {
        "query_id": query_record["query_id"],
        "question": query_record["question"],
        "ground_truth_answer": query_record["answer"],
        "llm_answer": answer,
        "total_latency": time.time() - t0,
    }


async def run_mode(
    rag: HyperRAG,
    queries: list[dict],
    mode: str,
    output_dir: Path,
    dataset: str,
    top_k: int,
    concurrency: int,
) -> dict:
    print(f"\n{'=' * 72}")
    print(f"Running mode: {mode} ({MODE_DESCRIPTIONS[mode]})")
    print(f"{'=' * 72}")

    semaphore = asyncio.Semaphore(concurrency)

    async def wrapped(idx: int, query_record: dict) -> dict:
        async with semaphore:
            q_short = query_record["question"][:60]
            prefix = f"[{idx}/{len(queries)}]"
            try:
                result = await run_single_query(rag, query_record, mode, top_k)
                print(
                    f"{prefix} OK ({result['total_latency']:.1f}s) | {q_short}",
                    flush=True,
                )
                return result
            except Exception as exc:
                print(f"{prefix} ERR: {exc} | {q_short}", flush=True)
                return {
                    "query_id": query_record["query_id"],
                    "question": query_record["question"],
                    "ground_truth_answer": query_record["answer"],
                    "llm_answer": "",
                    "error": str(exc),
                    "total_latency": 0.0,
                }

    t0 = time.time()
    results = await asyncio.gather(
        *(wrapped(idx, query) for idx, query in enumerate(queries, 1))
    )
    valid = [row for row in results if "error" not in row]
    metrics = persist_official_outputs(
        results,
        output_dir,
        label=mode,
        metadata=build_run_metadata(
            dataset=dataset,
            sample_count=len(results),
            overrides={
                "model_name_and_version": LLM_MODEL,
                "embedding_model_and_version": EMB_MODEL,
                "retrieval_configuration": {
                    "mode": mode,
                    "top_k": top_k,
                    "description": MODE_DESCRIPTIONS[mode],
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics={
            "queries_count": len(results),
            "n_valid": len(valid),
            "n_failed": len(results) - len(valid),
            "avg_total_latency": (
                sum(row["total_latency"] for row in valid) / len(valid) if valid else 0.0
            ),
            "wall_time": time.time() - t0,
        },
    )
    return metrics


async def main(args):
    dataset_cfg = get_dataset_config(args.dataset)
    queries = load_queries(args.queries or dataset_cfg["queries"])
    if args.max_queries > 0:
        queries = queries[: args.max_queries]

    rag = HyperRAG(
        working_dir=Path(args.graph_dir or dataset_cfg["graph_dir"]),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM,
            max_token_size=8192,
            func=embedding_func,
        ),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    for mode in args.modes:
        all_metrics[mode] = await run_mode(
            rag=rag,
            queries=queries,
            mode=mode,
            output_dir=output_dir,
            dataset=args.dataset,
            top_k=args.top_k,
            concurrency=args.concurrency,
        )

    with open(output_dir / "mode_baseline_summary.json", "w", encoding="utf-8") as handle:
        json.dump(all_metrics, handle, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 72}")
    print("Query-mode baseline summary")
    print(f"API Provider: {API_PROVIDER}")
    print(f"LLM Model:    {LLM_MODEL}")
    print(f"Embedding:    {EMB_MODEL}")
    print(f"{'=' * 72}")
    print(f"{'Mode':<10} {'EM':>8} {'F1':>8} {'Latency':>10} {'Failed':>8}")
    print("-" * 72)
    for mode in args.modes:
        metric = all_metrics[mode]
        print(
            f"{mode:<10} {metric['em'] * 100:>7.1f}% {metric['f1'] * 100:>7.1f}% "
            f"{metric.get('avg_total_latency', 0):>9.2f}s {metric.get('n_failed', 0):>8d}"
        )
    print(f"{'=' * 72}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Official-eval harness for built-in query modes")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], default="hotpotqa")
    parser.add_argument("--queries", default=None)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default="benchmark/results_query_mode_baselines")
    parser.add_argument("--max_queries", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["llm", "naive", "graph"],
        default=["llm", "naive", "graph"],
    )
    asyncio.run(main(parser.parse_args()))
