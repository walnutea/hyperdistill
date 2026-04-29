"""
Prompt and postprocess controls for the structured answer interface.

Goal:
  Hold retrieval, distillation, path scoring, and evaluation fixed while
  testing whether low-refusal prompting plus light answer normalization can
  recover the remaining gap of scored+structured.
"""

import sys
from copy import deepcopy
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import time

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from experiments.evaluation import (
    build_run_metadata,
    extract_final_answer,
    extract_final_answer_relaxed,
    extract_final_answer_relaxed_normtrim,
    get_dataset_config,
    persist_official_outputs,
)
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


async def run_generation_variant(rag, queries, param, variant, output_dir, concurrency):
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
                    answer_extractor=extract_final_answer,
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

    metrics = persist_official_outputs(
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
                    "answer_extractor": "extract_final_answer",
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
            "wall_time": time.time() - t0,
        },
    )
    return results, metrics


def derive_results(results, extractor, variant_name):
    derived = []
    for result in results:
        clone = deepcopy(result)
        if "error" not in clone:
            clone["llm_answer"] = extractor(clone.get("raw_llm_answer", ""))
        derived.append(clone)
    return {
        "name": variant_name,
        "results": derived,
    }


def persist_derived_variant(output_dir, dataset, derived_variant):
    valid = [r for r in derived_variant["results"] if "error" not in r]
    return persist_official_outputs(
        derived_variant["results"],
        output_dir,
        label=derived_variant["name"],
        metadata=build_run_metadata(
            dataset=dataset,
            sample_count=len(derived_variant["results"]),
            overrides={
                "retrieval_configuration": {
                    "mode": "hyper",
                    "budget": FIXED_BUDGET,
                    "variant": derived_variant["name"],
                    "derived_from_raw_outputs": True,
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics={
            "queries_count": len(derived_variant["results"]),
            "n_valid": len(valid),
            "n_failed": len(derived_variant["results"]) - len(valid),
            "raw_evidence_coverage": (sum(r["raw_evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "evidence_coverage": (sum(r["evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_prompt_tokens": (sum(r["prompt_tokens"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_compression_ratio": (sum(r["compression_ratio"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_total_latency": (sum(r["total_latency"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_entities": (sum(r["entity_count"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_hyperedges": (sum(r["hyperedge_count"] for r in valid) / len(valid)) if valid else 0.0,
            "avg_sources": (sum(r["source_count"] for r in valid) / len(valid)) if valid else 0.0,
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

    generation_variants = [
        {
            "name": "rank_structured_light",
            "dataset": args.dataset,
            "use_path_scoring": False,
            "use_structured_prompt": True,
            "structured_template_name": "structured_prompt_light",
        },
        {
            "name": "scored_answer_only",
            "dataset": args.dataset,
            "use_path_scoring": True,
            "use_structured_prompt": True,
            "structured_template_name": "structured_prompt_light_answer_only",
        },
        {
            "name": "scored_answer_only_low_refusal",
            "dataset": args.dataset,
            "use_path_scoring": True,
            "use_structured_prompt": True,
            "structured_template_name": "structured_prompt_light_answer_only_low_refusal",
        },
    ]

    summary = {
        "config": {
            "dataset": args.dataset,
            "sample_count": len(queries),
            "budget": FIXED_BUDGET,
        }
    }

    print("=" * 90)
    print("ANSWER POSTPROCESS CONTROLS")
    print(f"Dataset:   {args.dataset}")
    print(f"Queries:   {len(queries)}")
    print(f"Output:    {output_dir}")
    print("=" * 90)

    raw_results_by_name = {}
    for variant in generation_variants:
        print("-" * 90)
        print(f"Running: {variant['name']}")
        results, metrics = await run_generation_variant(
            rag=rag,
            queries=queries,
            param=param,
            variant=variant,
            output_dir=output_dir,
            concurrency=args.concurrency,
        )
        raw_results_by_name[variant["name"]] = results
        summary[variant["name"]] = metrics

    derived_variants = [
        derive_results(
            raw_results_by_name["scored_answer_only"],
            extract_final_answer_relaxed,
            "scored_answer_only_relaxed_extract",
        ),
        derive_results(
            raw_results_by_name["scored_answer_only"],
            extract_final_answer_relaxed_normtrim,
            "scored_answer_only_relaxed_normtrim",
        ),
        derive_results(
            raw_results_by_name["scored_answer_only_low_refusal"],
            extract_final_answer_relaxed,
            "scored_answer_only_low_refusal_relaxed_extract",
        ),
        derive_results(
            raw_results_by_name["scored_answer_only_low_refusal"],
            extract_final_answer_relaxed_normtrim,
            "scored_answer_only_low_refusal_relaxed_normtrim",
        ),
    ]

    for derived_variant in derived_variants:
        print("-" * 90)
        print(f"Deriving: {derived_variant['name']}")
        summary[derived_variant["name"]] = persist_derived_variant(
            output_dir=output_dir,
            dataset=args.dataset,
            derived_variant=derived_variant,
        )

    with open(output_dir / "comparison.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("=" * 90)
    for name, metrics in summary.items():
        if name == "config":
            continue
        print(
            f"{name:42s} "
            f"EM={metrics['em']*100:5.2f}% "
            f"F1={metrics['f1']*100:5.2f}% "
            f"Tokens={metrics.get('avg_prompt_tokens', 0):7.1f}"
        )
    print(f"Saved to: {output_dir}")
    print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prompt and answer postprocess controls")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], default="hotpotqa")
    parser.add_argument("--queries", default=None)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default="benchmark/results_answer_postprocess_controls")
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    asyncio.run(main(parser.parse_args()))
