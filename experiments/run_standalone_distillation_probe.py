"""
Standalone distillation probe for the paper's controlled baseline table.

Produces the core controlled comparison by evaluating:
  - Baseline: Hyper-RAG with topological ranking + plain prompt
  - HyperDistill: Hyper-RAG with structural scoring + structured prompt

No query decomposition. No hybrid retrieval. No semantic reranking.
This isolates the contribution of the post-retrieval distillation layer.

Uses OFFICIAL HotpotQA EM/F1 evaluation (strict equality, token-level F1).

Usage:
    # HotpotQA full dev (Table 1 core)
    python experiments/run_standalone_distillation_probe.py --dataset hotpotqa

    # 2Wiki full dev
    python experiments/run_standalone_distillation_probe.py --dataset 2wiki

    # Quick test
    python experiments/run_standalone_distillation_probe.py --dataset hotpotqa --max_queries 20

    # With concurrency (API models)
    python experiments/run_standalone_distillation_probe.py --dataset hotpotqa --concurrency 4
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import time
import asyncio
import argparse
import re
from datetime import datetime

import numpy as np

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache
from hyperrag.distill import distill_evidence, DistillConfig
from hyperrag.prompt_formatter import format_structured_prompt, format_baseline_prompt
from hyperrag.prompt import PROMPTS
from hyperrag.operate import _build_entity_query_context, _build_relation_query_context
from experiments.evaluation import build_run_metadata, get_eval_backend, persist_official_outputs

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM, API_PROVIDER


# ── Protocol Constants (from eval_protocol.yaml) ─────────────────
TEMPERATURE = 0.0
MAX_TOKENS = 512
SEED = 42

# Fixed budget (shared by both Baseline and HyperDistill)
FIXED_BUDGET = {
    "max_entities": 10,
    "max_relationships": 20,
    "max_source_texts": 8,
    "min_entity_rank": 3.0,
    "min_hyperedge_rank": 2.0,
    "top_k_hyperedges": 5,
}

DATASET_PRESETS = {
    "hotpotqa": {
        "queries": "benchmark/hotpotqa_distractor/queries.jsonl",
        "graph_dir": "data/hotpotqa_distractor_hypergraph",
    },
    "2wiki": {
        "queries": "benchmark/2wiki/queries.jsonl",
        "graph_dir": "data/2wiki_hypergraph",
    },
    "musique": {
        "queries": "benchmark/musique/queries.jsonl",
        "graph_dir": "data/musique_hypergraph",
    },
}

# ── LLM / Embedding ─────────────────────────────────────────────

DIRECT_SYSTEM_PROMPT = """You are a direct and concise assistant. 
DO NOT use <think> tags. 
DO NOT provide any internal reasoning or thinking process. 
Provide your response immediately and directly."""


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    final_system = system_prompt
    if final_system:
        final_system = f"{final_system}\n\nIMPORTANT: {DIRECT_SYSTEM_PROMPT}"
    else:
        final_system = DIRECT_SYSTEM_PROMPT
    return await openai_complete_if_cache(
        LLM_MODEL, prompt,
        system_prompt=final_system, history_messages=history_messages,
        api_key=LLM_API_KEY, base_url=LLM_BASE_URL,
        temperature=TEMPERATURE, **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL,
    )


# ── Retrieval (graph-only, no hybrid) ────────────────────────────

async def retrieve_evidence(rag, query, param):
    """Pure hypergraph retrieval. No hybrid, no decomposition."""
    kw_prompt = PROMPTS["keywords_extraction"].format(query=query)
    result = await rag.llm_model_func(kw_prompt)

    try:
        start_idx = result.find('{')
        end_idx = result.rfind('}')
        if start_idx != -1 and end_idx != -1:
            result = result[start_idx:end_idx+1]
        data = json.loads(result)
        entity_keywords = data.get("low_level_keywords", [])
        relation_keywords = data.get("high_level_keywords", [])
    except (json.JSONDecodeError, Exception):
        entity_keywords = []
        relation_keywords = []

    entity_context = None
    relation_context = None

    if entity_keywords:
        entity_context = await _build_entity_query_context(
            " ".join(entity_keywords),
            rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb, rag.text_chunks, param,
        )
    if relation_keywords:
        relation_context = await _build_relation_query_context(
            " ".join(relation_keywords),
            rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb, rag.relationships_vdb,
            rag.text_chunks, param,
        )

    ec = entity_context or {"entities": [], "hyperedges": [], "text_units": []}
    rc = relation_context or {"entities": [], "hyperedges": [], "text_units": []}

    return {
        "entities": ec.get("entities", []) + rc.get("entities", []),
        "hyperedges": ec.get("hyperedges", []) + rc.get("hyperedges", []),
        "text_units": ec.get("text_units", []) + rc.get("text_units", []),
    }


# ── Evidence Coverage ────────────────────────────────────────────

def compute_evidence_coverage(entities, sources, gt_answer):
    """Check if ground truth answer appears in retrieved evidence."""
    from experiments.official_eval.eval_wrapper import normalize_answer
    gt_norm = normalize_answer(gt_answer)
    if not gt_norm:
        return 0.0
    for e in entities:
        name = normalize_answer(e.get("entity_name", ""))
        desc = normalize_answer(e.get("description", ""))
        if gt_norm in name or gt_norm in desc:
            return 1.0
    for t in sources:
        content = normalize_answer(t.get("content", "") or t.get("text", ""))
        if gt_norm in content:
            return 1.0
    return 0.0


# ── Single Query Runner ─────────────────────────────────────────

async def run_single_query(rag, query_record, param, variant, dataset):
    """
    Run a single query under the specified variant.
    
    variant: "baseline" or "entrorag"
    """
    query = query_record["question"]
    ground_truth = query_record["answer"]
    query_id = query_record["query_id"]
    t_start = time.time()

    # 1. Retrieve (same for both variants)
    raw_evidence = await retrieve_evidence(rag, query, param)

    raw_ev_cov = compute_evidence_coverage(
        raw_evidence.get("entities", []),
        raw_evidence.get("text_units", []),
        ground_truth,
    )

    # 2. Distill
    distill_config = DistillConfig(
        use_path_entropy=(variant == "entrorag"),  # OFF for baseline
        min_entity_rank=FIXED_BUDGET["min_entity_rank"],
        min_hyperedge_rank=FIXED_BUDGET["min_hyperedge_rank"],
        top_k_hyperedges=FIXED_BUDGET["top_k_hyperedges"],
        max_entities=FIXED_BUDGET["max_entities"],
        max_relationships=FIXED_BUDGET["max_relationships"],
        max_source_texts=FIXED_BUDGET["max_source_texts"],
    )

    distilled = distill_evidence(raw_evidence, query, distill_config)

    ev_cov = compute_evidence_coverage(
        [{"entity_name": e.get("entity_name", ""), "description": e.get("description", "")}
         for e in distilled.entities],
        [{"content": t.get("text", t.get("content", ""))} for t in distilled.text_units],
        ground_truth,
    )

    # 3. Prompt (different format per variant)
    if variant == "entrorag":
        prompt = format_structured_prompt(
            entities=distilled.entities,
            hyperedges=distilled.hyperedges,
            text_units=distilled.text_units,
            query=query,
            entropy_paths=distilled.entropy_paths,
        )
    else:
        # format_baseline_prompt takes a single context_data string
        context_parts = []
        for e in distilled.entities:
            name = e.get("entity_name", "")
            desc = e.get("description", "")
            context_parts.append(f"{name}: {desc}" if desc else name)
        for h in distilled.hyperedges:
            src = h.get("src_id", "")
            tgt = h.get("tgt_id", "")
            desc = h.get("description", "")
            context_parts.append(f"{src} -> {tgt}: {desc}")
        for t in distilled.text_units:
            content = t.get("text", t.get("content", ""))
            if content:
                context_parts.append(content)
        context_data = "\n".join(context_parts)
        prompt = format_baseline_prompt(
            context_data=context_data,
            query=query,
        )

    prompt_tokens = len(prompt.split())

    # 4. Generate
    answer = await rag.llm_model_func(prompt, max_tokens=MAX_TOKENS)
    # Strip <think> tags if present
    if "<think>" in answer and "</think>" in answer:
        answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()
    elif "</think>" in answer:
        answer = answer.split("</think>")[-1].strip()

    total_latency = time.time() - t_start

    # 5. Official evaluation (per-query)
    gold_item = ground_truth
    if dataset == "musique":
        gold_item = {
            "answer": ground_truth,
            "answer_aliases": list(query_record.get("answer_aliases", []) or []),
        }
    per_query_metrics = get_eval_backend(dataset).evaluate_single(answer, gold_item)

    return {
        "query_id": query_id,
        "question": query,
        "ground_truth_answer": ground_truth,
        "answer_aliases": list(query_record.get("answer_aliases", []) or []),
        "llm_answer": answer,
        "variant": variant,
        "official_em": per_query_metrics["em"],
        "official_f1": per_query_metrics["f1"],
        "prompt_tokens": prompt_tokens,
        "total_latency": total_latency,
        "raw_evidence_coverage": raw_ev_cov,
        "evidence_coverage": ev_cov,
        "entity_count": len(distilled.entities),
        "source_count": len(distilled.text_units),
        "entropy_paths_count": len(distilled.entropy_paths) if hasattr(distilled, 'entropy_paths') else 0,
    }


# ── Load Queries ─────────────────────────────────────────────────

def load_queries(path: str) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                qid = rec.get("_id", rec.get("id", ""))
                if not qid:
                    qid = f"q_{len(queries)}"
                queries.append({
                    "query_id": str(qid),
                    "question": rec["question"],
                    "answer": rec["answer"],
                    "answer_aliases": list(rec.get("answer_aliases", []) or []),
                    "supporting_titles": rec.get("supporting_titles", []),
                })
    return queries


# ── Main ─────────────────────────────────────────────────────────

async def run_variant(rag, queries, variant, args, output_dir):
    """Run all queries for a single variant (baseline or entrorag)."""
    param = QueryParam(mode="hyper", top_k=10)
    
    semaphore = asyncio.Semaphore(args.concurrency)

    async def _run_wrapped(idx, query):
        async with semaphore:
            q_short = query["question"][:60]
            prefix = f"    [{idx}/{len(queries)}]"
            try:
                r = await run_single_query(rag, query, param, variant, args.dataset)
                em_mark = "✓" if r["official_em"] > 0 else "✗"
                print(f"{prefix} {em_mark} EM={r['official_em']:.0f} F1={r['official_f1']:.2f} "
                      f"({r['total_latency']:.1f}s) | {q_short}")
                return r
            except Exception as e:
                print(f"{prefix} ERR: {e} | {q_short}")
                return {"error": str(e), "query_id": query["query_id"],
                        "question": query["question"],
                        "ground_truth_answer": query["answer"]}

    tasks = [_run_wrapped(i, q) for i, q in enumerate(queries, 1)]
    results = await asyncio.gather(*tasks)

    valid = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    n = len(valid)
    return persist_official_outputs(
        results,
        output_dir,
        label=variant,
        metadata=build_run_metadata(
            dataset=args.dataset,
            sample_count=len(results),
            overrides={
                "retrieval_configuration": {
                    "mode": "hyper",
                    "variant": variant,
                    "budget": FIXED_BUDGET,
                    "decompose": False,
                    "hybrid": False,
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics={
            "raw_ev_cov": sum(r["raw_evidence_coverage"] for r in valid) / n if n else 0.0,
            "ev_cov": sum(r["evidence_coverage"] for r in valid) / n if n else 0.0,
            "avg_tokens": sum(r["prompt_tokens"] for r in valid) / n if n else 0.0,
            "avg_latency": sum(r["total_latency"] for r in valid) / n if n else 0.0,
            "avg_entities": sum(r["entity_count"] for r in valid) / n if n else 0.0,
            "avg_sources": sum(r["source_count"] for r in valid) / n if n else 0.0,
            "n_valid": n,
            "n_failed": len(failed),
        },
    )


async def main(args):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"p0_{args.dataset}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    preset = DATASET_PRESETS[args.dataset]

    # Load RAG
    graph_dir = Path(args.graph_dir or preset["graph_dir"])
    if not graph_dir.exists():
        print(f"❌ Graph dir not found: {graph_dir}")
        sys.exit(1)

    rag = HyperRAG(
        working_dir=graph_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func,
        ),
    )

    # Load queries
    queries_path = Path(args.queries or preset["queries"])
    queries = load_queries(str(queries_path))
    total = len(queries)
    if args.max_queries > 0:
        queries = queries[:args.max_queries]

    print(f"\n{'='*80}")
    print("  STANDALONE DISTILLATION PROBE")
    print(f"  Dataset:        {args.dataset} ({len(queries)}/{total} queries)")
    print(f"  Model:          {LLM_MODEL}")
    print(f"  Embedding:      {EMB_MODEL}")
    print(f"  Queries file:   {queries_path}")
    print(f"  Budget:         Fixed (E={FIXED_BUDGET['max_entities']}, "
          f"R={FIXED_BUDGET['max_relationships']}, S={FIXED_BUDGET['max_source_texts']})")
    print(f"  Concurrency:    {args.concurrency}")
    print(f"  Evaluation:     OFFICIAL (strict EM, token F1)")
    print(f"  Output:         {output_dir}")
    print(f"{'='*80}")

    all_metrics = {}

    # ── Run Baseline ─────────────────────────────────────────────
    print(f"\n{'─'*80}")
    print(f"  VARIANT: Baseline (topological ranking + plain prompt)")
    print(f"{'─'*80}")
    t0 = time.time()
    baseline_metrics = await run_variant(rag, queries, "baseline", args, output_dir)
    t_baseline = time.time() - t0
    all_metrics["baseline"] = baseline_metrics

    # ── Run HyperDistill ────────────────────────────────────────
    print(f"\n{'─'*80}")
    print("  VARIANT: HyperDistill (structural scoring + structured prompt)")
    print(f"{'─'*80}")
    t0 = time.time()
    entrorag_metrics = await run_variant(rag, queries, "entrorag", args, output_dir)
    t_entrorag = time.time() - t0
    all_metrics["entrorag"] = entrorag_metrics

    # ── Final Comparison ─────────────────────────────────────────
    print(f"\n\n{'='*80}")
    print(f"  CONTROLLED STANDALONE RESULTS ({args.dataset})")
    print(f"  Model: {LLM_MODEL} | Eval: OFFICIAL")
    print(f"{'='*80}")
    print(f"{'Method':<20} {'EM':>8} {'F1':>8} {'Tokens':>8} {'RawEv':>8} {'EvCov':>8} {'Lat':>8}")
    print(f"{'─'*80}")
    
    for name, m in [("Baseline", baseline_metrics), ("HyperDistill", entrorag_metrics)]:
        print(f"{name:<20} {m['em']*100:>7.1f}% {m['f1']*100:>7.1f}% "
              f"{m.get('avg_tokens', 0):>7.0f} {m.get('raw_ev_cov', 0)*100:>7.1f}% "
              f"{m.get('ev_cov', 0)*100:>7.1f}% {m.get('avg_latency', 0):>7.1f}s")
    
    # Delta row
    d_em = (entrorag_metrics['em'] - baseline_metrics['em']) * 100
    d_f1 = (entrorag_metrics['f1'] - baseline_metrics['f1']) * 100
    d_tok = entrorag_metrics.get('avg_tokens', 0) - baseline_metrics.get('avg_tokens', 0)
    print(f"{'─'*80}")
    print(f"{'Δ (HyperDistill)':<20} {d_em:>+7.1f}% {d_f1:>+7.1f}% {d_tok:>+7.0f}")
    print(f"{'='*80}")
    print(f"\n⏱️  Baseline: {t_baseline:.0f}s | HyperDistill: {t_entrorag:.0f}s")
    print(f"📊 Results saved to: {output_dir}/")

    # Save combined metrics
    with open(output_dir / "comparison.json", "w") as f:
        json.dump(all_metrics, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Standalone distillation probe for the controlled baseline table"
    )
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], required=True,
                        help="Dataset to evaluate on")
    parser.add_argument("--max_queries", type=int, default=0,
                        help="Max queries (0 = full dev set)")
    parser.add_argument("--queries", default=None,
                        help="Override queries.jsonl path")
    parser.add_argument("--graph_dir", default=None,
                        help="Override graph directory")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Concurrent query execution (default: 1)")
    parser.add_argument("--output_dir", default="benchmark/results_standalone_probe",
                        help="Output directory")
    args = parser.parse_args()
    asyncio.run(main(args))
