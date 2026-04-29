"""
Module Attribution Ablation (Strict 2×2 Fixed-Budget Design)

Axes:
  - Subgraph Selection: Rank-only (baseline) vs Path-Scoring-enhanced (distilled)
  - Serialization Format: Plain text vs Structure-Aware prompt

ALL 4 variants share the SAME evidence budget:
  max_entities=10, max_relationships=20, max_source_texts=8

The ONLY difference is:
  - Rank-only: entities/hyperedges sorted by (rank, weight), top-N kept
  - Path-Scoring: entities boosted by query-aware path score, then top-N kept

This ensures any EM/F1 delta is attributable to the selection algorithm
or the prompt format, NOT to budget asymmetry.

Variants:
  V1: Rank-only subgraph + Plain serialization         (double baseline)
  V2: Rank-only subgraph + Structured serialization    (prompt-only gain)
  V3: Path-scoring subgraph + Plain serialization      (scoring-only gain)
  V4: Path-scoring subgraph + Structured serialization (full HyperDistill)

Usage:
  export API_PROVIDER=ollama
  python experiments/run_module_ablation.py --dataset 2wiki --max_queries 100
  python experiments/run_module_ablation.py --dataset hotpotqa --max_queries 100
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
from hyperrag.distill import distill_evidence, DistillConfig
from hyperrag.prompt_formatter import format_structured_prompt, format_baseline_prompt
from hyperrag.prompt import PROMPTS
from hyperrag.operate import _build_entity_query_context, _build_relation_query_context
from hyperrag.query_decomposer import retrieve_with_decomposition
from experiments.evaluation import (
    build_run_metadata,
    extract_final_answer,
    get_dataset_config,
    get_generation_config,
    persist_official_outputs,
)

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM, API_PROVIDER, CONCURRENCY


GENERATION_CONFIG = get_generation_config()


# ── Fixed Budget (shared across ALL variants) ─────────────────────
FIXED_BUDGET = {
    "max_entities": 10,
    "max_relationships": 20,
    "max_source_texts": 8,
    "max_source_chunk_tokens": 300,
    "min_entity_rank": 3.0,
    "min_hyperedge_rank": 2.0,
    "top_k_hyperedges": 5,
}


# ── LLM / Embedding ──────────────────────────────────────────────

async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    return await openai_complete_if_cache(
        LLM_MODEL, prompt, system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=LLM_API_KEY, base_url=LLM_BASE_URL,
        temperature=GENERATION_CONFIG.get("temperature", 0.0),
        **kwargs,
    )

async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL,
    )


# ── Metrics ───────────────────────────────────────────────────────

def normalize_answer(s: str) -> str:
    import re
    s = s.lower().strip()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def compute_exact_match(prediction: str, ground_truth: str, question: str = "") -> float:
    if "insufficient evidence" in prediction.lower():
        return 0.0
    pred_norm = normalize_answer(prediction)
    if question:
        q_norm = normalize_answer(question)
        pred_norm = pred_norm.replace(q_norm, "")
    return 1.0 if normalize_answer(ground_truth) in pred_norm else 0.0

def compute_f1_score(prediction: str, ground_truth: str) -> float:
    import re
    gt_tokens = normalize_answer(ground_truth).split()
    if not gt_tokens:
        return 1.0 if not normalize_answer(prediction).split() else 0.0
    sentences = re.split(r'[.\n]', prediction)
    sentences = [s.strip() for s in sentences if s.strip()] + [prediction]
    best_f1 = 0.0
    for sent in sentences:
        pred_tokens = normalize_answer(sent).split()
        if not pred_tokens:
            continue
        common = set(pred_tokens) & set(gt_tokens)
        nc = sum(min(pred_tokens.count(w), gt_tokens.count(w)) for w in common)
        if nc == 0:
            continue
        p, r = nc / len(pred_tokens), nc / len(gt_tokens)
        best_f1 = max(best_f1, 2 * p * r / (p + r))
    return best_f1

def compute_evidence_coverage(distilled_entities, distilled_sources, ground_truth_answer):
    """Check if the ground truth answer string appears in distilled evidence."""
    gt_norm = normalize_answer(ground_truth_answer)
    if not gt_norm:
        return 0.0
    # Check entities
    for e in distilled_entities:
        name = normalize_answer(e.get("entity_name", ""))
        desc = normalize_answer(e.get("description", ""))
        if gt_norm in name or gt_norm in desc:
            return 1.0
    # Check source texts
    for t in distilled_sources:
        content = normalize_answer(t.get("content", "") or t.get("text", ""))
        if gt_norm in content:
            return 1.0
    return 0.0

def load_queries(path: str) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


# ── Retrieve (frozen, identical for all variants) ─────────────────

async def retrieve_evidence(rag, query, param):
    """Frozen retrieval layer — identical across all ablation variants."""
    kw_prompt = PROMPTS["keywords_extraction"].format(query=query)
    # Stop early to prevent local MLX models from generating hallucinations
    result = await rag.llm_model_func(kw_prompt, stop=["<|endoftext|>", "<|im_end|>", "Human:"])
    try:
        # Remove trailing tokens from open-source models (like MLX Qwen output)
        for stop_token in ["<|endoftext|>", "<|im_end|>", "\nHuman:", "\n\nHuman:"]:
            if stop_token in result:
                result = result.split(stop_token)[0]
        
        start_idx = result.find('{')
        end_idx = result.rfind('}')
        if start_idx != -1 and end_idx != -1:
            result = result[start_idx:end_idx+1]

        data = json.loads(result)
        entity_keywords = data.get("low_level_keywords", [])
        relation_keywords = data.get("high_level_keywords", [])
    except json.JSONDecodeError:
        entity_keywords, relation_keywords = [], []

    ec, rc = None, None
    if entity_keywords:
        ec = await _build_entity_query_context(
            " ".join(entity_keywords),
            rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb, rag.text_chunks, param
        )
    if relation_keywords:
        rc = await _build_relation_query_context(
            " ".join(relation_keywords),
            rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb, rag.relationships_vdb,
            rag.text_chunks, param
        )
    ec = ec or {"entities": [], "hyperedges": [], "text_units": []}
    rc = rc or {"entities": [], "hyperedges": [], "text_units": []}
    evidence = {
        "entities": ec.get("entities", []) + rc.get("entities", []),
        "hyperedges": ec.get("hyperedges", []) + rc.get("hyperedges", []),
        "text_units": ec.get("text_units", []) + rc.get("text_units", []),
    }
    # Hybrid supplement
    try:
        chunk_results = await rag.chunks_vdb.query(query, top_k=5)
        if chunk_results:
            chunk_ids = [r["id"] for r in chunk_results]
            chunks = await rag.text_chunks.get_by_ids(chunk_ids)
            existing = {t.get("content", t.get("text", ""))[:200] for t in evidence["text_units"]}
            for chunk in chunks:
                if chunk and "content" in chunk and chunk["content"][:200] not in existing:
                    evidence["text_units"].append(chunk)
                    existing.add(chunk["content"][:200])
    except Exception:
        pass
    return evidence


# ── Single query with variant control ─────────────────────────────

async def run_single_query_variant(
    rag, query_record, param,
    use_path_scoring: bool,
    use_structured_prompt: bool,
    log_dir: str,
    structured_template_name: str = "structured_prompt",
    answer_extractor=extract_final_answer,
    adaptive_budget: bool = False,
):
    """
    Run one query. Control variables:
      - use_path_scoring: whether to use structural-score reranking within the fixed budget
      - use_structured_prompt: whether to use Structure-Aware serialization
      - structured_template_name: prompt template basename for structured mode
      - answer_extractor: callable that maps raw model output to final answer text
    Budget is ALWAYS the same (FIXED_BUDGET).
    """
    query = query_record["question"]
    t_start = time.time()

    # 1. Retrieve (frozen) with decomposition enabled
    async def _retrieve(rag_inst, q, p):
        return await retrieve_evidence(rag_inst, q, p)
        
    raw_evidence = await retrieve_with_decomposition(
        rag, query, param, llm_func=rag.llm_model_func, retrieve_func=_retrieve,
    )
    raw_evidence.pop("_sub_queries", None)
    raw_evidence.pop("_decomposed", None)

    # Count raw evidence for compression ratio
    raw_token_est = sum(len(str(e)) for e in raw_evidence.get("entities", []))

    raw_ev_coverage = compute_evidence_coverage(
        raw_evidence.get("entities", []),
        raw_evidence.get("text_units", []),
        query_record["answer"]
    )
    raw_token_est += sum(len(str(h)) for h in raw_evidence.get("hyperedges", []))
    raw_token_est += sum(len(t.get("content", "")) for t in raw_evidence.get("text_units", []))

    # 2. Distill (with or without path scoring, but SAME budget)
    config = DistillConfig(
        use_path_entropy=use_path_scoring,
        min_entity_rank=FIXED_BUDGET["min_entity_rank"],
        min_hyperedge_rank=FIXED_BUDGET["min_hyperedge_rank"],
        top_k_hyperedges=FIXED_BUDGET["top_k_hyperedges"],
        max_entities=FIXED_BUDGET["max_entities"],
        max_relationships=FIXED_BUDGET["max_relationships"],
        max_source_texts=FIXED_BUDGET["max_source_texts"],
        max_source_chunk_tokens=FIXED_BUDGET["max_source_chunk_tokens"],
        adaptive_budget=adaptive_budget,
    )
    distilled = distill_evidence(raw_evidence, query, config, entropy_log_dir=log_dir)

    # 3. Prompt (structured vs plain — given the SAME distilled subgraph)
    if use_structured_prompt:
        prompt = format_structured_prompt(
            entities=distilled.entities, hyperedges=distilled.hyperedges,
            text_units=distilled.text_units, query=query,
            entropy_paths=distilled.entropy_paths,
            template_name=structured_template_name,
        )
    else:
        plain_parts = []
        for e in distilled.entities:
            plain_parts.append(f"{e.get('entity_name', '')}: {e.get('description', '')}")
        for h in distilled.hyperedges:
            plain_parts.append(f"Relation: {h.get('keywords', '')} — {h.get('description', '')}")
        for t in distilled.text_units:
            plain_parts.append(t.get("content", ""))
        prompt = format_baseline_prompt(context_data="\n".join(plain_parts), query=query)

    prompt_tokens = len(prompt.split())

    # Compression ratio
    final_token_est = sum(len(str(e)) for e in distilled.entities)
    final_token_est += sum(len(str(h)) for h in distilled.hyperedges)
    final_token_est += sum(len(t.get("content", "")) for t in distilled.text_units)
    compression_ratio = final_token_est / raw_token_est if raw_token_est > 0 else 1.0

    # Evidence Coverage
    ev_coverage = compute_evidence_coverage(
        distilled.entities, distilled.text_units,
        query_record["answer"]
    )

    # 4. Generate
    raw_answer = await rag.llm_model_func(
        prompt,
        max_tokens=GENERATION_CONFIG.get("max_tokens", 512),
    )
    answer = answer_extractor(raw_answer)
    total_latency = time.time() - t_start

    return {
        "query_id": query_record["query_id"],
        "question": query,
        "ground_truth_answer": query_record["answer"],
        "raw_llm_answer": raw_answer,
        "llm_answer": answer,
        "prompt_tokens": prompt_tokens,
        "total_latency": total_latency,
        "compression_ratio": compression_ratio,
        "raw_evidence_coverage": raw_ev_coverage,
        "evidence_coverage": ev_coverage,
        "mean_path_entropy": distilled.metadata.get("mean_entropy", 0.0),
        "budget_strategy": distilled.metadata.get("budget_strategy", "fixed"),
        "budget_tier": distilled.metadata.get("budget_tier", "fixed"),
        "budget_anchor_count": distilled.metadata.get("anchor_count", 0),
        "budget_path_count": distilled.metadata.get("path_count", 0),
        "selected_budget": distilled.metadata.get("selected_budget", {}),
        "entity_count": len(distilled.entities),
        "hyperedge_count": len(distilled.hyperedges),
        "source_count": len(distilled.text_units),
    }


def compute_auxiliary_metrics(results):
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
        "avg_compression_ratio": sum(r["compression_ratio"] for r in valid) / n,
        "raw_evidence_coverage": sum(r.get("raw_evidence_coverage", 0.0) for r in valid) / n,
        "evidence_coverage": sum(r["evidence_coverage"] for r in valid) / n,
        "avg_total_latency": sum(r["total_latency"] for r in valid) / n,
        "avg_entities": sum(r["entity_count"] for r in valid) / n,
        "avg_hyperedges": sum(r["hyperedge_count"] for r in valid) / n,
        "avg_sources": sum(r["source_count"] for r in valid) / n,
        "error_count": len(results) - n,
    }


# ── Variant Definitions ──────────────────────────────────────────

VARIANTS = [
    {
        "name": "V1_rank_plain",
        "label": "V1: Rank-only + Plain",
        "use_path_scoring": False,
        "use_structured_prompt": False,
    },
    {
        "name": "V2_rank_structured",
        "label": "V2: Rank-only + Structured",
        "use_path_scoring": False,
        "use_structured_prompt": True,
    },
    {
        "name": "V3_scored_plain",
        "label": "V3: Path-Scoring + Plain",
        "use_path_scoring": True,
        "use_structured_prompt": False,
    },
    {
        "name": "V4_scored_structured",
        "label": "V4: Path-Scoring + Structured (Full)",
        "use_path_scoring": True,
        "use_structured_prompt": True,
    },
]


async def run_ablation(args):
    queries = load_queries(args.queries)
    if args.start_index > 0:
        queries = queries[args.start_index:]
    if args.max_queries > 0:
        queries = queries[:args.max_queries]
    print(f"Loaded {len(queries)} queries")
    print(f"StartIndex: {args.start_index}")
    print(f"Fixed Budget: {FIXED_BUDGET}")
    print(f"Concurrency: {args.concurrency}")

    graph_dir = Path(args.graph_dir)
    if not graph_dir.exists():
        print(f"ERROR: Graph directory '{graph_dir}' not found.")
        return

    rag = HyperRAG(
        working_dir=graph_dir, llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func),
    )
    param = QueryParam(mode="hyper", top_k=10)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {}

    for variant in VARIANTS:
        log_dir = str(output_dir / f"logs_{variant['name']}")
        print(f"\n{'='*60}")
        print(f"Running: {variant['label']}")
        print(f"  path_scoring={variant['use_path_scoring']}, structured_prompt={variant['use_structured_prompt']}")
        print(f"{'='*60}")

        results = [None] * len(queries)
        t_wall = time.time()
        semaphore = asyncio.Semaphore(args.concurrency)

        async def _run_wrapped(idx, q):
            async with semaphore:
                prefix = f"  [{idx}/{len(queries)}]"
                q_short = q["question"][:55]
                if args.concurrency == 1:
                    print(f"{prefix} {q_short}...", end=" ", flush=True)
                try:
                    r = await run_single_query_variant(
                        rag, q, param,
                        use_path_scoring=variant["use_path_scoring"],
                        use_structured_prompt=variant["use_structured_prompt"],
                        log_dir=log_dir,
                    )
                    if args.concurrency == 1:
                        print(f"OK ({r['total_latency']:.1f}s, cov={r['evidence_coverage']:.0f})")
                    else:
                        print(f"{prefix} OK ({r['total_latency']:.1f}s, cov={r['evidence_coverage']:.0f}) | {q_short}")
                    return r
                except Exception as e:
                    if args.concurrency == 1:
                        print(f"ERR: {e}")
                    else:
                        print(f"{prefix} ERR: {e} | {q_short}")
                    return {
                        "query_id": q["query_id"], "question": q["question"],
                        "ground_truth_answer": q["answer"], "llm_answer": "",
                        "error": str(e), "prompt_tokens": 0, "total_latency": 0,
                        "compression_ratio": 1.0, "evidence_coverage": 0.0,
                        "mean_path_entropy": 0.0, "entity_count": 0,
                        "hyperedge_count": 0, "source_count": 0,
                    }

        tasks = [_run_wrapped(i, q) for i, q in enumerate(queries, 1)]
        results = await asyncio.gather(*tasks)
        wall_time = time.time() - t_wall

        with open(output_dir / f"results_{variant['name']}.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        metrics = persist_official_outputs(
            results,
            output_dir,
            label=variant["name"],
            metadata=build_run_metadata(
                dataset=args.dataset,
                sample_count=len(results),
                overrides={
                    "model_name_and_version": LLM_MODEL,
                    "embedding_model_and_version": EMB_MODEL,
                    "retrieval_configuration": {
                        "mode": "hyper",
                        "budget": FIXED_BUDGET,
                        "variant": variant["label"],
                        "use_path_scoring": variant["use_path_scoring"],
                        "use_structured_prompt": variant["use_structured_prompt"],
                    },
                    "runs_per_config": 1,
                },
            ),
            extra_metrics={
                **compute_auxiliary_metrics(results),
                "wall_time": wall_time,
            },
        )
        all_metrics[variant["name"]] = metrics

    # ── Print comparison ──────────────────────────────────────────
    print(f"\n\n{'='*90}")
    print(f"Module Attribution Ablation — Fixed Budget ({args.dataset})")
    print(f"API Provider: {API_PROVIDER}")
    print(f"LLM Model:    {LLM_MODEL}")
    print(f"Embedding:    {EMB_MODEL} (dim={EMB_DIM})")
    print(f"Budget:       E≤{FIXED_BUDGET['max_entities']}, R≤{FIXED_BUDGET['max_relationships']}, S≤{FIXED_BUDGET['max_source_texts']}")
    print(f"{'='*90}")
    header = f"{'Variant':<38} {'EM':>6} {'F1':>6} {'Tokens':>7} {'Compr':>6} {'RawEv':>6} {'EvCov':>6} {'Lat':>6}"
    print(header)
    print("-" * 92)
    for v in VARIANTS:
        m = all_metrics[v["name"]]
        print(f"{v['label']:<38} "
              f"{m.get('em',0)*100:>5.1f}% "
              f"{m.get('f1',0)*100:>5.1f}% "
              f"{m.get('avg_prompt_tokens',0):>7.0f} "
              f"{m.get('avg_compression_ratio',0):>5.2f} "
              f"{m.get('raw_evidence_coverage',0)*100:>5.1f}% "
              f"{m.get('evidence_coverage',0)*100:>5.1f}% "
              f"{m.get('avg_total_latency',0):>5.1f}s")

    # Contribution decomposition
    m1 = all_metrics["V1_rank_plain"]
    m2 = all_metrics["V2_rank_structured"]
    m3 = all_metrics["V3_scored_plain"]
    m4 = all_metrics["V4_scored_structured"]

    print(f"\n{'─'*90}")
    print("Contribution Decomposition (vs V1 Baseline):")
    for label, m in [("Prompt Format (V2-V1)", m2), ("Path Scoring (V3-V1)", m3), ("Full Model (V4-V1)", m4)]:
        d_em = (m.get("em", 0) - m1.get("em", 0)) * 100
        d_f1 = (m.get("f1", 0) - m1.get("f1", 0)) * 100
        d_tok = m.get("avg_prompt_tokens", 0) - m1.get("avg_prompt_tokens", 0)
        d_cov = (m.get("evidence_coverage", 0) - m1.get("evidence_coverage", 0)) * 100
        print(f"  {label:<28} EM {d_em:+5.1f}%  F1 {d_f1:+5.1f}%  Tokens {d_tok:+6.0f}  EvCov {d_cov:+5.1f}%")

    # Synergy check
    indep_em = ((m2.get("em",0) - m1.get("em",0)) +
                (m3.get("em",0) - m1.get("em",0))) * 100
    actual_em = (m4.get("em",0) - m1.get("em",0)) * 100
    print(f"\n  Synergy check (EM):  independent sum = {indep_em:+.1f}%,  actual = {actual_em:+.1f}%")
    if actual_em > indep_em:
        print(f"  → Super-additive synergy: modules amplify each other")
    elif abs(actual_em - indep_em) < 1.0:
        print(f"  → Approximately additive: modules contribute independently")
    else:
        print(f"  → Sub-additive: some overlap in contribution")
    print(f"{'='*90}")

    with open(output_dir / "module_ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nAll results saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Module Attribution Ablation (Fixed Budget 2×2)")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], default="2wiki")
    parser.add_argument("--queries", default=None)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    args = parser.parse_args()

    hotpot_cfg = get_dataset_config("hotpotqa")
    twiki_cfg = get_dataset_config("2wiki")
    presets = {
        "hotpotqa": {
            "queries": hotpot_cfg.get("queries", "benchmark/hotpotqa_distractor/queries.jsonl"),
            "graph_dir": hotpot_cfg.get("graph_dir", "data/hotpotqa_distractor_hypergraph"),
            "output_dir": "benchmark/results_ablation_hotpotqa",
        },
        "2wiki": {
            "queries": twiki_cfg.get("queries", "benchmark/2wiki/queries.jsonl"),
            "graph_dir": twiki_cfg.get("graph_dir", "data/2wiki_hypergraph"),
            "output_dir": "benchmark/results_ablation_2wiki",
        },
    }
    preset = presets[args.dataset]
    if args.queries is None: args.queries = preset["queries"]
    if args.graph_dir is None: args.graph_dir = preset["graph_dir"]
    if args.output_dir is None: args.output_dir = preset["output_dir"]

    asyncio.run(run_ablation(args))


if __name__ == "__main__":
    main()
