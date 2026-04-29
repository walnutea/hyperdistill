"""
Run Hyper-RAG Benchmark Experiment on HotpotQA

Pipeline per query:
  Query → Keyword extraction → Hyper-RAG retrieval → Evidence distillation
  → Prompt generation → LLM answer → Metrics collection

Evaluation:
  - Exact Match (EM)
  - Evidence Title Recall
  - Entropy / Token / Latency statistics

Usage:
  python experiments/run_hotpotqa_experiment.py [--max_queries 0] [--graph_dir data/hotpotqa_hypergraph]
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import time
import logging
import asyncio
import argparse
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache
from hyperrag.distill import distill_evidence, DistillConfig
from hyperrag.prompt_formatter import format_structured_prompt
from hyperrag.operate import _build_entity_query_context, _build_relation_query_context
from hyperrag.prompt import PROMPTS
from hyperrag.query_decomposer import retrieve_with_decomposition
from experiments.evaluation import (
    build_run_metadata,
    extract_final_answer,
    get_dataset_config,
    get_generation_config,
    persist_official_outputs,
)
from experiments.retrieval_helpers import lexical_chunk_fallback

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM, CONCURRENCY


GENERATION_CONFIG = get_generation_config()


# ── LLM / Embedding wrappers ─────────────────────────────────────

async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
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


# ── Query loading ─────────────────────────────────────────────────

def load_queries(path: str) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


# ── Retrieval (frozen) ────────────────────────────────────────────

async def retrieve_evidence(
    rag: HyperRAG,
    query: str,
    param: QueryParam,
    use_hybrid: bool = False,
    hybrid_top_k: int = 5,
) -> Dict[str, Any]:
    """Retrieve raw evidence using Hyper-RAG (frozen retrieval).

    When use_hybrid=True, supplements graph-based retrieval with direct
    chunks_vdb semantic matching to catch text units missed by graph traversal.
    """
    kw_prompt = PROMPTS["keywords_extraction"].format(query=query)
    result = await rag.llm_model_func(kw_prompt)

    try:
        result = result.strip().strip("```json").strip("```").strip()
        data = json.loads(result)
        entity_keywords = data.get("low_level_keywords", [])
        relation_keywords = data.get("high_level_keywords", [])
    except json.JSONDecodeError:
        entity_keywords = []
        relation_keywords = []

    entity_context = None
    relation_context = None

    if entity_keywords:
        entity_context = await _build_entity_query_context(
            " ".join(entity_keywords),
            rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb,
            rag.text_chunks,
            param
        )

    if relation_keywords:
        relation_context = await _build_relation_query_context(
            " ".join(relation_keywords),
            rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb,
            rag.relationships_vdb,
            rag.text_chunks,
            param
        )

    ec = entity_context if entity_context else {"entities": [], "hyperedges": [], "text_units": []}
    rc = relation_context if relation_context else {"entities": [], "hyperedges": [], "text_units": []}

    evidence = {
        "entities": ec.get("entities", []) + rc.get("entities", []),
        "hyperedges": ec.get("hyperedges", []) + rc.get("hyperedges", []),
        "text_units": ec.get("text_units", []) + rc.get("text_units", []),
    }

    # ── Hybrid: supplement with direct chunks_vdb semantic search ──
    if use_hybrid:
        try:
            chunk_results = await rag.chunks_vdb.query(query, top_k=hybrid_top_k)
            if chunk_results:
                chunk_ids = [r["id"] for r in chunk_results]
                chunks = await rag.text_chunks.get_by_ids(chunk_ids)
                # Deduplicate against graph-retrieved text_units
                existing_prefixes = {
                    t.get("content", t.get("text", ""))[:200]
                    for t in evidence["text_units"]
                }
                hybrid_added = 0
                for chunk in chunks:
                    if chunk is None or "content" not in chunk:
                        continue
                    prefix = chunk["content"][:200]
                    if prefix not in existing_prefixes:
                        evidence["text_units"].append(chunk)
                        existing_prefixes.add(prefix)
                        hybrid_added += 1
                lexical_chunks = await lexical_chunk_fallback(rag.text_chunks, query, top_k=3)
                for chunk in lexical_chunks:
                    content = chunk.get("content", "")
                    if not content:
                        continue
                    prefix = content[:200]
                    if prefix in existing_prefixes:
                        continue
                    evidence["text_units"].append(chunk)
                    existing_prefixes.add(prefix)
                    hybrid_added += 1
                if hybrid_added > 0:
                    logger.info(f"Hybrid retrieval added {hybrid_added} text chunks")
        except Exception as e:
            logger.warning(f"Hybrid retrieval failed: {e}")

    return evidence


# ── Single query experiment ──────────────────────────────────────

async def run_single_query(
    rag: HyperRAG,
    query_record: dict,
    param: QueryParam,
    distill_config: DistillConfig,
    entropy_log_dir: str,
    use_decomposition: bool = True,
    use_hybrid: bool = True,
    hybrid_top_k: int = 5,
) -> dict:
    """Run a single query through the full EDAP pipeline."""
    query = query_record["question"]
    t_start = time.time()

    # 1. Retrieve (with optional query decomposition)
    t_ret = time.time()
    # Build a partial retrieve_func that includes hybrid settings
    async def _retrieve(rag_inst, q, p):
        return await retrieve_evidence(rag_inst, q, p, use_hybrid=use_hybrid, hybrid_top_k=hybrid_top_k)

    if use_decomposition:
        raw_evidence = await retrieve_with_decomposition(
            rag, query, param,
            llm_func=rag.llm_model_func,
            retrieve_func=_retrieve,
        )
        sub_queries = raw_evidence.pop("_sub_queries", [query])
        was_decomposed = raw_evidence.pop("_decomposed", False)
    else:
        raw_evidence = await _retrieve(rag, query, param)
        sub_queries = [query]
        was_decomposed = False
    retrieval_latency = time.time() - t_ret

    raw_ev_coverage = compute_evidence_coverage(
        raw_evidence.get("entities", []),
        raw_evidence.get("text_units", []),
        query_record["answer"]
    )

    # 2. Distill
    distilled = distill_evidence(
        raw_evidence, query, distill_config,
        entropy_log_dir=entropy_log_dir
    )

    # 3. Prompt
    ev_coverage = compute_evidence_coverage(
        [{"entity_name": e.get("entity_name", ""), "description": e.get("description", "")} for e in distilled.entities],
        [{"content": t.get("text", t.get("content", ""))} for t in distilled.text_units],
        query_record["answer"]
    )
    prompt = format_structured_prompt(
        entities=distilled.entities,
        hyperedges=distilled.hyperedges,
        text_units=distilled.text_units,
        query=query,
        entropy_paths=distilled.entropy_paths
    )
    prompt_tokens = len(prompt.split())

    # 4. Generate
    raw_answer = await rag.llm_model_func(
        prompt,
        max_tokens=GENERATION_CONFIG.get("max_tokens", 512),
    )
    answer = extract_final_answer(raw_answer)
    total_latency = time.time() - t_start

    # 5. Collect metrics
    retrieved_entity_names = [e.get("entity_name", "") for e in distilled.entities]
    retrieved_source_texts = [t.get("text", t.get("content", "")) for t in distilled.text_units]

    result = {
        "query_id": query_record["query_id"],
        "question": query,
        "ground_truth_answer": query_record["answer"],
        "supporting_titles": query_record.get("supporting_titles", []),
        "llm_answer": answer,

        "retrieved_entities": retrieved_entity_names,
        "retrieved_relations": len(distilled.hyperedges),
        "retrieved_sources": len(distilled.text_units),

        "raw_evidence_coverage": raw_ev_coverage,
        "evidence_coverage": ev_coverage,

        "entropy_paths_count": len(distilled.entropy_paths),
        "mean_path_entropy": distilled.metadata.get("mean_entropy", 0.0),
        "max_path_entropy": distilled.metadata.get("max_entropy", 0.0),

        "prompt_tokens": prompt_tokens,
        "retrieval_latency": retrieval_latency,
        "total_latency": total_latency,

        "sub_queries_count": len(sub_queries),
        "was_decomposed": was_decomposed,
    }

    return result


# ── Evaluation ────────────────────────────────────────────────────

def extract_answer(text: str) -> str:
    """
    Extract the core answer from verbose LLM output.
    
    Looks for patterns like:
      - "Answer: X" or "Answer:\n\nX"
      - "The answer is X"
      - "Therefore, X"
    Falls back to first sentence if no pattern found.
    """
    import re
    
    if not text:
        return ""
    
    text = text.strip()
    
    # Pattern 1: "Answer:" or "Answer:\n\n"
    match = re.search(r'(?i)^answer[:\s]*\n*(.+?)(?:\n\n|Reasoning|$)', text, re.DOTALL)
    if match:
        ans = match.group(1).strip()
        # Take first sentence
        first_sent = re.split(r'[.\n]', ans)
        if first_sent:
            return first_sent[0].strip()
        return ans
    
    # Pattern 2: "The answer is X" or "is X."
    match = re.search(r'(?i)the answer is[:\s]+(.+?)(?:\.|$)', text)
    if match:
        return match.group(1).strip()
    
    # Pattern 3: "Therefore, X" (conclusion sentence)
    match = re.search(r'(?i)therefore,?\s+(?:the answer is\s+)?(.+?)(?:\.|$)', text)
    if match:
        return match.group(1).strip()
    
    # Pattern 4: "insufficient evidence"
    if re.search(r'(?i)insufficient evidence', text):
        return "insufficient evidence"
    
    # Fallback: first sentence
    first = re.split(r'[.\n]', text)
    return first[0].strip() if first else text


def normalize_answer(s: str) -> str:
    """Lowercase, strip, remove articles/punct for EM comparison."""
    import re
    s = s.lower().strip()
    # Remove articles
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    # Remove punctuation
    s = re.sub(r'[^\w\s]', '', s)
    # Collapse whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def compute_evidence_coverage(distilled_entities, distilled_sources, ground_truth_answer):
    gt_norm = normalize_answer(ground_truth_answer)
    if not gt_norm:
        return 0.0
    for e in distilled_entities:
        name = normalize_answer(e.get("entity_name", ""))
        desc = normalize_answer(e.get("description", ""))
        if gt_norm in name or gt_norm in desc:
            return 1.0
    for t in distilled_sources:
        content = normalize_answer(t.get("content", "") or t.get("text", ""))
        if gt_norm in content:
            return 1.0
    return 0.0

def compute_exact_match(prediction: str, ground_truth: str, question: str = "") -> float:
    """Check if normalized prediction contains normalized ground truth (relaxed)."""
    if "insufficient evidence" in prediction.lower():
        return 0.0
    pred_norm = normalize_answer(prediction)
    if question:
        q_norm = normalize_answer(question)
        pred_norm = pred_norm.replace(q_norm, "")
    gt_norm = normalize_answer(ground_truth)
    return 1.0 if gt_norm in pred_norm else 0.0


def compute_f1_score(prediction: str, ground_truth: str) -> float:
    """
    Best-sentence token F1 (adapted for verbose LLM output).
    Splits prediction into sentences, computes F1 for each,
    and returns the max. This avoids penalizing verbose reasoning.
    """
    import re
    gt_tokens = normalize_answer(ground_truth).split()
    if not gt_tokens:
        return 1.0 if not normalize_answer(prediction).split() else 0.0
    
    # Split into sentences/lines
    sentences = re.split(r'[.\n]', prediction)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        return 0.0
    
    # Also try full text as a candidate
    sentences.append(prediction)
    
    best_f1 = 0.0
    for sent in sentences:
        pred_tokens = normalize_answer(sent).split()
        if not pred_tokens:
            continue
        common = set(pred_tokens) & set(gt_tokens)
        num_common = sum(min(pred_tokens.count(w), gt_tokens.count(w)) for w in common)
        if num_common == 0:
            continue
        precision = num_common / len(pred_tokens)
        recall = num_common / len(gt_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    
    return best_f1


def compute_evidence_recall(
    retrieved_sources: list[str],
    supporting_titles: list[str]
) -> float:
    """Check if any retrieved source text mentions a supporting title."""
    if not supporting_titles:
        return 0.0

    hits = 0
    all_sources_text = " ".join(retrieved_sources).lower()

    for title in supporting_titles:
        if title.lower() in all_sources_text:
            hits += 1

    return hits / len(supporting_titles)


def compute_auxiliary_metrics(results: list[dict]) -> dict:
    """Compute non-official aggregate metrics over successful queries."""
    valid_results = [r for r in results if "error" not in r]
    n = len(valid_results)
    if n == 0:
        return {
            "queries_count": len(results),
            "n_valid": 0,
            "n_failed": len(results),
        }

    metrics = {
        "queries_count": len(results),
        "n_valid": n,
        "n_failed": len(results) - n,
        "raw_evidence_coverage": sum(r.get("raw_evidence_coverage", 0.0) for r in valid_results) / n,
        "evidence_coverage": sum(r.get("evidence_coverage", 0.0) for r in valid_results) / n,
        "avg_prompt_tokens": sum(r["prompt_tokens"] for r in valid_results) / n,
        "avg_path_entropy": sum(r["mean_path_entropy"] for r in valid_results) / n,
        "avg_retrieval_latency": sum(r["retrieval_latency"] for r in valid_results) / n,
        "avg_total_latency": sum(r["total_latency"] for r in valid_results) / n,
        "avg_entities_retrieved": sum(len(r["retrieved_entities"]) for r in valid_results) / n,
        "avg_relations_retrieved": sum(r["retrieved_relations"] for r in valid_results) / n,
        "avg_sources_retrieved": sum(r["retrieved_sources"] for r in valid_results) / n,
    }

    return metrics


# ── Main ──────────────────────────────────────────────────────────

async def run_experiment(args):
    # Load queries
    queries = load_queries(args.queries)
    print(f"Loaded {len(queries)} queries")

    if args.max_queries > 0:
        queries = queries[:args.max_queries]
        print(f"  Limited to {args.max_queries} queries")

    # Init HyperRAG
    graph_dir = Path(args.graph_dir)
    if not graph_dir.exists():
        print(f"ERROR: Graph directory '{graph_dir}' not found.")
        print(f"  Run first: python experiments/build_hotpotqa_graph.py")
        return
    print(f"Loading hypergraph from {graph_dir}...")

    rag = HyperRAG(
        working_dir=graph_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    # Config
    param = QueryParam(mode="hyper", top_k=10)
    distill_config = DistillConfig(
        use_path_entropy=True,
        min_entity_rank=3.0,
        min_hyperedge_rank=2.0,
        top_k_hyperedges=5,
        max_entities=10,
        max_relationships=20,
        max_source_texts=8,
    )

    entropy_log_dir = str(Path(args.output_dir) / "entropy_logs")
    results_dir = Path(args.output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Run queries
    all_results = [None] * len(queries)
    print(f"\nRunning {len(queries)} queries...")
    print(f"Concurrency: {args.concurrency}")
    print("=" * 60)

    semaphore = asyncio.Semaphore(args.concurrency)

    async def _run_wrapped(idx, q):
        async with semaphore:
            prefix = f"  [{idx}/{len(queries)}]"
            q_short = q["question"][:60]
            if args.concurrency == 1:
                print(f"{prefix} {q_short}...", end=" ", flush=True)

            try:
                result = await run_single_query(
                    rag, q, param, distill_config, entropy_log_dir,
                    use_decomposition=args.decompose,
                    use_hybrid=args.hybrid,
                    hybrid_top_k=args.hybrid_top_k,
                )
                if args.concurrency == 1:
                    print(f"OK ({result['total_latency']:.1f}s, {result['prompt_tokens']} tokens)")
                else:
                    print(f"{prefix} OK ({result['total_latency']:.1f}s, {result['prompt_tokens']} tokens) | {q_short}")
                return result
            except Exception as e:
                if args.concurrency == 1:
                    print(f"ERROR: {e}")
                else:
                    print(f"{prefix} ERROR: {e} | {q_short}")
                return {
                    "query_id": q["query_id"],
                    "question": q["question"],
                    "ground_truth_answer": q["answer"],
                    "llm_answer": f"ERROR: {e}",
                    "error": str(e),
                    "retrieved_entities": [],
                    "retrieved_relations": 0,
                    "retrieved_sources": 0,
                    "entropy_paths_count": 0,
                    "mean_path_entropy": 0.0,
                    "max_path_entropy": 0.0,
                    "prompt_tokens": 0,
                    "retrieval_latency": 0.0,
                    "total_latency": 0.0,
                }

    tasks = [_run_wrapped(i, q) for i, q in enumerate(queries, 1)]
    all_results = await asyncio.gather(*tasks)

    # Save results and official evaluation outputs
    results_file = results_dir / "hotpotqa_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {results_file}")

    metadata = build_run_metadata(
        dataset="hotpotqa",
        sample_count=len(all_results),
        overrides={
            "model_name_and_version": LLM_MODEL,
            "embedding_model_and_version": EMB_MODEL,
            "retrieval_configuration": {
                "mode": "hyper",
                "decompose": args.decompose,
                "hybrid": args.hybrid,
                "hybrid_top_k": args.hybrid_top_k,
            },
            "runs_per_config": 1,
        },
    )
    auxiliary_metrics = compute_auxiliary_metrics(all_results)
    metrics = persist_official_outputs(
        all_results,
        results_dir,
        metadata=metadata,
        extra_metrics=auxiliary_metrics,
        results_filename="hotpotqa_results.json",
    )

    # Print summary
    print(f"\n{'='*50}")
    print(f"HotpotQA Hyper-RAG Experiment")
    print(f"{'='*50}")
    print(f"  queries:            {metrics.get('queries_count', 0)}")
    print(f"  Exact Match:        {metrics.get('em', 0)*100:.1f}%")
    print(f"  F1 Score:           {metrics.get('f1', 0)*100:.1f}%")
    print(f"  Avg Prompt Tokens:  {metrics.get('avg_prompt_tokens', 0):.0f}")
    print(f"  Avg Path Entropy:   {metrics.get('avg_path_entropy', 0):.3f}")
    print(f"  Avg Retrieval Time: {metrics.get('avg_retrieval_latency', 0):.2f}s")
    print(f"  Avg Total Latency:  {metrics.get('avg_total_latency', 0):.2f}s")
    print(f"  Avg Entities:       {metrics.get('avg_entities_retrieved', 0):.1f}")
    print(f"  Avg Relations:      {metrics.get('avg_relations_retrieved', 0):.1f}")
    print(f"  Avg Sources:        {metrics.get('avg_sources_retrieved', 0):.1f}")
    print(f"{'='*50}")

    # Save metrics
    metrics_file = results_dir / "experiment_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Metrics saved to {metrics_file}")


def main():
    hotpot_cfg = get_dataset_config("hotpotqa")
    parser = argparse.ArgumentParser(description="Run Hyper-RAG experiment on HotpotQA")
    parser.add_argument("--queries", default=hotpot_cfg.get("queries", "benchmark/hotpotqa_distractor/queries.jsonl"), help="Path to queries.jsonl")
    parser.add_argument("--graph_dir", default=hotpot_cfg.get("graph_dir", "data/hotpotqa_distractor_hypergraph"), help="Hypergraph directory")
    parser.add_argument("--output_dir", default="benchmark/results", help="Output directory")
    parser.add_argument("--max_queries", type=int, default=0, help="Max queries to run (0=all)")
    parser.add_argument("--decompose", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable query decomposition for multi-hop retrieval (default: on)")
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable hybrid retrieval with chunks_vdb (default: on)")
    parser.add_argument("--hybrid_top_k", type=int, default=5,
                        help="Number of chunks to retrieve via hybrid path (default: 5)")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY,
                        help="Number of concurrent queries (default: provider config)")
    args = parser.parse_args()

    asyncio.run(run_experiment(args))


if __name__ == "__main__":
    main()
