"""
Full Pipeline Grid Search — Budget × Hybrid × Decomposition × Dataset

This experiment sweeps across the full parameter space
to produce the broad full-pipeline comparison table for the paper.

Grid dimensions:
  1. Dataset:          [hotpotqa, 2wiki]
  2. Hybrid Retrieval: [OFF, ON (top_k=5), ON (top_k=10)]
  3. Budget Level:     [Tight (E=10), Medium (E=20), Relaxed (E=30)]
  4. Decomposition:    [ON, OFF]

Total configurations: 2 × 3 × 3 × 2 = 36 cells
Each cell runs 100 queries → 3,600 LLM calls total.
Estimated runtime: 2–4 hours (local 4B model) or 4–8 hours (cloud API).

Usage:
    # Full sweep (will take hours)
    python experiments/run_full_pipeline_sweep.py --max_queries 100

    # Quick test (10 min)
    python experiments/run_full_pipeline_sweep.py --max_queries 10

    # Single dataset
    python experiments/run_full_pipeline_sweep.py --datasets hotpotqa --max_queries 50
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import time
import asyncio
import argparse
import csv
import re
from datetime import datetime

import numpy as np

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache
from hyperrag.distill import distill_evidence, DistillConfig
from hyperrag.prompt_formatter import format_baseline_prompt, format_structured_prompt
from hyperrag.prompt import PROMPTS
from hyperrag.operate import _build_entity_query_context, _build_relation_query_context
from hyperrag.query_decomposer import retrieve_with_decomposition
from experiments.evaluation import (
    build_run_metadata,
    extract_final_answer,
    get_generation_config,
    persist_official_outputs,
)
from experiments.retrieval_helpers import lexical_chunk_fallback

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM, API_PROVIDER, CONCURRENCY


GENERATION_CONFIG = get_generation_config()


# ── LLM / Embedding Functions ────────────────────────────────────

# Global flag for reasoning suppression
class GlobalFlags:
    no_reasoning = False

FLAGS = GlobalFlags()

DIRECT_SYSTEM_PROMPT = """You are a direct and concise assistant. 
DO NOT use <think> tags. 
DO NOT provide any internal reasoning or thinking process. 
Provide your response immediately and directly."""

async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    # Use direct system prompt if reasoning is disabled
    final_system = system_prompt
    if FLAGS.no_reasoning:
        if final_system:
            final_system = f"{final_system}\n\nIMPORTANT: {DIRECT_SYSTEM_PROMPT}"
        else:
            final_system = DIRECT_SYSTEM_PROMPT

    return await openai_complete_if_cache(
        LLM_MODEL, prompt,
        system_prompt=final_system, history_messages=history_messages,
        api_key=LLM_API_KEY, base_url=LLM_BASE_URL,
        temperature=GENERATION_CONFIG.get("temperature", 0.0),
        **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL,
    )


# ── Grid Definitions ─────────────────────────────────────────────

BUDGET_PROFILES = {
    "tight": {
        "max_entities": 10,
        "max_relationships": 20,
        "max_source_texts": 8,
        "top_k_hyperedges": 5,
    },
    "medium": {
        "max_entities": 20,
        "max_relationships": 30,
        "max_source_texts": 12,
        "top_k_hyperedges": 8,
    },
    "relaxed": {
        "max_entities": 30,
        "max_relationships": 40,
        "max_source_texts": 15,
        "top_k_hyperedges": 10,
    },
}

HYBRID_PROFILES = {
    "off": {"use_hybrid": False, "hybrid_top_k": 0},
    "top5": {"use_hybrid": True, "hybrid_top_k": 5},
    "top10": {"use_hybrid": True, "hybrid_top_k": 10},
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


# ── Evaluation Utilities ─────────────────────────────────────────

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
    gt_norm = normalize_answer(ground_truth)
    return 1.0 if gt_norm in pred_norm else 0.0


def compute_f1_score(prediction: str, ground_truth: str, question: str = "") -> float:
    import re
    gt_tokens = normalize_answer(ground_truth).split()
    if not gt_tokens:
        return 1.0 if not normalize_answer(prediction).split() else 0.0

    # Step 1: Strip citation markers BEFORE splitting (works on raw text)
    clean_pred = re.sub(r'[\(\[]\s*[ES]\d+(?:\s*,\s*[ES]\d+)*\s*[\)\]]', '', prediction)

    # Step 2: Remove question text (raw string level, case-insensitive)
    if question:
        clean_pred = re.sub(re.escape(question), '', clean_pred, flags=re.IGNORECASE)

    # Step 3: Split on punctuation WHILE IT STILL EXISTS (before normalize strips it)
    fragments = re.split(r'[.\n,;:()（）"\']', clean_pred)
    fragments = [s.strip() for s in fragments if s.strip()]
    if not fragments:
        return 0.0

    # Also try the full cleaned text as a candidate
    fragments.append(clean_pred)

    # Step 4: Compute best-fragment F1 (normalize each fragment individually)
    best_f1 = 0.0
    for frag in fragments:
        pred_tokens = normalize_answer(frag).split()
        if not pred_tokens:
            continue
        common = set(pred_tokens) & set(gt_tokens)
        nc = sum(min(pred_tokens.count(w), gt_tokens.count(w)) for w in common)
        if nc == 0:
            continue
        p, r = nc / len(pred_tokens), nc / len(gt_tokens)
        best_f1 = max(best_f1, 2 * p * r / (p + r))
    return best_f1


def compute_evidence_coverage(entities, sources, gt_answer):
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


# ── Retrieval ─────────────────────────────────────────────────────

async def retrieve_evidence(rag, query, param, use_hybrid=False, hybrid_top_k=5):
    kw_prompt = PROMPTS["keywords_extraction"].format(query=query)
    result = await rag.llm_model_func(kw_prompt)

    try:
        # Extract json object robustly (skips <think> blocks and markdown)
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

    evidence = {
        "entities": ec.get("entities", []) + rc.get("entities", []),
        "hyperedges": ec.get("hyperedges", []) + rc.get("hyperedges", []),
        "text_units": ec.get("text_units", []) + rc.get("text_units", []),
    }

    # Hybrid augmentation
    if use_hybrid and hybrid_top_k > 0:
        try:
            chunk_results = await rag.chunks_vdb.query(query, top_k=hybrid_top_k)
            if chunk_results:
                chunk_ids = [r["id"] for r in chunk_results]
                chunks = await rag.text_chunks.get_by_ids(chunk_ids)
                existing_prefixes = {
                    t.get("content", t.get("text", ""))[:200]
                    for t in evidence["text_units"]
                }
                for chunk in chunks:
                    if chunk is None or "content" not in chunk:
                        continue
                    prefix = chunk["content"][:200]
                    if prefix not in existing_prefixes:
                        evidence["text_units"].append(chunk)
                        existing_prefixes.add(prefix)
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
        except Exception:
            pass

    return evidence


def load_queries(path: str) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                queries.append({
                    "query_id": rec.get("_id", rec.get("id", "")),
                    "question": rec["question"],
                    "answer": rec["answer"],
                    "supporting_titles": rec.get("supporting_titles", []),
                })
    return queries


# ── Single Query Runner ──────────────────────────────────────────

async def run_single_query(rag, query_record, param, distill_config,
                            use_decompose, use_hybrid, hybrid_top_k,
                            embed_func=None, use_adaptive_budget=False,
                            use_structured_prompt=True):
    query = query_record["question"]
    ground_truth = query_record["answer"]
    t_start = time.time()

    # 1. Retrieve
    n_sub_queries = 1
    async def _retrieve(rag_inst, q, p):
        return await retrieve_evidence(rag_inst, q, p,
                                        use_hybrid=use_hybrid,
                                        hybrid_top_k=hybrid_top_k)

    if use_decompose:
        raw_evidence = await retrieve_with_decomposition(
            rag, query, param,
            llm_func=rag.llm_model_func, retrieve_func=_retrieve,
        )
        n_sub_queries = len(raw_evidence.pop("_sub_queries", [])) or 1
        raw_evidence.pop("_decomposed", None)
    else:
        raw_evidence = await _retrieve(rag, query, param)

    raw_ev_cov = compute_evidence_coverage(
        raw_evidence.get("entities", []),
        raw_evidence.get("text_units", []),
        ground_truth,
    )

    raw_token_est = (
        sum(len(str(e)) for e in raw_evidence.get("entities", []))
        + sum(len(str(h)) for h in raw_evidence.get("hyperedges", []))
        + sum(len(t.get("content", "")) for t in raw_evidence.get("text_units", []))
    )

    # 1.5. Compute semantic scores (embedding cosine similarity)
    semantic_scores = None
    if embed_func and raw_evidence.get("entities"):
        try:
            entities_for_embed = raw_evidence["entities"]
            # Build text representations for each entity
            entity_texts = []
            entity_names = []
            for e in entities_for_embed:
                name = e.get("entity_name", "")
                desc = e.get("description", "")
                entity_texts.append(f"{name}: {desc}" if desc else name)
                entity_names.append(name)

            if entity_texts:
                # Batch embed: [query, entity1, entity2, ...]
                all_texts = [query] + entity_texts
                embeddings = await embed_func(all_texts)
                query_emb = embeddings[0]
                entity_embs = embeddings[1:]

                # Cosine similarity
                semantic_scores = {}
                q_norm = np.linalg.norm(query_emb)
                if q_norm > 0:
                    for name, e_emb in zip(entity_names, entity_embs):
                        e_norm = np.linalg.norm(e_emb)
                        if e_norm > 0:
                            sim = float(np.dot(query_emb, e_emb) / (q_norm * e_norm))
                            semantic_scores[name] = max(0.0, sim)  # clamp negatives
        except Exception:
            semantic_scores = None  # fallback to keyword overlap

    # 2. Distill (with adaptive budget scaling if enabled)
    active_config = distill_config
    if use_adaptive_budget and n_sub_queries > 1:
        # Scale UP the grid-specified budget by complexity, don't override it
        scale = 1.0 + (n_sub_queries - 1) * 0.5  # 2-hop=1.5x, 3-hop=2.0x
        active_config = DistillConfig(
            use_path_entropy=distill_config.use_path_entropy,
            min_entity_rank=distill_config.min_entity_rank,
            min_hyperedge_rank=distill_config.min_hyperedge_rank,
            top_k_hyperedges=int(distill_config.top_k_hyperedges * scale),
            max_entities=int(distill_config.max_entities * scale),
            max_relationships=int(distill_config.max_relationships * scale),
            max_source_texts=int(distill_config.max_source_texts * scale),
        )

    distilled = distill_evidence(
        raw_evidence, query, active_config,
        semantic_scores=semantic_scores,
    )

    ev_cov = compute_evidence_coverage(
        [{"entity_name": e.get("entity_name", ""), "description": e.get("description", "")}
         for e in distilled.entities],
        [{"content": t.get("text", t.get("content", ""))} for t in distilled.text_units],
        ground_truth,
    )

    # 3. Prompt
    if use_structured_prompt:
        prompt = format_structured_prompt(
            entities=distilled.entities,
            hyperedges=distilled.hyperedges,
            text_units=distilled.text_units,
            query=query,
            entropy_paths=distilled.entropy_paths,
        )
    else:
        context_parts = []
        for e in distilled.entities:
            name = e.get("entity_name", "")
            desc = e.get("description", "")
            if name or desc:
                context_parts.append(f"{name}: {desc}" if desc else name)
        for h in distilled.hyperedges:
            src = h.get("src_id", "")
            tgt = h.get("tgt_id", "")
            desc = h.get("description", "")
            relation = f"{src} -> {tgt}".strip()
            if relation or desc:
                context_parts.append(f"{relation}: {desc}" if desc else relation)
        for t in distilled.text_units:
            content = t.get("text", t.get("content", ""))
            if content:
                context_parts.append(content)
        prompt = format_baseline_prompt(
            context_data="\n".join(context_parts),
            query=query,
        )
    prompt_tokens = len(prompt.split())

    compression_ratio = prompt_tokens / max(raw_token_est, 1)

    # 4. Generate
    # Increase max_tokens for reasoning models and strip <think> tags
    raw_answer = await rag.llm_model_func(
        prompt,
        max_tokens=GENERATION_CONFIG.get("max_tokens", 512),
    )
    answer = extract_final_answer(raw_answer)
    if "<think>" in answer and "</think>" in answer:
        answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()
    elif "</think>" in answer:
        answer = answer.split("</think>")[-1].strip()

    total_latency = time.time() - t_start

    return {
        "query_id": query_record["query_id"],
        "question": query,
        "ground_truth_answer": ground_truth,
        "llm_answer": answer,
        "prompt_tokens": prompt_tokens,
        "total_latency": total_latency,
        "compression_ratio": compression_ratio,
        "raw_evidence_coverage": raw_ev_cov,
        "evidence_coverage": ev_cov,
        "entity_count": len(distilled.entities),
        "source_count": len(distilled.text_units),
        "n_sub_queries": n_sub_queries,
        "has_semantic_scores": semantic_scores is not None,
    }


# ── Main Sweep ────────────────────────────────────────────────────

async def main(args):
    FLAGS.no_reasoning = args.no_reasoning
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"sweep_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets_to_run = [ds.strip() for ds in args.datasets.split(",") if ds.strip()]
    budgets_to_run = [b.strip() for b in args.budgets.split(",") if b.strip()]
    hybrids_to_run = [h.strip() for h in args.hybrids.split(",") if h.strip()]
    decompose_options = [True, False] if args.decompose == "both" else [args.decompose == "on"]

    # Build grid
    grid = []
    for ds in datasets_to_run:
        for budget_name, budget_cfg in BUDGET_PROFILES.items():
            if budget_name not in budgets_to_run:
                continue
            for hybrid_name, hybrid_cfg in HYBRID_PROFILES.items():
                if hybrid_name not in hybrids_to_run:
                    continue
                for decompose in decompose_options:
                    grid.append({
                        "dataset": ds,
                        "budget_name": budget_name,
                        "budget_cfg": budget_cfg,
                        "hybrid_name": hybrid_name,
                        "hybrid_cfg": hybrid_cfg,
                        "decompose": decompose,
                    })

    total_cells = len(grid)
    total_queries = total_cells * args.max_queries

    print(f"\n{'='*80}")
    print(f"  FULL PIPELINE GRID SEARCH")
    print(f"  API Provider:   {API_PROVIDER}")
    print(f"  LLM Model:      {LLM_MODEL}")
    print(f"  Embedding:      {EMB_MODEL} (dim={EMB_DIM})")
    print(f"  Datasets:       {datasets_to_run}")
    print(f"  Grid cells:     {total_cells}")
    print(f"  Queries/cell:   {args.max_queries}")
    print(f"  Total LLM calls: ~{total_queries} (retrieval) + ~{total_queries} (generation)")
    print(f"  Output:         {output_dir}")
    print(f"{'='*80}\n")

    # CSV output for easy analysis
    csv_path = output_dir / "sweep_results.csv"
    csv_fields = [
        "dataset", "budget", "hybrid", "decompose", "variant",
        "max_entities", "hybrid_top_k",
        "EM", "F1", "RawEv", "EvCov",
        "Tokens", "Compression", "Latency",
        "Entities", "Sources", "Queries",
    ]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    # Cache RAG instances per dataset
    rag_cache = {}

    for cell_idx, cell in enumerate(grid, 1):
        ds = cell["dataset"]
        preset = DATASET_PRESETS[ds]

        variant_label = "FullPipe-Plain" if args.entropy_off else "FullPipe-HyperDistill"
        cell_label = (
            f"{ds} | budget={cell['budget_name']} | "
            f"hybrid={cell['hybrid_name']} | "
            f"decompose={'ON' if cell['decompose'] else 'OFF'} | "
            f"variant={variant_label}"
        )

        print(f"\n{'─'*80}")
        print(f"  [{cell_idx}/{total_cells}] {cell_label}")
        print(f"{'─'*80}")

        # Load RAG (cached per dataset)
        if ds not in rag_cache:
            graph_dir = Path(preset["graph_dir"])
            if not graph_dir.exists():
                print(f"  ⚠️  Graph dir not found: {graph_dir}, skipping dataset {ds}")
                continue
            rag_cache[ds] = HyperRAG(
                working_dir=graph_dir,
                llm_model_func=llm_model_func,
                embedding_func=EmbeddingFunc(
                    embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func,
                ),
            )

        rag = rag_cache[ds]
        queries = load_queries(preset["queries"])
        if args.max_queries > 0:
            queries = queries[:args.max_queries]

        param = QueryParam(mode="hyper", top_k=10)
        distill_config = DistillConfig(
            use_path_entropy=not args.entropy_off,
            min_entity_rank=3.0,
            min_hyperedge_rank=2.0,
            top_k_hyperedges=0 if args.entropy_off else cell["budget_cfg"]["top_k_hyperedges"],
            max_entities=cell["budget_cfg"]["max_entities"],
            max_relationships=cell["budget_cfg"]["max_relationships"],
            max_source_texts=cell["budget_cfg"]["max_source_texts"],
        )

        results = []
        t_wall = time.time()

        # Run with concurrency control
        semaphore = asyncio.Semaphore(args.concurrency)

        async def _run_wrapped(idx, query):
            async with semaphore:
                q_short = query["question"][:50]
                # If concurrency > 1, don't use 'end=" "' to avoid messy logs
                prefix = f"    [{idx}/{len(queries)}]"
                if args.concurrency == 1:
                    print(f"{prefix} {q_short}...", end=" ", flush=True)
                
                try:
                    r = await run_single_query(
                        rag, query, param, distill_config,
                        use_decompose=cell["decompose"],
                        use_hybrid=cell["hybrid_cfg"]["use_hybrid"],
                        hybrid_top_k=cell["hybrid_cfg"]["hybrid_top_k"],
                        embed_func=embedding_func if args.semantic else None,
                        use_adaptive_budget=args.adaptive_budget,
                        use_structured_prompt=not args.entropy_off,
                    )
                    if args.concurrency == 1:
                        print(f"OK ({r['total_latency']:.1f}s)")
                    else:
                        print(f"{prefix} OK ({r['total_latency']:.1f}s) | {q_short}...")
                    return r
                except Exception as e:
                    if args.concurrency == 1:
                        print(f"ERR: {e}")
                    else:
                        print(f"{prefix} ERR: {e} | {q_short}")
                    return {
                        "error": str(e),
                        "query_id": query["query_id"],
                        "question": query["question"],
                        "ground_truth_answer": query["answer"],
                    }

        # Execute all queries in the cell
        tasks = [_run_wrapped(i, q) for i, q in enumerate(queries, 1)]
        results = await asyncio.gather(*tasks)

        wall_time = time.time() - t_wall

        valid = [r for r in results if "error" not in r]
        n = len(valid)
        cell_slug = (
            f"{ds}_{cell['budget_name']}_{cell['hybrid_name']}_"
            f"decomp{'ON' if cell['decompose'] else 'OFF'}_"
            f"{'plain' if args.entropy_off else 'entrorag'}"
        )
        metrics = persist_official_outputs(
            results,
            output_dir,
            label=cell_slug,
            metadata=build_run_metadata(
                dataset=ds,
                sample_count=len(results),
                overrides={
                    "model_name_and_version": LLM_MODEL,
                    "embedding_model_and_version": EMB_MODEL,
                    "retrieval_configuration": {
                        "mode": "hyper",
                        "budget": cell["budget_name"],
                        "budget_config": cell["budget_cfg"],
                        "hybrid": cell["hybrid_name"],
                        "hybrid_config": cell["hybrid_cfg"],
                        "decompose": cell["decompose"],
                        "entrorag_enabled": not args.entropy_off,
                        "use_path_entropy": not args.entropy_off,
                        "use_structured_prompt": not args.entropy_off,
                        "top_k_hyperedges": distill_config.top_k_hyperedges,
                        "semantic": args.semantic,
                        "adaptive_budget": args.adaptive_budget,
                    },
                    "runs_per_config": 1,
                },
            ),
            extra_metrics={
                "queries_count": len(results),
                "n_valid": n,
                "n_failed": len(results) - n,
                "RawEv": (sum(r["raw_evidence_coverage"] for r in valid) / n) if n else 0.0,
                "EvCov": (sum(r["evidence_coverage"] for r in valid) / n) if n else 0.0,
                "Tokens": (sum(r["prompt_tokens"] for r in valid) / n) if n else 0.0,
                "Compression": (sum(r["compression_ratio"] for r in valid) / n) if n else 0.0,
                "Latency": (sum(r["total_latency"] for r in valid) / n) if n else 0.0,
                "Entities": (sum(r["entity_count"] for r in valid) / n) if n else 0.0,
                "Sources": (sum(r["source_count"] for r in valid) / n) if n else 0.0,
                "wall_time": wall_time,
            },
        )

        # Print inline
        print(f"\n  EM={metrics['em']*100:.1f}%  F1={metrics['f1']*100:.1f}%  "
              f"RawEv={metrics['RawEv']*100:.1f}%  EvCov={metrics['EvCov']*100:.1f}%  "
              f"Tokens={metrics['Tokens']:.0f}  Lat={metrics['Latency']:.1f}s  "
              f"Wall={wall_time:.0f}s")

        # Write CSV row
        csv_writer.writerow({
            "dataset": ds,
            "budget": cell["budget_name"],
            "hybrid": cell["hybrid_name"],
            "decompose": "ON" if cell["decompose"] else "OFF",
            "variant": "plain" if args.entropy_off else "entrorag",
            "max_entities": cell["budget_cfg"]["max_entities"],
            "hybrid_top_k": cell["hybrid_cfg"]["hybrid_top_k"],
            "EM": f"{metrics['em']*100:.1f}",
            "F1": f"{metrics['f1']*100:.1f}",
            "RawEv": f"{metrics['RawEv']*100:.1f}",
            "EvCov": f"{metrics['EvCov']*100:.1f}",
            "Tokens": f"{metrics['Tokens']:.0f}",
            "Compression": f"{metrics['Compression']:.3f}",
            "Latency": f"{metrics['Latency']:.1f}",
            "Entities": f"{metrics['Entities']:.1f}",
            "Sources": f"{metrics['Sources']:.1f}",
            "Queries": len(results),
        })
        csv_file.flush()

        # Save per-cell JSON
        cell_file = output_dir / f"results_{cell_slug}.json"
        with open(cell_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    csv_file.close()

    # ── Final Summary Table ──────────────────────────────────────
    print(f"\n\n{'='*100}")
    print(f"  FULL PIPELINE SWEEP — FINAL RESULTS")
    print(f"  Model: {LLM_MODEL} | Embedding: {EMB_MODEL}")
    print(f"{'='*100}")

    # Re-read CSV for a pretty table
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if rows:
        header = (
            f"{'Dataset':<10} {'Budget':<8} {'Hybrid':<8} {'Decomp':<8} "
            f"{'Variant':<10} "
            f"{'EM':>6} {'F1':>6} {'RawEv':>7} {'EvCov':>7} "
            f"{'Tokens':>7} {'Lat':>6}"
        )
        print(header)
        print("-" * 100)
        for row in rows:
            print(
                f"{row['dataset']:<10} {row['budget']:<8} {row['hybrid']:<8} "
                f"{row['decompose']:<8} {row['variant']:<10} "
                f"{row['EM']:>5}% {row['F1']:>5}% "
                f"{row['RawEv']:>6}% {row['EvCov']:>6}% "
                f"{row['Tokens']:>7} {row['Latency']:>5}s"
            )
    print(f"{'='*100}")
    print(f"\n📊 CSV saved to: {csv_path}")
    print(f"📁 All results in: {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full Pipeline Grid Search Sweep")
    parser.add_argument("--datasets", default="hotpotqa,2wiki",
                        help="Comma-separated dataset names (default: hotpotqa,2wiki)")
    parser.add_argument("--budgets", default="tight,medium,relaxed",
                        help="Comma-separated budget profiles to run (default: tight,medium,relaxed)")
    parser.add_argument("--hybrids", default="off,top5,top10",
                        help="Comma-separated hybrid profiles to run (default: off,top5,top10)")
    parser.add_argument("--max_queries", type=int, default=100,
                        help="Queries per grid cell (default: 100)")
    parser.add_argument("--decompose", choices=["on", "off", "both"], default="both",
                        help="Decomposition setting (default: both)")
    parser.add_argument("--output_dir", default="benchmark/results_full_sweep",
                        help="Output directory (default: benchmark/results_full_sweep)")
    parser.add_argument("--semantic", action="store_true", default=False,
                        help="Enable embedding-based semantic scoring for entity survival")
    parser.add_argument("--adaptive_budget", action="store_true", default=False,
                        help="Enable adaptive budget scaling based on query complexity")
    parser.add_argument("--entropy_off", action="store_true",
                        help="Disable path entropy and structured prompt; use plain topological distillation only")
    parser.add_argument("--no_reasoning", action="store_true", default=GENERATION_CONFIG.get("no_reasoning", False),
                        help="Attempt to suppress reasoning/thinking in LLMs via system prompt")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY,
                        help="Number of concurrent queries to run (default: provider config)")
    args = parser.parse_args()
    asyncio.run(main(args))
