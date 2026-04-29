"""
Error Taxonomy Tracker (Exp 6)

Classifies wrong answers into 3 error types:
  Type 1 — Retrieval Miss:  answer not in raw retrieved evidence (retriever's fault)
  Type 2 — Distillation Drop: answer in raw evidence but NOT in distilled evidence (our fault)
  Type 3 — Generation Failure: answer in distilled evidence but LLM still got it wrong (LLM's fault)

This is critical for showing that HyperDistill is a post-retrieval optimization layer
that does not discard critical evidence."

Usage:
  export API_PROVIDER=ollama
  python experiments/run_error_taxonomy.py --dataset 2wiki --max_queries 100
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
from hyperrag.prompt_formatter import format_structured_prompt
from hyperrag.prompt import PROMPTS
from hyperrag.operate import _build_entity_query_context, _build_relation_query_context
from hyperrag.query_decomposer import retrieve_with_decomposition

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM, API_PROVIDER


FIXED_BUDGET = {
    "max_entities": 10, "max_relationships": 20, "max_source_texts": 8,
    "min_entity_rank": 3.0, "min_hyperedge_rank": 2.0, "top_k_hyperedges": 5,
}


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    return await openai_complete_if_cache(
        LLM_MODEL, prompt, system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=LLM_API_KEY, base_url=LLM_BASE_URL, **kwargs)

async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL)


def normalize_answer(s):
    import re
    s = s.lower().strip()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = re.sub(r'[^\w\s]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def answer_in_evidence(answer, entities, text_units):
    """Check if the ground-truth answer appears in evidence (entities, descriptions, or source texts)."""
    gt = normalize_answer(answer)
    if not gt:
        return False
    for e in entities:
        if gt in normalize_answer(e.get("entity_name", "")):
            return True
        if gt in normalize_answer(e.get("description", "")):
            return True
    for t in text_units:
        content = t.get("content", "") or t.get("text", "")
        if gt in normalize_answer(content):
            return True
    return False


def compute_em(pred, gt, question=""):
    if "insufficient evidence" in pred.lower():
        return False
    pred_norm = normalize_answer(pred)
    if question:
        q_norm = normalize_answer(question)
        pred_norm = pred_norm.replace(q_norm, "")
    return normalize_answer(gt) in pred_norm


def load_queries(path):
    qs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qs.append(json.loads(line))
    return qs


def load_existing_cases(path: Path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_summary(cases):
    total = len(cases)
    correct_cases = [c for c in cases if c.get("error_type") == "CORRECT"]
    type1_cases = [c for c in cases if c.get("error_type") == "TYPE1_RETRIEVAL_MISS"]
    type2_cases = [c for c in cases if c.get("error_type") == "TYPE2_DISTILLATION_DROP"]
    type3_cases = [c for c in cases if c.get("error_type") == "TYPE3_GENERATION_FAILURE"]
    correct = len(correct_cases)
    wrong = total - correct
    t1 = len(type1_cases)
    t2 = len(type2_cases)
    t3 = len(type3_cases)
    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "type1_retrieval_miss": t1,
        "type2_distillation_drop": t2,
        "type3_generation_failure": t3,
        "distillation_safety_rate": (1 - t2 / wrong) if wrong > 0 else 1.0,
        "retrieval_ceiling": (1 - t1 / total) if total > 0 else 0.0,
    }


def save_progress(path: Path, cases):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)


async def retrieve_evidence(rag, query, param):
    kw_prompt = PROMPTS["keywords_extraction"].format(query=query)
    result = await rag.llm_model_func(kw_prompt)
    try:
        result = result.strip().strip("```json").strip("```").strip()
        data = json.loads(result)
        ek = data.get("low_level_keywords", [])
        rk = data.get("high_level_keywords", [])
    except json.JSONDecodeError:
        ek, rk = [], []
    ec, rc = None, None
    if ek:
        ec = await _build_entity_query_context(
            " ".join(ek), rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb, rag.text_chunks, param)
    if rk:
        rc = await _build_relation_query_context(
            " ".join(rk), rag.chunk_entity_relation_hypergraph,
            rag.entities_vdb, rag.relationships_vdb, rag.text_chunks, param)
    ec = ec or {"entities": [], "hyperedges": [], "text_units": []}
    rc = rc or {"entities": [], "hyperedges": [], "text_units": []}
    ev = {
        "entities": ec.get("entities", []) + rc.get("entities", []),
        "hyperedges": ec.get("hyperedges", []) + rc.get("hyperedges", []),
        "text_units": ec.get("text_units", []) + rc.get("text_units", []),
    }
    try:
        cr = await rag.chunks_vdb.query(query, top_k=5)
        if cr:
            cids = [r["id"] for r in cr]
            cks = await rag.text_chunks.get_by_ids(cids)
            ex = {t.get("content", t.get("text", ""))[:200] for t in ev["text_units"]}
            for ck in cks:
                if ck and "content" in ck and ck["content"][:200] not in ex:
                    ev["text_units"].append(ck)
                    ex.add(ck["content"][:200])
    except Exception:
        pass
    return ev


async def run_taxonomy(args):
    queries = load_queries(args.queries)
    if args.max_queries > 0:
        queries = queries[:args.max_queries]
    print(f"Loaded {len(queries)} queries")

    rag = HyperRAG(
        working_dir=Path(args.graph_dir),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func),
    )
    param = QueryParam(mode="hyper", top_k=10)
    config = DistillConfig(
        use_path_entropy=True,
        min_entity_rank=FIXED_BUDGET["min_entity_rank"],
        min_hyperedge_rank=FIXED_BUDGET["min_hyperedge_rank"],
        top_k_hyperedges=FIXED_BUDGET["top_k_hyperedges"],
        max_entities=FIXED_BUDGET["max_entities"],
        max_relationships=FIXED_BUDGET["max_relationships"],
        max_source_texts=FIXED_BUDGET["max_source_texts"],
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cases_path = output_dir / "error_taxonomy_cases.json"
    summary_path = output_dir / "error_taxonomy_summary.json"

    existing_cases = load_existing_cases(cases_path) if args.resume else []
    completed_ids = {c["query_id"] for c in existing_cases if "query_id" in c}

    # Counters
    all_cases = list(existing_cases)

    print(f"\n{'='*60}")
    print(f"Error Taxonomy Analysis")
    print(f"{'='*60}")
    if existing_cases:
        print(f"Resuming from existing output: {len(existing_cases)} cases already saved")

    for i, q in enumerate(queries, 1):
        if q["query_id"] in completed_ids:
            print(f"  [{i}/{len(queries)}] {q['question'][:55]}... skip(saved)")
            continue
        query = q["question"]
        answer = q["answer"]
        print(f"  [{i}/{len(queries)}] {query[:55]}...", end=" ", flush=True)

        try:
            # 1. Retrieve (raw, before distillation)
            async def _ret(ri, qr, p):
                return await retrieve_evidence(ri, qr, p)
            raw_evidence = await retrieve_with_decomposition(
                rag, query, param, llm_func=rag.llm_model_func, retrieve_func=_ret)
            raw_evidence.pop("_sub_queries", None)
            raw_evidence.pop("_decomposed", None)

            # 2. Check: is answer in RAW evidence?
            in_raw = answer_in_evidence(
                answer,
                raw_evidence.get("entities", []),
                raw_evidence.get("text_units", [])
            )

            # 3. Distill
            distilled = distill_evidence(raw_evidence, query, config)

            # 4. Check: is answer in DISTILLED evidence?
            in_distilled = answer_in_evidence(
                answer, distilled.entities, distilled.text_units
            )

            # 5. Generate answer
            prompt = format_structured_prompt(
                entities=distilled.entities, hyperedges=distilled.hyperedges,
                text_units=distilled.text_units, query=query,
                entropy_paths=distilled.entropy_paths)
            llm_answer = await rag.llm_model_func(prompt, max_tokens=300)

            # 6. Check: is LLM answer correct?
            is_correct = compute_em(llm_answer, answer, query)

            case = {
                "query_id": q["query_id"], "question": query,
                "ground_truth": answer, "llm_answer": llm_answer,
                "in_raw_evidence": in_raw,
                "in_distilled_evidence": in_distilled,
                "is_correct": is_correct,
                "raw_entity_count": len(raw_evidence.get("entities", [])),
                "raw_source_count": len(raw_evidence.get("text_units", [])),
                "distilled_entity_count": len(distilled.entities),
                "distilled_source_count": len(distilled.text_units),
            }

            if is_correct:
                case["error_type"] = "CORRECT"
                print(f"✓")
            elif not in_raw:
                case["error_type"] = "TYPE1_RETRIEVAL_MISS"
                print(f"✗ T1-RetMiss")
            elif in_raw and not in_distilled:
                case["error_type"] = "TYPE2_DISTILLATION_DROP"
                print(f"✗ T2-DistDrop")
            else:
                case["error_type"] = "TYPE3_GENERATION_FAILURE"
                print(f"✗ T3-GenFail")

            all_cases.append(case)
            completed_ids.add(q["query_id"])
            if len(all_cases) % args.save_every == 0:
                save_progress(cases_path, all_cases)
                with open(summary_path, "w", encoding="utf-8") as f:
                    json.dump(build_summary(all_cases), f, indent=2)

        except Exception as e:
            print(f"ERR: {e}")

    # ── Summary ───────────────────────────────────────────────────
    summary = build_summary(all_cases)
    total = summary["total"]
    correct = summary["correct"]
    wrong = summary["wrong"]
    t1 = summary["type1_retrieval_miss"]
    t2 = summary["type2_distillation_drop"]
    t3 = summary["type3_generation_failure"]

    print(f"\n{'='*60}")
    print(f"Error Taxonomy Results ({args.dataset})")
    print(f"  API Provider: {API_PROVIDER}")
    print(f"  LLM Model:    {LLM_MODEL}")
    print(f"  Embedding:    {EMB_MODEL}")
    print(f"{'='*60}")
    print(f"  Total queries:           {total}")
    print(f"  Correct (EM):            {correct} ({correct/total*100:.1f}%)")
    print(f"  Wrong:                   {wrong} ({wrong/total*100:.1f}%)")
    print(f"{'─'*60}")
    if wrong > 0:
        print(f"  Type 1 — Retrieval Miss:     {t1:>3} ({t1/wrong*100:.1f}% of errors)")
        print(f"  Type 2 — Distillation Drop:  {t2:>3} ({t2/wrong*100:.1f}% of errors)")
        print(f"  Type 3 — Generation Failure: {t3:>3} ({t3/wrong*100:.1f}% of errors)")
    print(f"{'─'*60}")
    print(f"  Distillation safety rate:  {(1 - t2/wrong)*100:.1f}% (evidence preserved)" if wrong > 0 else "")
    print(f"  Retrieval ceiling:         {(1 - t1/total)*100:.1f}% (max possible EM if distill+gen were perfect)")
    print(f"{'='*60}")

    # Save all details
    save_progress(cases_path, all_cases)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDetailed cases → {cases_path}")
    print(f"Summary        → {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Error Taxonomy Tracker (Exp 6)")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki"], default="2wiki")
    parser.add_argument("--queries", default=None)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--max_queries", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    presets = {
        "hotpotqa": {"queries": "benchmark/hotpotqa/queries.jsonl", "graph_dir": "data/hotpotqa_hypergraph",
                     "output_dir": "benchmark/results_error_hotpotqa"},
        "2wiki": {"queries": "benchmark/2wiki/queries.jsonl", "graph_dir": "data/2wiki_hypergraph",
                  "output_dir": "benchmark/results_error_2wiki"},
    }
    p = presets[args.dataset]
    if args.queries is None: args.queries = p["queries"]
    if args.graph_dir is None: args.graph_dir = p["graph_dir"]
    if args.output_dir is None: args.output_dir = p["output_dir"]

    asyncio.run(run_taxonomy(args))


if __name__ == "__main__":
    main()
