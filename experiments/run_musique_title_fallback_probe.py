"""MuSiQue retrieval-optimization probe: title lexical fallback vs existing retrieval modes."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import math
import re
import time
from collections import defaultdict

import numpy as np

from experiments.evaluation import (
    build_run_metadata,
    extract_final_answer,
    persist_official_outputs,
)
from hyperrag import HyperRAG, QueryParam
from hyperrag.llm import openai_complete_if_cache, openai_embedding
from hyperrag.prompt_formatter import format_baseline_prompt
from hyperrag.utils import EmbeddingFunc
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

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "for", "to", "from", "and", "or",
    "is", "are", "was", "were", "be", "by", "with", "what", "which", "who", "whom",
    "where", "when", "why", "how", "did", "does", "do", "into", "called", "name",
    "country", "team", "league", "manufacturer", "headquarters", "location", "host",
}

MODE_DESCRIPTIONS = {
    "fallback_only": "Title lexical fallback over corpus titles",
    "naive_only": "Dense chunk retrieval baseline",
    "graph_only": "Pairwise graph retrieval baseline",
    "fallback_graph": "Title lexical fallback concatenated with graph retrieval",
}


def load_queries(path: str) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            queries.append(
                {
                    "query_id": str(record.get("query_id", record.get("_id", len(queries)))),
                    "question": record["question"],
                    "answer": record["answer"],
                    "answer_aliases": list(record.get("answer_aliases", []) or []),
                    "supporting_titles": list(record.get("supporting_titles", []) or []),
                }
            )
    return queries


def load_corpus(path: str):
    title_to_chunks = defaultdict(list)
    titles = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            title = row["title"]
            title_to_chunks[title].append(row)
    for title, rows in title_to_chunks.items():
        titles.append(
            {
                "title": title,
                "norm_title": normalize_text(title),
                "title_tokens": tokenize(title),
                "rows": sorted(rows, key=lambda x: x.get("paragraph_idx", 0)),
            }
        )
    return title_to_chunks, titles


async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    return await openai_complete_if_cache(
        LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0.0,
        **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts,
        model=EMB_MODEL,
        api_key=EMB_API_KEY,
        base_url=EMB_BASE_URL,
    )


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def tokenize(text: str) -> list[str]:
    return [tok for tok in normalize_text(text).split() if tok and tok not in STOPWORDS and len(tok) > 1]


def lexical_title_score(question: str, title_entry: dict) -> float:
    q_norm = normalize_text(question)
    q_tokens = tokenize(question)
    if not q_tokens:
        return 0.0
    q_set = set(q_tokens)
    t_set = set(title_entry["title_tokens"])
    overlap = q_set & t_set
    if not overlap:
        return 0.0
    overlap_score = len(overlap) / math.sqrt(max(len(q_set), 1) * max(len(t_set), 1))
    exact_bonus = 0.5 if title_entry["norm_title"] and title_entry["norm_title"] in q_norm else 0.0
    long_token_bonus = sum(0.12 for tok in overlap if len(tok) >= 6)
    return overlap_score + exact_bonus + long_token_bonus


def retrieve_lexical_titles(question: str, title_entries: list[dict], top_k_titles: int) -> list[dict]:
    scored = []
    for entry in title_entries:
        score = lexical_title_score(question, entry)
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda item: (item[0], len(item[1]["title_tokens"])), reverse=True)
    return [{"title": entry["title"], "score": score, "rows": entry["rows"]} for score, entry in scored[:top_k_titles]]


def build_lexical_context(question: str, title_entries: list[dict], top_k_titles: int, max_chars: int) -> tuple[str, list[str]]:
    top_titles = retrieve_lexical_titles(question, title_entries, top_k_titles)
    chunks = []
    used_titles = []
    current_len = 0
    for item in top_titles:
        used_titles.append(item["title"])
        for row in item["rows"]:
            text = row.get("text", "").strip()
            if not text:
                continue
            block = f"Title: {item['title']}\nParagraph {row.get('paragraph_idx', 0)}: {text}"
            if current_len + len(block) > max_chars and chunks:
                return "\n\n--Lexical Title Match--\n\n".join(chunks), used_titles
            chunks.append(block)
            current_len += len(block)
    return "\n\n--Lexical Title Match--\n\n".join(chunks), used_titles


def supporting_title_stats(context: str, supporting_titles: list[str], lexical_titles: list[str] | None = None) -> tuple[int, int]:
    context_norm = normalize_text(context)
    hits = 0
    for title in supporting_titles:
        title_norm = normalize_text(title)
        in_context = bool(title_norm and title_norm in context_norm)
        in_lexical = lexical_titles is not None and title in lexical_titles
        if in_context or in_lexical:
            hits += 1
    return hits, len(supporting_titles)


async def answer_from_context(rag: HyperRAG, question: str, context_data: str) -> str:
    prompt = format_baseline_prompt(context_data=context_data, query=question)
    raw_answer = await rag.llm_model_func(prompt, max_tokens=512)
    return extract_final_answer(str(raw_answer))


async def get_mode_context(rag: HyperRAG, question: str, mode: str, top_k: int) -> str:
    return await rag.aquery(
        question,
        QueryParam(mode=mode, top_k=top_k, only_need_context=True),
    )


async def run_single_query(rag: HyperRAG, query_record: dict, title_entries: list[dict], mode: str, top_k: int, lexical_top_k: int, max_chars: int) -> dict:
    t0 = time.time()
    question = query_record["question"]
    context_data = ""
    lexical_titles: list[str] = []

    if mode == "fallback_only":
        context_data, lexical_titles = build_lexical_context(question, title_entries, lexical_top_k, max_chars)
    elif mode == "naive_only":
        context_data = await get_mode_context(rag, question, "naive", top_k)
    elif mode == "graph_only":
        context_data = await get_mode_context(rag, question, "graph", top_k)
    elif mode == "fallback_graph":
        lexical_context, lexical_titles = build_lexical_context(question, title_entries, lexical_top_k, max_chars // 2)
        graph_context = await get_mode_context(rag, question, "graph", top_k)
        context_parts = []
        if lexical_context:
            context_parts.append("-----LexicalTitles-----\n" + lexical_context)
        if graph_context:
            context_parts.append("-----GraphContext-----\n" + graph_context)
        context_data = "\n\n".join(context_parts)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    answer = await answer_from_context(rag, question, context_data) if context_data else "insufficient evidence"
    title_hits, support_count = supporting_title_stats(
        context_data,
        query_record.get("supporting_titles", []),
        lexical_titles=lexical_titles,
    )
    return {
        "query_id": query_record["query_id"],
        "question": question,
        "ground_truth_answer": query_record["answer"],
        "answer_aliases": query_record.get("answer_aliases", []),
        "llm_answer": answer,
        "total_latency": time.time() - t0,
        "support_title_hits": title_hits,
        "support_title_total": support_count,
        "query_hit": 1 if title_hits > 0 else 0,
        "lexical_titles": lexical_titles,
        "retrieved_context_preview": context_data[:1200],
    }


async def run_mode(rag: HyperRAG, queries: list[dict], title_entries: list[dict], mode: str, output_dir: Path, top_k: int, lexical_top_k: int, max_chars: int, concurrency: int) -> dict:
    print(f"\n{'=' * 72}\nRunning retrieval probe mode: {mode} ({MODE_DESCRIPTIONS[mode]})\n{'=' * 72}")
    semaphore = asyncio.Semaphore(concurrency)

    async def wrapped(idx: int, query_record: dict) -> dict:
        async with semaphore:
            prefix = f"[{idx}/{len(queries)}]"
            q_short = query_record['question'][:60]
            try:
                result = await run_single_query(rag, query_record, title_entries, mode, top_k, lexical_top_k, max_chars)
                print(f"{prefix} OK ({result['total_latency']:.1f}s) | title_hits={result['support_title_hits']}/{result['support_title_total']} | {q_short}", flush=True)
                return result
            except Exception as exc:
                print(f"{prefix} ERR: {exc} | {q_short}", flush=True)
                return {
                    "query_id": query_record["query_id"],
                    "question": query_record["question"],
                    "ground_truth_answer": query_record["answer"],
                    "answer_aliases": query_record.get("answer_aliases", []),
                    "llm_answer": "",
                    "error": str(exc),
                    "total_latency": 0.0,
                    "support_title_hits": 0,
                    "support_title_total": len(query_record.get("supporting_titles", [])),
                    "query_hit": 0,
                }

    t0 = time.time()
    results = await asyncio.gather(*(wrapped(idx, query) for idx, query in enumerate(queries, 1)))
    valid = [row for row in results if "error" not in row]
    total_support = sum(row.get("support_title_total", 0) for row in valid)
    total_hits = sum(row.get("support_title_hits", 0) for row in valid)
    metrics = persist_official_outputs(
        results,
        output_dir / mode,
        label=mode,
        metadata=build_run_metadata(
            dataset="musique",
            sample_count=len(results),
            overrides={
                "model_name_and_version": LLM_MODEL,
                "retrieval_configuration": {
                    "mode": mode,
                    "top_k": top_k,
                    "lexical_top_k": lexical_top_k,
                    "description": MODE_DESCRIPTIONS[mode],
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics={
            "queries_count": len(results),
            "n_valid": len(valid),
            "n_failed": len(results) - len(valid),
            "avg_total_latency": (sum(row["total_latency"] for row in valid) / len(valid) if valid else 0.0),
            "supporting_title_query_hit_rate": (sum(row.get("query_hit", 0) for row in valid) / len(valid) if valid else 0.0),
            "supporting_title_recall": (total_hits / total_support if total_support else 0.0),
            "avg_support_title_hits": (total_hits / len(valid) if valid else 0.0),
            "insufficient_evidence_count": sum(1 for row in valid if row.get("llm_answer") == "insufficient evidence"),
            "wall_time": time.time() - t0,
        },
    )
    details_path = output_dir / mode / "results_detail.json"
    details_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


async def main(args):
    queries = load_queries(args.queries)
    if args.max_queries > 0:
        queries = queries[: args.max_queries]

    _, title_entries = load_corpus(args.corpus)

    rag = HyperRAG(
        working_dir=Path(args.graph_dir),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM,
            max_token_size=8192,
            func=embedding_func,
        ),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for mode in args.modes:
        summary[mode] = await run_mode(
            rag=rag,
            queries=queries,
            title_entries=title_entries,
            mode=mode,
            output_dir=output_dir,
            top_k=args.top_k,
            lexical_top_k=args.lexical_top_k,
            max_chars=args.max_chars,
            concurrency=args.concurrency,
        )

    (output_dir / "comparison.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 88}")
    print("MuSiQue title fallback probe summary")
    print(f"API Provider: {API_PROVIDER}")
    print(f"LLM Model:    {LLM_MODEL}")
    print(f"Embedding:    {EMB_MODEL}")
    print(f"{'=' * 88}")
    print(f"{'Mode':<18} {'EM':>8} {'F1':>8} {'QHit':>8} {'TRecall':>9} {'Latency':>10} {'Fail':>6}")
    print("-" * 88)
    for mode in args.modes:
        metric = summary[mode]
        print(
            f"{mode:<18} {metric['em'] * 100:>7.1f}% {metric['f1'] * 100:>7.1f}% "
            f"{metric.get('supporting_title_query_hit_rate', 0) * 100:>7.1f}% "
            f"{metric.get('supporting_title_recall', 0) * 100:>8.1f}% "
            f"{metric.get('avg_total_latency', 0):>9.2f}s {metric.get('n_failed', 0):>6d}"
        )
    print(f"{'=' * 88}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MuSiQue retrieval probe: title lexical fallback")
    parser.add_argument("--queries", default="benchmark/musique/queries.jsonl")
    parser.add_argument("--corpus", default="benchmark/musique/corpus.jsonl")
    parser.add_argument("--graph_dir", default="data/musique_hypergraph_gemma")
    parser.add_argument("--output_dir", default="/tmp/paper_v2_musique_title_fallback_probe_20_qwen")
    parser.add_argument("--max_queries", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--lexical_top_k", type=int, default=10)
    parser.add_argument("--max_chars", type=int, default=6000)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["fallback_only", "naive_only", "graph_only", "fallback_graph"],
        choices=["fallback_only", "naive_only", "graph_only", "fallback_graph"],
    )
    asyncio.run(main(parser.parse_args()))
