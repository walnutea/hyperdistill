"""
MuSiQue dev jsonl -> Hyper-RAG benchmark preprocessor.

Pipeline:
  1. Load MuSiQue dev jsonl
  2. Sample N questions (default: 300)
  3. Extract and deduplicate supporting/context paragraphs by title
  4. Output corpus.jsonl + queries.jsonl
"""

import argparse
import hashlib
import json
import os
import random
from collections import OrderedDict


DEFAULT_DATASET_PATH = "data/musique/data/musique_full_v1.0_dev.jsonl"
OUTPUT_DIR = "benchmark/musique"
DEFAULT_N_QUESTIONS = 300
MIN_TOKENS = 20


def make_id(*parts) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def token_count(text: str) -> int:
    return len((text or "").split())


def load_dataset(path: str) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                items.append(json.loads(line))
    print(f"Loaded MuSiQue records: {len(items)}")
    return items


def sample_questions(items: list[dict], n_questions: int, seed: int) -> list[dict]:
    random.seed(seed)
    sampled = random.sample(items, min(n_questions, len(items)))
    print(f"Sampled {len(sampled)} questions (seed={seed})")
    return sampled


def build_corpus(sampled: list[dict]) -> list[dict]:
    paragraphs: "OrderedDict[tuple[str, int], str]" = OrderedDict()
    for record in sampled:
        for para in record.get("paragraphs", []):
            title = (para.get("title") or "").strip()
            idx = int(para.get("idx", 0))
            text = (para.get("paragraph_text") or "").strip()
            if not title or not text or token_count(text) < MIN_TOKENS:
                continue
            paragraphs.setdefault((title, idx), text)

    corpus = []
    for title_idx, text in paragraphs.items():
        title, idx = title_idx
        corpus.append(
            {
                "doc_id": make_id(title),
                "title": title,
                "chunk_id": make_id(title, idx),
                "text": text,
                "source": "musique",
                "paragraph_idx": idx,
            }
        )
    print(f"Built corpus paragraphs: {len(corpus)}")
    return corpus


def build_queries(sampled: list[dict]) -> list[dict]:
    queries = []
    for record in sampled:
        supporting_titles = [
            para.get("title")
            for para in record.get("paragraphs", [])
            if para.get("is_supporting")
        ]
        supporting_titles = list(OrderedDict.fromkeys(title for title in supporting_titles if title))
        supporting_paragraphs = [
            {
                "title": para.get("title", ""),
                "paragraph_idx": int(para.get("idx", 0)),
            }
            for para in record.get("paragraphs", [])
            if para.get("is_supporting")
        ]
        hop_type = str(record.get("id", "")).split("__", 1)[0] or "musique"
        queries.append(
            {
                "query_id": record.get("id"),
                "question": record.get("question", ""),
                "answer": record.get("answer", ""),
                "answer_aliases": list(record.get("answer_aliases", []) or []),
                "answerable": bool(record.get("answerable", True)),
                "type": hop_type,
                "level": hop_type,
                "supporting_titles": supporting_titles,
                "supporting_paragraphs": supporting_paragraphs,
                "question_decomposition": record.get("question_decomposition", []),
            }
        )
    return queries


def save_jsonl(items: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(items)} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MuSiQue -> Hyper-RAG benchmark preprocessor")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", default=OUTPUT_DIR)
    parser.add_argument("--n_questions", type=int, default=DEFAULT_N_QUESTIONS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    sampled = sample_questions(items, args.n_questions, args.seed)
    corpus = build_corpus(sampled)
    queries = build_queries(sampled)

    save_jsonl(corpus, os.path.join(args.output, "corpus.jsonl"))
    save_jsonl(queries, os.path.join(args.output, "queries.jsonl"))

    print("=" * 60)
    print("MuSiQue Benchmark Statistics")
    print("=" * 60)
    print(f"queries_count:    {len(queries)}")
    print(f"corpus_count:     {len(corpus)}")
    if corpus:
        lengths = [token_count(item['text']) for item in corpus]
        print(f"avg_chunk_tokens: {sum(lengths) / len(lengths):.1f}")
        print(f"max_chunk_tokens: {max(lengths)}")
    print(f"output_dir:       {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
