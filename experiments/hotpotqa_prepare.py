"""
HotpotQA dev_fullwiki → Hyper-RAG Benchmark Preprocessor

Pipeline:
  1. Load hotpot_dev_fullwiki_v1.json
  2. Sample N questions (default: 300)
  3. Extract & deduplicate context articles
  4. Convert sentences → paragraphs → 300-token chunks
  5. Output corpus.jsonl + queries.jsonl

Usage:
  python experiments/hotpotqa_prepare.py [--n_questions 300] [--seed 42]
"""

import json
import os
import random
import hashlib
import argparse
from pathlib import Path
from collections import OrderedDict


# ── Config ──────────────────────────────────────────────────────────

DEFAULT_N_QUESTIONS = 300
CHUNK_TOKEN_LIMIT = 300
MAX_CHUNKS_PER_ARTICLE = 8
MIN_CHUNK_TOKENS = 20
DATASET_PATH = "datasets/hotpot_dev_fullwiki_v1.json"
OUTPUT_DIR = "benchmark/hotpotqa"


# ── Utilities ───────────────────────────────────────────────────────

def token_count(text: str) -> int:
    """Rough token estimate (splitting on whitespace)."""
    return len(text.split())


def make_id(*parts) -> str:
    """Deterministic hash-based ID."""
    raw = "|".join(str(p) for p in parts)
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def chunk_text(text: str, max_tokens: int = CHUNK_TOKEN_LIMIT) -> list[str]:
    """
    Split text into chunks of at most max_tokens.
    Tries to break on sentence boundaries ('. ') first.
    """
    words = text.split()
    if len(words) <= max_tokens:
        return [text]

    chunks = []
    current = []
    current_len = 0

    sentences = text.replace(". ", ".\n").split("\n")

    for sentence in sentences:
        s_words = sentence.split()
        s_len = len(s_words)

        if current_len + s_len > max_tokens and current:
            chunks.append(" ".join(current))
            current = []
            current_len = 0

        current.extend(s_words)
        current_len += s_len

    if current:
        chunks.append(" ".join(current))

    return chunks


# ── Main Pipeline ───────────────────────────────────────────────────

def load_dataset(path: str) -> list[dict]:
    print(f"Loading dataset from {path}...")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  Total records: {len(data)}")
    return data


def sample_questions(data: list[dict], n: int, seed: int) -> list[dict]:
    random.seed(seed)
    sampled = random.sample(data, min(n, len(data)))
    print(f"  Sampled {len(sampled)} questions (seed={seed})")
    return sampled


def extract_articles(sampled: list[dict]) -> dict[str, list[str]]:
    """
    Extract and deduplicate articles from context fields.
    Returns: {title: [sentence1, sentence2, ...]}
    """
    articles = OrderedDict()
    for record in sampled:
        for title, sentences in record.get("context", []):
            title = title.strip()
            if title and title not in articles:
                articles[title] = sentences
    print(f"  Unique articles: {len(articles)}")
    return articles


def build_corpus(articles: dict[str, list[str]]) -> list[dict]:
    """Convert articles → chunked corpus entries."""
    corpus = []
    stats = {"total_chunks": 0, "skipped_short": 0}

    for title, sentences in articles.items():
        # Join sentences into a single paragraph
        paragraph = " ".join(s.strip() for s in sentences if s.strip())
        if not paragraph:
            continue

        # Chunk
        chunks = chunk_text(paragraph, CHUNK_TOKEN_LIMIT)

        # Apply per-article cap
        chunks = chunks[:MAX_CHUNKS_PER_ARTICLE]

        for i, chunk in enumerate(chunks):
            if token_count(chunk) < MIN_CHUNK_TOKENS:
                stats["skipped_short"] += 1
                continue

            doc_id = make_id(title)
            chunk_id = make_id(title, i)

            corpus.append({
                "doc_id": doc_id,
                "title": title,
                "chunk_id": chunk_id,
                "text": chunk,
                "source": "hotpotqa"
            })
            stats["total_chunks"] += 1

    print(f"  Total chunks: {stats['total_chunks']} (skipped {stats['skipped_short']} short)")
    return corpus


def build_queries(sampled: list[dict]) -> list[dict]:
    """Convert sampled records → query entries."""
    queries = []
    for record in sampled:
        supporting_facts = record.get("supporting_facts", [])
        supporting_titles = list(OrderedDict.fromkeys(
            title for title, _ in supporting_facts
        ))
        supporting_sent_ids = [
            {"title": title, "sent_id": sid}
            for title, sid in supporting_facts
        ]

        queries.append({
            "query_id": record["_id"],
            "question": record["question"],
            "answer": record["answer"],
            "type": record.get("type", ""),
            "level": record.get("level", ""),
            "supporting_titles": supporting_titles,
            "supporting_sent_ids": supporting_sent_ids
        })
    return queries


def save_jsonl(data: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  Saved {len(data)} records → {path}")


def print_statistics(corpus: list[dict], queries: list[dict], articles: dict):
    print("\n" + "=" * 50)
    print("HotpotQA Benchmark Statistics")
    print("=" * 50)

    # Corpus stats
    chunk_lengths = [token_count(c["text"]) for c in corpus]
    unique_articles = len(set(c["doc_id"] for c in corpus))

    print(f"  articles_count:     {unique_articles}")
    print(f"  chunks_count:       {len(corpus)}")
    print(f"  queries_count:      {len(queries)}")
    print(f"  avg_chunk_length:   {sum(chunk_lengths) / len(chunk_lengths):.1f} tokens")
    print(f"  min_chunk_length:   {min(chunk_lengths)} tokens")
    print(f"  max_chunk_length:   {max(chunk_lengths)} tokens")

    # Query stats
    q_types = {}
    q_levels = {}
    for q in queries:
        q_types[q.get("type", "unknown")] = q_types.get(q.get("type", "unknown"), 0) + 1
        q_levels[q.get("level", "unknown")] = q_levels.get(q.get("level", "unknown"), 0) + 1

    print(f"  query_types:        {q_types}")
    print(f"  query_levels:       {q_levels}")
    print("=" * 50)


# ── Entry Point ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="HotpotQA → Hyper-RAG benchmark preprocessor")
    parser.add_argument("--dataset", default=DATASET_PATH, help="Path to hotpot_dev_fullwiki_v1.json")
    parser.add_argument("--output", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--n_questions", type=int, default=DEFAULT_N_QUESTIONS, help="Number of questions to sample")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # 1. Load
    data = load_dataset(args.dataset)

    # 2. Sample
    sampled = sample_questions(data, args.n_questions, args.seed)

    # 3. Extract articles
    articles = extract_articles(sampled)

    # 4. Build corpus (deduplicate, chunk)
    corpus = build_corpus(articles)

    # 5. Build queries
    queries = build_queries(sampled)

    # 6. Save
    save_jsonl(corpus, os.path.join(args.output, "corpus.jsonl"))
    save_jsonl(queries, os.path.join(args.output, "queries.jsonl"))

    # 7. Statistics
    print_statistics(corpus, queries, articles)

    print(f"\nDone. Output directory: {args.output}/")


if __name__ == "__main__":
    main()
