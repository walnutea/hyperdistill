import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import time
import signal
import argparse
import asyncio
import numpy as np
from collections import OrderedDict

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
from hyperrag.llm import openai_embedding, openai_complete_if_cache

from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM


async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    return await openai_complete_if_cache(
        LLM_MODEL, prompt,
        system_prompt=system_prompt, history_messages=history_messages,
        api_key=LLM_API_KEY, base_url=LLM_BASE_URL, **kwargs,
    )


async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts, model=EMB_MODEL, api_key=EMB_API_KEY, base_url=EMB_BASE_URL,
    )


def load_and_deduplicate(corpus_path: str) -> list[tuple[str, str]]:
    """
    Load corpus.jsonl, deduplicate by title.
    Returns list of (title, text) pairs.
    """
    articles = OrderedDict()
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            title = c["title"]
            if title not in articles:
                articles[title] = []
            articles[title].append(c["text"])

    return [(t, " ".join(parts)) for t, parts in articles.items()]


def _repair_corrupted_vdb(working_dir: Path):
    """Check for 0-byte VDB files and remove them so HyperRAG recreates them."""
    vdb_files = [
        "vdb_entities.json",
        "vdb_relationships.json",
        "vdb_chunks.json",
    ]
    repaired = False
    for name in vdb_files:
        fpath = working_dir / name
        if fpath.exists() and fpath.stat().st_size == 0:
            print(f"  ⚠️  Corrupted file detected: {name} (0 bytes) — removing for rebuild")
            fpath.unlink()
            repaired = True
    return repaired


async def build_graph(args):
    corpus_path = Path(args.corpus)
    working_dir = Path(args.output)
    working_dir.mkdir(parents=True, exist_ok=True)

    # Checkpoint file for resume support
    checkpoint_file = working_dir / "build_checkpoint.json"

    # Load & deduplicate
    print(f"Loading corpus from {corpus_path}...")
    articles = load_and_deduplicate(str(corpus_path))
    print(f"  Total unique articles: {len(articles)}")

    # Apply limit
    if args.max_docs > 0:
        articles = articles[:args.max_docs]
        print(f"  Limited to {len(articles)} articles")

    # Stats
    lengths = [len(text.split()) for _, text in articles]
    if lengths:
        print(f"  avg_words_per_article: {sum(lengths)/len(lengths):.0f}")
        print(f"  max_words_per_article: {max(lengths)}")

    # Prepare: "Title. paragraph"
    doc_texts = [f"{title}. {text}" for title, text in articles]

    # Load checkpoint (resume support)
    start_index = 0
    if checkpoint_file.exists():
        try:
            ckpt = json.loads(checkpoint_file.read_text())
            start_index = ckpt.get("completed_docs", 0)
            if start_index > 0:
                print(f"\n  ✅ Resuming from checkpoint: {start_index}/{len(doc_texts)} docs already done")
        except Exception:
            start_index = 0

    if start_index >= len(doc_texts):
        print(f"\n  All {len(doc_texts)} documents already processed. Nothing to do.")
        return

    # Repair corrupted VDB files before init
    _repair_corrupted_vdb(working_dir)

    # Init HyperRAG
    print(f"\nInitializing HyperRAG (working_dir={working_dir})...")
    rag = HyperRAG(
        working_dir=working_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    # Graceful shutdown: wait for current batch, then exit
    shutdown_requested = False
    def _signal_handler(sig, frame):
        nonlocal shutdown_requested
        if shutdown_requested:
            print("\n  ⛔ Force quit.")
            sys.exit(1)
        shutdown_requested = True
        print("\n  🛑 Shutdown requested. Finishing current batch then saving...")

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # Insert in batches (from checkpoint)
    batch_size = args.batch_size
    remaining_docs = doc_texts[start_index:]
    total_batches = (len(remaining_docs) + batch_size - 1) // batch_size
    total_batches_all = (len(doc_texts) + batch_size - 1) // batch_size
    print(f"\nInserting {len(remaining_docs)} remaining documents in {total_batches} batches...")
    start_time = time.time()
    completed = start_index

    for i in range(0, len(remaining_docs), batch_size):
        if shutdown_requested:
            print(f"\n  ✅ Graceful shutdown at {completed}/{len(doc_texts)} docs. Checkpoint saved.")
            break

        batch = remaining_docs[i:i + batch_size]
        batch_num_all = (start_index + i) // batch_size + 1
        print(f"  [{batch_num_all}/{total_batches_all}] {len(batch)} docs (total {completed}/{len(doc_texts)})...", end=" ", flush=True)
        try:
            await rag.ainsert(batch)
            completed += len(batch)
            # Save checkpoint after each successful batch
            checkpoint_file.write_text(json.dumps({
                "completed_docs": completed,
                "total_docs": len(doc_texts),
                "corpus_path": str(corpus_path),
                "last_update": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, indent=2))
            print(f"OK ({time.time()-start_time:.0f}s elapsed)")
        except Exception as e:
            print(f"ERROR: {e}")
            # Try one-by-one for the failed batch
            for doc in batch:
                try:
                    await rag.ainsert(doc)
                    completed += 1
                    checkpoint_file.write_text(json.dumps({
                        "completed_docs": completed,
                        "total_docs": len(doc_texts),
                        "corpus_path": str(corpus_path),
                        "last_update": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }, indent=2))
                except Exception as e2:
                    print(f"    FAILED: {e2}")

    build_time = time.time() - start_time

    # Summary
    print(f"\n{'='*50}")
    print(f"2WikiMultihopQA Hypergraph Index Summary")
    print(f"{'='*50}")
    print(f"  articles_count:        {len(articles)}")
    print(f"  chunks_inserted:       {completed}")
    print(f"  resumed_from:          {start_index}")
    if lengths:
        print(f"  avg_words_per_article: {sum(lengths)/len(lengths):.0f}")
        print(f"  max_words_per_article: {max(lengths)}")
    print(f"  build_time:            {build_time:.1f}s")
    print(f"  output_dir:            {working_dir}")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="Build Hyper-RAG index from 2WikiMultihopQA")
    parser.add_argument("--corpus", default="benchmark/2wiki/corpus.jsonl")
    parser.add_argument("--output", default="data/2wiki_hypergraph")
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--max_docs", type=int, default=500)
    args = parser.parse_args()
    asyncio.run(build_graph(args))


if __name__ == "__main__":
    main()
