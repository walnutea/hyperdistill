"""
Build Hyper-RAG Hypergraph Index from HotpotQA Corpus

HotpotQA context paragraphs are already short (~94 words avg).
Each paragraph is treated as a single source chunk — no re-chunking.

Usage:
  python experiments/build_hotpotqa_graph.py --max_docs 200
  python experiments/build_hotpotqa_graph.py                 # full corpus
"""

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
from hyperrag.utils import EmbeddingFunc, compute_mdhash_id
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


def _prepare_vdb_rebuilds(working_dir: Path) -> set[str]:
    """
    Detect unusable NanoVectorDB JSON files and move them aside so they can be
    rebuilt from the persisted hypergraph / KV stores.
    """
    vdb_files = {
        "entities": "vdb_entities.json",
        "relationships": "vdb_relationships.json",
        "chunks": "vdb_chunks.json",
    }
    rebuild_namespaces: set[str] = set()
    for namespace, name in vdb_files.items():
        fpath = working_dir / name
        if not fpath.exists():
            continue
        needs_rebuild = False
        reason = ""
        if fpath.stat().st_size == 0:
            needs_rebuild = True
            reason = "0 bytes"
        else:
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    json.load(f)
            except Exception as exc:
                needs_rebuild = True
                reason = f"invalid JSON ({exc.__class__.__name__})"
        if needs_rebuild:
            backup = fpath.with_suffix(fpath.suffix + f".corrupt.{int(time.time())}")
            print(f"  ⚠️  Corrupted file detected: {name} ({reason}) — moving to {backup.name} and rebuilding")
            fpath.rename(backup)
            rebuild_namespaces.add(namespace)
    return rebuild_namespaces


def _yield_batches(items: list[tuple[str, dict]], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


async def _rebuild_vector_indexes(rag: HyperRAG, rebuild_namespaces: set[str], batch_size: int = 400):
    if not rebuild_namespaces:
        return

    hg = rag.chunk_entity_relation_hypergraph

    if "entities" in rebuild_namespaces:
        print("  🔧 Rebuilding entity vector index from persisted hypergraph...")
        vertices = sorted(await hg.get_all_vertices())
        entity_items = []
        for v in vertices:
            v_data = await hg.get_vertex(v) or {}
            entity_items.append((
                compute_mdhash_id(v, prefix="ent-"),
                {
                    "content": v + v_data.get("description", ""),
                    "entity_name": v,
                },
            ))
        for batch in _yield_batches(entity_items, batch_size):
            await rag.entities_vdb.upsert(dict(batch))
        await rag.entities_vdb.index_done_callback()
        print(f"    rebuilt {len(entity_items)} entity vectors")

    if "relationships" in rebuild_namespaces:
        print("  🔧 Rebuilding relationship vector index from persisted hypergraph...")
        edges = sorted([tuple(sorted(e)) for e in await hg.get_all_hyperedges()])
        relation_items = []
        for edge in edges:
            e_data = await hg.get_hyperedge(edge) or {}
            id_set = list(edge)
            relation_items.append((
                compute_mdhash_id(str(id_set), prefix="rel-"),
                {
                    "id_set": id_set,
                    "content": e_data.get("keywords", "") + str(id_set) + e_data.get("description", ""),
                },
            ))
        for batch in _yield_batches(relation_items, batch_size):
            await rag.relationships_vdb.upsert(dict(batch))
        await rag.relationships_vdb.index_done_callback()
        print(f"    rebuilt {len(relation_items)} relationship vectors")

    if "chunks" in rebuild_namespaces:
        print("  🔧 Rebuilding chunk vector index from persisted chunk store...")
        chunk_items = []
        for chunk_id, chunk_data in rag.text_chunks._data.items():
            chunk_items.append((
                chunk_id,
                {"content": chunk_data.get("content", "")},
            ))
        for batch in _yield_batches(chunk_items, batch_size):
            await rag.chunks_vdb.upsert(dict(batch))
        await rag.chunks_vdb.index_done_callback()
        print(f"    rebuilt {len(chunk_items)} chunk vectors")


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
    rebuild_namespaces = _prepare_vdb_rebuilds(working_dir)

    # Init HyperRAG
    print(f"\nInitializing HyperRAG (working_dir={working_dir})...")
    rag = HyperRAG(
        working_dir=working_dir,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
        ),
    )

    await _rebuild_vector_indexes(rag, rebuild_namespaces)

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
    print(f"HotpotQA Hypergraph Index Summary")
    print(f"{'='*50}")
    print(f"  articles_count:        {len(articles)}")
    print(f"  chunks_inserted:       {completed}")
    print(f"  resumed_from:          {start_index}")
    print(f"  avg_words_per_article: {sum(lengths)/len(lengths):.0f}")
    print(f"  max_words_per_article: {max(lengths)}")
    print(f"  build_time:            {build_time:.1f}s")
    print(f"  output_dir:            {working_dir}")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="Build Hyper-RAG index from HotpotQA")
    parser.add_argument("--corpus", default="benchmark/hotpotqa/corpus.jsonl")
    parser.add_argument("--output", default="data/hotpotqa_hypergraph")
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--max_docs", type=int, default=0)
    args = parser.parse_args()
    asyncio.run(build_graph(args))


if __name__ == "__main__":
    main()
