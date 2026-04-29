import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse

from experiments.build_2wiki_graph import build_graph


def main():
    parser = argparse.ArgumentParser(description="Build Hyper-RAG index from MuSiQue")
    parser.add_argument("--corpus", default="benchmark/musique/corpus.jsonl")
    parser.add_argument("--output", default="data/musique_hypergraph")
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--max_docs", type=int, default=500)
    args = parser.parse_args()

    import asyncio

    asyncio.run(build_graph(args))


if __name__ == "__main__":
    main()
