# Dataset Notes

This release package does **not** redistribute benchmark datasets. You should obtain the original data from the corresponding public sources and review their licenses or usage terms before running the scripts here.

## Datasets referenced by the paper

- **HotpotQA**
  - Main paper experiments and compression comparisons
  - Preparation script: `experiments/hotpotqa_prepare.py`
  - Graph builder: `experiments/build_hotpotqa_graph.py`

- **2WikiMultihopQA**
  - Cross-dataset limitation probe
  - Preparation script: `experiments/2wiki_prepare.py`
  - Graph builder: `experiments/build_2wiki_graph.py`

- **MuSiQue**
  - Supporting cross-dataset utilities
  - Preparation script: `experiments/musique_prepare.py`
  - Graph builder: `experiments/build_musique_graph.py`

## Expected workflow

For each dataset you want to use:

1. Download the raw benchmark files yourself.
2. Place them in locations expected by your local setup.
3. Run the corresponding `*_prepare.py` script to create the paper-facing JSONL files.
4. Run the corresponding `build_*_graph.py` script to construct the HyperRAG graph store.

## What is not included

This package intentionally excludes:

- raw benchmark downloads
- processed JSONL benchmark files
- graph indices and vector stores
- cached retrieval results
- final run outputs and report snapshots

Please use `REPRODUCE.md` together with this file when setting up a clean environment.
