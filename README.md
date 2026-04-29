# HyperDistill Code Release (Curated Paper Package)

![Paper release](https://img.shields.io/badge/release-paper--code-2f6feb)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![License](https://img.shields.io/badge/license-Apache--2.0-4c1)

This directory is a curated code package for the ICIC 2026 paper:

**HyperDistill: Structure-Aware Budgeted Evidence Distillation for Hypergraph Multi-Hop Question Answering**

The goal of this package is to provide a clean, paper-oriented starting point for understanding and reproducing the main experiments without shipping the entire development repository.

## Package layout

- `hyperrag/`  
  Core retrieval, distillation, serialization, prompting, and utility code.

- `experiments/`  
  Paper-facing experiment entrypoints, evaluation helpers, and dataset preparation scripts.

- `reproduce/`  
  Chunked runners and merge scripts for the main reported settings.

- `examples/`  
  Small runnable examples for quickly checking the core library workflow.

- `tools/`  
  Lightweight utility scripts for environment checks.

- `requirements.txt`  
  Python dependency list copied from the working repository.

- `my_config.example.py`  
  Example runtime configuration. Copy it to `my_config.py` and fill in your own API and model settings.

- `REPRODUCE.md`  
  Step-by-step reproduction notes for the main paper protocols.

- `DATASETS.md`  
  Notes on the benchmark datasets referenced by the paper and what is intentionally not redistributed here.

- `RELEASE_NOTES.md`  
  Short release-scope notes describing what this public package includes and excludes.

- `GITHUB_LAUNCH.md`  
  Suggested repository description, topics, and first-release text for a public GitHub launch.

- `CITATION.cff`  
  Citation metadata for the associated paper and code release.

- `LICENSE`  
  Repository license.

## Included experiment entrypoints

### Main paper experiments

- `experiments/run_hotpotqa_experiment.py`  
  Main HyperDistill run on HotpotQA.

- `experiments/run_compression_baselines.py`  
  Same-subgraph and matched-budget baseline comparisons, including Semantic Top-K, ColBERT-inspired reranking, and HyperDistill.

- `experiments/run_standalone_distillation_probe.py`  
  Controlled standalone comparison between the plain Hyper-RAG baseline and HyperDistill.

### Boundary and robustness analyses

- `experiments/run_2wiki_experiment.py`  
  Cross-dataset boundary probe on 2WikiMultihopQA.

- `experiments/run_full_pipeline_control.py`  
  Rich-context full-pipeline boundary comparison.

- `experiments/run_full_pipeline_interface_probe.py`  
  Interface-level probe under a stronger retrieval pipeline.

- `experiments/run_full_pipeline_sweep.py`  
  Auxiliary full-pipeline sweep retained as a supporting diagnostic script.

### Ablation, sensitivity, and diagnostics

- `experiments/run_module_ablation.py`  
  Structured-interface and selection ablations.

- `experiments/run_structured_interface_controls.py`  
  Prompt-interface control study.

- `experiments/run_structured_interface_micro_controls.py`  
  Fine-grained answer-interface micro-controls.

- `experiments/run_answer_postprocess_controls.py`  
  Prompt and answer-postprocessing controls.

- `experiments/run_structured_interface_confirm.py`  
  Confirmation run for the best structured-interface configuration.

- `experiments/run_hyperparam_sensitivity.py`  
  Sensitivity sweeps for the main weighting and temperature parameters.

- `experiments/run_error_taxonomy.py`  
  Rule-based error taxonomy analysis.

- `experiments/run_bootstrap_ci.py`  
  Bootstrap confidence intervals for official EM/F1 result files.

- `experiments/run_dataset_structure_stats.py`  
  Structural statistics for local HyperRAG graphs.

- `experiments/check_hypergraph_build.py`  
  Build-health checker for graph indices.

- `experiments/run_hybrid_ablation.py`  
  Hybrid retrieval ablation.

- `experiments/run_entropy_ablation.py`  
  Entropy-on vs entropy-off ablation.

- `experiments/run_query_mode_baselines.py`  
  Evaluation harness for reusable library query modes.

- `experiments/generate_benchmark_report.py`  
  Markdown report generator for experiment outputs.

### Data preparation and graph construction

- `experiments/hotpotqa_prepare.py`
- `experiments/2wiki_prepare.py`
- `experiments/musique_prepare.py`
- `experiments/build_hotpotqa_graph.py`
- `experiments/build_2wiki_graph.py`
- `experiments/build_musique_graph.py`

### Additional cross-dataset utility

- `experiments/run_musique_title_fallback_probe.py`  
  Retrieval-oriented MuSiQue probe kept as a supporting utility for cross-dataset analysis.

## Reproduction helpers

The `reproduce/` directory contains shell and merge scripts for chunked evaluation on larger query slices, including:

- `run_hotpotqa_1000_chunked.sh`
- `run_hotpotqa_matched_budget_chunked.sh`
- `run_hotpotqa_same_retrieval_ablation_chunked.sh`
- `run_hotpotqa_300_colbert_budget1800_chunked.sh`
- `run_2wiki_boundary_chunked.sh`

These scripts default to writing outputs under `/tmp` and assume that the required datasets and graph indices are already prepared.

## Examples and tools

- `examples/hyperrag_demo.py`  
  Small end-to-end example using mock text input.

- `examples/mock_data.txt`  
  Sample text used by the demo.

- `tools/check_ollama.sh`  
  Simple Ollama connectivity check driven by `OLLAMA_HOST`.

## Quick start

1. Copy the configuration template:

```bash
cp my_config.example.py my_config.py
```

2. Edit `my_config.py` with your own LLM and embedding endpoints.

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Prepare the benchmark data and graph indices.

5. Run the desired experiment from the repository root.

If you are starting from the paper's main tables, the most direct path is:

1. Read `DATASETS.md`
2. Follow `REPRODUCE.md`
3. Start with `experiments/run_compression_baselines.py`

## What is intentionally omitted

This release excludes:

- manuscript drafts and revision notes
- local reports and planning files
- local caches and vector indices
- API keys and private configuration
- benchmark outputs and result snapshots
- unrelated service code and exploratory utilities

## Notes

- This package is intentionally compact and paper-focused.
- It does **not** include benchmark datasets, built graph stores, or final result caches.
- Some scripts assume OpenAI-compatible LLM and embedding endpoints, but the configuration file is easy to adapt.
- If you only want to reproduce the main comparison tables, start from `experiments/run_compression_baselines.py` and the scripts under `reproduce/`.
- Some utility scripts are included to make the release less brittle and easier to extend, but they are not all required for the paper's primary tables.
