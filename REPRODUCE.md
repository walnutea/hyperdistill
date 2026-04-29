# Reproduction Notes

This document gives a paper-oriented reproduction path for the curated HyperDistill release package.

## 1. Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

Create the runtime config:

```bash
cp my_config.example.py my_config.py
```

Then edit `my_config.py` with your own LLM and embedding endpoints.

## 2. Prepare benchmark data

The release does **not** include benchmark datasets. After downloading the datasets yourself, prepare the paper-facing JSONL files:

```bash
python experiments/hotpotqa_prepare.py
python experiments/2wiki_prepare.py
python experiments/musique_prepare.py
```

## 3. Build graph indices

Build the local HyperRAG graph stores:

```bash
python experiments/build_hotpotqa_graph.py
python experiments/build_2wiki_graph.py
python experiments/build_musique_graph.py
```

If needed, inspect a build directory with:

```bash
python experiments/check_hypergraph_build.py --build_dir data/hotpotqa_distractor_hypergraph
```

## 4. Main paper runs

### Controlled standalone distillation

```bash
python experiments/run_standalone_distillation_probe.py --dataset hotpotqa
```

### Same-subgraph and matched-budget comparison

```bash
python experiments/run_compression_baselines.py --dataset hotpotqa
```

For large-slice chunked reruns, use:

```bash
bash reproduce/run_hotpotqa_1000_chunked.sh
bash reproduce/run_hotpotqa_matched_budget_chunked.sh
```

### Cross-dataset boundary probe

```bash
python experiments/run_2wiki_experiment.py --dataset 2wiki
```

Or the chunked helper:

```bash
bash reproduce/run_2wiki_boundary_chunked.sh
```

### Full-pipeline boundary

```bash
python experiments/run_full_pipeline_control.py --dataset hotpotqa
python experiments/run_full_pipeline_interface_probe.py --dataset hotpotqa
```

## 5. Ablation and analysis

```bash
python experiments/run_module_ablation.py --dataset hotpotqa
python experiments/run_structured_interface_confirm.py --dataset hotpotqa
python experiments/run_hyperparam_sensitivity.py --dataset hotpotqa --graph_dir data/hotpotqa_distractor_hypergraph --output_dir outputs/sensitivity
python experiments/run_error_taxonomy.py --dataset hotpotqa
python experiments/run_bootstrap_ci.py --run_dir path/to/run_dir
```

Additional supporting analyses:

```bash
python experiments/run_query_mode_baselines.py --dataset hotpotqa
python experiments/run_hybrid_ablation.py --dataset hotpotqa
python experiments/run_entropy_ablation.py --dataset hotpotqa
python experiments/run_dataset_structure_stats.py --dataset hotpotqa
python experiments/generate_benchmark_report.py --results_dir path/to/results --queries benchmark/hotpotqa_distractor/queries.jsonl --corpus benchmark/hotpotqa_distractor/corpus.jsonl
```

## 6. Notes

- Many scripts write outputs under `benchmark/`, `outputs/`, or `/tmp` by default.
- The shell scripts under `reproduce/` are convenience runners for large query slices and assume the corresponding graph directories already exist.
- The release package is paper-focused; it does not ship result caches, built vector stores, or benchmark data files.
