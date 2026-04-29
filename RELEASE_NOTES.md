# Release Notes

This public package is a curated paper release for:

**HyperDistill: Structure-Aware Budgeted Evidence Distillation for Hypergraph Multi-Hop Question Answering**

## Scope of this release

The package is intended to support:

- inspection of the core HyperDistill implementation
- reproduction of the paper's main HotpotQA comparison protocols
- reproduction of the cross-dataset and full-pipeline boundary probes
- follow-up analysis using the included ablation and diagnostic scripts

## What was deliberately kept

- the main `hyperrag/` library code
- paper-facing experiment entrypoints
- chunked reproduction helpers
- supporting analysis and diagnostic utilities
- a lightweight example and environment check script

## What was deliberately removed

- manuscript drafting artifacts
- local planning files
- benchmark caches and built graph stores
- result snapshots from the authors' environment
- private paths, private host settings, and local machine assumptions
- unrelated service code and exploratory repository content

## Practical expectation

This is **not** a turnkey one-command artifact. It is a cleaned and documented research release that preserves the code paths most relevant to the paper while avoiding unnecessary repository bulk.
