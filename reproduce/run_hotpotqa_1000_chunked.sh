#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

QUERIES="${QUERIES:-$ROOT/benchmark/hotpotqa_distractor_1000/queries.jsonl}"
GRAPH_DIR="${GRAPH_DIR:-/tmp/hyperdistill_hotpotqa_graph_1000}"
OUT_ROOT="${OUT_ROOT:-/tmp/hyperdistill_hotpotqa_same_subgraph_1000_chunks}"

DATASET="${DATASET:-hotpotqa}"
TOTAL_QUERIES="${TOTAL_QUERIES:-1000}"
CHUNK_SIZE="${CHUNK_SIZE:-100}"
CONCURRENCY="${CONCURRENCY:-10}"
VARIANTS="${VARIANTS:-semantic_topk,entrorag}"

API_PROVIDER_VALUE="${API_PROVIDER_VALUE:-qwen}"
OLLAMA_BASE_URL_VALUE="${OLLAMA_BASE_URL_VALUE:-http://127.0.0.1:11434/v1}"
OLLAMA_EMB_BASE_URL_VALUE="${OLLAMA_EMB_BASE_URL_VALUE:-http://127.0.0.1:11434/v1}"

export API_PROVIDER="$API_PROVIDER_VALUE"
export OLLAMA_BASE_URL="$OLLAMA_BASE_URL_VALUE"
export OLLAMA_EMB_BASE_URL="$OLLAMA_EMB_BASE_URL_VALUE"

cd "$ROOT"

echo "========================================"
echo "Chunked compression runner"
echo "ROOT:         $ROOT"
echo "DATASET:      $DATASET"
echo "QUERIES:      $QUERIES"
echo "GRAPH_DIR:    $GRAPH_DIR"
echo "OUT_ROOT:     $OUT_ROOT"
echo "TOTAL:        $TOTAL_QUERIES"
echo "CHUNK_SIZE:   $CHUNK_SIZE"
echo "CONCURRENCY:  $CONCURRENCY"
echo "VARIANTS:     $VARIANTS"
echo "========================================"

mkdir -p "$OUT_ROOT"

IFS=',' read -r -a variant_array <<< "$VARIANTS"

run_chunk() {
  local variant="$1"
  local start="$2"
  local end="$3"
  local out_dir="$OUT_ROOT/${variant}_$(printf '%03d' "$start")_$(printf '%03d' "$end")"

  if [[ -f "$out_dir/comparison.json" ]]; then
    echo "[skip] $variant $start-$end already finished: $out_dir"
    return 0
  fi

  echo "[run ] $variant $start-$end -> $out_dir"

  python experiments/run_compression_baselines.py \
    --dataset "$DATASET" \
    --queries "$QUERIES" \
    --graph_dir "$GRAPH_DIR" \
    --start_index "$start" \
    --max_queries "$CHUNK_SIZE" \
    --concurrency "$CONCURRENCY" \
    --variants "$variant" \
    --output_dir "$out_dir"

  echo "[done] $variant $start-$end"
}

for variant in "${variant_array[@]}"; do
  start=0
  while [[ "$start" -lt "$TOTAL_QUERIES" ]]; do
    end=$((start + CHUNK_SIZE - 1))
    if [[ "$end" -ge "$TOTAL_QUERIES" ]]; then
      end=$((TOTAL_QUERIES - 1))
    fi
    run_chunk "$variant" "$start" "$end"
    start=$((start + CHUNK_SIZE))
  done
done

echo "All requested chunks submitted sequentially."
