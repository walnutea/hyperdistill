#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${OUT_ROOT:-/tmp/hyperdistill_2wiki_boundary_100_chunks}"
QUERIES="${QUERIES:-$ROOT/benchmark/2wiki/queries.jsonl}"
GRAPH_DIR="${GRAPH_DIR:-$ROOT/data/2wiki_hypergraph}"
TOTAL_QUERIES="${TOTAL_QUERIES:-100}"
CHUNK_SIZE="${CHUNK_SIZE:-25}"
CONCURRENCY="${CONCURRENCY:-10}"

export API_PROVIDER="${API_PROVIDER:-qwen}"
export OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434/v1}"
export OLLAMA_EMB_BASE_URL="${OLLAMA_EMB_BASE_URL:-http://127.0.0.1:11434/v1}"

mkdir -p "$OUT_ROOT"/slices

make_slice() {
  local start="$1"
  local count="$2"
  local out="$3"
  python - <<PY
from pathlib import Path
src = Path(r"$QUERIES").read_text(encoding="utf-8").splitlines()
start = $start
count = $count
Path(r"$out").write_text("\\n".join(src[start:start+count]) + "\\n", encoding="utf-8")
PY
}

run_chunk() {
  local start="$1"
  local end="$2"
  local count="$3"
  local name
  name=$(printf "chunk_%03d_%03d" "$start" "$end")
  local chunk_dir="$OUT_ROOT/$name"
  local slice="$OUT_ROOT/slices/${name}.jsonl"
  local log="$chunk_dir/run.log"

  mkdir -p "$chunk_dir"
  if [ -f "$chunk_dir/comparison.json" ] || [ -f "$chunk_dir/merged_summary.json" ]; then
    echo "[skip] $name"
    return
  fi

  make_slice "$start" "$count" "$slice"
  echo "[run] $name"
  python "$ROOT/experiments/run_standalone_distillation_probe.py" \
    --dataset 2wiki \
    --queries "$slice" \
    --graph_dir "$GRAPH_DIR" \
    --concurrency "$CONCURRENCY" \
    --output_dir "$chunk_dir" \
    2>&1 | tee "$log"

  latest=$(find "$chunk_dir" -maxdepth 1 -type d -name 'p0_2wiki_*' | sort | tail -n 1)
  if [ -n "${latest:-}" ]; then
    cp "$latest/comparison.json" "$chunk_dir/comparison.json"
    cp -R "$latest/baseline" "$chunk_dir/" || true
    cp -R "$latest/entrorag" "$chunk_dir/" || true
  fi
}

start=0
while [ "$start" -lt "$TOTAL_QUERIES" ]; do
  count="$CHUNK_SIZE"
  remaining=$((TOTAL_QUERIES - start))
  if [ "$remaining" -lt "$count" ]; then
    count="$remaining"
  fi
  end=$((start + count - 1))
  run_chunk "$start" "$end" "$count"
  start=$((end + 1))
done

python "$ROOT/reproduce/merge_boundary_chunks.py" "$OUT_ROOT"
echo "[done] $OUT_ROOT"
