#!/bin/bash
set -euo pipefail

export API_PROVIDER="${API_PROVIDER:-qwen}"
export OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434/v1}"
export OLLAMA_EMB_BASE_URL="${OLLAMA_EMB_BASE_URL:-http://127.0.0.1:11434/v1}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUERIES="${QUERIES:-$ROOT/benchmark/hotpotqa_distractor_1000/queries.jsonl}"
GRAPH_DIR="${GRAPH_DIR:-/tmp/hyperdistill_hotpotqa_graph_1000}"
OUT_ROOT="${OUT_ROOT:-/tmp/hyperdistill_hotpotqa_colbert_budget1800_chunks}"
TOTAL_QUERIES="${TOTAL_QUERIES:-300}"
CHUNK_SIZE="${CHUNK_SIZE:-100}"
CONCURRENCY="${CONCURRENCY:-10}"
VARIANT="colbert_rerank"
PROMPT_TOKEN_CAP="${PROMPT_TOKEN_CAP:-1800}"
STATUS_FILE="$OUT_ROOT/status.json"

mkdir -p "$OUT_ROOT"
cd "$ROOT"

python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
if not p.exists():
    p.write_text(json.dumps({
        "variant": r"$VARIANT",
        "completed": [],
        "last_chunk": "",
        "status": "running",
        "concurrency": int(r"$CONCURRENCY"),
        "total_queries": int(r"$TOTAL_QUERIES"),
        "chunk_size": int(r"$CHUNK_SIZE"),
        "prompt_token_cap": int(r"$PROMPT_TOKEN_CAP"),
    }, indent=2))
PY

update_status() {
  local chunk="$1"
  python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
obj = json.loads(p.read_text()) if p.exists() else {}
completed = set(obj.get("completed", []))
completed.add(r"$chunk")
obj["completed"] = sorted(completed)
obj["last_chunk"] = r"$chunk"
obj["status"] = "running"
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
PY
}

finish_status() {
  python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
obj = json.loads(p.read_text()) if p.exists() else {}
obj["status"] = "completed"
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
PY
}

run_chunk() {
  local start="$1"
  local end=$(( start + CHUNK_SIZE - 1 ))
  if (( end >= TOTAL_QUERIES )); then end=$(( TOTAL_QUERIES - 1 )); fi
  local tag
  tag=$(printf "%03d_%03d" "$start" "$end")
  local out_dir="$OUT_ROOT/${VARIANT}_${tag}"
  local log_file="$out_dir/run.log"

  mkdir -p "$out_dir"
  if [[ -f "$out_dir/comparison.json" ]]; then
    echo "[skip] $VARIANT $tag"
    update_status "$tag"
    return 0
  fi

  echo "[run] $VARIANT $tag"
  python experiments/run_compression_baselines.py \
    --dataset hotpotqa \
    --queries "$QUERIES" \
    --graph_dir "$GRAPH_DIR" \
    --start_index "$start" \
    --max_queries "$CHUNK_SIZE" \
    --concurrency "$CONCURRENCY" \
    --variants "$VARIANT" \
    --prompt_token_cap "$PROMPT_TOKEN_CAP" \
    --output_dir "$out_dir" \
    2>&1 | tee "$log_file"

  [[ -f "$out_dir/comparison.json" ]] || { echo "[fail] missing comparison.json for $tag"; exit 1; }
  update_status "$tag"
  python "$ROOT/reproduce/merge_hotpotqa_variant_chunks.py" \
    --root "$OUT_ROOT" \
    --variant "$VARIANT" \
    --out "$OUT_ROOT/${VARIANT}_merged_summary.json" >/dev/null 2>&1 || true
}

start=0
while (( start < TOTAL_QUERIES )); do
  run_chunk "$start"
  start=$(( start + CHUNK_SIZE ))
done

python "$ROOT/reproduce/merge_hotpotqa_variant_chunks.py" \
  --root "$OUT_ROOT" \
  --variant "$VARIANT" \
  --out "$OUT_ROOT/${VARIANT}_merged_summary.json" | tee "$OUT_ROOT/merge.log"
finish_status
echo "[done] ColBERT-style 300-query budget-1800 chunked run complete"
