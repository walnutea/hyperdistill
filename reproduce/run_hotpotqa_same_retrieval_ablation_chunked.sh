#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${OUT_ROOT:-/tmp/hyperdistill_hotpotqa_same_retrieval}"
QUERIES="${QUERIES:-$ROOT/benchmark/hotpotqa_distractor_1000/queries.jsonl}"
GRAPH_DIR="${GRAPH_DIR:-/tmp/hyperdistill_hotpotqa_graph_1000}"
TOTAL_QUERIES="${TOTAL_QUERIES:-300}"
CHUNK_SIZE="${CHUNK_SIZE:-100}"
CONCURRENCY="${CONCURRENCY:-10}"
STATUS_FILE="$OUT_ROOT/status.json"

mkdir -p "$OUT_ROOT"

python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
if not p.exists():
    p.write_text(json.dumps({
        "mode": "same_retrieval_ablation",
        "completed": [],
        "last_chunk": "",
        "status": "running"
    }, indent=2))
PY

for ((start=0; start<TOTAL_QUERIES; start+=CHUNK_SIZE)); do
  end=$((start + CHUNK_SIZE - 1))
  if (( end >= TOTAL_QUERIES )); then end=$((TOTAL_QUERIES - 1)); fi
  chunk="$(printf '%03d_%03d' "$start" "$end")"
  out_dir="$OUT_ROOT/ablation_${chunk}"
  log_file="$out_dir/run.log"
  mkdir -p "$out_dir"

  if [[ -f "$out_dir/module_ablation_summary.json" ]]; then
    echo "[skip] ablation $chunk"
    continue
  fi

  echo "[run] ablation $chunk"
  python -u "$ROOT/experiments/run_module_ablation.py" \
    --dataset hotpotqa \
    --queries "$QUERIES" \
    --graph_dir "$GRAPH_DIR" \
    --output_dir "$out_dir" \
    --start_index "$start" \
    --max_queries "$CHUNK_SIZE" \
    --concurrency "$CONCURRENCY" \
    2>&1 | tee "$log_file"

  python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
obj = json.loads(p.read_text())
completed = set(obj.get("completed", []))
completed.add(r"$chunk")
obj["completed"] = sorted(completed)
obj["last_chunk"] = r"$chunk"
obj["status"] = "running"
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
PY
 done

python "$ROOT/reproduce/merge_module_ablation_chunks.py" \
  --root "$OUT_ROOT" \
  --out "$OUT_ROOT/module_ablation_merged_summary.json" >/dev/null

python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
obj = json.loads(p.read_text())
obj["status"] = "completed"
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
PY

echo "[done] same-retrieval ablation run complete"
