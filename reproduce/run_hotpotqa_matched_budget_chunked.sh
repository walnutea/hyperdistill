#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${OUT_ROOT:-/tmp/hyperdistill_hotpotqa_matched_budget}"
QUERIES="${QUERIES:-$ROOT/benchmark/hotpotqa_distractor_1000/queries.jsonl}"
GRAPH_DIR="${GRAPH_DIR:-/tmp/hyperdistill_hotpotqa_graph_1000}"
TOTAL_QUERIES="${TOTAL_QUERIES:-300}"
CHUNK_SIZE="${CHUNK_SIZE:-100}"
CONCURRENCY="${CONCURRENCY:-1}"
PROMPT_TOKEN_CAP="${PROMPT_TOKEN_CAP:-1800}"
LLMLINGUA_MODEL="${LLMLINGUA_MODEL:-microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank}"
VARIANTS="${VARIANTS:-raw_flatten,semantic_topk,entrorag,llmlingua}"
STATUS_FILE="$OUT_ROOT/status.json"

mkdir -p "$OUT_ROOT"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
if not p.exists():
    p.write_text(json.dumps({
        "mode": "matched_budget",
        "completed": [],
        "last_chunk": "",
        "status": "running",
        "prompt_token_cap": int(r"$PROMPT_TOKEN_CAP"),
        "variants": r"$VARIANTS".split(',')
    }, indent=2))
PY

IFS=',' read -r -a variant_arr <<< "$VARIANTS"

for variant in "${variant_arr[@]}"; do
  variant="$(echo "$variant" | xargs)"
  for ((start=0; start<TOTAL_QUERIES; start+=CHUNK_SIZE)); do
    end=$((start + CHUNK_SIZE - 1))
    if (( end >= TOTAL_QUERIES )); then end=$((TOTAL_QUERIES - 1)); fi
    chunk="$(printf '%03d_%03d' "$start" "$end")"
    out_dir="$OUT_ROOT/${variant}_${chunk}"
    log_file="$out_dir/run.log"
    mkdir -p "$out_dir"

    if [[ -f "$out_dir/comparison.json" ]]; then
      echo "[skip] $variant $chunk"
      continue
    fi

    echo "[run] $variant $chunk"
    python -u "$ROOT/experiments/run_compression_baselines.py" \
      --dataset hotpotqa \
      --queries "$QUERIES" \
      --graph_dir "$GRAPH_DIR" \
      --start_index "$start" \
      --max_queries "$CHUNK_SIZE" \
      --concurrency "$CONCURRENCY" \
      --variants "$variant" \
      --llmlingua_target_tokens "$PROMPT_TOKEN_CAP" \
      --llmlingua_model "$LLMLINGUA_MODEL" \
      --prompt_token_cap "$PROMPT_TOKEN_CAP" \
      --output_dir "$out_dir" \
      2>&1 | tee "$log_file"

    python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
obj = json.loads(p.read_text())
completed = set(obj.get("completed", []))
completed.add(r"$variant:$chunk")
obj["completed"] = sorted(completed)
obj["last_chunk"] = r"$variant:$chunk"
obj["status"] = "running"
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
PY
  done

done

for variant in "${variant_arr[@]}"; do
  variant="$(echo "$variant" | xargs)"
  python "$ROOT/reproduce/merge_hotpotqa_variant_chunks.py" \
    --root "$OUT_ROOT" \
    --variant "$variant" \
    --out "$OUT_ROOT/${variant}_merged_summary.json" >/dev/null
 done

python - <<PY
import json
from pathlib import Path
p = Path(r"$STATUS_FILE")
obj = json.loads(p.read_text())
obj["status"] = "completed"
p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
PY

echo "[done] matched-budget run complete"
