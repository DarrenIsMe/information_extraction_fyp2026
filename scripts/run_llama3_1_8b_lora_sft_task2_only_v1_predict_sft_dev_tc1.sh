#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH="outputs/task2_only_v1/llama_1epoch/final_adapter"
SOURCE_DEV="data/sft/direct_json_v2/dev_chat.jsonl"
PROCESSED_DIR="outputs/task2_only_v1/dev_inference_input"
OUTPUT_DIR="outputs/task2_only_v1/llama_1epoch_eval/sft_dev"
RUN_NAME="llama3_1_8b_lora_sft_task2_only_v1_sft_dev"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$PROCESSED_DIR" "$OUTPUT_DIR"

export SOURCE_DEV PROCESSED_DIR ADAPTER_PATH OUTPUT_DIR RUN_NAME

python - <<'PY'
import csv
import json
import os
from pathlib import Path

from src.evaluate import EVAL_FIELDS, parse_json_safely

source = Path(os.environ["SOURCE_DEV"])
output = Path(os.environ["PROCESSED_DIR"])

def article_from_messages(messages):
    user = [message["content"] for message in messages if message.get("role") == "user"][-1]
    marker = 'Article:\n"""'
    start = user.find(marker)
    end = user.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError("Could not extract article from SFT dev prompt")
    return user[start + len(marker):end]

rows = []
with source.open("r", encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        record = json.loads(line)
        assistant = [m["content"] for m in record["messages"] if m.get("role") == "assistant"][-1]
        gold = parse_json_safely(assistant)
        if gold is None:
            raise ValueError(f"Invalid gold JSON for docid={record['docid']}")
        row = {"docid": str(record["docid"]), "text": article_from_messages(record["messages"])}
        row.update({field: str(gold[field]) for field in EVAL_FIELDS})
        rows.append(row)
if len(rows) != 317 or len({row["docid"] for row in rows}) != 317:
    raise SystemExit("ERROR: expected exactly 317 unique SFT dev examples.")
columns = ["docid", "text", *EVAL_FIELDS]
for filename in ("train.csv", "validation.csv"):
    with (output / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
with (output / "test_unlabelled.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["docid", "text"])
    writer.writeheader()
    writer.writerows({"docid": row["docid"], "text": row["text"]} for row in rows)
print("Prepared exact 317-example SFT dev inference view.")
PY

if [[ ! -f "$ADAPTER_PATH/adapter_config.json" ]]; then
  echo "ERROR: frozen Task-2 adapter is missing." >&2
  exit 1
fi

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --processed_dir "$PROCESSED_DIR" \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --missing_value N/A \
  --output_schema task2_only_v1 \
  --no-resume

python - <<'PY'
import json
import os
from pathlib import Path
import pandas as pd

output = Path(os.environ["OUTPUT_DIR"])
run_name = os.environ["RUN_NAME"]
predictions = pd.read_csv(output / f"{run_name}_predictions.csv", dtype=str, keep_default_na=False)
with (output / "run_summary.json").open("r", encoding="utf-8") as handle:
    summary = json.load(handle)
if len(predictions) != 317 or predictions["docid"].nunique() != 317:
    raise SystemExit("ERROR: incomplete Task-2 SFT dev predictions.")
if summary.get("output_schema") != "task2_only_v1" or summary.get("n_evaluated_examples") != 317:
    raise SystemExit("ERROR: SFT dev run summary failed Task-2 controls.")
print("SUCCESS: evaluated all 317 SFT dev examples.")
PY
