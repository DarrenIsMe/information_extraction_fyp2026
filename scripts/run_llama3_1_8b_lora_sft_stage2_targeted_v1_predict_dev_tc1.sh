#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH="outputs/llama3_1_8b_lora_sft_stage2/targeted_v1_1epoch_lr5e5/final_adapter"
SFT_DEV_JSONL="data/sft/direct_json_v2/dev_chat.jsonl"
PROCESSED_DEV_DIR="outputs/llama3_1_8b_lora_sft_stage2_eval/targeted_v1_1epoch_lr5e5_dev/dev_inference_inputs/llama_sft_dev_processed"
OUTPUT_DIR="outputs/llama3_1_8b_lora_sft_stage2_eval/targeted_v1_1epoch_lr5e5_dev"
RUN_NAME="llama3_1_8b_lora_sft_stage2_targeted_v1_1epoch_lr5e5_sft_dev_full"
STAGE1_OUTPUT_DIR="outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$PROCESSED_DEV_DIR" "$OUTPUT_DIR"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Base model: $BASE_MODEL"
echo "Adapter path: $ADAPTER_PATH"
echo "Output directory: $OUTPUT_DIR"
echo "Run name: $RUN_NAME"

# Activate the research environment before launching.


echo "which python: $(which python)"
python - <<'PY'
import importlib.metadata as metadata
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version.replace("\n", " "))
for package in ["torch", "transformers", "peft", "bitsandbytes", "tokenizers", "pandas"]:
    try:
        print(f"{package} version:", metadata.version(package))
    except metadata.PackageNotFoundError:
        print(f"{package} version: NOT INSTALLED")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not found on PATH."
fi

python - <<'PY'
import sys
from pathlib import Path

import torch

adapter_path = Path("outputs/llama3_1_8b_lora_sft_stage2/targeted_v1_1epoch_lr5e5/final_adapter")
dev_jsonl = Path("data/sft/direct_json_v2/dev_chat.jsonl")
output_dir = Path("outputs/llama3_1_8b_lora_sft_stage2_eval/targeted_v1_1epoch_lr5e5_dev")
stage1_output_dir = Path("outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256")

def count_jsonl(path):
    return sum(1 for line in path.open("r", encoding="utf-8") if line.strip())

if not adapter_path.exists():
    print(f"ERROR: Stage-2 adapter not found: {adapter_path}", file=sys.stderr)
    sys.exit(1)
if not dev_jsonl.exists():
    print(f"ERROR: DEV source not found: {dev_jsonl}", file=sys.stderr)
    sys.exit(1)
dev_rows = count_jsonl(dev_jsonl)
if dev_rows != 317:
    print(f"ERROR: DEV rows = {dev_rows}; expected 317.", file=sys.stderr)
    sys.exit(1)
if output_dir == stage1_output_dir or str(output_dir).startswith(str(stage1_output_dir) + "/"):
    print(f"ERROR: Stage-2 output would overwrite Stage-1 output: {output_dir}", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("ERROR: CUDA is not available. Refusing CPU inference.", file=sys.stderr)
    sys.exit(1)

print("Preflight passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
PY

python - <<'PY'
import csv
import json
from pathlib import Path

from src.evaluate import EVAL_FIELDS, parse_json_safely

source_path = Path("data/sft/direct_json_v2/dev_chat.jsonl")
output_dir = Path("outputs/llama3_1_8b_lora_sft_stage2_eval/targeted_v1_1epoch_lr5e5_dev/dev_inference_inputs/llama_sft_dev_processed")
output_dir.mkdir(parents=True, exist_ok=True)

def article_text_from_messages(messages):
    user_messages = [message for message in messages if message.get("role") == "user"]
    if not user_messages:
        raise ValueError("No user message found.")
    content = user_messages[-1].get("content", "")
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start >= 0 and end > start:
        return content[start + len(marker):end]
    return content

rows = []
with source_path.open("r", encoding="utf-8") as handle:
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record["messages"]
        assistant = [message for message in messages if message.get("role") == "assistant"][-1]
        labels = parse_json_safely(assistant.get("content", ""))
        if labels is None:
            raise ValueError(f"{source_path}:{line_number} assistant JSON could not be parsed.")
        row = {"docid": str(record["docid"]), "text": article_text_from_messages(messages)}
        for field in EVAL_FIELDS:
            row[field] = str(labels.get(field, ""))
        rows.append(row)

if len(rows) != 317:
    raise SystemExit(f"ERROR: Expected 317 SFT dev rows, found {len(rows)}.")
if len({row["docid"] for row in rows}) != 317:
    raise SystemExit("ERROR: SFT dev rows do not contain 317 unique docids.")

labelled_columns = ["docid", "text", *EVAL_FIELDS]
test_columns = ["docid", "text"]
for filename in ["train.csv", "validation.csv"]:
    with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=labelled_columns)
        writer.writeheader()
        writer.writerows(rows)
with (output_dir / "test_unlabelled.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=test_columns)
    writer.writeheader()
    writer.writerows({column: row[column] for column in test_columns} for row in rows)

print(f"Wrote processed SFT dev view with {len(rows)} rows to {output_dir}")
PY

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --processed_dir "$PROCESSED_DEV_DIR" \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --missing_value N/A

echo "LLaMA Stage-2 targeted V1 full DEV inference completed at $(date)"
