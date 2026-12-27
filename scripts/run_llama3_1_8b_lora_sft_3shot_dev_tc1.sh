#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter"
TRAIN_JSONL="data/sft/direct_json_v2/train_chat.jsonl"
DEV_JSONL="data/sft/direct_json_v2/dev_chat.jsonl"
FEWSHOT_CONFIG="configs/fewshot/llama3_1_8b_lora_sft_fixed_3shot_v1.json"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/llama3_1_8b_lora_sft_eval/fewshot_3shot_dev_v1}"
MAX_INPUT_TOKENS="${MAX_INPUT_TOKENS:-3072}"
RUN_TOKENIZER_PREFLIGHT_FOR_ALL_ARMS="${RUN_TOKENIZER_PREFLIGHT_FOR_ALL_ARMS:-0}"
REQUIRE_NO_TARGET_TRUNCATION="${REQUIRE_NO_TARGET_TRUNCATION:-0}"
EXPERIMENT_ARM="${EXPERIMENT_ARM:-}"

case "$EXPERIMENT_ARM" in
  zero_shot)
    OUTPUT_DIR="$OUTPUT_ROOT/zero_shot"
    RUN_NAME="llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_zero_shot"
    ;;
  three_shot)
    OUTPUT_DIR="$OUTPUT_ROOT/three_shot"
    RUN_NAME="llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_3shot"
    ;;
  *)
    echo "ERROR: set EXPERIMENT_ARM to zero_shot or three_shot." >&2
    exit 2
    ;;
esac

PROCESSED_DEV_DIR="$OUTPUT_DIR/processed_dev"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$PROCESSED_DEV_DIR" "$OUTPUT_DIR"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Experiment arm: $EXPERIMENT_ARM"
echo "Base model: $BASE_MODEL"
echo "Adapter path: $ADAPTER_PATH"
echo "SFT DEV source: $DEV_JSONL"
echo "Output directory: $OUTPUT_DIR"
echo "Maximum input tokens: $MAX_INPUT_TOKENS"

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

export ADAPTER_PATH TRAIN_JSONL DEV_JSONL FEWSHOT_CONFIG PROCESSED_DEV_DIR EXPERIMENT_ARM

python - <<'PY'
import csv
import json
import os
import sys
from pathlib import Path

import torch

from src.evaluate import EVAL_FIELDS, parse_json_safely

adapter_path = Path(os.environ["ADAPTER_PATH"])
train_path = Path(os.environ["TRAIN_JSONL"])
dev_path = Path(os.environ["DEV_JSONL"])
fewshot_path = Path(os.environ["FEWSHOT_CONFIG"])
output_dir = Path(os.environ["PROCESSED_DEV_DIR"])
experiment_arm = os.environ["EXPERIMENT_ARM"]

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available. Refusing CPU inference.", file=sys.stderr)
    raise SystemExit(1)
if not adapter_path.is_dir():
    raise SystemExit(f"ERROR: missing one-epoch adapter: {adapter_path}")
if not (adapter_path / "adapter_config.json").is_file():
    raise SystemExit("ERROR: adapter_config.json is missing from the one-epoch adapter.")
if not any(
    (adapter_path / name).is_file()
    for name in ("adapter_model.safetensors", "adapter_model.bin")
):
    raise SystemExit("ERROR: one-epoch adapter weights are missing.")

def article_text_from_messages(messages):
    user_messages = [message for message in messages if message.get("role") == "user"]
    if len(user_messages) != 1:
        raise ValueError("Expected exactly one user message.")
    content = user_messages[0].get("content", "")
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError("Could not locate article markers.")
    return content[start + len(marker):end]

rows = []
dev_docids = set()
with dev_path.open("r", encoding="utf-8") as handle:
    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record["messages"]
        assistant = [
            message for message in messages if message.get("role") == "assistant"
        ]
        if len(assistant) != 1:
            raise ValueError(f"{dev_path}:{line_number} must have one assistant message.")
        labels = parse_json_safely(assistant[0].get("content", ""))
        if labels is None or list(labels.keys()) != EVAL_FIELDS:
            raise ValueError(f"{dev_path}:{line_number} assistant JSON is invalid.")
        docid = str(record["docid"])
        row = {"docid": docid, "text": article_text_from_messages(messages)}
        row.update({field: str(labels[field]) for field in EVAL_FIELDS})
        rows.append(row)
        dev_docids.add(docid)

if len(rows) != 317 or len(dev_docids) != 317:
    raise SystemExit(
        f"ERROR: expected 317 SFT DEV rows/docids; found {len(rows)}/{len(dev_docids)}."
    )

train_docids = set()
with train_path.open("r", encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            train_docids.add(str(json.loads(line)["docid"]))
if len(train_docids) != 2855:
    raise SystemExit(f"ERROR: expected 2855 unique SFT train docids, found {len(train_docids)}.")
if train_docids & dev_docids:
    raise SystemExit("ERROR: SFT train and DEV docids overlap.")

if experiment_arm == "three_shot":
    if not fewshot_path.is_file():
        raise SystemExit(
            "ERROR: approved fixed three-shot config is missing. Review the candidate report "
            f"before creating: {fewshot_path}"
        )
    with fewshot_path.open("r", encoding="utf-8") as handle:
        fewshot = json.load(handle)
    if fewshot.get("source_split") not in {"train", "SFT train only"}:
        raise SystemExit("ERROR: few-shot config does not declare train-only provenance.")
    examples = fewshot.get("examples", [])
    if len(examples) != 3:
        raise SystemExit("ERROR: fixed few-shot config must contain exactly three examples.")
    demo_docids = [str(example.get("docid", "")) for example in examples]
    if len(set(demo_docids)) != 3 or not set(demo_docids) <= train_docids:
        raise SystemExit("ERROR: demonstration docids are not three distinct SFT train rows.")
    if set(demo_docids) & dev_docids:
        raise SystemExit("ERROR: demonstration docids overlap SFT DEV.")
    print("Approved train-only demonstration docids:", demo_docids)

labelled_columns = ["docid", "text", *EVAL_FIELDS]
test_columns = ["docid", "text"]
output_dir.mkdir(parents=True, exist_ok=True)
for filename in ("train.csv", "validation.csv"):
    with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=labelled_columns)
        writer.writeheader()
        writer.writerows(rows)
with (output_dir / "test_unlabelled.csv").open(
    "w", newline="", encoding="utf-8"
) as handle:
    writer = csv.DictWriter(handle, fieldnames=test_columns)
    writer.writeheader()
    writer.writerows({column: row[column] for column in test_columns} for row in rows)

print("CUDA device:", torch.cuda.get_device_name(0))
print(f"Prepared controlled SFT DEV view with {len(rows)} rows at {output_dir}")
print("Official FORCE validation used: False")
PY

PREDICT_COMMAND=(
  python scripts/predict_lora_sft.py
  --base_model "$BASE_MODEL"
  --adapter_path "$ADAPTER_PATH"
  --output_dir "$OUTPUT_DIR"
  --run_name "$RUN_NAME"
  --split validation
  --processed_dir "$PROCESSED_DEV_DIR"
  --max_new_tokens 256
  --max_input_tokens "$MAX_INPUT_TOKENS"
  --missing_value N/A
)

if [ "$EXPERIMENT_ARM" = "three_shot" ] || [ "$RUN_TOKENIZER_PREFLIGHT_FOR_ALL_ARMS" = "1" ]; then
  echo "Running exact tokenizer-only prompt-length audit before model inference."
  AUDIT_COMMAND=(
    python scripts/audit_fewshot_prompt_lengths.py
    --base_model "$BASE_MODEL"
    --adapter_path "$ADAPTER_PATH"
    --dev_jsonl "$DEV_JSONL"
    --fewshot_examples_json "$FEWSHOT_CONFIG"
    --max_input_tokens "$MAX_INPUT_TOKENS"
    --output_dir "$OUTPUT_ROOT/prompt_length_audit"
    --require_all_three_demonstrations_retained
  )
  if [ "$REQUIRE_NO_TARGET_TRUNCATION" = "1" ]; then
    AUDIT_COMMAND+=(--require_no_target_truncation)
  fi
  printf 'Audit command:'
  printf ' %q' "${AUDIT_COMMAND[@]}"
  printf '\n'
  "${AUDIT_COMMAND[@]}"
  echo "Exact tokenizer hard preflight passed; GPU inference may begin."
fi

if [ "$EXPERIMENT_ARM" = "three_shot" ]; then
  PREDICT_COMMAND+=(--fewshot_examples_json "$FEWSHOT_CONFIG")
fi

printf 'Prediction command:'
printf ' %q' "${PREDICT_COMMAND[@]}"
printf '\n'
"${PREDICT_COMMAND[@]}"

ZERO_PREDICTIONS="$OUTPUT_ROOT/zero_shot/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_zero_shot_predictions.csv"
THREE_PREDICTIONS="$OUTPUT_ROOT/three_shot/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_3shot_predictions.csv"

if [ -f "$ZERO_PREDICTIONS" ] && [ -f "$THREE_PREDICTIONS" ] && [ -f "$FEWSHOT_CONFIG" ]; then
  echo "Both controlled arms are complete; creating the DEV comparison."
  python scripts/compare_zero_vs_3shot_dev.py \
    --fewshot_examples_json "$FEWSHOT_CONFIG" \
    --zero_predictions "$ZERO_PREDICTIONS" \
    --three_predictions "$THREE_PREDICTIONS" \
    --output_dir "$OUTPUT_ROOT/comparison" \
    --expected_max_input_tokens "$MAX_INPUT_TOKENS"
else
  echo "The other controlled arm is not complete yet; comparison is deferred."
fi

echo "Llama 3.1 8B $EXPERIMENT_ARM SFT DEV inference completed at $(date)"
