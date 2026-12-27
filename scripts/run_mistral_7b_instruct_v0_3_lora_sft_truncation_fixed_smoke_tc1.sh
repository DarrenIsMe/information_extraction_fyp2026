#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_smoke.yaml"
OUTPUT_DIR="outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_smoke"
SELECTED_TRAIN_FILE="$OUTPUT_DIR/smoke_selection/train_chat_truncation_fixed_smoke.jsonl"
SELECTED_DEV_FILE="$OUTPUT_DIR/smoke_selection/dev_chat_truncation_fixed_smoke.jsonl"

cd "$PROJECT_DIR"
mkdir -p outputs/logs
mkdir -p "$OUTPUT_DIR/smoke_selection"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Config path: $CONFIG_PATH"
echo "Output directory: $OUTPUT_DIR"

# Activate the research environment before launching.


echo "which python: $(which python)"
python - <<'PY'
import importlib.metadata as metadata
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version.replace("\n", " "))

for package in ["torch", "transformers", "trl", "peft", "bitsandbytes", "tokenizers"]:
    try:
        print(f"{package} version:", metadata.version(package))
    except metadata.PackageNotFoundError:
        print(f"{package} version: NOT INSTALLED")
PY

python scripts/check_mistral_full_dataset_response_preservation.py --allow_download

python - <<'PY'
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from scripts.train_lora_sft import format_mistral_completion_collator_text, read_jsonl

model_name = "mistralai/Mistral-7B-Instruct-v0.3"
max_seq_length = 4096
response_template = "[/INST]"
train_file = Path("data/sft/direct_json_v2/train_chat.jsonl")
dev_file = Path("data/sft/direct_json_v2/dev_chat.jsonl")
selected_train_file = Path("outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_smoke/smoke_selection/train_chat_truncation_fixed_smoke.jsonl")
selected_dev_file = Path("outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_smoke/smoke_selection/dev_chat_truncation_fixed_smoke.jsonl")

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def select_rows(path, target_count):
    rows = read_jsonl(path)
    overlength_indices = []
    for index, row in enumerate(rows):
        formatted = format_mistral_completion_collator_text(
            messages=row["messages"],
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            response_template=response_template,
        )
        if formatted["original_length"] > max_seq_length:
            overlength_indices.append(index)
    if not overlength_indices:
        print(f"ERROR: no originally overlength examples found in {path}", file=sys.stderr)
        sys.exit(1)

    selected_indices = list(range(min(target_count, len(rows))))
    chosen_overlength = overlength_indices[0]
    if chosen_overlength not in selected_indices:
        selected_indices[-1] = chosen_overlength
    selected_indices = sorted(set(selected_indices))
    if len(selected_indices) != target_count:
        print(f"ERROR: selected {len(selected_indices)} rows, expected {target_count}", file=sys.stderr)
        sys.exit(1)
    return rows, selected_indices, overlength_indices

train_rows, train_selected, train_overlength = select_rows(train_file, 32)
dev_rows, dev_selected, dev_overlength = select_rows(dev_file, 16)

selected_train_file.parent.mkdir(parents=True, exist_ok=True)
selected_train_file.write_text(
    "".join(json.dumps(train_rows[index], ensure_ascii=False) + "\n" for index in train_selected),
    encoding="utf-8",
)
selected_dev_file.write_text(
    "".join(json.dumps(dev_rows[index], ensure_ascii=False) + "\n" for index in dev_selected),
    encoding="utf-8",
)

print("Created truncation-fixed smoke selection files.")
print("Train selected rows:", len(train_selected))
print("Dev selected rows:", len(dev_selected))
print("Train originally overlength line numbers:", [index + 1 for index in train_overlength])
print("Dev originally overlength line numbers:", [index + 1 for index in dev_overlength])
print("Included train overlength line:", train_overlength[0] + 1)
print("Included dev overlength line:", dev_overlength[0] + 1)
print("Selected train file:", selected_train_file)
print("Selected dev file:", selected_dev_file)
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not found on PATH."
fi

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available inside this job. Refusing to run Mistral truncation-fixed smoke training on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python scripts/train_lora_sft.py \
  --config "$CONFIG_PATH" \
  --train_file "$SELECTED_TRAIN_FILE" \
  --dev_file "$SELECTED_DEV_FILE"

echo "Mistral-7B-Instruct-v0.3 truncation-fixed LoRA-SFT smoke training job completed at $(date)"
