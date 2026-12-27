#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch.yaml"
OUTPUT_DIR="outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_full_1epoch"
TRAIN_FILE="data/sft/direct_json_v2/train_chat.jsonl"
DEV_FILE="data/sft/direct_json_v2/dev_chat.jsonl"

cd "$PROJECT_DIR"
mkdir -p outputs/logs
mkdir -p "$OUTPUT_DIR"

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

python - <<'PY'
import sys
from pathlib import Path

import yaml

config_path = Path("configs/mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch.yaml")
train_file = Path("data/sft/direct_json_v2/train_chat.jsonl")
dev_file = Path("data/sft/direct_json_v2/dev_chat.jsonl")
expected_output_dir = "outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_full_1epoch"

if not config_path.exists():
    print(f"ERROR: corrected full Mistral YAML not found: {config_path}", file=sys.stderr)
    sys.exit(1)
if not train_file.exists():
    print(f"ERROR: training JSONL not found: {train_file}", file=sys.stderr)
    sys.exit(1)
if not dev_file.exists():
    print(f"ERROR: dev JSONL not found: {dev_file}", file=sys.stderr)
    sys.exit(1)

train_rows = sum(1 for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip())
dev_rows = sum(1 for line in dev_file.read_text(encoding="utf-8").splitlines() if line.strip())
if train_rows != 2855:
    print(f"ERROR: expected 2855 non-empty training rows, found {train_rows}", file=sys.stderr)
    sys.exit(1)
if dev_rows != 317:
    print(f"ERROR: expected 317 non-empty dev rows, found {dev_rows}", file=sys.stderr)
    sys.exit(1)

config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
for key in ["max_train_samples", "max_eval_samples", "max_steps", "resume_from_checkpoint"]:
    if config.get(key) is not None:
        print(f"ERROR: expected {key}=null for full run, found {config.get(key)!r}", file=sys.stderr)
        sys.exit(1)
if config.get("validate_only") is not False:
    print(f"ERROR: expected validate_only=false, found {config.get('validate_only')!r}", file=sys.stderr)
    sys.exit(1)
if config.get("output_dir") != expected_output_dir:
    print(f"ERROR: output_dir mismatch: {config.get('output_dir')!r}", file=sys.stderr)
    sys.exit(1)
if config.get("output_dir") in {
    "outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_full_1epoch",
    "outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_smoke",
}:
    print(f"ERROR: output_dir points at a previous Mistral run: {config.get('output_dir')}", file=sys.stderr)
    sys.exit(1)
if config.get("training_chat_template") != "mistral":
    print(f"ERROR: training_chat_template must be mistral, found {config.get('training_chat_template')!r}", file=sys.stderr)
    sys.exit(1)
if config.get("response_template") != "[/INST]":
    print(f"ERROR: response_template must be [/INST], found {config.get('response_template')!r}", file=sys.stderr)
    sys.exit(1)

print("Preflight config/data checks passed.")
print("Training rows:", train_rows)
print("Dev rows:", dev_rows)
print("Output directory:", config["output_dir"])
print("Training chat template:", config["training_chat_template"])
print("Response template:", config["response_template"])
print("Expected optimiser steps: 357")
PY

python scripts/check_mistral_full_dataset_response_preservation.py

if [ -d "$OUTPUT_DIR/final_adapter" ]; then
  echo "ERROR: final_adapter already exists in corrected full output directory: $OUTPUT_DIR/final_adapter" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not found on PATH."
fi

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available inside this job. Refusing to run Mistral truncation-fixed full training on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python scripts/train_lora_sft.py \
  --config "$CONFIG_PATH"

echo "Mistral-7B-Instruct-v0.3 truncation-fixed LoRA-SFT full 1-epoch training job completed at $(date)"
