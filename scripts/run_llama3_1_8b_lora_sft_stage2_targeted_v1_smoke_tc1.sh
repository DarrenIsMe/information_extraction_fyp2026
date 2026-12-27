#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/llama3_1_8b_lora_sft_stage2_targeted_v1_smoke.yaml"
STAGE2_TRAIN_FILE="data/sft/stage2_targeted_v1/stage2_train_chat.jsonl"
DEV_FILE="data/sft/direct_json_v2/dev_chat.jsonl"
INITIAL_ADAPTER_PATH="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter"
OUTPUT_DIR="outputs/llama3_1_8b_lora_sft_stage2/targeted_v1_smoke_lr5e5"
STAGE1_OUTPUT_DIR="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Config: $CONFIG_PATH"
echo "Initial adapter: $INITIAL_ADAPTER_PATH"
echo "Output directory: $OUTPUT_DIR"

# Activate the research environment before launching.


echo "which python: $(which python)"
python - <<'PY'
import importlib.metadata as metadata
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version.replace("\n", " "))
for package in ["torch", "transformers", "trl", "peft", "bitsandbytes", "tokenizers", "datasets", "PyYAML"]:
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
import json
import math
import sys
from pathlib import Path

import torch
import yaml

config_path = Path("configs/llama3_1_8b_lora_sft_stage2_targeted_v1_smoke.yaml")
stage2_train = Path("data/sft/stage2_targeted_v1/stage2_train_chat.jsonl")
dev_file = Path("data/sft/direct_json_v2/dev_chat.jsonl")
initial_adapter = Path("outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter")
output_dir = Path("outputs/llama3_1_8b_lora_sft_stage2/targeted_v1_smoke_lr5e5")
stage1_output = Path("outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch")

def count_jsonl(path):
    return sum(1 for line in path.open("r", encoding="utf-8") if line.strip())

for path in [config_path, stage2_train, dev_file, initial_adapter]:
    if not path.exists():
        print(f"ERROR: Required path not found: {path}", file=sys.stderr)
        sys.exit(1)

train_rows = count_jsonl(stage2_train)
dev_rows = count_jsonl(dev_file)
if train_rows != 1471:
    print(f"ERROR: Stage-2 training rows = {train_rows}; expected 1471.", file=sys.stderr)
    sys.exit(1)
if dev_rows != 317:
    print(f"ERROR: DEV rows = {dev_rows}; expected 317.", file=sys.stderr)
    sys.exit(1)
if output_dir == stage1_output or str(output_dir).startswith(str(stage1_output) + "/"):
    print(f"ERROR: Smoke output points inside completed Stage-1 output: {output_dir}", file=sys.stderr)
    sys.exit(1)
if (output_dir / "final_adapter").exists():
    print(f"ERROR: Smoke output already contains final_adapter: {output_dir / 'final_adapter'}", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("ERROR: CUDA is not available. Refusing CPU Stage-2 smoke training.", file=sys.stderr)
    sys.exit(1)

config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
checks = {
    "train_file": str(stage2_train),
    "dev_file": str(dev_file),
    "initial_adapter_path": str(initial_adapter),
    "output_dir": str(output_dir),
    "response_only_loss": True,
    "response_only_loss_method": "assistant_only",
    "training_chat_template": "llama3",
}
for key, expected in checks.items():
    if config.get(key) != expected:
        print(f"ERROR: Config {key}={config.get(key)!r}; expected {expected!r}.", file=sys.stderr)
        sys.exit(1)
if config.get("max_train_samples") != 16 or config.get("max_eval_samples") != 8 or config.get("max_steps") != 2:
    print("ERROR: Smoke limits are not max_train_samples=16, max_eval_samples=8, max_steps=2.", file=sys.stderr)
    sys.exit(1)

print("Preflight passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python scripts/train_lora_sft.py \
  --config "$CONFIG_PATH"

python - <<'PY'
import json
import math
import sys
from pathlib import Path

output_dir = Path("outputs/llama3_1_8b_lora_sft_stage2/targeted_v1_smoke_lr5e5")
summary_path = output_dir / "run_summary.json"
train_metrics_path = output_dir / "training_metrics.json"
eval_metrics_path = output_dir / "eval_metrics.json"
final_adapter = output_dir / "final_adapter"

for path in [summary_path, train_metrics_path, eval_metrics_path, final_adapter]:
    if not path.exists():
        print(f"ERROR: Expected output missing after smoke: {path}", file=sys.stderr)
        sys.exit(1)

summary = json.loads(summary_path.read_text(encoding="utf-8"))
train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))
eval_metrics = json.loads(eval_metrics_path.read_text(encoding="utf-8"))

if not summary.get("initial_adapter_loaded"):
    print("ERROR: run_summary did not record initial_adapter_loaded=true.", file=sys.stderr)
    sys.exit(1)
if summary.get("initial_adapter_path") != "outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter":
    print("ERROR: run_summary initial_adapter_path mismatch.", file=sys.stderr)
    sys.exit(1)
if not summary.get("kbit_training_prepared"):
    print("ERROR: kbit_training_prepared was not true for this 4-bit Stage-2 continuation smoke.", file=sys.stderr)
    sys.exit(1)
if not summary.get("response_only_loss_requested"):
    print("ERROR: response_only_loss_requested was not true.", file=sys.stderr)
    sys.exit(1)
if summary.get("full_conversation_loss_used"):
    print("ERROR: full_conversation_loss_used was true; response-only loss was not active.", file=sys.stderr)
    sys.exit(1)
response_only_mechanisms = [
    name
    for name in ["assistant_only_loss_used", "completion_only_loss_used", "completion_collator_loss_used"]
    if summary.get(name)
]
if not response_only_mechanisms:
    print("ERROR: no valid response-only loss mechanism was active.", file=sys.stderr)
    sys.exit(1)
if summary.get("trainable_parameters", 0) <= 0 or summary.get("trainable_percentage", 0) <= 0:
    print("ERROR: no trainable adapter parameters recorded.", file=sys.stderr)
    sys.exit(1)
for label, metrics, key in [("train", train_metrics, "train_loss"), ("eval", eval_metrics, "eval_loss")]:
    value = metrics.get(key)
    if value is None or not math.isfinite(float(value)):
        print(f"ERROR: {label} loss is not finite: {value}", file=sys.stderr)
        sys.exit(1)

print("Response-only mechanism(s) used:", ", ".join(response_only_mechanisms))
print("Post-smoke checks passed: initial adapter loaded/trainable, k-bit prep active, response-only loss active, losses finite, final adapter saved.")
PY

echo "LLaMA Stage-2 targeted V1 smoke training job completed at $(date)"
