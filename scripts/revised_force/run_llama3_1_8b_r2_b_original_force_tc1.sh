#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/revised_force/r2_weak_field_aux/llama3_1_8b_r2_b_original_force_response_only_1epoch.yaml"
BASELINE_CONFIG="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
TRAIN_FILE="data/sft/direct_json_v2/train_chat.jsonl"
DEV_FILE="data/sft/direct_json_v2/dev_chat.jsonl"
SUMMARY_FILE="data/revised_force/sft/r2_weak_field_aux/build_summary.json"
INITIAL_ADAPTER="outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_a_aux/final_adapter"
OUTPUT_DIR="outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_b_original_force"

cd "$PROJECT_DIR"
mkdir -p outputs/revised_force/analysis/logs "$OUTPUT_DIR"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Initial adapter: $INITIAL_ADAPTER"
echo "Output directory: $OUTPUT_DIR"

# Activate the research environment before launching.


python - <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

config_path = Path("configs/revised_force/r2_weak_field_aux/llama3_1_8b_r2_b_original_force_response_only_1epoch.yaml")
baseline_path = Path("configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml")
train_file = Path("data/sft/direct_json_v2/train_chat.jsonl")
dev_file = Path("data/sft/direct_json_v2/dev_chat.jsonl")
summary_path = Path("data/revised_force/sft/r2_weak_field_aux/build_summary.json")
initial_adapter = Path("outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_a_aux/final_adapter")
output_dir = Path("outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_b_original_force")

for path in [config_path, baseline_path, train_file, dev_file, summary_path, initial_adapter]:
    if not path.exists():
        print(f"ERROR: Required R2-B path not found: {path}", file=sys.stderr)
        sys.exit(1)

def count_jsonl(path):
    return sum(1 for line in path.open("r", encoding="utf-8") if line.strip())

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

if count_jsonl(train_file) != 2855 or count_jsonl(dev_file) != 317:
    print("ERROR: Original R2-B train/dev counts are not 2,855/317.", file=sys.stderr)
    sys.exit(1)

summary = json.loads(summary_path.read_text(encoding="utf-8"))
if summary["r2_b"]["differences_from_revised_event_labels"] != 233:
    print("ERROR: R2-B does not prove exclusion of all 233 revised event labels.", file=sys.stderr)
    sys.exit(1)
if summary["r2_b"]["original_event_label_matches"] != 3172:
    print("ERROR: R2-B original event labels were not verified for all 3,172 rows.", file=sys.stderr)
    sys.exit(1)
if any(value != 3172 for value in summary["r2_b"]["original_force_field_matches"].values()):
    print("ERROR: R2-B seven-field targets were not verified against original FORCE for all rows.", file=sys.stderr)
    sys.exit(1)
if sha256_file(train_file) != summary["r2_b"]["train_sha256"] or sha256_file(dev_file) != summary["r2_b"]["dev_sha256"]:
    print("ERROR: Original direct_json_v2 files changed after R2 preparation.", file=sys.stderr)
    sys.exit(1)

config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
baseline = yaml.safe_load(baseline_path.read_text(encoding="utf-8"))
expected_paths = {
    "train_file": str(train_file),
    "dev_file": str(dev_file),
    "output_dir": str(output_dir),
    "initial_adapter_path": str(initial_adapter),
}
for key, expected in expected_paths.items():
    if config.get(key) != expected:
        print(f"ERROR: R2-B config {key}={config.get(key)!r}; expected {expected!r}.", file=sys.stderr)
        sys.exit(1)
for key in expected_paths:
    config.pop(key, None)
    baseline.pop(key, None)
if config != baseline:
    print("ERROR: R2-B non-path hyperparameters differ from the locked baseline.", file=sys.stderr)
    sys.exit(1)

if (output_dir / "final_adapter").exists():
    print(f"ERROR: Refusing to overwrite existing R2-B adapter: {output_dir / 'final_adapter'}", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable. Refusing CPU R2-B training.", file=sys.stderr)
    sys.exit(1)

print("R2-B continuation preflight passed.")
print("CUDA device:", torch.cuda.get_device_name(0))
PY

python scripts/train_lora_sft.py \
  --config "$CONFIG_PATH"

echo "Llama 3.1 8B R2-B original FORCE continuation completed at $(date)"
