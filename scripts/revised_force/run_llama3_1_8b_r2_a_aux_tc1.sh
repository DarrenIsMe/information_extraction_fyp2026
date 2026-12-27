#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/revised_force/r2_weak_field_aux/llama3_1_8b_r2_a_aux_response_only_1epoch.yaml"
BASELINE_CONFIG="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
TRAIN_FILE="data/revised_force/sft/r2_weak_field_aux/train_chat.jsonl"
DEV_FILE="data/revised_force/sft/r2_weak_field_aux/dev_chat.jsonl"
SUMMARY_FILE="data/revised_force/sft/r2_weak_field_aux/build_summary.json"
OUTPUT_DIR="outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_a_aux"

cd "$PROJECT_DIR"
mkdir -p outputs/revised_force/analysis/logs "$OUTPUT_DIR"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Config: $CONFIG_PATH"
echo "Output directory: $OUTPUT_DIR"

# Activate the research environment before launching.


python - <<'PY'
import json
import sys
from pathlib import Path

import torch
import yaml

from scripts.revised_force.train_r2_weak_field_aux import validate_r2_aux_assistant_json

config_path = Path("configs/revised_force/r2_weak_field_aux/llama3_1_8b_r2_a_aux_response_only_1epoch.yaml")
baseline_path = Path("configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml")
train_file = Path("data/revised_force/sft/r2_weak_field_aux/train_chat.jsonl")
dev_file = Path("data/revised_force/sft/r2_weak_field_aux/dev_chat.jsonl")
summary_path = Path("data/revised_force/sft/r2_weak_field_aux/build_summary.json")
output_dir = Path("outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_a_aux")

for path in [config_path, baseline_path, train_file, dev_file, summary_path]:
    if not path.exists():
        print(f"ERROR: Required R2-A path not found: {path}", file=sys.stderr)
        sys.exit(1)

def load_jsonl(path):
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]

train_rows = load_jsonl(train_file)
dev_rows = load_jsonl(dev_file)
if len(train_rows) != 1475 or len(dev_rows) != 155:
    print(f"ERROR: R2-A counts are {len(train_rows)}/{len(dev_rows)}; expected 1475/155.", file=sys.stderr)
    sys.exit(1)

for split_name, rows in [("train", train_rows), ("dev", dev_rows)]:
    for index, row in enumerate(rows):
        messages = row.get("messages", [])
        assistant = [message for message in messages if message.get("role") == "assistant"]
        user = [message for message in messages if message.get("role") == "user"]
        if len(assistant) != 1 or len(user) != 1:
            print(f"ERROR: Malformed {split_name} record {index}.", file=sys.stderr)
            sys.exit(1)
        validate_r2_aux_assistant_json(assistant[0]["content"])
        if "<NER>" in user[0]["content"] or "<RE>" in user[0]["content"] or "<ED>" in user[0]["content"]:
            print(f"ERROR: XML marker found in R2-A user input at {split_name} record {index}.", file=sys.stderr)
            sys.exit(1)

summary = json.loads(summary_path.read_text(encoding="utf-8"))
if not summary.get("build_pass"):
    print("ERROR: R2-A build summary did not pass.", file=sys.stderr)
    sys.exit(1)
if summary["leakage_checks"] != {
    "official_validation_id_overlap_with_r2_a_train": 0,
    "official_validation_text_overlap_with_r2_a_train": 0,
    "original_dev_ids_in_r2_a_train": 0,
    "r2_a_train_dev_id_overlap": 0,
}:
    print("ERROR: R2-A leakage checks are not all zero.", file=sys.stderr)
    sys.exit(1)
if summary["r2_a"]["free_text_reasoning_used"] or summary["r2_a"]["xml_available_in_user_input"]:
    print("ERROR: R2-A summary indicates reasoning/XML input leakage.", file=sys.stderr)
    sys.exit(1)

config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
baseline = yaml.safe_load(baseline_path.read_text(encoding="utf-8"))
expected_paths = {
    "train_file": str(train_file),
    "dev_file": str(dev_file),
    "output_dir": str(output_dir),
}
for key, expected in expected_paths.items():
    if config.get(key) != expected:
        print(f"ERROR: R2-A config {key}={config.get(key)!r}; expected {expected!r}.", file=sys.stderr)
        sys.exit(1)
for key in expected_paths:
    config.pop(key, None)
    baseline.pop(key, None)
if config != baseline:
    print("ERROR: R2-A non-path hyperparameters differ from the locked baseline.", file=sys.stderr)
    sys.exit(1)

if (output_dir / "final_adapter").exists():
    print(f"ERROR: Refusing to overwrite existing R2-A adapter: {output_dir / 'final_adapter'}", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable. Refusing CPU R2-A training.", file=sys.stderr)
    sys.exit(1)

print("R2-A training preflight passed.")
print("CUDA device:", torch.cuda.get_device_name(0))
PY

python scripts/revised_force/train_r2_weak_field_aux.py \
  --config "$CONFIG_PATH"

echo "Llama 3.1 8B R2-A auxiliary training completed at $(date)"
