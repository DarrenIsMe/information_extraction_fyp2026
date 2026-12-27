#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/revised_force/llama3_1_8b_r1_event_revision_response_only_full_1epoch.yaml"
BASELINE_CONFIG="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
TRAIN_FILE="data/revised_force/sft/r1_event_revision/train_chat.jsonl"
DEV_FILE="data/revised_force/sft/r1_event_revision/dev_chat.jsonl"
CONTROL_REPORT="data/revised_force/analysis/r1_controlled_comparison.json"
OUTPUT_DIR="outputs/revised_force/llama3_1_8b/r1_event_revision/training"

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

config_path = Path("configs/revised_force/llama3_1_8b_r1_event_revision_response_only_full_1epoch.yaml")
baseline_path = Path("configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml")
train_file = Path("data/revised_force/sft/r1_event_revision/train_chat.jsonl")
dev_file = Path("data/revised_force/sft/r1_event_revision/dev_chat.jsonl")
control_report_path = Path("data/revised_force/analysis/r1_controlled_comparison.json")
output_dir = Path("outputs/revised_force/llama3_1_8b/r1_event_revision/training")

for path in [config_path, baseline_path, train_file, dev_file, control_report_path]:
    if not path.exists():
        print(f"ERROR: Required R1 path not found: {path}", file=sys.stderr)
        sys.exit(1)

def count_jsonl(path):
    return sum(1 for line in path.open("r", encoding="utf-8") if line.strip())

if count_jsonl(train_file) != 2855 or count_jsonl(dev_file) != 317:
    print("ERROR: R1 train/dev counts are not 2,855/317.", file=sys.stderr)
    sys.exit(1)

report = json.loads(control_report_path.read_text(encoding="utf-8"))
if not report.get("controlled_experiment_pass"):
    print("ERROR: R1 controlled comparison did not pass.", file=sys.stderr)
    sys.exit(1)
if report["train"]["event_label_differences"] != 213 or report["dev"]["event_label_differences"] != 20:
    print("ERROR: R1 event-change counts are not 213/20.", file=sys.stderr)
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
        print(f"ERROR: R1 config {key}={config.get(key)!r}; expected {expected!r}.", file=sys.stderr)
        sys.exit(1)
for key in expected_paths:
    config.pop(key, None)
    baseline.pop(key, None)
if config != baseline:
    print("ERROR: R1 hyperparameters differ from the locked baseline config.", file=sys.stderr)
    sys.exit(1)

if (output_dir / "final_adapter").exists():
    print(f"ERROR: Refusing to overwrite existing R1 adapter: {output_dir / 'final_adapter'}", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable. Refusing CPU R1 training.", file=sys.stderr)
    sys.exit(1)

print("R1 training preflight passed.")
print("CUDA device:", torch.cuda.get_device_name(0))
PY

python scripts/train_lora_sft.py \
  --config "$CONFIG_PATH"

echo "Llama 3.1 8B R1 event-revision training completed at $(date)"

