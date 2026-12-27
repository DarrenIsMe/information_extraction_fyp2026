#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
ADAPTER_PATH="outputs/revised_force/llama3_1_8b/r1_event_revision/training/final_adapter"
OUTPUT_DIR="outputs/revised_force/llama3_1_8b/r1_event_revision/validation_maxnew256"
RUN_NAME="llama3_1_8b_r1_event_revision_validation_full"

cd "$PROJECT_DIR"
mkdir -p outputs/revised_force/analysis/logs

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Adapter: $ADAPTER_PATH"
echo "Output directory: $OUTPUT_DIR"

# Activate the research environment before launching.


python - <<'PY'
import sys
from pathlib import Path

import pandas as pd
import torch

adapter = Path("outputs/revised_force/llama3_1_8b/r1_event_revision/training/final_adapter")
output_dir = Path("outputs/revised_force/llama3_1_8b/r1_event_revision/validation_maxnew256")
validation = Path("data/processed/force_2025/validation.csv")

if not adapter.exists():
    print(f"ERROR: R1 adapter does not exist: {adapter}", file=sys.stderr)
    sys.exit(1)
if not validation.exists() or len(pd.read_csv(validation, dtype=str, keep_default_na=False)) != 357:
    print("ERROR: Untouched official validation set is missing or not 357 rows.", file=sys.stderr)
    sys.exit(1)
if output_dir.exists() and any(output_dir.iterdir()):
    print(f"ERROR: Refusing to overwrite non-empty validation output: {output_dir}", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable. Refusing CPU validation inference.", file=sys.stderr)
    sys.exit(1)

print("R1 validation preflight passed.")
print("CUDA device:", torch.cuda.get_device_name(0))
PY

python scripts/predict_lora_sft.py \
  --base_model meta-llama/Llama-3.1-8B-Instruct \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --max_new_tokens 256 \
  --max_input_tokens 3072

echo "Llama 3.1 8B R1 full validation inference completed at $(date)"

