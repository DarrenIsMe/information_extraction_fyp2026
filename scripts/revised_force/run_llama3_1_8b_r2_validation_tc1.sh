#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
ADAPTER_PATH="outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_b_original_force/final_adapter"
OUTPUT_DIR="outputs/revised_force/llama3_1_8b/r2_weak_field_aux/validation_maxnew256"
RUN_NAME="llama3_1_8b_r2_weak_field_aux_validation_full"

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

adapter = Path("outputs/revised_force/llama3_1_8b/r2_weak_field_aux/stage_b_original_force/final_adapter")
output_dir = Path("outputs/revised_force/llama3_1_8b/r2_weak_field_aux/validation_maxnew256")
processed_dir = Path("data/processed/force_2025")

if not adapter.exists():
    print(f"ERROR: R2-B adapter does not exist: {adapter}", file=sys.stderr)
    sys.exit(1)
for file_name in ["train.csv", "validation.csv", "test_unlabelled.csv"]:
    if not (processed_dir / file_name).exists():
        print(f"ERROR: Required processed FORCE file is missing: {processed_dir / file_name}", file=sys.stderr)
        sys.exit(1)
validation = pd.read_csv(processed_dir / "validation.csv", dtype=str, keep_default_na=False)
if len(validation) != 357:
    print("ERROR: Untouched official validation set is not 357 rows.", file=sys.stderr)
    sys.exit(1)
if output_dir.exists() and any(output_dir.iterdir()):
    print(f"ERROR: Refusing to overwrite non-empty R2 validation output: {output_dir}", file=sys.stderr)
    sys.exit(1)
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable. Refusing CPU R2 validation inference.", file=sys.stderr)
    sys.exit(1)

print("R2 official-validation preflight passed.")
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

echo "Llama 3.1 8B R2 official validation completed at $(date)"
