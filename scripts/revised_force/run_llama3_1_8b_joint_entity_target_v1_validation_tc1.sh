#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
ADAPTER_PATH="outputs/revised_force/llama3_1_8b/joint_entity_target_v1/training/final_adapter"
OUTPUT_DIR="outputs/revised_force/llama3_1_8b/joint_entity_target_v1/validation_maxnew1024"
RUN_NAME="llama3_1_8b_joint_entity_target_v1_validation_full"
MAX_NEW_TOKENS=1024

# The larger joint schema requires this budget; reject the old baseline cap.
if [ "$MAX_NEW_TOKENS" != "1024" ]; then
  echo "ERROR: Joint-v1 validation requires max_new_tokens=1024 for schema completeness." >&2
  exit 1
fi

cd "$PROJECT_DIR"
mkdir -p outputs/revised_force/analysis/logs

# Activate the research environment before launching.


python - <<'PY'
import sys
from pathlib import Path

import pandas as pd
import torch

adapter = Path("outputs/revised_force/llama3_1_8b/joint_entity_target_v1/training/final_adapter")
output_dir = Path("outputs/revised_force/llama3_1_8b/joint_entity_target_v1/validation_maxnew1024")
validation = Path("data/processed/force_2025/validation.csv")

if not adapter.exists():
    print(f"ERROR: Joint-v1 adapter does not exist: {adapter}", file=sys.stderr)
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

print("Joint-v1 official-validation preflight passed.")
print("CUDA device:", torch.cuda.get_device_name(0))
PY

python scripts/revised_force/predict_joint_entity_target.py \
  --base_model meta-llama/Llama-3.1-8B-Instruct \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --max_input_tokens 3072

echo "Llama 3.1 8B joint entity-target V1 official validation completed at $(date)"
