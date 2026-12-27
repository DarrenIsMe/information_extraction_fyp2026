#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH="outputs/task2_only_v1/llama_1epoch/final_adapter"
PROCESSED_DIR="data/processed/force_2025"
VALIDATION_FILE="$PROCESSED_DIR/validation.csv"
OUTPUT_DIR="outputs/task2_only_v1/llama_1epoch_eval/official_validation"
RUN_NAME="llama3_1_8b_lora_sft_task2_only_v1_official_validation"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

export ADAPTER_PATH PROCESSED_DIR VALIDATION_FILE OUTPUT_DIR RUN_NAME

python - <<'PY'
import hashlib
import os
from pathlib import Path
import pandas as pd
import torch

adapter = Path(os.environ["ADAPTER_PATH"])
validation_path = Path(os.environ["VALIDATION_FILE"])
if not (adapter / "adapter_config.json").is_file():
    raise SystemExit("ERROR: frozen Task-2 adapter is missing.")
if not any((adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    raise SystemExit("ERROR: frozen Task-2 adapter weights are missing.")
expected_hash = "c2782aa261d525e2e6b773762e4774b085c80cc321923418a8c2d3c786528189"
actual_hash = hashlib.sha256(validation_path.read_bytes()).hexdigest()
if actual_hash != expected_hash:
    raise SystemExit(f"ERROR: official validation hash mismatch: {actual_hash}")
validation = pd.read_csv(validation_path, dtype=str, keep_default_na=False)
if len(validation) != 357 or validation["docid"].nunique() != 357:
    raise SystemExit("ERROR: expected exactly 357 unique official validation examples.")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing inference.")
print("Official-validation preflight passed.")
PY

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --processed_dir "$PROCESSED_DIR" \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --output_schema task2_only_v1

python - <<'PY'
import json
import os
from pathlib import Path
import pandas as pd

output = Path(os.environ["OUTPUT_DIR"])
run_name = os.environ["RUN_NAME"]
predictions = pd.read_csv(output / f"{run_name}_predictions.csv", dtype=str, keep_default_na=False)
with (output / "run_summary.json").open("r", encoding="utf-8") as handle:
    summary = json.load(handle)
if len(predictions) != 357 or predictions["docid"].nunique() != 357:
    raise SystemExit("ERROR: incomplete official-validation predictions.")
if summary.get("output_schema") != "task2_only_v1" or summary.get("n_evaluated_examples") != 357:
    raise SystemExit("ERROR: official-validation run summary failed Task-2 controls.")
print("SUCCESS: evaluated all 357 official validation examples.")
PY
