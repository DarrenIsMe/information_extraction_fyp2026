#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter"
OUTPUT_DIR="outputs/llama_evidence_first/pilot50_v1"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Base model: $BASE_MODEL"
echo "Adapter path: $ADAPTER_PATH"
echo "Output directory: $OUTPUT_DIR"

# Activate the research environment before launching.


echo "which python: $(which python)"
python - <<'PY'
import importlib.metadata as metadata
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version.replace("\n", " "))
for package in ["torch", "transformers", "peft", "bitsandbytes", "tokenizers", "pandas"]:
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
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available. Refusing CPU inference.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
PY

python - <<'PY'
from pathlib import Path

required = [
    Path("outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter"),
    Path("outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"),
    Path("data/sft/direct_json_v2/dev_chat.jsonl"),
    Path("prompts/llama_evidence_first_v1.txt"),
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise SystemExit("ERROR: Missing required input(s):\n" + "\n".join(missing))
print("Input file preflight passed.")
PY

python scripts/run_llama_evidence_first_pilot.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --pilot_size 50 \
  --max_input_tokens 3072 \
  --max_new_tokens 512

echo "LLaMA evidence-first pilot50 job completed at $(date)"
