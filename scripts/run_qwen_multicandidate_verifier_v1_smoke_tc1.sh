#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p outputs/logs

echo "Date: $(date)"
echo "Working directory: $(pwd)"

# Activate the research environment before launching.


python - <<'PY'
import importlib.metadata as metadata
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version.replace("\n", " "))
for package in ["torch", "transformers", "pandas", "tokenizers", "accelerate"]:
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
    print("ERROR: CUDA is not available inside this job. Refusing to run verifier on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python scripts/run_qwen_multicandidate_verifier.py \
  --output-dir outputs/lora_model_comparison/llama_qwen_mistral_full_validation/qwen_multicandidate_verifier_v1_smoke \
  --prompt-path prompts/qwen_multicandidate_verifier_v1.txt \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --max_article_tokens 2500 \
  --max_input_tokens 4096 \
  --limit 5

echo "Qwen multicandidate verifier V1 smoke job completed at $(date)"
