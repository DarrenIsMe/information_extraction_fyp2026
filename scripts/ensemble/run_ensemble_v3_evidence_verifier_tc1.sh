#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CASES="outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/all_three_different_cases.csv"
PROMPT="prompts/qwen_evidence_verifier_v3.txt"
MODE="${V3_MODE:-smoke}"
COMMON_ARGS=(
  --cases "$CASES"
  --prompt "$PROMPT"
  --model-name "Qwen/Qwen2.5-7B-Instruct"
  --random-seed 42
  --max-input-tokens 32000
  --max-new-tokens 160
  --resume
)

case "$MODE" in
  smoke)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev/smoke3"
    MODE_ARGS=(--limit 3 --strict-smoke-checks)
    ;;
  full)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev"
    MODE_ARGS=()
    ;;
  *)
    echo "ERROR: V3_MODE must be 'smoke' or 'full'; found '$MODE'." >&2
    exit 1
    ;;
esac

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export CASES MODE OUTPUT_DIR PROMPT
python - <<'PY'
import importlib.metadata
import os
from pathlib import Path

import pandas as pd
import torch

actual_versions = {
    package: importlib.metadata.version(package)
    for package in ("transformers", "torch", "pandas", "tokenizers", "accelerate")
}
if actual_versions["transformers"] != "4.46.3":
    raise SystemExit(
        "ERROR: expected transformers==4.46.3, found "
        + actual_versions["transformers"]
    )
if not actual_versions["torch"].startswith("2.4.1"):
    raise SystemExit(
        "ERROR: expected torch 2.4.1.x, found " + actual_versions["torch"]
    )
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing verifier inference on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")

cases_path = Path(os.environ["CASES"])
prompt_path = Path(os.environ["PROMPT"])
if not cases_path.is_file():
    raise SystemExit(f"ERROR: missing V1 65-case artifact: {cases_path}")
if not prompt_path.is_file():
    raise SystemExit(f"ERROR: missing frozen V3 prompt: {prompt_path}")
cases = pd.read_csv(cases_path, dtype=str, keep_default_na=False)
if len(cases) != 65 or cases[["docid", "field"]].duplicated().any():
    raise SystemExit("ERROR: expected exactly 65 unique docid/field cases")
if __import__("os").environ["FORCE_CASE_025"] in set(cases["docid"]):
    raise SystemExit("ERROR: invalid docid ref_025 must not enter V3")

print("Environment:", actual_versions)
print("GPU:", properties.name)
print("Mode:", os.environ["MODE"])
print("Output directory:", os.environ["OUTPUT_DIR"])
print("Verifier: direct Qwen/Qwen2.5-7B-Instruct base model")
print("Extraction LoRA adapter: none")
print("Cases: SFT DEV 65 all-three-different Task-2 field cases")
print("Official validation used: false")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/ensemble/run_ensemble_v3_evidence_verifier.py \
  "${COMMON_ARGS[@]}" \
  --output-dir "$OUTPUT_DIR" \
  "${MODE_ARGS[@]}"

echo "Ensemble V3 evidence-verifier $MODE run completed at $(date)"
