#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
OUTPUT_DIR="${ENSEMBLE_V2_OUTPUT_DIR:-outputs/ensemble_llama_qwen_gemma/confidence_v2_sft_dev/raw_candidate_scores}"
CASES="outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/all_three_different_cases.csv"
SCORERS=(llama qwen gemma)
LIMIT_ARGS=()

if [[ -n "${CONFIDENCE_LIMIT:-}" ]]; then
  if [[ ! "$CONFIDENCE_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: CONFIDENCE_LIMIT must be a positive integer." >&2
    exit 1
  fi
  LIMIT_ARGS=(--limit "$CONFIDENCE_LIMIT")
fi

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

TASK_ID="${FORCE_SHARD_INDEX:-}"
if [[ ! "$TASK_ID" =~ ^[0-2]$ ]]; then
  echo "ERROR: submit this launcher as its declared Slurm array (task IDs 0-2)." >&2
  exit 1
fi
SCORER="${SCORERS[$TASK_ID]}"

export SCORER CASES OUTPUT_DIR
python - <<'PY'
import importlib.metadata
import os
from pathlib import Path

import pandas as pd
import torch

expected_versions = {
    "transformers": "4.46.3",
    "peft": "0.13.2",
}
actual_versions = {
    package: importlib.metadata.version(package)
    for package in ("transformers", "peft", "torch", "pandas", "tokenizers")
}
for package, expected in expected_versions.items():
    if actual_versions[package] != expected:
        raise SystemExit(
            f"ERROR: expected {package}=={expected}, found {actual_versions[package]}"
        )
if not actual_versions["torch"].startswith("2.4.1"):
    raise SystemExit(f"ERROR: expected torch 2.4.1.x, found {actual_versions['torch']}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing confidence scoring on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")

cases_path = Path(os.environ["CASES"])
if not cases_path.is_file():
    raise SystemExit(f"ERROR: missing 65-case DEV artifact: {cases_path}")
cases = pd.read_csv(cases_path, dtype=str, keep_default_na=False)
if len(cases) != 65 or cases[["docid", "field"]].duplicated().any():
    raise SystemExit("ERROR: all_three_different_cases.csv is not the expected 65 unique cases")
if __import__("os").environ["FORCE_CASE_025"] in set(cases["docid"]):
    raise SystemExit("ERROR: invalid docid ref_025 must not be scored")

print("Environment:", actual_versions)
print("GPU:", properties.name)
print("Scorer:", os.environ["SCORER"])
print("Cases: 65 all-three-different SFT DEV field cases")
print("Official validation used: false")
print("Selector or threshold tuning performed: false")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/ensemble/collect_ensemble_v2_candidate_confidence.py \
  --scorer "$SCORER" \
  --cases "$CASES" \
  --output-dir "$OUTPUT_DIR" \
  --max-input-tokens 3072 \
  --max-new-tokens 256 \
  --resume \
  "${LIMIT_ARGS[@]}"

echo "Raw Ensemble V2 confidence collection completed for scorer=$SCORER at $(date)"
