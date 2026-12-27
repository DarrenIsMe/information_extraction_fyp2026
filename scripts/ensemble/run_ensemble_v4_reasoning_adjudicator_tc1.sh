#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CASES="outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/all_three_different_cases.csv"
V3_PREDICTIONS="outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev/verifier_predictions.csv"
PROMPT="prompts/qwen_reasoning_adjudicator_v4.txt"
MODE="${V4_MODE:-smoke}"
COMMON_ARGS=(
  --cases "$CASES"
  --v3-predictions "$V3_PREDICTIONS"
  --prompt "$PROMPT"
  --model-name "Qwen/Qwen2.5-7B-Instruct"
  --max-input-tokens 32000
  --max-new-tokens 320
  --resume
)

case "$MODE" in
  smoke)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/reasoning_adjudicator_v4_sft_dev/smoke3"
    MODE_ARGS=(--limit 3 --strict-smoke-checks)
    ;;
  full)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/reasoning_adjudicator_v4_sft_dev"
    MODE_ARGS=()
    ;;
  *)
    echo "ERROR: V4_MODE must be 'smoke' or 'full'; found '$MODE'." >&2
    exit 1
    ;;
esac

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export CASES MODE OUTPUT_DIR PROMPT V3_PREDICTIONS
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
    raise SystemExit("ERROR: CUDA is unavailable; refusing V4 inference on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")

cases_path = Path(os.environ["CASES"])
v3_path = Path(os.environ["V3_PREDICTIONS"])
prompt_path = Path(os.environ["PROMPT"])
for label, path in [
    ("V1 65-case artifact", cases_path),
    ("completed V3 predictions", v3_path),
    ("frozen V4 prompt", prompt_path),
]:
    if not path.is_file():
        raise SystemExit(f"ERROR: missing {label}: {path}")

cases = pd.read_csv(
    cases_path,
    usecols=["docid", "field"],
    dtype=str,
    keep_default_na=False,
)
v3 = pd.read_csv(
    v3_path,
    usecols=[
        "docid",
        "field",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
    ],
    dtype=str,
    keep_default_na=False,
)
if len(cases) != 65 or cases[["docid", "field"]].duplicated().any():
    raise SystemExit("ERROR: expected exactly 65 unique V1 docid/field cases")
if len(v3) != 65 or v3[["docid", "field"]].duplicated().any():
    raise SystemExit("ERROR: expected exactly 65 unique completed V3 mappings")
if list(map(tuple, cases[["docid", "field"]].to_numpy())) != list(
    map(tuple, v3[["docid", "field"]].to_numpy())
):
    raise SystemExit("ERROR: completed V3 case membership/order differs from V1")
if __import__("os").environ["FORCE_CASE_025"] in set(cases["docid"]):
    raise SystemExit("ERROR: invalid docid ref_025 must not enter V4")

print("Environment:", actual_versions)
print("GPU:", properties.name)
print("Mode:", os.environ["MODE"])
print("Output directory:", os.environ["OUTPUT_DIR"])
print("Verifier: direct Qwen/Qwen2.5-7B-Instruct base model")
print("Extraction LoRA adapter: none")
print("Candidate order: loaded directly from completed V3 predictions")
print("Gold columns read by launcher preflight: false")
print("Official validation used: false")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/ensemble/run_ensemble_v4_reasoning_adjudicator.py \
  "${COMMON_ARGS[@]}" \
  --output-dir "$OUTPUT_DIR" \
  "${MODE_ARGS[@]}"

echo "Ensemble V4 structured-adjudicator $MODE run completed at $(date)"
