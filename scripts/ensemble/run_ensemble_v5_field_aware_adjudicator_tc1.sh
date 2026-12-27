#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CASES="outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/all_three_different_cases.csv"
V3_PREDICTIONS="outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev/verifier_predictions.csv"
V4_DIR="outputs/ensemble_llama_qwen_gemma/reasoning_adjudicator_v4_sft_dev_maxnew512"
V4_PREDICTIONS="$V4_DIR/verifier_predictions.csv"
V4_MANIFEST="$V4_DIR/run_manifest.json"
PROMPT="prompts/qwen_field_aware_adjudicator_v5.txt"
MODE="${V5_MODE:-smoke}"
COMMON_ARGS=(
  --cases "$CASES"
  --v3-predictions "$V3_PREDICTIONS"
  --v4-predictions "$V4_PREDICTIONS"
  --v4-reference-manifest "$V4_MANIFEST"
  --prompt "$PROMPT"
  --model-name "Qwen/Qwen2.5-7B-Instruct"
  --max-input-tokens 32000
  --max-new-tokens 512
  --resume
)

case "$MODE" in
  smoke)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/field_aware_adjudicator_v5_sft_dev/smoke6"
    MODE_ARGS=(--smoke-six --strict-smoke-checks)
    ;;
  full)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/field_aware_adjudicator_v5_sft_dev"
    MODE_ARGS=()
    ;;
  *)
    echo "ERROR: V5_MODE must be 'smoke' or 'full'; found '$MODE'." >&2
    exit 1
    ;;
esac

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export CASES MODE OUTPUT_DIR PROMPT V3_PREDICTIONS V4_MANIFEST V4_PREDICTIONS
python - <<'PY'
import importlib.metadata
import json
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
    raise SystemExit("ERROR: CUDA is unavailable; refusing V5 inference on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")

paths = {
    "V1 65-case artifact": Path(os.environ["CASES"]),
    "completed V3 predictions": Path(os.environ["V3_PREDICTIONS"]),
    "V4-512 predictions": Path(os.environ["V4_PREDICTIONS"]),
    "V4-512 manifest": Path(os.environ["V4_MANIFEST"]),
    "V5 prompt": Path(os.environ["PROMPT"]),
}
for label, path in paths.items():
    if not path.is_file():
        raise SystemExit(f"ERROR: missing {label}: {path}")

cases = pd.read_csv(
    paths["V1 65-case artifact"],
    usecols=["docid", "field"],
    dtype=str,
    keep_default_na=False,
)
v3 = pd.read_csv(
    paths["completed V3 predictions"],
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
    raise SystemExit("ERROR: expected exactly 65 unique V1 cases")
if len(v3) != 65 or v3[["docid", "field"]].duplicated().any():
    raise SystemExit("ERROR: expected exactly 65 unique V3 mappings")
if list(map(tuple, cases[["docid", "field"]].to_numpy())) != list(
    map(tuple, v3[["docid", "field"]].to_numpy())
):
    raise SystemExit("ERROR: V1 and V3 case membership/order differ")

manifest = json.loads(paths["V4-512 manifest"].read_text(encoding="utf-8"))
if manifest.get("max_input_tokens") != 32000:
    raise SystemExit("ERROR: V4 reference max_input_tokens is not 32000")
if manifest.get("max_new_tokens") != 512:
    raise SystemExit("ERROR: V4 reference max_new_tokens is not 512")
if manifest.get("selected_case_count") != 65:
    raise SystemExit("ERROR: V4 reference is not the full 65-case run")

smoke = {
    "organization": __import__("os").environ["FORCE_CASE_036"],
    "product": __import__("os").environ["FORCE_CASE_037"],
    "cause": __import__("os").environ["FORCE_CASE_038"],
    "disease": __import__("os").environ["FORCE_CASE_039"],
    "number_of_people_affected": __import__("os").environ["FORCE_CASE_040"],
    "location": __import__("os").environ["FORCE_CASE_041"],
}
for field, docid in smoke.items():
    matches = cases[cases["field"].eq(field) & cases["docid"].eq(docid)]
    if len(matches) != 1:
        raise SystemExit(
            f"ERROR: missing unique smoke case field={field} docid={docid}"
        )

print("Environment:", actual_versions)
print("GPU:", properties.name)
print("Mode:", os.environ["MODE"])
print("Output directory:", os.environ["OUTPUT_DIR"])
print("Verifier: direct Qwen/Qwen2.5-7B-Instruct base model")
print("Extraction LoRA adapter: none")
print("Candidate order: loaded directly from completed V3 predictions")
print("V4 comparison: controlled maxnew512 run")
print("max_input_tokens: 32000")
print("max_new_tokens: 512")
print("do_sample: false")
print("Gold columns read by launcher preflight: false")
print("Official validation used: false")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/ensemble/run_ensemble_v5_field_aware_adjudicator.py \
  "${COMMON_ARGS[@]}" \
  --output-dir "$OUTPUT_DIR" \
  "${MODE_ARGS[@]}"

echo "Ensemble V5 field-aware $MODE run completed at $(date)"
