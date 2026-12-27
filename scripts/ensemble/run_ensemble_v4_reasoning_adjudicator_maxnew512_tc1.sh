#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CASES="outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/all_three_different_cases.csv"
V3_PREDICTIONS="outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev/verifier_predictions.csv"
PROMPT="prompts/qwen_reasoning_adjudicator_v4.txt"
ORIGINAL_DIR="outputs/ensemble_llama_qwen_gemma/reasoning_adjudicator_v4_sft_dev"
ORIGINAL_MANIFEST="$ORIGINAL_DIR/run_manifest.json"
OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/reasoning_adjudicator_v4_sft_dev_maxnew512"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export CASES ORIGINAL_DIR ORIGINAL_MANIFEST OUTPUT_DIR PROMPT V3_PREDICTIONS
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
    raise SystemExit("ERROR: CUDA is unavailable; refusing V4 inference on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")

paths = {
    "V1 cases": Path(os.environ["CASES"]),
    "completed V3 predictions": Path(os.environ["V3_PREDICTIONS"]),
    "unchanged V4 prompt": Path(os.environ["PROMPT"]),
    "original V4 manifest": Path(os.environ["ORIGINAL_MANIFEST"]),
    "original V4 predictions": Path(os.environ["ORIGINAL_DIR"])
    / "verifier_predictions.csv",
}
for label, path in paths.items():
    if not path.is_file():
        raise SystemExit(f"ERROR: missing {label}: {path}")

reference = json.loads(paths["original V4 manifest"].read_text(encoding="utf-8"))
if reference.get("max_new_tokens") != 320:
    raise SystemExit(
        "ERROR: original V4 manifest does not record max_new_tokens=320"
    )
if reference.get("selected_case_count") != 65:
    raise SystemExit("ERROR: original V4 manifest is not the full 65-case run")

original = pd.read_csv(
    paths["original V4 predictions"],
    usecols=["docid", "field", "schema_success", "max_new_tokens"],
    dtype=str,
    keep_default_na=False,
)
if len(original) != 65 or original[["docid", "field"]].duplicated().any():
    raise SystemExit("ERROR: original V4 predictions are not 65 unique cases")
if set(original["max_new_tokens"]) != {"320"}:
    raise SystemExit("ERROR: original V4 rows do not uniformly record 320 tokens")
expected_invalid = {__import__("os").environ["FORCE_CASE_027"], __import__("os").environ["FORCE_CASE_028"], __import__("os").environ["FORCE_CASE_029"], __import__("os").environ["FORCE_CASE_030"], __import__("os").environ["FORCE_CASE_031"], __import__("os").environ["FORCE_CASE_032"], __import__("os").environ["FORCE_CASE_033"], __import__("os").environ["FORCE_CASE_034"]}
schema_ok = original["schema_success"].str.lower().isin({"true", "1", "yes"})
actual_invalid = set(original.loc[~schema_ok, "docid"])
if int((~schema_ok).sum()) != 8 or actual_invalid != expected_invalid:
    raise SystemExit(
        f"ERROR: original invalid docids changed: {sorted(actual_invalid)}"
    )

print("Environment:", actual_versions)
print("GPU:", properties.name)
print("Verifier: direct Qwen/Qwen2.5-7B-Instruct base model")
print("Extraction LoRA adapter: none")
print("Cases: same full 65 V4 disagreements")
print("Candidate mapping: same completed V3 predictions")
print("Prompt: unchanged V4 prompt")
print("do_sample: false")
print("max_input_tokens: 32000 (unchanged)")
print("Only intended difference: max_new_tokens 320 -> 512")
print("New output directory:", os.environ["OUTPUT_DIR"])
print("Official validation used: false")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/ensemble/run_ensemble_v4_reasoning_adjudicator.py \
  --cases "$CASES" \
  --v3-predictions "$V3_PREDICTIONS" \
  --prompt "$PROMPT" \
  --model-name "Qwen/Qwen2.5-7B-Instruct" \
  --max-input-tokens 32000 \
  --max-new-tokens 512 \
  --reference-manifest "$ORIGINAL_MANIFEST" \
  --output-dir "$OUTPUT_DIR" \
  --resume

python scripts/ensemble/audit_ensemble_v4_maxnew512_rerun.py \
  --original-dir "$ORIGINAL_DIR" \
  --rerun-dir "$OUTPUT_DIR"

echo "Controlled Ensemble V4 maxnew512 full run and non-reconstruction audit completed at $(date)"
