#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CASES="outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/all_three_different_cases.csv"
V3_PREDICTIONS="outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev/verifier_predictions.csv"
PROMPT="prompts/evidence_verifier_v6_common.txt"
V3_PROMPT="prompts/qwen_evidence_verifier_v3.txt"
MODE="${V6_MODE:-smoke}"
COMMON_ARGS=(
  --cases "$CASES"
  --v3-predictions "$V3_PREDICTIONS"
  --prompt "$PROMPT"
  --v3-prompt "$V3_PROMPT"
  --max-input-tokens 32000
  --resume
)

case "$MODE" in
  smoke)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/multiverifier_jury_v6_sft_dev/smoke3"
    MAX_NEW_TOKENS=160
    MODE_ARGS=(--smoke-three --strict-smoke-checks)
    ;;
  full)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/multiverifier_jury_v6_sft_dev"
    MAX_NEW_TOKENS=160
    MODE_ARGS=()
    ;;
  full_maxnew320)
    OUTPUT_DIR="outputs/ensemble_llama_qwen_gemma/multiverifier_jury_v6_sft_dev_maxnew320"
    MAX_NEW_TOKENS=320
    MODE_ARGS=()
    ;;
  *)
    echo "ERROR: V6_MODE must be 'smoke', 'full', or 'full_maxnew320'; found '$MODE'." >&2
    exit 1
    ;;
esac

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export CASES MAX_NEW_TOKENS MODE OUTPUT_DIR PROMPT V3_PREDICTIONS V3_PROMPT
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
    raise SystemExit("ERROR: expected torch 2.4.1.x, found " + actual_versions["torch"])
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing V6 inference on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")

paths = {
    "V1 65-case artifact": Path(os.environ["CASES"]),
    "completed V3 predictions": Path(os.environ["V3_PREDICTIONS"]),
    "V6 common prompt": Path(os.environ["PROMPT"]),
    "V3 prompt": Path(os.environ["V3_PROMPT"]),
}
for label, path in paths.items():
    if not path.is_file():
        raise SystemExit(f"ERROR: missing {label}: {path}")
if paths["V6 common prompt"].read_bytes() != paths["V3 prompt"].read_bytes():
    raise SystemExit("ERROR: V6 common prompt is not byte-identical to V3 prompt")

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
    raise SystemExit("ERROR: expected exactly 65 unique completed V3 mappings")
if list(map(tuple, cases[["docid", "field"]].to_numpy())) != list(
    map(tuple, v3[["docid", "field"]].to_numpy())
):
    raise SystemExit("ERROR: V1 and V3 case membership/order differ")

smoke = [
    (__import__("os").environ["FORCE_CASE_038"], "cause"),
    (__import__("os").environ["FORCE_CASE_040"], "number_of_people_affected"),
    (__import__("os").environ["FORCE_CASE_039"], "disease"),
]
for docid, field in smoke:
    if len(cases[cases["docid"].eq(docid) & cases["field"].eq(field)]) != 1:
        raise SystemExit(f"ERROR: missing smoke case docid={docid} field={field}")

print("Environment:", actual_versions)
print("GPU:", properties.name)
print("Mode:", os.environ["MODE"])
print("Output directory:", os.environ["OUTPUT_DIR"])
print("Judges: meta-llama/Llama-3.1-8B-Instruct, Qwen/Qwen2.5-7B-Instruct, google/gemma-2-9b-it")
print("Extraction LoRA adapters: none")
print("Judge loading: sequential, one base model at a time")
print("Semantic prompt: byte-identical to V3")
print("Candidate order: loaded directly from completed V3 predictions")
print("max_input_tokens: 32000 (truncation prohibited)")
print("max_new_tokens:", os.environ["MAX_NEW_TOKENS"])
print("do_sample: false")
print("Gold columns read by launcher preflight: false")
print("Official validation used: false")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/ensemble/run_ensemble_v6_multiverifier_jury.py \
  "${COMMON_ARGS[@]}" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --output-dir "$OUTPUT_DIR" \
  "${MODE_ARGS[@]}"

echo "Ensemble V6 multi-verifier jury $MODE run completed at $(date)"
