#!/bin/bash

set -euo pipefail

# Preserve the reviewed demonstrations and all modelling/generation controls.
# The V2 experiment changes only the input-token ceiling and output namespace.
export MAX_INPUT_TOKENS=6144
export OUTPUT_ROOT="outputs/llama3_1_8b_lora_sft_eval/fewshot_3shot_dev_v2_maxinput6144"

# Gate both submissions on the exact tokenizer audit. It checks both zero-shot
# and three-shot prompts and refuses inference if any target or demonstration
# would be truncated.
export RUN_TOKENIZER_PREFLIGHT_FOR_ALL_ARMS=1
export REQUIRE_NO_TARGET_TRUNCATION=1

exec bash "${FORCE_PROJECT_ROOT:-$PWD}"/scripts/run_llama3_1_8b_lora_sft_3shot_dev_tc1.sh
