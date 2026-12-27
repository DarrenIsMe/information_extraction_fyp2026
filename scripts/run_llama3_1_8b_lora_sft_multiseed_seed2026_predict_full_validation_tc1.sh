#!/usr/bin/env bash

set -euo pipefail
exec bash "${FORCE_PROJECT_ROOT:-$PWD}"/scripts/run_llama3_1_8b_lora_sft_multiseed_predict_full_validation_tc1_worker.sh 2026
