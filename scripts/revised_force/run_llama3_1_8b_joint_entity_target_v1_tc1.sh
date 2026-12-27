#!/bin/bash

# PREPARED ONLY. Do not run full training until the dedicated smoke passes.
set -euo pipefail
cd "${FORCE_PROJECT_ROOT:-$PWD}"

# Activate the research environment before launching.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

CONFIG_PATH="configs/revised_force/joint_entity_target_v1/llama3_1_8b_joint_entity_target_v1_response_only_1epoch.yaml"
python scripts/revised_force/check_joint_entity_target_preflight.py --config "$CONFIG_PATH"
python scripts/revised_force/train_joint_entity_target_sft.py --config "$CONFIG_PATH"
