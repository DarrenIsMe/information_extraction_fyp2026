#!/bin/bash

# PREPARED ONLY. This job TRAINS for two optimizer steps when explicitly submitted.
set -euo pipefail
cd "${FORCE_PROJECT_ROOT:-$PWD}"

# Activate the research environment before launching.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

CONFIG_PATH="configs/revised_force/joint_entity_target_v1/llama3_1_8b_joint_entity_target_v1_smoke.yaml"
python scripts/revised_force/check_joint_entity_target_preflight.py --config "$CONFIG_PATH" --smoke
python scripts/revised_force/train_joint_entity_target_sft.py --config "$CONFIG_PATH" --smoke
