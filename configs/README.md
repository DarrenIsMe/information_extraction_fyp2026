# Choosing a training configuration

Start with the three one-epoch recipes below to reconstruct the final vote. Each YAML file sets up one adapter. The [voter](../final_framework/combine_predictions.py) takes the resulting prediction CSVs directly and has no training configuration.

## Final model settings

Use the [workflow guide](../scripts/README.md) to prepare the FORCE workbooks and run [notebook 07](../notebooks/07_prepare_sft_dataset.ipynb). All three recipes expect `train_chat.jsonl` and `dev_chat.jsonl` in `data/sft/direct_json_v2/`. The development split comes from training. Official validation is reserved for the separate prediction commands.

| Configuration for `--config` | Training template | Historical validation run | Seven-field Exact F1 |
| --- | --- | --- | ---: |
| [Llama 3.1 8B Instruct](llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml) | `llama3` | `llama_hist_official` | 0.7678 |
| [Qwen 2.5 7B Instruct](qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml) | `qwen` | `qwen_official` | 0.7501 |
| [Mistral 7B Instruct v0.3, corrected truncation](mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch.yaml) | `mistral` | `mistral_official` | 0.7505 |

Find each run in [MASTER_RESULTS.csv](../results/MASTER_RESULTS.csv). These are recorded scores on 357 articles. The historical Llama run used a different output directory from the current recipe. The [five-seed manifest](llama3_1_8b_lora_sft_multiseed_manifest.json) describes a later comparison. Its seed-42 repetition has a different score and did not supply the vote.

1. Install the [GPU dependencies](../requirements/gpu.txt) in a separate environment and obtain authorised model access. Follow the [commands for each model](../docs/reproducibility.md). Inspect `model_name`, both input paths and `output_dir` before starting the [trainer](../scripts/train_lora_sft.py).
2. Check response supervision. The recipes request `assistant_only` loss. The historical runtime used a completion-only collator. Confirm the resolved mode in `run_summary.json`. The current trainer implements the Mistral truncation correction. The YAML filename identifies the run and output path. Use the [response preservation check](../scripts/check_mistral_full_dataset_response_preservation.py) to verify that long articles leave room for the complete target.
3. Pass each `output_dir/final_adapter` to the [predictor](../scripts/predict_lora_sft.py) with its matching base model and revision. Keep the three runs separate. The [vote](../final_framework/combine_predictions.py) and [scorer](../scripts/evaluate_csv.py) need only the [CPU requirements](../requirements.txt) once you have the CSVs.

## Model revisions and executable code

For each Hub model, select a reviewed full commit hash. Pass it as `--model_revision` to training and prediction. The trainer also accepts `model_revision` in YAML, with an explicit command-line value taking precedence. Record the resolved revision and keep the matching adapter and tokeniser together. Start a fresh output directory when switching revisions so that a resumed prediction run cannot mix candidates. A branch or tag can change. Exact historical revisions are unavailable for some runs.

The active trainer and predictor [disable remote code](../scripts/model_loading.py) by default. The trainer rejects `trust_remote_code` in YAML. Only opt in with the full `--trust_remote_code` command-line flag if a model genuinely requires its own Python implementation and you have inspected that code. It can execute with the permissions of the invoking process. Keep credentials and unrelated private data out of the runtime. A revision pins Hub assets for that repository. Check local adapter files, local tokenisers and code from other repositories separately.

The [historical script inventory](../experiments/README.md) identifies older, more permissive loaders. The GPU recipes have not been retested with fresh models or the new loading defaults.

## Other configuration families

| Files | Purpose and limits |
| --- | --- |
| [Early Direct JSON](lora_sft_direct_json_v1.yaml) and [earlier Mistral recipe](mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_full_1epoch.yaml) | Historical settings. Select the explicitly corrected Mistral recipe above for the vote. |
| [Two epochs](llama3_1_8b_lora_sft_direct_json_v2_response_only_full_2epoch.yaml) and [multiple seeds](llama3_1_8b_lora_sft_multiseed_manifest.json) | Llama duration and variability studies. Files labelled `smoke` are small operational checks. |
| [Gemma](gemma2_9b_it_lora_sft_direct_json_v2_response_only_full_1epoch.yaml), [targeted continuation](llama3_1_8b_lora_sft_stage2_targeted_v1_1epoch.yaml) and [Task 2 only](llama3_1_8b_lora_sft_task2_only_v1_1epoch.yaml) | Additional model, second-stage development experiment and six-field extraction comparison, respectively. |
| [Cleaning ablations](cleaning_ablation_v1/) and [revised supervision](revised_force/) | Separate inputs, private decisions and output paths. Preparation notes predate some results. Check the [experiment guide](../docs/experiments.md) for outcomes. |
