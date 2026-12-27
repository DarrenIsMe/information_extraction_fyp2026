# Reproducing the study

Run commands from the project root. Use a disposable, private working copy whenever you supply real data. Keep article text, model responses and score diagnostics out of shared folders. The extraction scripts can write article text and reference answers alongside predictions. Inspect existing paths carefully before a rerun.

## 1. CPU demonstration and tests

Use a fresh virtual environment. The local verification used Python 3.14.3, pandas 3.0.2, PyYAML 6.0.3, openpyxl 3.1.5 and pytest 9.2.0. The dependency file allows compatible versions. These checks do not download models.

```sh
python -m pip install -r requirements.txt
python examples/demo.py
python -m pytest -q
```

The example supplies fictional candidates to `choose_majority_value` in [the original voter](../scripts/analyze_llama_qwen_mistral_majority_vote.py). Inspect `agreement_pattern` and `selected_value` for the difference between normalised agreement and the returned spelling. The synthetic prediction scores 1 for the event and 4/6 across the six extraction fields, or 5/7 overall. This one-article example illustrates the scoring conventions.

## 2. Recreate private training inputs

Obtain the [authorised workbooks](../data/README.md). The new CPU entry point mirrors the joins and missing-value handling in [notebook 01](../notebooks/01_data_exploration.ipynb).

```sh
python src/prepare.py --raw-dir data/raw/force_2025 --output-dir data/processed/force_2025
```

The labelled workbooks use an inner join on both `docid` and `text`. A partial match warns about lost rows, including text mismatches for shared IDs. Add `--strict` to reject such joins. Missing columns, empty inputs, invalid or duplicate IDs, duplicate join keys and a join with no matches stop preparation in either mode. Diagnostics report counts without quoting articles. Store IDs as text in the workbooks to retain leading zeros.

The preprocessing comparison checked 33,771 cells. For Direct JSON V2, run the code cells in [notebook 07](../notebooks/07_prepare_sft_dataset.ipynb) in order, with the repository root or `notebooks` as the working directory. A Jupyter client is optional for CPU testing and required for interactive notebooks. The notebook takes only the labelled training pool. It writes chat and prompt-completion JSONL files, split membership, a preview and quality diagnostics to `data/sft/direct_json_v2`.

In an isolated private check, the unchanged code cells regenerated all four JSONL exports, both split lists, the preview and the quality table with matching bytes. The summary contains local paths and is excluded from that comparison. The original development set had 317 articles and training had 2,855. Preserve the split files if repeating runs. Do not treat a DEV compatibility export named `validation.csv` as official validation.

## 3. Train or generate with models

**Reconstructed GPU workflow.** The following commands were checked against the source and configuration names. Training and generation were not rerun. No base models, tokenisers or adapters are distributed. Use a separate environment from the CPU demo.

The principal model identifiers are

| Model | Base model | Role |
| --- | --- | --- |
| Llama | `meta-llama/Llama-3.1-8B-Instruct` | Historical fallback |
| Qwen | `Qwen/Qwen2.5-7B-Instruct` | Second candidate |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` | Third candidate, corrected truncation |
| Gemma | `google/gemma-2-9b-it` | Separate comparator |

Obtain model access under the providers’ terms and authenticate outside the repository. Select a reviewed full Hub commit hash for each model. Set `LLAMA_REVISION`, `QWEN_REVISION` and `MISTRAL_REVISION` to those hashes in the shell running the examples below. Record them with each run. The historical revisions were incompletely recorded.

The active trainer and predictor default to `trust_remote_code=False`. The historical trainer enabled it and the predictor defaulted to it. Only use the explicit `--trust_remote_code` flag after reviewing any required custom Python code and dependencies. A local cache may contain executable code. See the [configuration guide](../configs/README.md) for the scope of pinning and the [archive map](../experiments/README.md) for exceptions.

The surviving environment points to Python 3.10.20 and a PyTorch 2.4.1 CUDA 12.1 build. Install the compatible PyTorch build for your hardware before the remaining dependencies. [GPU requirements](../requirements/gpu.txt) combine recorded versions with reconstructed supporting packages. Hardware compatibility, fresh installation and bitwise generation are unverified. Use an environment with sufficient GPU memory and start with the small-sample controls exposed by `--help`.

```sh
python -m pip install -r requirements/gpu.txt
python scripts/train_lora_sft.py --help
python scripts/predict_lora_sft.py --help
```

Use a fresh output directory for each model and revision. Check the [Mistral response boundary](../scripts/check_mistral_full_dataset_response_preservation.py) with the corresponding cached tokeniser first. `--allow_download` controls tokeniser retrieval separately from code execution. This check requires the private training examples. Run the three training jobs separately.

```sh
python scripts/check_mistral_full_dataset_response_preservation.py --model_revision "${MISTRAL_REVISION:?Set MISTRAL_REVISION}"
python scripts/train_lora_sft.py --config configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml --model_revision "${LLAMA_REVISION:?Set LLAMA_REVISION}"
python scripts/train_lora_sft.py --config configs/qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml --model_revision "${QWEN_REVISION:?Set QWEN_REVISION}"
python scripts/train_lora_sft.py --config configs/mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch.yaml --model_revision "${MISTRAL_REVISION:?Set MISTRAL_REVISION}"
```

The historical Llama run used `outputs/lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter`. The later configuration writes to a model-specific folder instead. The commands below follow the later configuration. The repeat at seed 42 was a separate run.

```sh
python scripts/predict_lora_sft.py --base_model meta-llama/Llama-3.1-8B-Instruct --adapter_path outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter --output_dir outputs/replay/llama --run_name llama --split validation --max_input_tokens 3072 --max_new_tokens 256 --no-resume --model_revision "${LLAMA_REVISION:?Set LLAMA_REVISION}"
python scripts/predict_lora_sft.py --base_model Qwen/Qwen2.5-7B-Instruct --adapter_path outputs/qwen2_5_7b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter --output_dir outputs/replay/qwen --run_name qwen --split validation --max_input_tokens 3072 --max_new_tokens 256 --no-resume --model_revision "${QWEN_REVISION:?Set QWEN_REVISION}"
python scripts/predict_lora_sft.py --base_model mistralai/Mistral-7B-Instruct-v0.3 --adapter_path outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_full_1epoch/final_adapter --output_dir outputs/replay/mistral --run_name mistral --split validation --max_input_tokens 3072 --max_new_tokens 256 --no-resume --model_revision "${MISTRAL_REVISION:?Set MISTRAL_REVISION}"
```

To smoke-test one model, append `--max_samples 5` and use a different output directory. Final evaluation requires all three prediction files to cover the full validation set. Never mix partial and complete results.

## 4. Combine predictions and score

Supply one UTF-8 CSV per model to the [CSV combiner](../final_framework/combine_predictions.py) and a separate labelled CSV to the [scorer](../scripts/evaluate_csv.py). Include `docid` and all [seven fields](../data/README.md) in every file. Both commands require the same unique IDs across their respective inputs and reject empty or whitespace-only IDs. IDs are matched exactly, preserving leading zeros. Use a fresh output file outside the project.

```sh
python final_framework/combine_predictions.py --llama outputs/replay/llama/llama_predictions.csv --qwen outputs/replay/qwen/qwen_predictions.csv --mistral outputs/replay/mistral/mistral_predictions.csv --output ../private_vote.csv
python scripts/evaluate_csv.py --predictions ../private_vote.csv --gold data/processed/force_2025/validation.csv
```

With preserved private predictions the stand-alone combiner, the historical analysis function and the publication copy agreed on all 2,499 values. The seven-field Exact F1 was 0.7788226719900896. New generations may differ. The [historical results](../results/README.md) keep the original precision.

## 5. Scope of earlier experiments

| Area | What is available and what is missing |
| --- | --- |
| Prompting | The [templates](../prompts) and ten candidate prompts are supplied. Exact V2.1 and V5.1 text and historical Ollama model digest are unknown. Illustrations in the V1 to V6 series and in selected few-shot, candidate, correction and two-stage prompts and in earlier notebook revisions are synthetic. For example, the Cloudberry oat squares illustration shows how to drop the sales description. Use authorised original wording for a historical run. The baseline notebook defaults to a training sample. Check its split, sample mode, endpoint and output folder before use. |
| Few-shot | The two `.template.txt` files retain instructions with the private example blocks removed. Supply authorised examples locally as `prompt_fs1.txt` or `prompt_fs2.txt` in the same directory, and set `PROMPT_FS1_DOCIDS` or `PROMPT_FS2_DOCIDS` to a comma-separated membership list. The separate fixed three-shot configuration requires local construction with [the generator](../scripts/build_fixed_fewshot_config.py). |
| Secondary analyses | Some data cleaning, BIO, adjudication and verifier scripts require private audit inputs. Their `FORCE_CASE_*` environment references stand for withheld record keys or an index. `FORCE_PRODUCT_ENCODED` and `FORCE_PRODUCT_DECODED` hold original comparison values. `FORCE_LENGTH_MAP` expects a JSON object. `FORCE_ADJUDICATION_CSV` names a local adjudication file. These inputs may be required at import time. No mapping, individual judgement or genuine value is supplied. Only authorised holders can replay these exact decisions. |
| Cleaning ablation | The frozen launchers require earlier versions of the trainer and predictor. See the isolated layout below. The guards remain intact. |
| Historical scripts | [Earlier implementations](../experiments/historical) preserve alternative evaluators, prompt notebooks, response masking and workbook comparisons. [Unlinked drafts](../experiments/historical/working_variants/README.md) preserve additional methods without evidence that a particular draft produced a reported score. These are reference snapshots with historical imports and expected layouts. Run only in a private work area. Some print input records and write to `work/`. |
| Shell wrappers | Names retain their historical suffixes. Scheduler directives, account details and environment activation were removed. Start at the project root or specify `FORCE_PROJECT_ROOT`. Optional `FORCE_RUN_ID` and `FORCE_SHARD_INDEX` replace scheduler metadata. Two smoke jobs now refuse pre-existing outputs. Embedded Python and model command arguments were inspected. Bash execution and GPU jobs remain unverified. |

### Historical configuration notes and pinned ablations

Configuration notes reflect the preparation stage. For example, the R1 notes precede the recorded R1 evaluation. Use the [results table](../results/MASTER_RESULTS.csv) and experiment guide for final status.

The trainer and predictor in [pinned](../scripts/cleaning_ablation/pinned) are byte-for-byte matches for the original ablation guards. **These historical copies enable model-supplied code by default.** The verification commands below check hashes only. They were recovered from local source objects. A particular development branch or commit could not be established. Create a separate disposable copy of this release and place only those two pinned scripts over the matching filenames immediately under `scripts/` in that disposable copy. Leave the main implementation untouched. Run the following in the disposable root to verify the dependencies without executing the model jobs.

```sh
python scripts/cleaning_ablation/frozen/train_lora_sft_ablation.py --verify-only
python scripts/cleaning_ablation/frozen/predict_lora_sft_ablation.py --verify-only
```

The guards deliberately reject the newer scripts. A passing hash check verifies file identity. Running the full ablation still needs private case inputs, datasets and model access.

Use the [experiment guide](experiments.md) and [research history](research_history.md) to trace the studies. No workflow requires access to a university system. Rerunning the full study requires material outside this release.
