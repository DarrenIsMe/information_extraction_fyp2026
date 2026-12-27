# Running the extraction workflow

For the final system, train three adapters separately, generate one set of predictions per model and vote on each field. **If you already have the three prediction CSVs, start at step 5.** The vote needs no reference labels. To try it without private data, run `python examples/demo.py` from the repository root.

The [reproduction guide](../docs/reproducibility.md) provides the commands for each model. Use a private working copy, run commands from its root and keep data, predictions and logs there. Some scripts write article text and labels to disk.

## From workbooks to scores

| Step | Entry point | Inputs and outputs |
| --- | --- | --- |
| 1. Prepare the data | [Workbook preparation](../src/prepare.py) | Read the three [authorised FORCE workbooks](../data/README.md). Write `train.csv`, `validation.csv` and `test_unlabelled.csv` to a fresh directory. |
| 2. Build supervised fine-tuning examples | [Notebook 07](../notebooks/07_prepare_sft_dataset.ipynb) | Run its cells in order. The labelled training pool supplies 2,855 training and 317 development examples. Keep the split lists and the two chat JSONL files under `data/sft/direct_json_v2/`. |
| 3. Train each model | [Adapter trainer](train_lora_sft.py) | Use the [one-epoch configurations](../configs/README.md) for Llama, Qwen and corrected Mistral. Each output directory holds a `final_adapter/` and `run_summary.json`. |
| 4. Generate candidates | [Adapter predictor](predict_lora_sft.py) | Pair each adapter with its own base model and select `--split validation`. Give each run a fresh output directory. Each `<run_name>_predictions.csv` should contain the same 357 validation IDs. |
| 5. Combine three CSVs | [Standalone voter](../final_framework/combine_predictions.py) | Supply `--llama`, `--qwen` and `--mistral`. Choose a new `--output` file outside the project. It contains one row per document in Llama input order. |
| 6. Score the vote | [CSV scorer](evaluate_csv.py) | Supply the voted CSV as `--predictions` and the labelled validation CSV as `--gold`. Read the event, six-field, overall and per-field results from standard output as JSON. |

Install [CPU dependencies](../requirements.txt) for steps 1, 5 and 6. Step 2 also needs a notebook runner. Steps 3 and 4 need a separate [GPU environment](../requirements/gpu.txt), approved model access and reviewed model revisions. The model runs are reconstructed recipes. The public package includes neither adapters nor the original predictions.

## Check the interfaces

- **Workbooks.** The labelled sheets join on both `docid` and `text`. Use `--strict` to stop when records would drop out of the join. Resolve input problems before training.
- **CSVs.** Include `docid` and all [seven field columns](../data/README.md). Keep IDs as strings. The voting and scoring commands reject missing, blank, whitespace-only or duplicate IDs and different document sets. `007` and `7` remain distinct. Keep the 317 development examples separate from official validation.
- **Prediction and resume.** The adapter and prompt predictors check the requested split before sampling. A checkpoint may cover part of that selection, but every ID must be unique and belong to it. Keep the original output columns, including diagnostics. Prompt runs resume only complete raw-output and prediction pairs. They retry incomplete pairs after an interruption. Start a fresh run when the data, model revision or prompt changes. IDs alone cannot establish that two runs match.
- **Model loading.** Start with the default of remote code disabled. Read the [revision and code policy](../configs/README.md) before loading a tokeniser or model. A tokeniser saved in an adapter directory is part of that local artefact.
- **Results.** Compare the seven-field macro Exact F1 with `lqm_majority` in [MASTER_RESULTS.csv](../results/MASTER_RESULTS.csv). The [research analysis](analyze_llama_qwen_mistral_majority_vote.py) supplies the decision function. Its full analysis also expects historical prediction paths and validation labels and writes decision and error tables.

## Supporting investigations

| Question | Where to look |
| --- | --- |
| How did prompting compare with fine-tuning? | [Baseline notebook](../notebooks/02_baseline_prompting.ipynb), [Ollama](predict_ollama_prompt.py) and [Hugging Face](predict_hf_prompt.py) prompting |
| What happens when candidates disagree? | [Pairwise verifier](run_qwen_verifier_v2_disagreements.py), [margin sweep](sweep_qwen_verifier_margin_thresholds_per_field.py) and [development-tuned selector](analyze_llama_qwen_mistral_dev_tuned_field_selector.py) |
| Which studies use different data or model sets? | [Gemma trio](ensemble/), [cleaning](data_cleaning/), [controlled ablations](cleaning_ablation/), [revised supervision](revised_force/) and [span alignment](bio_audit/) |

The [experiment map](../experiments/README.md) links these alternatives to their evidence. The `run_*_tc1.sh` launchers preserve run-specific paths and settings. Inspect them before reuse. The [pinned ablation scripts](cleaning_ablation/pinned/) preserve older remote-code behaviour and are for historical inspection.
