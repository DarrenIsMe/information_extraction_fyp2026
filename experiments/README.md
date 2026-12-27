# Tracing a result to its implementation

Start with the [script guide](../scripts/README.md) for a new run. This directory contains earlier implementations for comparison. The final workflow uses the current preparation utility, notebook 07, three [adapter configurations](../configs/README.md), the predictor, the standalone vote and the CSV scorer.

## Find the evidence

1. Locate a `run_id` in [MASTER_RESULTS.csv](../results/MASTER_RESULTS.csv). Check the split, sample size, evaluation scope, status and tuning flags before comparing scores.
2. Look up the same ID in [PER_FIELD_RESULTS.csv](../results/PER_FIELD_RESULTS.csv) to inspect individual fields. For example, filter `lqm_majority` and `llama_hist_official` by `field` to compare the vote and the historical Llama adapter.
3. Use [EXPERIMENT_INDEX.csv](../results/EXPERIMENT_INDEX.csv) for supplementary evidence. Its 100 historical entries correspond to the master records. The other 100 entries describe supporting material. The [experiment guide](../docs/experiments.md) explains development trials, partial evaluations and failures.

## Main validation comparisons

Each score below is seven-field macro Exact F1 on 357 labelled validation articles. The official test split has no reference labels in this study.

| Research question | Implementation and inputs | Historical run and score |
| --- | --- | --- |
| What did prompting achieve? | [Baseline notebook](../notebooks/02_baseline_prompting.ipynb) and [related V5 prompt](../prompts/force_2025/prompt_v5.txt). The exact V5.1 wording and model digest are missing. | `prompt_llama3_1_8b_prompt_v5.1_validation_full_full` · 0.5795 |
| What did fine-tuning add? | [Trainer](../scripts/train_lora_sft.py) and [predictor](../scripts/predict_lora_sft.py) using [Llama](../configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml), [Qwen](../configs/qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml) and [corrected Mistral](../configs/mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch.yaml) | `llama_hist_official` · 0.7678, `qwen_official` · 0.7501, `mistral_official` · 0.7505 |
| Can Qwen arbitrate disagreements? | [V2 verifier](../scripts/run_qwen_verifier_v2_disagreements.py) with the [field rubric](../prompts/qwen_pairwise_verifier_v2_field_rubric.txt), then a [per-field threshold sweep](../scripts/sweep_qwen_verifier_margin_thresholds_per_field.py) using validation labels | `lq_per_field_margin` · 0.7727 |
| Which rule was selected? | [Fixed vote](../final_framework/combine_predictions.py) on the three candidates above. [Historical analysis](../scripts/analyze_llama_qwen_mistral_majority_vote.py) reports agreement patterns and errors. | **`lqm_majority` · 0.7788** |
| Do learned overrides help? | [Field selector](../scripts/analyze_llama_qwen_mistral_dev_tuned_field_selector.py) and [logistic selector](../scripts/train_and_evaluate_learned_override_selector_v1.py) using internal development predictions and labels | `lqm_dev_field_selector` · 0.7787, `lqm_learned_selector` · 0.7771 |
| How much could an ideal selector recover? | [Three-model oracle](../scripts/analyze_llama_qwen_mistral_oracle_upper_bound.py) consults gold labels to choose candidates. It cannot predict on unseen, unlabelled articles. | `lqm_oracle` · 0.8521 |

For the final vote, [prepare the workbooks](../data/README.md), build [supervised examples](../notebooks/07_prepare_sft_dataset.ipynb), train the three adapters and generate three prediction CSVs. Combine them before [scoring](../scripts/evaluate_csv.py). The [CPU environment](../requirements.txt) covers voting and scoring. Model runs require [GPU dependencies](../requirements/gpu.txt) and access to the weights. The learned selector also uses scikit-learn. The private predictions and original model snapshots are unavailable in this release.

## Explore earlier work safely

The [research history](../docs/research_history.md) explains why the methods changed. [Workbook audits](historical/workbook_audits/) examine source data. [Early training](historical/early_training/) and [revisions](historical/revisions/) retain older settings, notebooks and evaluators. [Working variants](historical/working_variants/README.md) are unlinked drafts. Their filename suffixes establish neither chronology nor which run produced a score.

**Inspect archived code before running it.** Historical training enabled `trust_remote_code=True` and adapter prediction enabled it by default. The following copies retain that behaviour in some or all model-loading calls.

| Location | Scripts to review |
| --- | --- |
| [Masking studies](historical/masking/) and [compute variant](historical/compute/scripts/merge_lora_adapter.py) | The three trainer variants and the adapter merger |
| [Revision 3a044d96b03f](historical/revisions/3a044d96b03f/scripts/) and [revision 8c857fa16a5f](historical/revisions/8c857fa16a5f/scripts/) | `train_lora_sft.py` and `predict_lora_sft.py` in each snapshot |
| [Working variants](historical/working_variants/) | Suffixed LoRA trainers and predictors, joint entity-target helpers, trainers and predictor, and the Llama evidence-first pilot |
| [Few-shot audit 00378a](historical/working_variants/audit_fewshot_prompt_lengths_00378a.py) and [few-shot audit e03ff8](historical/working_variants/audit_fewshot_prompt_lengths_e03ff8.py) | Both pass `True` as the third argument to `load_tokenizer`, enabling repository code. |
| [Pinned trainer](../scripts/cleaning_ablation/pinned/train_lora_sft.py) and [pinned predictor](../scripts/cleaning_ablation/pinned/predict_lora_sft.py) | The frozen cleaning experiment checks the exact bytes of these earlier implementations. |

A local cache can contain executable code. Treat these snapshots as reference material. Some expect earlier directory layouts, print raw records or require withheld inputs. Follow the [reproduction guide](../docs/reproducibility.md) for revision pinning, historical hash checks and privacy precautions.
