# Guide to the experiments

The final system uses a fixed vote among Llama, Qwen and Mistral. The tables below explain the comparisons behind that choice and the results that would be misleading to rank alongside it.

## Read the evidence tables

| File | Unit of observation | How to use it |
| --- | --- | --- |
| [MASTER_RESULTS.csv](../results/MASTER_RESULTS.csv) | 100 historical result records | Find `run_id`, then check the split, sample size, field coverage, status and tuning flags. The inventory includes pilots, diagnostics and an average across seeds. |
| [PER_FIELD_RESULTS.csv](../results/PER_FIELD_RESULTS.csv) | 652 field-level entries | Join on `run_id` and select `field` to compare matching evaluation scopes. |
| [EXPERIMENT_INDEX.csv](../results/EXPERIMENT_INDEX.csv) | 100 historical records and 100 supplementary references | Filter `record_type` first. Supplementary entries describe evidence associated with the research. They do not establish 100 more experiments. |

A blank metric indicates missing or inapplicable evidence. Use `seven_field_average_exact_f1` for a complete joint evaluation. Use `evaluated_field_average_exact_f1` only after checking which fields were evaluated. The historical `deployable` flag concerns whether a decision can be made without gold labels. It says nothing about operational readiness or how thresholds were selected.

## Prompt engineering

These scores use seven fields on the 357 official validation articles.

| Approach | Exact F1 | Implementation |
| --- | ---: | --- |
| Llama zero-shot V5, logged as V5.1 | 0.5795 | [Baseline notebook](../notebooks/02_baseline_prompting.ipynb) |
| Llama V6 | 0.5806 | [V6 instructions](../prompts/force_2025/prompt_v6.txt) |
| Llama few-shot FS1 / FS2 | 0.5392 / 0.5512 | [FS1](../prompts/force_2025/prompt_fs1.template.txt) and [FS2](../prompts/force_2025/prompt_fs2.template.txt) wrappers |
| Llama two-stage V3 | 0.5518 | [Event classification followed by extraction](../notebooks/03_two_stage_extraction.ipynb) |
| Llama candidate 10 | 0.5814 | [Candidate prompt](../prompts/candidates/candidate_10.txt) and [comparison](../notebooks/06_candidate10_validation_comparison.ipynb) |
| Qwen zero-shot V5 | 0.5798 | [Hugging Face prompting](../scripts/predict_hf_prompt.py) |

The GEPA-inspired search screened ten fixed prompts in [round one](../notebooks/05_prompt_optimization_pilot.ipynb) and [round two](../notebooks/05_prompt_optimization_pilot_round2.ipynb). It used 50-example optimisation and development subsets. Candidate 10 reached 0.6077 on its 50-example development subset and 0.5814 on official validation. The latter exceeded the reported V5 baseline by 0.0019. The [weak-field correction study](../notebooks/04_weak_field_correction.ipynb) used 100 training examples, so its two results belong with the pilots.

## Supervised adaptation

The original one-epoch comparisons use the same 357 validation articles. [Training](../scripts/train_lora_sft.py) and [prediction](../scripts/predict_lora_sft.py) share the seven-field task. The [methodology](methodology.md) describes masking, truncation and evaluation.

| Run | Model | Event F1 | Six-field F1 | Seven-field F1 |
| --- | --- | ---: | ---: | ---: |
| `llama_hist_official` | Llama 3.1 8B Instruct | 0.9664 | 0.7347 | 0.7678 |
| `qwen_official` | Qwen 2.5 7B Instruct | 0.9608 | 0.7150 | 0.7501 |
| `mistral_official` | Mistral 7B Instruct v0.3, truncation corrected | 0.9619 | 0.7152 | 0.7505 |
| `gemma_official` | Gemma 2 9B IT | 0.9649 | 0.7345 | 0.7674 |

### Duration and random seeds

Two epochs of Llama training yielded 0.7662. The [five-seed analysis](../scripts/aggregate_llama3_1_8b_lora_sft_multiseed_validation.py) used five fresh one-epoch runs on the same validation split.

| Seed | 42 | 123 | 456 | 789 | 2026 | Mean | Sample SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-field Exact F1 | 0.7703 | 0.7695 | 0.7561 | 0.7465 | 0.7627 | 0.7610 | 0.0100 |

The separate historical seed-42 run supplied the Llama predictions for the final vote. Replacing it with the fresh seed-42 run would change the experiment. The five-seed spread describes Llama alone.

### Training and inference variants

| Question | Scope | Outcome |
| --- | --- | --- |
| Do fixed examples help the adapted Llama model? | 317 development articles, seven fields, 6,144-token input limit | [Three-shot](../scripts/compare_zero_vs_3shot_dev.py) scored 0.6945 against a matched zero-shot control of 0.7395. |
| Does targeted continuation help? | 317 development articles, seven fields | [Stage 2](../scripts/build_stage2_targeted_sft_dataset.py) continued training for one epoch at 0.00005 and scored 0.7343, below Stage 1 at 0.7398. [Taking only the Stage 2 product](../scripts/evaluate_stage1_stage2_product_hybrid_dev.py) raised the score to 0.7426. |
| Is event prediction useful to extraction? | 357 validation articles, **six extraction fields** | [Task 2 alone](../scripts/compare_joint_vs_task2_only_lora.py) reached 0.7318. Joint training reached 0.7347 on the same six fields. |
| Does asking for evidence first help? | 50 development articles, **five fields** | [Evidence-first extraction](../scripts/run_llama_evidence_first_pilot.py) scored 0.5264 against direct extraction at 0.6645. Both omit event and organisation. |

## Combining model outputs

The following comparisons use seven fields on official validation. The pair is Llama and Qwen. The trio adds Mistral.

| Method | Exact F1 | Selection evidence |
| --- | ---: | --- |
| [Pairwise verifier V1](../scripts/run_qwen_verifier_disagreements.py) | 0.7564 | Qwen chooses between disagreeing candidates |
| [Pairwise verifier V2](../scripts/run_qwen_verifier_v2_disagreements.py) | 0.7593 | Field-specific rubric |
| [Gate on disease and people affected](../scripts/apply_qwen_verifier_v2_gated_choices_and_evaluate.py) | 0.7687 | Validation-tuned |
| [Global margin](../scripts/sweep_qwen_verifier_margin_thresholds.py) | 0.7640 | Validation-tuned |
| [Per-field margin](../scripts/sweep_qwen_verifier_margin_thresholds_per_field.py) | 0.7727 | Validation-tuned |
| [Three-model vote](../scripts/analyze_llama_qwen_mistral_majority_vote.py) | **0.7788** | Fixed agreement and fallback rules |
| [Field selector](../scripts/analyze_llama_qwen_mistral_dev_tuned_field_selector.py) | 0.7787 | Enable an override only for fields with more fixes than breaks on development data |
| [Learned selector](../scripts/train_and_evaluate_learned_override_selector_v1.py) | 0.7771 | Logistic regression fitted on development data with a 0.5 override threshold |
| [Multi-candidate verifier](../scripts/run_qwen_multicandidate_verifier.py) | 0.7428 | Qwen adjudicates disagreements |

The margin selectors compare the verifier's log probabilities for the Qwen and Llama options. Sweeping a separate threshold per field improved the observed score over a global threshold. Validation labels influenced these thresholds. The fixed vote required neither a fitted selector nor an extra adjudication call. Its lead over the development-tuned field selector was just 0.0001.

The [pairwise oracle](../scripts/analyze_llama_qwen_oracle_upper_bound.py) and [three-model oracle](../scripts/analyze_llama_qwen_mistral_oracle_upper_bound.py) reached 0.8307 and 0.8521 using gold labels. Both measure what an idealised selector could recover from available candidates.

## Alternative trio and disagreement diagnostics

The [Llama, Qwen and Gemma study](../scripts/ensemble/) used the internal development split. Its V1 majority scored 0.7562 across 317 articles. V3 used a Qwen evidence verifier on 65 all-different field decisions, selected 15 correct values there and reached 0.7574 when the decisions were combined with the remaining development predictions.

| Investigation | Correct choices out of 65 field decisions | Interpretation |
| --- | ---: | --- |
| V2 confidence | 14 | Best individual scorer in the diagnostic |
| V4 reasoning, 320 new tokens | 13 | Incomplete or invalid run |
| V4 reasoning, 512 new tokens | 14 | Completed rerun |
| V5 field-aware adjudication | 14 | Completed |
| V6 strict jury | Unavailable | Failed validity checks |
| V6 robust aggregation | 13 | Post-hoc diagnostic with abstention |

These are counts of correct choices on a difficult subset. They cannot be compared directly with article-level macro F1.

## Data quality and alternative supervision

The [cleaning pipeline](../scripts/data_cleaning/) and [controlled comparisons](../scripts/cleaning_ablation/) separate changes in training membership from changes in wording. Each row uses the same 357 validation IDs and seven-field metric. The validation *text* varies as shown.

| Run | Training data | Validation text | Exact F1 |
| --- | --- | --- | ---: |
| C0 | Fresh original control | Original | 0.7658 |
| C1 | Cleaned membership and text | Original | 0.7555 |
| C2 | Original | Cleaned | 0.7648 |
| C3 | Cleaned membership and text | Cleaned | 0.7579 |
| T0 | Cleaned text, original membership | Original | 0.7638 |
| M0 | Original text, cleaned membership | Original | 0.7582 |

None exceeded the fresh C0 control in this comparison. The study also identified four training/test text overlaps under its normalisation rule. The separate cleaned split contained 2,849 training and 316 development records. The main result uses the original split.

[Revised supervision](../scripts/revised_force/) investigated three alternatives on official validation. R1 revised event labels only (0.7638). R2 first trained on auxiliary mentions and relations, then resumed the original seven-field task (0.7662). Joint Entity-Target V1 generated candidate lists and final answers together (0.7325). R2 and the two-epoch Llama run happen to round to the same score. Their procedures and training data differ. These studies require restricted inputs.

### Can token-level labels represent these answers?

The [span audit](../scripts/bio_audit/) and [BIO preparation](../scripts/bio/) examined whether field values can be aligned with article tokens for beginning, inside and outside labels. Strict eligibility required full representability and no overlap conflict. Only **909 of 3,172 training articles (28.66%)** and **107 of 357 validation articles (29.97%)** met both conditions. Training only on eligible articles would therefore discard most of the corpus.

These counts come from the boundary-aware conversion summary and section 5.4.6 of the project report. This supplementary feasibility result sits outside the 200-entry index. It measures eligibility for conversion. The study did not establish a completed encoder benchmark.
