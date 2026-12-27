# Reading the validation evidence

| Table | Unit of analysis |
| --- | --- |
| [MASTER_RESULTS.csv](MASTER_RESULTS.csv) | 100 historical records including pilots, aggregate summaries, diagnostic experiments and failures |
| [PER_FIELD_RESULTS.csv](PER_FIELD_RESULTS.csv) | 652 field-level records associated with the historical results |
| [EXPERIMENT_INDEX.csv](EXPERIMENT_INDEX.csv) | 100 historical result references plus 100 supplementary run or analysis references |

Use `run_id` to join the master and field tables and `id` for historical index entries. Supplementary IDs are neutral labels. They do not represent 100 additional independent experiments. Blank cells indicate unavailable or inapplicable quantities. No missing result has been filled with zero. Source paths, private command lines and per-document evidence have been removed.

Check `split`, `n_examples`, `evaluation_scope`, `status`, `validation_tuned` and `gold_aware_oracle` before comparing records. The historical `deployable` flag concerns whether a prediction decision can be made without gold. It carries no assurance of production readiness or independent validation.

## Reference comparisons

- `prompt_llama3_1_8b_prompt_v5.1_validation_full_full` is the baseline called V5 in the report. The precise V5.1 text is missing.
- `llama_hist_official` is the original single-model result. The repeat with seed 42 is a separate run.
- `lqm_majority` is the fixed three-model vote. It has mean token F1 **0.8828** and mean Jaccard similarity **0.8678** in addition to macro Exact F1 **0.7788**.
- `lqm_dev_field_selector` and `lqm_learned_selector` are alternative development-based rules.
- `lq_per_field_margin` is a two-model analysis tuned on validation.
- `lq_pair_oracle` and `lqm_oracle` require access to the answers.

See the [experiment guide](../docs/experiments.md) for limitations and failed trials. Historical field counts differ for partial-task investigations.
