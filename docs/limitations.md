# Interpreting and reproducing the results

**The main result is a validation observation.** The three-model vote achieved 0.7788 seven-field macro Exact F1 on 357 labelled FORCE validation articles. The official test set has 1,005 articles without reference labels. This project reports no independent test score.

## What the evidence supports

| Question | Evidence and boundary |
| --- | --- |
| Can a reader inspect the decision rule and scoring? | The [voting function](../scripts/analyze_llama_qwen_mistral_majority_vote.py), [evaluator](../src/evaluate.py), synthetic examples and public tests are included. The demonstration uses simulated model predictions. |
| Can the saved result be reconstructed? | A private replay matched all 2,499 field decisions and the reported validation metrics. It used saved outputs from the original models. Article-level candidates and labels are withheld. |
| Can a reader rerun the historical models? | The scripts and model configurations describe the procedure. Repeating it requires authorised data, base-model access, compatible hardware and software, and newly trained or separately obtained adapters. This release includes no weights. |
| Has fresh training reproduced the final vote? | The publication checks did not retrain the models or regenerate the candidates. The five fresh Llama runs form a separate historical study. |
| Does this establish operational monitoring performance? | The study evaluates extraction from supplied articles. It does not measure live collection, changing news distributions, alert reliability, end-to-end latency or deployment cost. |

## Selection and uncertainty

The research consulted official validation results repeatedly. The global and per-field margin sweeps and the gated pairwise method used validation information directly. The three-model majority rule is fixed at prediction time, but its selection as the final framework followed these comparisons.

The historical vote's 0.0110 gain over Llama and 0.0001 lead over the development-tuned field selector are descriptive. There was no matched set of multi-seed ensemble replications or significance test establishing that these differences generalise. Llama's separate five-run sample standard deviation of 0.0100 is not an uncertainty interval for the ensemble.

Oracle selection uses reference labels. Its results describe the candidate pool under an idealised decision rule. A system processing new articles cannot make those decisions using the same information.

## Gaps in historical reconstruction

- **Prompt versions.** The report calls the baseline V5 and the inventory records V5.1. Exact V5.1 and V2.1 wording, historical Ollama model digest and quantisation are unresolved. The available [V5 prompt](../prompts/force_2025/prompt_v5.txt) is a related source. The few-shot wrappers omit original article examples. Selected product, cause, organisation, count and location illustrations were replaced with synthetic examples to avoid disclosing source wording. The rules retain their original structure. Even a single wording change can alter a response. The archived results predate these substitutions.
- **Early results.** Two 20-article prompt pilots predate recorded Exact F1. Three five-article V5 entries have aggregate log evidence without a matched prediction table. Blank score cells should remain blank.
- **Scoring scope.** Extraction-only experiments evaluate six fields and the evidence-first pilot evaluates five. The Gemma-based adjudication study evaluates 65 field disagreements, with a separate 317-article reconstruction for V3. Neither pilot scope supplies a seven-field official test result.
- **Secondary analyses.** Historical learned-selector fix and break summaries disagree. Use the verified aggregate score for that comparison. The [majority-vote counts](error_analysis.md) come from a separate reconstruction. Strict V6 jury aggregation failed validation checks, and robust aggregation is a post-hoc diagnostic.
- **Training identity.** Some historical checkpoint associations identify only a family of runs. Base model revisions, library builds, chat templates and masking support can affect a fresh run. Use the corrected Mistral configuration and distinguish the original Llama seed-42 run from its later repetition.
- **Private inputs.** Revised supervision, record-specific cleaning decisions, selected cases, few-shot demonstrations and individual adjudications require locally authorised inputs. Some scripts expose the algorithm but cannot run on public material alone. The project does not establish public redistribution rights for those inputs.
- **Incomplete investigations.** A matched multi-seed cleaning comparison, additional M2/T2 outcomes, a full official-validation vote for the Gemma trio and a completed BIO encoder study remain unconfirmed.

The [experiment guide](experiments.md) gives comparable groups and negative results. The [reproduction guide](reproducibility.md) distinguishes runnable examples from commands requiring external resources.
