# How the research developed

The project began with a question about instructions. Could a model identify the incident and fill six related fields in a single response? As the experiments progressed, the central question became which disagreements between adapted models were worth acting on.

## 1. Establish a baseline

The early [prompting notebook](../notebooks/02_baseline_prompting.ipynb) explored a direct JSON answer. Prompt revisions, few-shot examples, event-first routing and weak-field correction tested different ways to make the task explicit. Small pilots helped select candidates. Scores from these subsets depend on which articles were chosen.

The full validation comparison was less encouraging. The reported V5 baseline reached 0.5795. The best of the full-validation Llama prompt candidates in the inventory, candidate 10, reached 0.5814. Two-stage V3 reached 0.5518. These observations motivated learning the output format and field choices from labelled examples.

## 2. Adapt the models

[Direct JSON V2 preparation](../notebooks/07_prepare_sft_dataset.ipynb) separated development articles from adapter training. The work moved from early training checks to response-only supervision, with model-specific handling of chat boundaries. The Mistral investigation showed why a valid training row must retain enough tokens for the response after truncation.

The historical Llama adapter reached 0.7678 across all seven fields. The six extraction fields alone rose from 0.5219 in the prompting baseline to 0.7347 with adaptation. The comparison also covered Qwen, Mistral and Gemma. Later Llama runs varied by random seed, so the historical adapter remains a specific reference run.

## 3. Decide when to override Llama

Pairwise verification asked Qwen to choose between two candidate values. A validation-tuned per-field margin reached 0.7727. This explains why an intermediate result can look like the final answer if read in isolation.

Adding Mistral allowed a simpler test. Qwen and Mistral could jointly overrule Llama without an extra verification call. The fixed rule reached 0.7788. Selecting the eligible fields on the internal development set reached 0.7787, while a learned override model reached 0.7771. The [decision breakdown](error_analysis.md) shows how often an override helped or hurt.

## 4. Test alternative explanations

The investigations also asked whether the bottleneck was data quality, supervision or inference. They varied training membership, text cleaning, target structure, targeted continuation, extraction-only training and evidence-first reasoning. Separate development experiments substituted Gemma for Mistral and studied verifier confidence, reasoning and jury decisions on hard disagreements.

Some of these changes improved a subset or a single field. None established a stronger overall validation system than the three-model vote under the recorded comparison. See [experiments](experiments.md) for the split and denominator behind each result.

## Reading the historical source

The main research code lives in [scripts](../scripts/), [notebooks](../notebooks/), [prompts](../prompts/) and [configs](../configs/). The [historical variants](../experiments/historical/) support inspection of changes in implementation. They are partial snapshots and may rely on files, environments or earlier directory layouts that are unavailable.

| Material | What it preserves |
| --- | --- |
| [Revisions](../experiments/historical/revisions/) | Earlier notebooks, data analysis, scoring and adapter scripts. One evaluator predates extraction precision and recall. Another adds Exact F1 before Jaccard similarity. Use the [current evaluator](../src/evaluate.py) for the reported framework. |
| [Masking variants](../experiments/historical/masking/) | Changes to response supervision, collator fallback and model support |
| [Early training](../experiments/historical/early_training/) | A historical resume configuration without evaluation |
| [Compute variants](../experiments/historical/compute/) | Alternate configuration, merge and prompting files retained to distinguish historical environments |
| [Workbook audits](../experiments/historical/workbook_audits/) | Exploratory comparisons of article lineage, worksheet structure and text differences. Original workbooks are required. |

The [standalone voting command](../final_framework/combine_predictions.py) comes from an earlier technical submission. The [synthetic demonstration](../examples/demo.py), [preparation command](../src/prepare.py), [evaluation command](../scripts/evaluate_csv.py) and [public regression tests](../tests/) were prepared for this release. They let readers inspect selected steps without receiving the original articles, labels or model weights.
