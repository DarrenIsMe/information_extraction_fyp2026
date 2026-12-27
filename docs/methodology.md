# From news article to seven fields

The study asks whether small open-weight language models can extract structured facts from food recall and outbreak reports, and whether their disagreements can improve the final record. The main system adapts three models independently. It chooses a value for each field, so one article can have a product from one model and a location from another.

## Architecture

```mermaid
flowchart TD
    A["3,172 labelled training articles"] --> B["2,855 for fitting"]
    A --> C["317 for development"]
    B --> D["Direct JSON V2 training pairs"]
    D --> E["Llama 3.1 8B adapter"]
    D --> F["Qwen 2.5 7B adapter"]
    D --> G["Mistral 7B adapter"]
    H["357 validation articles"] --> I["Generate one record per model and article"]
    E --> I
    F --> I
    G --> I
    I --> J["Parse and align by document ID"]
    J --> K["Vote independently on seven fields"]
    K --> L["Score the combined records"]
    M["Validation labels"] --> L
    C --> N["Monitor training and develop alternatives"]
```

The official test set has 1,005 articles without labels. All main comparisons use the 357 labelled validation articles. The [experiment guide](experiments.md) separates the internal development studies and smaller pilots.

## Data and targets

The [preparation utility](../src/prepare.py) follows [notebook 01](../notebooks/01_data_exploration.ipynb). It joins the event and extraction worksheets on both `docid` and `text`, strips column-name whitespace and fills missing cells with `N/A`. The [loader](../src/data_loader.py) reads CSV values as strings and keeps empty cells intact. Use the [data guide](../data/README.md) for acquisition and handling.

[Notebook 07](../notebooks/07_prepare_sft_dataset.ipynb) creates the Direct JSON V2 examples. It reuses a saved training/development partition if present. Otherwise, it samples a rounded 10% of the official training pool for development with pandas and random state 42. The preserved membership check found 2,855 and 317 disjoint IDs covering the original pool. Recreating the sample depends on source row order.

| Task | JSON key | Meaning |
| --- | --- | --- |
| 1 | `food_safety_event` | Recall, outbreak or neither |
| 2 | `organization` | Organisation associated with the incident |
| 2 | `product` | Affected food or product |
| 2 | `cause` | Reported cause or hazard |
| 2 | `disease` | Reported illness |
| 2 | `number_of_people_affected` | Stated number of affected people |
| 2 | `location` | Location associated with the incident |

The spelling `organization` is part of the schema. The model supplies seven strings. The pipeline carries `docid` separately for alignment.

## Adapting the models

The [training script](../scripts/train_lora_sft.py) applies supervised fine-tuning (SFT) to low-rank adapters over quantised base models (QLoRA). Each training pair contains an article and a target JSON response. The main runs mask the instruction and article tokens so that the loss trains the model to produce the response.

| Setting | Main runs |
| --- | --- |
| Quantisation | 4-bit NF4 |
| LoRA rank, alpha, dropout | 16, 32, 0.05 |
| Adapted projections | Query, key, value, output, gate, up and down |
| Sequence limit | 4,096 tokens during training |
| Optimisation | 1 epoch, learning rate 0.0002, cosine schedule, warm-up ratio 0.03 |
| Batching | 1 example per device, 8 accumulation steps |
| Seed | 42 for the historical comparison |

The [configurations](../configs/) request `assistant_only` supervision. The historical runtime records show completion-only masking through a collator. Library version and chat-template support influence which code path runs. Inspect the resolved supervision mode and the number of supervised tokens before interpreting a new training run.

In the original Mistral run, long inputs could leave no response tokens to supervise. The corrected path shortens the article while preserving the assistant response. The [dataset check](../scripts/check_mistral_full_dataset_response_preservation.py) inspects that boundary. The final ensemble uses the [corrected Mistral configuration](../configs/mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch.yaml).

## From generated text to a candidate

[Adapter inference](../scripts/predict_lora_sft.py) used greedy decoding with up to 3,072 input tokens and 256 new tokens in the main comparison. The historical parser attempts to decode the text from the first opening brace to the last closing brace. Multiple objects or malformed output can therefore fail parsing.

Parsing and schema validation are separate. A decoded object passes the schema check if its key set matches the requested fields and all values are strings. Missing keys and failed parses produce empty field values in the JSON-to-row helper. A configured missing-value marker may replace those blanks. The historical run retained 357 rows per model, including five Mistral outputs that failed parsing.

## Which candidate wins?

The [standalone combiner](../final_framework/combine_predictions.py) accepts three prediction tables with unique, populated IDs and the same document set. It calls the historical [`choose_majority_value` function](../scripts/analyze_llama_qwen_mistral_majority_vote.py). Only the three candidate values enter the decision. The research analysis script also loads reference labels to measure the effects of those choices.

```mermaid
flowchart TD
    A["Normalise each of three field values"] --> B{"Does Llama agree with Qwen or Mistral?"}
    B -->|Yes| C["Keep the original Llama string"]
    B -->|No| D{"Do Qwen and Mistral agree?"}
    D -->|Yes| E["Keep the original Qwen string"]
    D -->|No| F["Fall back to the original Llama string"]
```

Missing values participate in the vote. Two missing predictions can overrule one populated prediction. When values agree after normalisation, the chosen model's original spelling and punctuation survive in the output.

## Scoring

The [evaluator](../src/evaluate.py) aligns rows by `docid`. It rejects duplicate IDs and, by default, missing predictions for labelled articles. Extra prediction IDs are counted separately. All seven fields use the same normalisation procedure.

1. Convert values to strings, apply Unicode NFKC, trim and lowercase.
2. Treat recognised missing-answer markers as empty. Replace `&` with `and` and remove apostrophes.
3. Replace runs of characters outside ASCII letters and digits with spaces, collapse whitespace and check missing markers again.

This rule can collapse distinctions in punctuation and discard non-ASCII letters. Exact matching requires equality of the resulting strings.

| Normalised prediction and reference | TP | FP | FN | Exact match |
| --- | ---: | ---: | ---: | ---: |
| Same non-empty value | 1 | 0 | 0 | 1 |
| Different non-empty values | 0 | 1 | 1 | 0 |
| Prediction only | 0 | 1 | 0 | 0 |
| Reference only | 0 | 0 | 1 | 0 |
| Both absent | 0 | 0 | 0 | 1 |

For each field, aggregate the counts over all articles and compute `2TP / (2TP + FP + FN)`. A zero denominator yields zero. Task 1 uses the event field alone. Task 2 averages the six extraction F1 scores. The seven-field result weights each field equally, so it equals `(Task 1 + 6 × Task 2) / 7`.

Token F1 counts repeated tokens using multiset overlap. Jaccard similarity divides the intersection of the unique token sets by their union. Both metrics give 1 for two empty values and 0 when only one is empty. The evaluator averages these article scores within each field, then averages across fields. The [error analysis](error_analysis.md) shows why these distinctions matter.
