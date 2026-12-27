# What changed when the models voted?

On the 357 official validation articles, the vote raised seven-field Exact F1 from **0.7678 to 0.7788**. All six extraction fields improved. Event classification lost one correct prediction. The largest F1 gains came from disease and the number of people affected.

![Paired points compare the historical Llama model and the three-model vote on each field. The table below gives all values.](figures/per_field.svg)

| Field | Adapted Llama | Majority vote | Change |
| --- | ---: | ---: | ---: |
| Food safety event | 0.9664 | 0.9636 | −0.0028 |
| Organisation | 0.9053 | 0.9088 | +0.0035 |
| Product | 0.7846 | 0.7923 | +0.0077 |
| Cause | 0.6352 | 0.6415 | +0.0063 |
| Disease | 0.7582 | 0.7867 | +0.0285 |
| People affected | 0.6431 | 0.6647 | +0.0216 |
| Location | 0.6820 | 0.6942 | +0.0122 |
| Six extraction fields | 0.7347 | 0.7480 | +0.0133 |
| All seven fields | 0.7678 | 0.7788 | +0.0110 |

The figure and first seven rows use `llama_hist_official` and `lqm_majority` from [per-field results](../results/PER_FIELD_RESULTS.csv). The task summaries come from [master results](../results/MASTER_RESULTS.csv). Differences use full precision before rounding.

## Why a small number of decisions mattered

The [voting rule](methodology.md) changes Llama's normalised value only when Qwen and Mistral agree with each other and disagree with Llama. A private replay of the saved candidate tables identified 140 such decisions out of 2,499.

| Agreement after normalisation | Decisions | Returned string |
| --- | ---: | --- |
| All three agree | 1,940 | Llama |
| Llama and Qwen only | 158 | Llama |
| Llama and Mistral only | 157 | Llama |
| Qwen and Mistral only | 140 | Qwen |
| All three differ | 104 | Llama |

Of the 140 changes, **65 corrected an error**, 45 replaced a correct value with a wrong one and 30 exchanged one wrong value for another. The net gain was 20 exact matches. Dividing 20 by 2,499 gives the increase in mean exact match, about 0.0080. Exact F1 rose by 0.0110 because it counts false positives and false negatives within each field before averaging.

The replay matched all 2,499 saved decisions both as original strings and after normalisation. The aggregate tables contain the scores. Recounting the agreement patterns requires the private article-level candidates.

## How missing values affect interpretation

The number of people affected illustrates the difference between metrics. For this field, 179 of 357 validation records had both an empty reference and an empty prediction. Those records count as perfect matches for exact match, token F1 and Jaccard similarity. They add nothing to the Exact F1 counts.

| People affected, majority vote | Value |
| --- | ---: |
| True positives | 112 |
| False positives | 57 |
| False negatives | 56 |
| Exact match | 0.8151 |
| Exact F1 | 0.6647 |
| Token F1 | 0.8759 |
| Jaccard similarity | 0.8599 |

The Exact F1 calculation is `224 / (224 + 57 + 56)`. Token overlap can also reward partial matches. A larger token score alone cannot tell us how often the system extracted the right count.

## What remains difficult

Cause had the lowest voted Exact F1 at 0.6415. Location reached 0.6942. The vote improved location Exact F1 even though average token F1 for that field fell from 0.8137 to 0.8085. The two metrics reward different properties of the predictions.

The [three-model oracle](../scripts/analyze_llama_qwen_mistral_oracle_upper_bound.py) used reference labels to select available correct answers and scored 0.8521. The gap of 0.0733 measures the difference from that diagnostic choice on these candidates. It does not predict the improvement a new verifier would achieve. When every candidate misses an answer, a selector restricted to those candidates cannot supply it.
