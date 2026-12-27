# Generative Information Extraction from Food Safety News Articles

**Nanyang Technological University, Singapore · Computer Science Final Year Project · 2026**

Can small open-weight language models turn a news article into a reliable food safety record? This project compares prompting, response-only QLoRA fine-tuning and ways of combining models. On **357 labelled FORCE validation articles**, Llama scored **0.7678** seven-field macro Exact F1, the best of the three individual adapters used in the final vote. Voting raised that score to **0.7788**.

The three models read each article independently. They may contribute different fields to the same record.

```mermaid
flowchart TD
  A["Food safety article"] --> L["Llama 3.1 8B"]
  A --> Q["Qwen 2.5 7B"]
  A --> M["Mistral 7B v0.3"]
  L --> V["Vote on each normalised field"]
  Q --> V
  M --> V
  V --> J["Return seven original strings as JSON"]
  J --> E["Evaluate against validation labels"]
```

## Try the vote offline

From the repository root, use a fresh Python environment. The local CPU verification used Python 3.14 on Windows. Install the lightweight packages once.

```sh
python -m pip install -r requirements.txt
python examples/demo.py
```

Run the regression tests with `python -m pytest -q`. The demo and tests need no GPU, credentials, network connection after setup, dataset or trained weights.

The demo supplies fictional candidates and calls the [research voting function](scripts/analyze_llama_qwen_mistral_majority_vote.py) and [evaluator](src/evaluate.py). It performs no language model inference.

> Cloudmere East traced 8 cases of violet fever to honey rolls from Kiteglass & Co. Tests identified the fictional agent violet spore.

The `prediction` entry in the demo output is

```json
{
  "food_safety_event": "Foodborne Disease Outbreak",
  "organization": "Kiteglass & Co.",
  "product": "Honey Rolls",
  "cause": "",
  "disease": "violet fever",
  "number_of_people_affected": "8",
  "location": "Cloudmere"
}
```

Two candidates agree on the product after normalisation, so the vote preserves Qwen’s spelling. Two missing cause values also agree, losing a correct Llama answer. Three different locations trigger the Llama fallback, which misses “East”. Those two errors leave five of seven fields correct.

## What improved?

Each row below uses the same official validation split. Task 1 classifies the event. Task 2 averages Exact F1 across the other six fields. The last column weights each of the seven fields equally.

| Approach | Event | Six extraction fields | Seven fields |
| --- | ---: | ---: | ---: |
| Llama prompt baseline, reported V5 | 0.9255 | 0.5219 | 0.5795 |
| Qwen 2.5 7B QLoRA | 0.9608 | 0.7150 | 0.7501 |
| Mistral 7B QLoRA, corrected truncation | 0.9619 | 0.7152 | 0.7505 |
| Gemma 2 9B QLoRA | 0.9649 | 0.7345 | 0.7674 |
| Llama 3.1 8B QLoRA | **0.9664** | 0.7347 | 0.7678 |
| Two-model per-field margin, validation-tuned | **0.9664** | 0.7404 | 0.7727 |
| Learned override selector | 0.9636 | 0.7460 | 0.7771 |
| Development-tuned field selector | **0.9664** | 0.7474 | 0.7787 |
| **Three-model majority vote** | 0.9636 | **0.7480** | **0.7788** |

![Per-field Exact F1 for Llama and the three-model vote](docs/figures/per_field.svg)

The vote improved all six extraction fields, with the largest gain in disease. Event F1 fell slightly. The gap to the development-tuned selector was only 0.0001. See the [error analysis](docs/error_analysis.md) for the 65 corrections, 45 regressions and 30 changes that remained wrong.

The three-model gold-aware oracle reached **0.8521** by consulting reference answers. This measures potential complementarity and cannot be used for prediction. The official test set has no public labels in this study. Validation was consulted repeatedly and no matched-seed ensemble comparison establishes statistical significance.

## What can be reproduced?

| Workflow | Evidence and requirements |
| --- | --- |
| Demonstration and automated checks | Runs with the public source and lightweight dependencies |
| Original preprocessing and SFT preparation | Checked privately against archived outputs. Bring authorised FORCE workbooks |
| Voting and scoring | Private comparison matched all **2,499** field decisions, including the raw strings. Bring your own candidate CSVs for a new run |
| Training and generation | Reconstructed GPU recipe. Base model access and locally trained adapters required. Fresh training was not repeated |
| Earlier research | Some prompts, private examples, hardware details and historical revisions remain unavailable |

## Explore the project

| Location | Use |
| --- | --- |
| [Methodology](docs/methodology.md) and [data](data/README.md) | Output schema, split preparation, agreement rule and metrics |
| [Reproduction guide](docs/reproducibility.md) | CPU commands, GPU recipes and access requirements |
| [Research history](docs/research_history.md) and [experiments](docs/experiments.md) | Prompting, training, verifiers, selectors, data quality and unsuccessful variants |
| [Results](results/README.md) | 100 historical records, 100 supplementary evidence entries and 652 field rows |
| [Script guide](scripts/README.md) | Follow the workflow from workbooks to scored predictions, or start with existing CSVs |
| [Configuration guide](configs/README.md) | Choose the three training recipes, pin model revisions and review code permissions |
| [Experiment map](experiments/README.md) | Trace a published score to its implementation and identify historical scripts with different loading defaults |
| [Prompt templates](prompts), [notebooks](notebooks) and [core modules](src) | Explore the original methods and evaluation logic |
| [Tests](tests) and [synthetic demo](examples/demo.py) | Behavioural checks and worked example |
| [Limitations](docs/limitations.md) | Validation reuse, missing provenance, restrictions and unsupported conclusions |

## Research context and attribution

This repository accompanies a 2026 NTU final-year project. It is a student research implementation. Credit for the benchmark and shared task belongs to their authors and organisers.

- Jana, Sinha and Dasgupta (2024). [FORCE benchmark paper](https://aclanthology.org/2024.smm4h-1.38/), SMM4H 2024.
- [SMM4H-HeaRD 2025 shared tasks](https://healthlanguageprocessing.org/smm4h-2025/), Task 5.
- Dettmers and colleagues (2023). [QLoRA](https://arxiv.org/abs/2305.14314). Hu and colleagues (2021). [LoRA](https://arxiv.org/abs/2106.09685).

Thanks to the project supervisor, the university and the contributors to the datasets, models and software used here. The project makes no claim of peer-reviewed publication. No software licence has been selected. Data, model weights, private annotations and article-level evidence are excluded. Consult the relevant rights holders before reuse or redistribution.
