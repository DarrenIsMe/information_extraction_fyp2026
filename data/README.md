# FORCE data and schema

## Obtain the research inputs

Start with the [2025 organiser page](https://healthlanguageprocessing.org/smm4h-2025/) and locate Task 5. The [official competition](https://codalab.lisn.upsaclay.fr/competitions/22154) identifies the task. Follow the organisers’ current registration and use conditions. If the files are no longer available there, request the 2025 Task 5 release from the organisers. The [2024 paper](https://aclanthology.org/2024.smm4h-1.38/) describes the underlying benchmark. Check the release and split sizes before comparing results.

The public demonstration uses fictional data. For a private reproduction, put the authorised workbooks in `data/raw/force_2025/` in a separate local working copy.

| Workbook | Rows | Role |
| --- | ---: | --- |
| `SMM4H-2025-Task5-Train.xlsx` | 3,172 | Labelled pool used for fine-tuning and internal development |
| `SMM4H-2025-Task5-Validation.xlsx` | 357 | Labelled official validation |
| `SMM4H-2025-Task5-Test.xlsx` | 1,005 | Unlabelled articles |

Run `python src/prepare.py --raw-dir data/raw/force_2025 --output-dir data/processed/force_2025`. It refuses to overwrite earlier exports. The labelled sheets join on `docid` and `text`. The three CSVs are `train.csv`, `validation.csv` and `test_unlabelled.csv`. The historical loader expects all three. Use strings for identifiers and keep empty strings when reading.

## Seven fields

| Key | Meaning |
| --- | --- |
| `food_safety_event` | Event category, covering recall, foodborne outbreak or neither |
| `organization` | Organisation associated with the event |
| `product` | Affected food or product |
| `cause` | Agent or reason associated with the event |
| `disease` | Illness mentioned in the article |
| `number_of_people_affected` | Textual count of affected people |
| `location` | Relevant geographical span |

The original key `organization` is retained in code and data. Unavailable values are handled by the historical normaliser. A number is represented as an extracted string.

## Split discipline

The [SFT notebook](../notebooks/07_prepare_sft_dataset.ipynb) draws a 317-article internal development set from training using seed 42 and retains 2,855 training articles. It reuses split lists if they already exist. Use a fresh work area for a fresh split. The conversion logic and prompts for Direct JSON V2 are in that notebook.

The development compatibility helper writes the same 317 examples into three differently named CSVs. Record the source directory, document membership and count with every run. The cleaned and revised supervision studies have different inputs and must be tracked separately. No test gold was available.

Keep all acquired data, SFT examples, predictions and derived records private. The preparer does not download data or grant permission to redistribute it. Access to the official workbooks does not provide access to the separate supervisor-provided annotations.
