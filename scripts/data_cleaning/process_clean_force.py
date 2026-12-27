"""Convert frozen FORCE Cleaned V1 into the generic processed schema.

This Stage 4 script performs schema preparation only. Generated rows come
exclusively from the frozen files in ``data/cleaned/force_v1``. The earlier
``data/processed/force_2025`` files are opened only as read-only comparison
references for the required provenance report; they never populate an output.

There is deliberately no text cleaning, label normalization, row filtering,
deduplication, model-specific formatting, or train/dev splitting in this file.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned" / "force_v1"
ORIGINAL_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "force_2025"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_clean" / "force_v1"

LABEL_COLUMNS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
LABELLED_OUTPUT_COLUMNS = ["docid", "text", *LABEL_COLUMNS]
TEST_OUTPUT_COLUMNS = ["docid", "text"]
LABELLED_CLEANED_COLUMNS = [
    "docid",
    "text_original",
    "text_clean",
    *LABEL_COLUMNS,
]
TEST_CLEANED_COLUMNS = ["docid", "text_original", "text_clean"]

SPLIT_FILES = {
    "train": {
        "input": "train_clean.csv",
        "output": "train.csv",
        "original_processed": "train.csv",
    },
    "validation": {
        "input": "validation_clean.csv",
        "output": "validation.csv",
        "original_processed": "validation.csv",
    },
    "test": {
        "input": "test_clean.csv",
        "output": "test_unlabelled.csv",
        "original_processed": "test_unlabelled.csv",
    },
}

EXPECTED_ROWS = {"train": 3165, "validation": 357, "test": 1005}

FROZEN_INPUT_SHA256 = {
    "train_clean.csv": "f4728140736f2e40f223ff4f1f525ae249e6734cb4c49d9b858d3d60244bd954",
    "validation_clean.csv": "c0c9c9dc8993e8b35a3f209676243e5f60f95d815273877bb3301f6bedd03f27",
    "test_clean.csv": "3fb589a1a512a5c72220b591007f9318ccc4a7c8f4eaa2800996310dd55c8a8a",
}

ORIGINAL_PROCESSED_SHA256 = {
    "train.csv": "e5475e9bb066b2f497b55fbc23ed8f6072f265c01cae9184580f78ead5e6bfac",
    "validation.csv": "c2782aa261d525e2e6b773762e4774b085c80cc321923418a8c2d3c786528189",
    "test_unlabelled.csv": "f7e3f29734b117e709ece29afbb785b6237f917056d09981d55073372b2e9a48",
}

TEXT_CHANGE_TYPES = [
    "TEXT_STRIP",
    "TEXT_HTML_ENTITY_DECODE",
    "TEXT_LINE_ENDING_NORMALIZATION",
    "TEXT_HORIZONTAL_WHITESPACE_NORMALIZATION",
    "SUBSCRIPTION_FOOTER_REMOVAL",
]

EXCLUSION_CHANGE_TYPES = {
    "TRAIN_TEST_LEAKAGE_EXCLUSION",
    "WITHIN_TRAIN_DUPLICATE_EXCLUSION",
    "UNUSABLE_SCRAPING_ARTIFACT_EXCLUSION",
}

APPROVED_ANNOTATION_FORMAT_CHANGE_TYPES = {
    "ANNOTATION_STRIP",
    "ANNOTATION_HTML_ENTITY_DECODE",
}


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def verify_expected_hashes(
    directory: Path,
    expected: dict[str, str],
    description: str,
) -> dict[str, str]:
    actual: dict[str, str] = {}
    for filename, expected_hash in expected.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {description} file: {path}")
        digest = sha256_file(path)
        actual[filename] = digest
        if digest != expected_hash:
            raise RuntimeError(
                f"{description} hash mismatch for {filename}: "
                f"expected {expected_hash}, found {digest}. Processing stopped."
            )
    return actual


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )


def require_columns(frame: pd.DataFrame, expected: list[str], name: str) -> None:
    actual = list(frame.columns)
    if actual != expected:
        raise RuntimeError(
            f"Unexpected schema for {name}: expected {expected}, found {actual}"
        )


def empty_cell_counts(frame: pd.DataFrame) -> dict[str, int]:
    return {column: int((frame[column] == "").sum()) for column in frame.columns}


def validate_cleaned_inputs(frames: dict[str, pd.DataFrame]) -> None:
    for split, frame in frames.items():
        expected_columns = (
            TEST_CLEANED_COLUMNS if split == "test" else LABELLED_CLEANED_COLUMNS
        )
        require_columns(frame, expected_columns, f"frozen {split}")
        if len(frame) != EXPECTED_ROWS[split]:
            raise RuntimeError(
                f"Frozen {split} row count is {len(frame)}, expected {EXPECTED_ROWS[split]}"
            )
        duplicate_count = int(frame["docid"].duplicated().sum())
        if duplicate_count:
            raise RuntimeError(f"Frozen {split} contains {duplicate_count} duplicate docids")
        if (frame["text_clean"] == "").any():
            docids = frame.loc[frame["text_clean"] == "", "docid"].tolist()
            raise RuntimeError(f"Frozen {split} contains empty cleaned text: {docids}")

        empty_counts = empty_cell_counts(frame)
        nonzero = {column: count for column, count in empty_counts.items() if count}
        if nonzero:
            raise RuntimeError(
                f"Frozen {split} contains empty spreadsheet-style values: {nonzero}. "
                "No decision was applied."
            )


def build_processed_frames(
    cleaned: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    outputs: dict[str, pd.DataFrame] = {}
    for split, source in cleaned.items():
        if split == "test":
            output = source[["docid", "text_clean"]].copy()
            output.columns = TEST_OUTPUT_COLUMNS
        else:
            output = source[["docid", "text_clean", *LABEL_COLUMNS]].copy()
            output.columns = LABELLED_OUTPUT_COLUMNS
        outputs[split] = output
    return outputs


def validate_processed_frames(
    cleaned: dict[str, pd.DataFrame],
    processed: dict[str, pd.DataFrame],
) -> None:
    for split, output in processed.items():
        source = cleaned[split]
        expected_columns = TEST_OUTPUT_COLUMNS if split == "test" else LABELLED_OUTPUT_COLUMNS
        require_columns(output, expected_columns, f"processed-clean {split}")
        if len(output) != EXPECTED_ROWS[split]:
            raise RuntimeError(f"Processed-clean {split} row count changed")
        if output["docid"].tolist() != source["docid"].tolist():
            raise RuntimeError(f"Processed-clean {split} membership or ordering changed")
        if output["text"].tolist() != source["text_clean"].tolist():
            raise RuntimeError(f"Processed-clean {split} text differs from frozen text_clean")
        if output["docid"].duplicated().any():
            raise RuntimeError(f"Processed-clean {split} contains duplicate docids")
        if (output["text"] == "").any():
            raise RuntimeError(f"Processed-clean {split} contains empty text")
        if split != "test":
            for field in LABEL_COLUMNS:
                if output[field].tolist() != source[field].tolist():
                    raise RuntimeError(
                        f"Processed-clean {split} annotation changed: {field}"
                    )


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    os.replace(temporary, path)


def atomic_write_text(path: Path, value: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )


def load_cleaned_change_log() -> pd.DataFrame:
    path = CLEANED_DIR / "change_log_compact.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen compact change log is missing: {path}")
    return read_csv(path)


def inherited_exclusions(change_log: pd.DataFrame) -> list[dict[str, str]]:
    rows = change_log[
        (change_log["split"] == "train")
        & (change_log["field"] == "__row__")
        & (change_log["change_type"].isin(EXCLUSION_CHANGE_TYPES))
    ]
    exclusions = [
        {
            "docid": row["docid"],
            "change_type": row["change_type"],
            "reason": row["reason"],
            "automatic_or_manual": row["automatic_or_manual"],
            "related_docids": row["related_docids"],
        }
        for row in rows.to_dict("records")
    ]
    return sorted(
        exclusions,
        key=lambda row: int(row["docid"]) if row["docid"].isdigit() else row["docid"],
    )


def annotation_differences(
    split: str,
    original_retained: pd.DataFrame,
    processed: pd.DataFrame,
    change_log: pd.DataFrame,
) -> dict[str, Any]:
    if split == "test":
        return {
            "annotations_available": False,
            "exact_cell_differences": 0,
            "semantic_annotation_differences": 0,
            "details": [],
        }

    details: list[dict[str, Any]] = []
    for field in LABEL_COLUMNS:
        different = original_retained[field].to_numpy() != processed[field].to_numpy()
        for position in different.nonzero()[0]:
            docid = processed.iloc[position]["docid"]
            old_value = original_retained.iloc[position][field]
            new_value = processed.iloc[position][field]
            matching_log = change_log[
                (change_log["split"] == split)
                & (change_log["docid"] == docid)
                & (change_log["field"] == field)
                & (change_log["change_type"].isin(APPROVED_ANNOTATION_FORMAT_CHANGE_TYPES))
                & (change_log["old_value"] == old_value)
                & (change_log["new_value"] == new_value)
            ]
            approved_formatting_only = len(matching_log) == 1
            details.append(
                {
                    "docid": docid,
                    "field": field,
                    "original_processed_value": old_value,
                    "processed_clean_value": new_value,
                    "approved_formatting_only": approved_formatting_only,
                    "change_type": (
                        matching_log.iloc[0]["change_type"]
                        if approved_formatting_only
                        else ""
                    ),
                }
            )

    semantic_count = sum(not item["approved_formatting_only"] for item in details)
    return {
        "annotations_available": True,
        "exact_cell_differences": len(details),
        "approved_formatting_cell_differences": len(details) - semantic_count,
        "semantic_annotation_differences": semantic_count,
        "details": details,
    }


def compare_with_original_processed(
    original: dict[str, pd.DataFrame],
    processed: dict[str, pd.DataFrame],
    change_log: pd.DataFrame,
    exclusions: list[dict[str, str]],
) -> dict[str, Any]:
    comparison: dict[str, Any] = {
        "role_of_original_processed": (
            "Read-only comparison reference; never used to populate Stage 4 outputs."
        ),
        "row_counts": {},
        "text_differences": {},
        "annotation_integrity": {},
    }

    exclusion_docids = {row["docid"] for row in exclusions}
    original_train_docids = original["train"]["docid"].tolist()
    processed_train_docids = processed["train"]["docid"].tolist()
    missing_train_docids = set(original_train_docids) - set(processed_train_docids)
    if missing_train_docids != exclusion_docids:
        raise RuntimeError(
            "Processed-clean training membership does not match inherited exclusions: "
            f"missing={sorted(missing_train_docids)}, "
            f"logged={sorted(exclusion_docids)}"
        )
    if len(exclusion_docids) != 7:
        raise RuntimeError(f"Expected seven inherited exclusions, found {len(exclusion_docids)}")

    for split in ("train", "validation", "test"):
        old = original[split]
        new = processed[split]
        old_ids = old["docid"].tolist()
        new_ids = new["docid"].tolist()
        if not set(new_ids).issubset(set(old_ids)):
            raise RuntimeError(f"Processed-clean {split} includes unknown docids")

        old_by_docid = old.set_index("docid", drop=False)
        retained = old_by_docid.loc[new_ids].reset_index(drop=True)
        text_difference_mask = retained["text"].to_numpy() != new["text"].to_numpy()
        differing_docids = set(new.loc[text_difference_mask, "docid"])

        by_change_type = {}
        for change_type in TEXT_CHANGE_TYPES:
            changed_docids = set(
                change_log.loc[
                    (change_log["split"] == split)
                    & (change_log["field"] == "text")
                    & (change_log["change_type"] == change_type),
                    "docid",
                ]
            )
            by_change_type[change_type] = len(differing_docids & changed_docids)

        comparison["row_counts"][split] = {
            "original_processed": len(old),
            "processed_clean": len(new),
            "difference": len(new) - len(old),
        }
        comparison["text_differences"][split] = {
            "retained_records_compared": len(new),
            "original_processed_text_not_equal_to_processed_clean_text": int(
                text_difference_mask.sum()
            ),
            "by_frozen_change_type_nonexclusive": by_change_type,
            "breakdown_note": (
                "Counts overlap because one frozen record can have multiple Stage 3 "
                "text transformations. Stage 4 introduced none of them."
            ),
        }
        comparison["annotation_integrity"][split] = annotation_differences(
            split,
            retained,
            new,
            change_log,
        )

        if split in {"validation", "test"} and old_ids != new_ids:
            raise RuntimeError(f"Original processed {split} membership/order changed")

    train_annotation = comparison["annotation_integrity"]["train"]
    validation_annotation = comparison["annotation_integrity"]["validation"]
    if train_annotation["semantic_annotation_differences"] != 0:
        raise RuntimeError("Semantic training annotation difference detected")
    expected_format_detail = [
        {
            "docid": os.environ["FORCE_CASE_014"],
            "field": "product",
            "original_processed_value": os.environ["FORCE_PRODUCT_ENCODED"],
            "processed_clean_value": os.environ["FORCE_PRODUCT_DECODED"],
            "approved_formatting_only": True,
            "change_type": "ANNOTATION_HTML_ENTITY_DECODE",
        }
    ]
    if train_annotation["details"] != expected_format_detail:
        raise RuntimeError(
            "Training annotation differences do not match the approved docid ref_014 HTML decode"
        )
    if validation_annotation["exact_cell_differences"] != 0:
        raise RuntimeError("Validation annotation difference detected")

    comparison["excluded_training_docids"] = exclusions
    comparison["validation_docids_unchanged"] = True
    comparison["test_docids_unchanged"] = True
    return comparison


def readme_text(summary: dict[str, Any]) -> str:
    output_rows = summary["outputs"]
    comparison = summary["comparison_with_original_processed"]
    exclusions = summary["inherited_training_exclusions"]
    exclusion_lines = "\n".join(
        f"- `{row['docid']}` — `{row['change_type']}`"
        for row in exclusions
    )
    hash_lines = "\n".join(
        f"- `{details['path']}` — SHA-256 `{details['sha256']}`"
        for details in output_rows.values()
    )
    text_lines = "\n".join(
        "- "
        + split.capitalize()
        + ": "
        + str(details["original_processed_text_not_equal_to_processed_clean_text"])
        + " of "
        + str(details["retained_records_compared"])
        for split, details in comparison["text_differences"].items()
    )

    return f"""# Processed Clean FORCE V1

## Purpose

Processed Clean FORCE V1 is the generic training-ready CSV representation of the frozen FORCE Cleaned V1 corpus. It is not another cleaning stage. Stage 4 only selects columns and renames `text_clean` to `text` for compatibility with downstream experiment pipelines.

Stage 4 made zero new cleaning decisions, zero new row exclusions, and zero semantic annotation modifications.

## Dataset layers

1. **Raw FORCE** — official immutable XLSX workbooks in `data/raw/force_2025/`.
2. **Original processed FORCE** — earlier schema/CSV preparation of the uncleaned benchmark in `data/processed/force_2025/`.
3. **FORCE Cleaned V1** — frozen quality-improved derivative with cleaning and review provenance in `data/cleaned/force_v1/`.
4. **Processed Clean FORCE V1** — this schema-only representation in `data/processed_clean/force_v1/`.

The original processed files are used only as read-only comparison references. Every output value comes from frozen FORCE Cleaned V1.

## Output schemas

Training and validation:

`docid, text, food_safety_event, organization, product, cause, disease, number_of_people_affected, location`

Test:

`docid, text`

In every output, `text` equals the corresponding frozen `text_clean`. `text_original` is intentionally omitted because it remains available in the cleaned provenance layer. Missing annotations remain the literal string `N/A`.

## Row counts

| Split | Rows |
|---|---:|
| Train | {output_rows['train']['row_count']} |
| Validation | {output_rows['validation']['row_count']} |
| Test | {output_rows['test']['row_count']} |

The output docid membership and ordering exactly match the frozen cleaned splits.

## Inherited training exclusions

No row was excluded during Stage 4. The seven absent training records were inherited from FORCE Cleaned V1:

{exclusion_lines}

## Comparison with original processed FORCE

Original processed training has 3,172 rows; processed-clean training has 3,165 rows. Validation remains 357 rows and test remains 1,005 rows, with unchanged membership and order.

Retained records whose original processed `text` differs from processed-clean `text`:

{text_lines}

These differences are effects of frozen Stage 3 cleaning. The non-exclusive transformation breakdown is recorded in `processing_summary.json`.

One product annotation changed only through HTML entity decoding. See the local comparison for details.

## Output hashes

{hash_lines}

## Reproduction

From the repository root:

```powershell
python scripts/data_cleaning/process_clean_force.py
```

The script contains no timestamp or volatile metadata. Repeated runs produce byte-identical outputs when the frozen inputs and script are unchanged.
"""


def main() -> None:
    output_dir = DEFAULT_OUTPUT_DIR.resolve()

    # Hash verification happens before the output directory is created or written.
    frozen_hashes = verify_expected_hashes(
        CLEANED_DIR,
        FROZEN_INPUT_SHA256,
        "frozen Cleaned V1 input",
    )
    original_processed_hashes = verify_expected_hashes(
        ORIGINAL_PROCESSED_DIR,
        ORIGINAL_PROCESSED_SHA256,
        "original processed comparison reference",
    )
    cleaned_tree_before = tree_hashes(CLEANED_DIR)

    cleaned = {
        split: read_csv(CLEANED_DIR / details["input"])
        for split, details in SPLIT_FILES.items()
    }
    validate_cleaned_inputs(cleaned)
    change_log = load_cleaned_change_log()
    exclusions = inherited_exclusions(change_log)

    processed = build_processed_frames(cleaned)
    validate_processed_frames(cleaned, processed)

    # These frames are comparison references only, never output sources.
    original_processed = {
        split: read_csv(ORIGINAL_PROCESSED_DIR / details["original_processed"])
        for split, details in SPLIT_FILES.items()
    }
    for split, frame in original_processed.items():
        expected_columns = TEST_OUTPUT_COLUMNS if split == "test" else LABELLED_OUTPUT_COLUMNS
        require_columns(frame, expected_columns, f"original processed {split}")

    comparison = compare_with_original_processed(
        original_processed,
        processed,
        change_log,
        exclusions,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, frame in processed.items():
        atomic_write_csv(output_dir / SPLIT_FILES[split]["output"], frame)

    # Re-read serialized files so validation covers the actual artifacts.
    written = {
        split: read_csv(output_dir / details["output"])
        for split, details in SPLIT_FILES.items()
    }
    validate_processed_frames(cleaned, written)

    output_details: dict[str, dict[str, Any]] = {}
    for split, details in SPLIT_FILES.items():
        output_path = output_dir / details["output"]
        output_details[split] = {
            "path": relative_path(output_path),
            "row_count": len(written[split]),
            "columns": list(written[split].columns),
            "sha256": sha256_file(output_path),
        }

    summary: dict[str, Any] = {
        "dataset": "Processed Clean FORCE V1",
        "stage": "4 generic schema preparation",
        "input_frozen_files": {
            split: {
                "path": relative_path(CLEANED_DIR / details["input"]),
                "sha256": frozen_hashes[details["input"]],
            }
            for split, details in SPLIT_FILES.items()
        },
        "processing_script": {
            "path": relative_path(Path(__file__).resolve()),
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(Path(__file__).resolve()),
            "operation": "select columns and rename text_clean to text",
            "contains_cleaning_logic": False,
        },
        "outputs": output_details,
        "output_schemas": {
            "train": LABELLED_OUTPUT_COLUMNS,
            "validation": LABELLED_OUTPUT_COLUMNS,
            "test": TEST_OUTPUT_COLUMNS,
        },
        "missing_value_representation": {
            "annotation_missing_value": "N/A",
            "reader_setting": "keep_default_na=False and na_filter=False",
            "empty_spreadsheet_style_values_found": 0,
        },
        "inherited_training_exclusions": exclusions,
        "comparison_reference_files": {
            split: {
                "path": relative_path(
                    ORIGINAL_PROCESSED_DIR / details["original_processed"]
                ),
                "sha256": original_processed_hashes[details["original_processed"]],
            }
            for split, details in SPLIT_FILES.items()
        },
        "comparison_with_original_processed": comparison,
        "integrity_checks": {
            "frozen_input_hashes_verified": True,
            "frozen_cleaned_v1_unchanged": True,
            "original_processed_force_unchanged": True,
            "row_counts_match_expected": True,
            "docid_membership_and_order_match_frozen_inputs": True,
            "duplicate_docids": 0,
            "empty_processed_text_records": 0,
            "processed_text_equals_frozen_text_clean": True,
            "validation_annotations_equal_frozen_cleaned_v1": True,
            "semantic_annotation_modifications": 0,
            "new_cleaning_decisions": 0,
            "new_row_exclusions": 0,
        },
        "scope_exclusions": [
            "No SFT or model-specific JSONL",
            "No BIO or IOB labels",
            "No tokenization",
            "No new train/dev split",
            "No model training",
        ],
        "volatile_timestamp_included": False,
    }

    atomic_write_json(output_dir / "processing_summary.json", summary)
    atomic_write_text(output_dir / "README.md", readme_text(summary))

    if tree_hashes(CLEANED_DIR) != cleaned_tree_before:
        raise RuntimeError("Frozen Cleaned V1 changed during Stage 4")
    verify_expected_hashes(
        CLEANED_DIR,
        FROZEN_INPUT_SHA256,
        "frozen Cleaned V1 input",
    )
    verify_expected_hashes(
        ORIGINAL_PROCESSED_DIR,
        ORIGINAL_PROCESSED_SHA256,
        "original processed comparison reference",
    )

    print(f"Processed Clean FORCE V1 created: {output_dir}")
    print(
        "rows: "
        + "; ".join(f"{split}={len(frame)}" for split, frame in written.items())
    )
    for split, details in output_details.items():
        print(f"SHA256 {details['path']}: {details['sha256']}")
    print("Stage 4 new cleaning decisions: 0")
    print("Stage 4 new exclusions: 0")
    print("Stage 4 semantic annotation modifications: 0")
    print("Frozen Cleaned V1 and original processed FORCE are unchanged.")


if __name__ == "__main__":
    main()
