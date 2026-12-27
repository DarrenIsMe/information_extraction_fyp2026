"""Deterministic, read-only data-quality audit for the FORCE dataset.

The script reads the official FORCE XLSX workbooks, reconstructs the labelled
splits using the original subtask merge, and writes audit reports only. It does
not write cleaned data or modify any source/processed dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import platform
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import openpyxl
import pandas as pd


SCRIPT_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "force_2025"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_cleaning" / "force_v1"

SOURCE_PATHS = {
    "train": RAW_DIR / "SMM4H-2025-Task5-Train.xlsx",
    "validation": RAW_DIR / "SMM4H-2025-Task5-Validation.xlsx",
    "test": RAW_DIR / "SMM4H-2025-Task5-Test.xlsx",
}

PROTECTED_PROCESSED_PATHS = {
    "train": PROJECT_ROOT / "data" / "processed" / "force_2025" / "train.csv",
    "validation": PROJECT_ROOT / "data" / "processed" / "force_2025" / "validation.csv",
    "test": PROJECT_ROOT / "data" / "processed" / "force_2025" / "test_unlabelled.csv",
}

STAGE1_SOURCE_SHA256 = {
    "train": "5ed88cfbb2e3d8a4b30c07df91861a1569028f7c6761ed6b7ba8881077a7ddca",
    "validation": "54ceb1f7f13cfc044f520a76d15385f28ad285e6b5ccc2ae6151b902428a9d72",
    "test": "30ff0a014664e330685ce05a090e7449aeb20885c12609c0b803161f654c087f",
}

STAGE1_PROCESSED_SHA256 = {
    "train": "e5475e9bb066b2f497b55fbc23ed8f6072f265c01cae9184580f78ead5e6bfac",
    "validation": "c2782aa261d525e2e6b773762e4774b085c80cc321923418a8c2d3c786528189",
    "test": "f7e3f29734b117e709ece29afbb785b6237f917056d09981d55073372b2e9a48",
}

EXPECTED_ROWS = {"train": 3_172, "validation": 357, "test": 1_005}
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}

LABEL_COLUMNS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

TRAIN_VALID_COLUMNS = ["docid", "text", *LABEL_COLUMNS]
TEST_COLUMNS = ["docid", "text"]

SHORT_ARTICLE_CHAR_THRESHOLD = 200
LONG_ARTICLE_CHAR_THRESHOLD = 15_000
EXTREMELY_LONG_ANNOTATION_CHARS = 1_000

NEAR_DUPLICATE_MIN_ANALYSIS_THRESHOLD = 0.80
NEAR_DUPLICATE_REPORT_THRESHOLD = 0.85
NEAR_DUPLICATE_COUNT_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)
NEAR_DUPLICATE_SHINGLE_SIZE = 5
MAX_SHINGLE_DOCUMENT_FREQUENCY = 100

BOILERPLATE_MIN_DOCUMENTS = 10
BOILERPLATE_MIN_CHARS = 40
BOILERPLATE_MAX_CHARS = 500
BOILERPLATE_MIN_WORDS = 6
BOILERPLATE_MAX_WORDS = 80

MISSING_LIKE_TOKENS = {
    "",
    "n/a",
    "na",
    "n.a.",
    "none",
    "null",
    "nan",
    "unknown",
    "not available",
    "not applicable",
}

HTML_ENTITY_RE = re.compile(r"&(?:#[0-9]+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]+);")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"]+")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
REPEATED_SPACE_RE = re.compile(r" {2,}")
REPEATED_NEWLINE_RE = re.compile(r"(?:\r?\n[ \t]*){2,}")
CURLY_QUOTE_RE = re.compile(r"[‘’‚‛“”„‟]")
DASH_VARIANT_RE = re.compile(r"[‐‑‒–—―]")

KNOWN_WEB_PATTERNS = {
    "food_safety_news_subscription": re.compile(
        r"(?i)to sign up for a free subscription to Food Safety News,? click here"
    ),
    "skip_to_content": re.compile(r"(?i)\bskip to (?:main )?content\b"),
    "privacy_or_terms_navigation": re.compile(
        r"(?i)\b(?:privacy policy|terms (?:of use|and conditions))\b"
    ),
    "newsletter_navigation": re.compile(
        r"(?i)\b(?:subscribe to (?:our|the) newsletter|sign up for (?:our|the) newsletter)\b"
    ),
    "share_navigation": re.compile(r"(?i)\bshare this (?:article|story)\b"),
    "food_safety_news_domain": re.compile(r"(?i)\bwww\.foodsafetynews\.com\b"),
}

CSV_SCHEMAS = {
    "structural_issues.csv": [
        "split",
        "docid",
        "row_number",
        "issue_type",
        "field",
        "current_value",
        "evidence",
        "proposed_action",
        "safe_for_automatic_cleaning",
    ],
    "text_issues.csv": [
        "split",
        "docid",
        "row_number",
        "issue_type",
        "occurrence_count",
        "evidence",
        "proposed_action",
        "safe_for_automatic_cleaning",
    ],
    "boilerplate_candidates.csv": [
        "candidate_id",
        "detection_method",
        "phrase",
        "normalized_phrase",
        "affected_document_count",
        "affected_splits",
        "example_docids",
        "sample_contexts",
        "proposed_action",
        "safe_for_automatic_cleaning",
    ],
    "exact_duplicates.csv": [
        "group_id",
        "group_size",
        "split_count",
        "splits",
        "split",
        "docid",
        "row_number",
        "text_length",
        "text_sha256",
        "annotation_signature",
    ],
    "normalized_duplicates.csv": [
        "group_id",
        "group_size",
        "split_count",
        "splits",
        "split",
        "docid",
        "row_number",
        "original_text_variant_count",
        "normalized_text_sha256",
        "normalization_only_match",
        "annotation_signature",
    ],
    "near_duplicate_candidates.csv": [
        "pair_id",
        "split_a",
        "docid_a",
        "row_number_a",
        "split_b",
        "docid_b",
        "row_number_b",
        "word_5_shingle_jaccard",
        "exact_text_match",
        "normalized_text_match",
        "annotations_available",
        "annotations_match",
        "differing_annotation_fields",
    ],
    "cross_split_overlap.csv": [
        "split_pair",
        "split_a",
        "docid_a",
        "row_number_a",
        "split_b",
        "docid_b",
        "row_number_b",
        "overlap_types",
        "same_docid",
        "exact_text_match",
        "normalized_text_match",
        "strong_near_duplicate_match",
        "word_5_shingle_jaccard",
        "annotations_available",
        "annotations_match",
        "differing_annotation_fields",
    ],
    "annotation_format_issues.csv": [
        "split",
        "docid",
        "row_number",
        "field",
        "issue_type",
        "current_value",
        "value_length",
        "evidence",
        "proposed_action",
        "safe_for_automatic_cleaning",
    ],
    "annotation_statistics.csv": [
        "split",
        "field",
        "record_type",
        "value",
        "value_representation",
        "count",
        "percentage",
        "is_missing_like",
        "is_rare_count_le_2",
        "unique_total",
        "unique_non_missing",
        "non_missing_count",
        "missing_count",
        "length_min",
        "length_max",
        "length_mean",
        "length_median",
        "length_std_dev_population",
        "length_p1",
        "length_p5",
        "length_p25",
        "length_p50",
        "length_p75",
        "length_p95",
        "length_p99",
    ],
    "conflicting_duplicate_annotations.csv": [
        "duplicate_basis",
        "group_id",
        "split_a",
        "docid_a",
        "row_number_a",
        "split_b",
        "docid_b",
        "row_number_b",
        "field",
        "value_a",
        "value_b",
        "values_equal_after_strip",
        "values_equal_casefolded",
        "priority",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for audit JSON/CSV reports.",
    )
    parser.add_argument(
        "--audit-timestamp",
        help=(
            "ISO-8601 audit timestamp. Supply this for byte-identical reruns; "
            "otherwise the current UTC time is recorded."
        ),
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def raw_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def report_docid(value: Any) -> str:
    text = raw_text(value)
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def value_representation(value: Any) -> str:
    if value is None:
        return "<NULL_CELL>"
    try:
        if pd.isna(value):
            return "<NULL_CELL>"
    except (TypeError, ValueError):
        pass
    text = str(value)
    if text == "":
        return "<EMPTY_STRING>"
    if text.strip() == "":
        return f"<WHITESPACE_ONLY:{text.encode('unicode_escape').decode('ascii')}>"
    return text


def is_missing_like(value: Any) -> bool:
    text = raw_text(value)
    return text.strip().casefold() in MISSING_LIKE_TOKENS


def comparison_normalize(value: Any) -> str:
    """Create a comparison-only representation; never write it to source data."""
    text = html.unescape(raw_text(value))
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def compact_context(text: str, start: int = 0, end: int | None = None, width: int = 220) -> str:
    if end is None:
        end = start
    left = max(0, start - width // 2)
    right = min(len(text), end + width // 2)
    context = text[left:right].replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    if left > 0:
        context = "…" + context
    if right < len(text):
        context += "…"
    return context


def percentile(values: list[int], quantile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), quantile))


def length_statistics(values: Iterable[str]) -> dict[str, float | int | None]:
    lengths = [len(value) for value in values]
    if not lengths:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std_dev_population": None,
            "p1": None,
            "p5": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p95": None,
            "p99": None,
        }
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": float(statistics.fmean(lengths)),
        "median": float(statistics.median(lengths)),
        "std_dev_population": float(statistics.pstdev(lengths)),
        "p1": percentile(lengths, 1),
        "p5": percentile(lengths, 5),
        "p25": percentile(lengths, 25),
        "p50": percentile(lengths, 50),
        "p75": percentile(lengths, 75),
        "p95": percentile(lengths, 95),
        "p99": percentile(lengths, 99),
    }


def load_labelled_split(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    subtask_1 = pd.read_excel(
        path, sheet_name="subtask_1", dtype=object, keep_default_na=False
    )
    subtask_2 = pd.read_excel(
        path, sheet_name="subtask_2", dtype=object, keep_default_na=False
    )
    subtask_1.columns = subtask_1.columns.str.strip()
    subtask_2.columns = subtask_2.columns.str.strip()
    subtask_1 = subtask_1.rename(columns={"Subtask1_Label": "food_safety_event"})

    merged = pd.merge(
        subtask_1,
        subtask_2,
        on=["docid", "text"],
        how="inner",
        sort=False,
    )
    merged = merged[TRAIN_VALID_COLUMNS].copy()

    left_keys = subtask_1[["docid", "text"]].drop_duplicates()
    right_keys = subtask_2[["docid", "text"]].drop_duplicates()
    left_unmatched = left_keys.merge(
        right_keys, on=["docid", "text"], how="left", indicator=True
    )
    right_unmatched = right_keys.merge(
        left_keys, on=["docid", "text"], how="left", indicator=True
    )
    diagnostics = {
        "subtask_1_rows": int(len(subtask_1)),
        "subtask_2_rows": int(len(subtask_2)),
        "merged_rows": int(len(merged)),
        "subtask_1_unmatched_keys": int((left_unmatched["_merge"] == "left_only").sum()),
        "subtask_2_unmatched_keys": int((right_unmatched["_merge"] == "left_only").sum()),
    }
    return merged, diagnostics


def load_test_split(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_excel(path, sheet_name="Sheet1", dtype=object, keep_default_na=False)
    frame.columns = frame.columns.str.strip()
    selected = frame[TEST_COLUMNS].copy()
    return selected, {"sheet_rows": int(len(frame)), "selected_rows": int(len(selected))}


def load_source_splits() -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    train, train_diagnostics = load_labelled_split(SOURCE_PATHS["train"])
    validation, validation_diagnostics = load_labelled_split(SOURCE_PATHS["validation"])
    test, test_diagnostics = load_test_split(SOURCE_PATHS["test"])
    splits = {"train": train, "validation": validation, "test": test}
    diagnostics = {
        "train": train_diagnostics,
        "validation": validation_diagnostics,
        "test": test_diagnostics,
    }
    for split, expected in EXPECTED_ROWS.items():
        actual = len(splits[split])
        if actual != expected:
            raise RuntimeError(f"Unexpected {split} row count: expected {expected}, found {actual}")
    return splits, diagnostics


def record_key(record: dict[str, Any]) -> tuple[int, str, int]:
    return (
        SPLIT_ORDER[record["split"]],
        record["docid"],
        record["row_number"],
    )


def make_records(splits: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        frame = splits[split]
        for row_index, row in frame.iterrows():
            annotations = None
            if split != "test":
                annotations = {field: raw_text(row[field]) for field in LABEL_COLUMNS}
            records.append(
                {
                    "index": len(records),
                    "split": split,
                    "docid": report_docid(row["docid"]),
                    "row_number": int(row_index) + 2,
                    "text": raw_text(row["text"]),
                    "normalized_text": comparison_normalize(row["text"]),
                    "annotations": annotations,
                }
            )
    return records


def annotation_comparison(
    left: dict[str, Any], right: dict[str, Any]
) -> tuple[str, str, str]:
    if left["annotations"] is None or right["annotations"] is None:
        return "false", "", ""
    differing = [
        field
        for field in LABEL_COLUMNS
        if left["annotations"][field] != right["annotations"][field]
    ]
    return "true", str(not differing).lower(), ";".join(differing)


def group_records(
    records: list[dict[str, Any]], key_name: str
) -> list[tuple[str, list[dict[str, Any]]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record[key_name]].append(record)
    duplicate_groups = [
        (key, sorted(members, key=record_key))
        for key, members in groups.items()
        if key != "" and len(members) > 1
    ]
    duplicate_groups.sort(key=lambda item: (-len(item[1]), sha256_text(item[0])))
    return duplicate_groups


def exact_duplicate_rows(
    groups: list[tuple[str, list[dict[str, Any]]]]
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    rows: list[dict[str, Any]] = []
    record_groups: dict[int, str] = {}
    for number, (text, members) in enumerate(groups, start=1):
        group_id = f"E{number:06d}"
        splits = sorted({member["split"] for member in members}, key=SPLIT_ORDER.get)
        for member in members:
            record_groups[member["index"]] = group_id
            rows.append(
                {
                    "group_id": group_id,
                    "group_size": len(members),
                    "split_count": len(splits),
                    "splits": ";".join(splits),
                    "split": member["split"],
                    "docid": member["docid"],
                    "row_number": member["row_number"],
                    "text_length": len(text),
                    "text_sha256": sha256_text(text),
                    "annotation_signature": json.dumps(
                        member["annotations"], ensure_ascii=False, sort_keys=True
                    )
                    if member["annotations"] is not None
                    else "",
                }
            )
    return rows, record_groups


def normalized_duplicate_rows(
    groups: list[tuple[str, list[dict[str, Any]]]]
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    rows: list[dict[str, Any]] = []
    record_groups: dict[int, str] = {}
    for number, (normalized_text, members) in enumerate(groups, start=1):
        group_id = f"N{number:06d}"
        splits = sorted({member["split"] for member in members}, key=SPLIT_ORDER.get)
        original_variant_count = len({member["text"] for member in members})
        for member in members:
            record_groups[member["index"]] = group_id
            rows.append(
                {
                    "group_id": group_id,
                    "group_size": len(members),
                    "split_count": len(splits),
                    "splits": ";".join(splits),
                    "split": member["split"],
                    "docid": member["docid"],
                    "row_number": member["row_number"],
                    "original_text_variant_count": original_variant_count,
                    "normalized_text_sha256": sha256_text(normalized_text),
                    "normalization_only_match": str(original_variant_count > 1).lower(),
                    "annotation_signature": json.dumps(
                        member["annotations"], ensure_ascii=False, sort_keys=True
                    )
                    if member["annotations"] is not None
                    else "",
                }
            )
    return rows, record_groups


def add_structural_issue(
    rows: list[dict[str, Any]],
    record: dict[str, Any],
    issue_type: str,
    field: str,
    current_value: str,
    evidence: str,
    proposed_action: str = "manual review",
    safe: bool = False,
) -> None:
    rows.append(
        {
            "split": record["split"],
            "docid": record["docid"],
            "row_number": record["row_number"],
            "issue_type": issue_type,
            "field": field,
            "current_value": current_value,
            "evidence": evidence,
            "proposed_action": proposed_action,
            "safe_for_automatic_cleaning": str(safe).lower(),
        }
    )


def structural_audit(
    splits: dict[str, pd.DataFrame],
    records: list[dict[str, Any]],
    exact_group_by_record: dict[int, str],
    normalized_group_by_record: dict[int, str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    records_by_split = {
        split: [record for record in records if record["split"] == split]
        for split in splits
    }

    for split, frame in splits.items():
        split_records = records_by_split[split]
        docids = [report_docid(value) for value in frame["docid"]]
        texts = [raw_text(value) for value in frame["text"]]
        docid_counts = Counter(docids)
        text_counts = Counter(texts)
        normalized_counts = Counter(record["normalized_text"] for record in split_records)
        row_signatures = [
            tuple(raw_text(row[column]) for column in frame.columns)
            for _, row in frame.iterrows()
        ]
        row_counts = Counter(row_signatures)

        empty_by_column = {
            column: sum(raw_text(value) == "" for value in frame[column])
            for column in frame.columns
        }
        whitespace_only_by_column = {
            column: sum(
                raw_text(value) != "" and raw_text(value).strip() == ""
                for value in frame[column]
            )
            for column in frame.columns
        }

        missing_annotations = {}
        missing_representations = {}
        if split != "test":
            for field in LABEL_COLUMNS:
                values = list(frame[field])
                missing_annotations[field] = sum(is_missing_like(value) for value in values)
                missing_representations[field] = dict(
                    sorted(
                        Counter(
                            value_representation(value)
                            for value in values
                            if is_missing_like(value)
                        ).items()
                    )
                )

        for record, signature in zip(split_records, row_signatures):
            docid = record["docid"]
            text = record["text"]
            if docid == "":
                add_structural_issue(
                    issues, record, "missing_docid", "docid", "", "Blank document identifier"
                )
            elif docid.strip() == "":
                add_structural_issue(
                    issues,
                    record,
                    "whitespace_only_docid",
                    "docid",
                    value_representation(docid),
                    "Document identifier contains only whitespace",
                )
            if docid_counts[docid] > 1:
                add_structural_issue(
                    issues,
                    record,
                    "duplicate_docid",
                    "docid",
                    docid,
                    f"docid appears {docid_counts[docid]} times in {split}",
                )
            if text == "":
                add_structural_issue(
                    issues, record, "missing_article_text", "text", "", "Empty article text"
                )
            elif text.strip() == "":
                add_structural_issue(
                    issues,
                    record,
                    "whitespace_only_article_text",
                    "text",
                    value_representation(text),
                    "Article text contains only whitespace",
                )
            if row_counts[signature] > 1:
                add_structural_issue(
                    issues,
                    record,
                    "exact_duplicate_row",
                    "all",
                    "",
                    f"Full row appears {row_counts[signature]} times in {split}",
                )
            if text != "" and text_counts[text] > 1:
                add_structural_issue(
                    issues,
                    record,
                    "exact_duplicate_article_text",
                    "text",
                    "",
                    f"Exact text group {exact_group_by_record.get(record['index'], '')}",
                )
            normalized = record["normalized_text"]
            if normalized and normalized_counts[normalized] > 1:
                add_structural_issue(
                    issues,
                    record,
                    "normalized_duplicate_article_text",
                    "text",
                    "",
                    f"Normalized text group {normalized_group_by_record.get(record['index'], '')}",
                )
            if len(text) < SHORT_ARTICLE_CHAR_THRESHOLD:
                add_structural_issue(
                    issues,
                    record,
                    "extremely_short_article",
                    "text",
                    "",
                    f"{len(text)} characters; context={compact_context(text)}",
                )
            if len(text) > LONG_ARTICLE_CHAR_THRESHOLD:
                add_structural_issue(
                    issues,
                    record,
                    "extremely_long_article",
                    "text",
                    "",
                    f"{len(text)} characters; context={compact_context(text)}",
                )

        summaries[split] = {
            "row_count": int(len(frame)),
            "unique_docid_count": len(set(docids)),
            "duplicate_docid_rows_beyond_first": sum(
                count - 1 for value, count in docid_counts.items() if value and count > 1
            ),
            "duplicate_docid_values": sum(
                count > 1 for value, count in docid_counts.items() if value
            ),
            "missing_docids": sum(value == "" for value in docids),
            "whitespace_only_docids": sum(
                value != "" and value.strip() == "" for value in docids
            ),
            "missing_article_text": sum(value == "" for value in texts),
            "empty_strings_by_column": empty_by_column,
            "whitespace_only_strings_by_column": whitespace_only_by_column,
            "exact_duplicate_rows_beyond_first": sum(
                count - 1 for count in row_counts.values() if count > 1
            ),
            "exact_duplicate_text_rows_beyond_first": sum(
                count - 1 for value, count in text_counts.items() if value and count > 1
            ),
            "exact_duplicate_text_documents": sum(
                count for value, count in text_counts.items() if value and count > 1
            ),
            "exact_duplicate_text_groups": sum(
                count > 1 for value, count in text_counts.items() if value
            ),
            "unique_text_count": len(set(texts)),
            "normalized_duplicate_text_rows_beyond_first": sum(
                count - 1
                for value, count in normalized_counts.items()
                if value and count > 1
            ),
            "normalized_duplicate_text_documents": sum(
                count for value, count in normalized_counts.items() if value and count > 1
            ),
            "normalized_duplicate_text_groups": sum(
                count > 1 for value, count in normalized_counts.items() if value
            ),
            "extremely_short_articles_lt_200_chars": sum(
                len(value) < SHORT_ARTICLE_CHAR_THRESHOLD for value in texts
            ),
            "extremely_long_articles_gt_15000_chars": sum(
                len(value) > LONG_ARTICLE_CHAR_THRESHOLD for value in texts
            ),
            "article_length_characters": length_statistics(texts),
            "missing_annotations_by_field": missing_annotations,
            "missing_representations_by_field": missing_representations,
        }

    issues.sort(
        key=lambda row: (
            SPLIT_ORDER[row["split"]],
            row["row_number"],
            row["issue_type"],
        )
    )
    return issues, summaries


def regex_issue(
    text: str, pattern: re.Pattern[str]
) -> tuple[int, str] | None:
    matches = list(pattern.finditer(text))
    if not matches:
        return None
    first = matches[0]
    return len(matches), compact_context(text, first.start(), first.end())


def text_quality_audit(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    issue_rows: list[dict[str, Any]] = []
    counts_by_split: dict[str, Counter[str]] = defaultdict(Counter)

    def add(
        record: dict[str, Any],
        issue_type: str,
        count: int,
        evidence: str,
        proposed_action: str,
        safe: bool,
    ) -> None:
        issue_rows.append(
            {
                "split": record["split"],
                "docid": record["docid"],
                "row_number": record["row_number"],
                "issue_type": issue_type,
                "occurrence_count": count,
                "evidence": evidence,
                "proposed_action": proposed_action,
                "safe_for_automatic_cleaning": str(safe).lower(),
            }
        )
        counts_by_split[record["split"]][issue_type] += 1

    regex_checks = [
        ("html_entity", HTML_ENTITY_RE, "consider deterministic HTML entity decoding", True),
        ("html_tag", HTML_TAG_RE, "inspect markup before deciding whether to remove it", False),
        ("url", URL_RE, "retain unless confirmed to be a scraping artifact", False),
        ("email_address", EMAIL_RE, "retain unless confirmed to be irrelevant boilerplate", False),
        ("repeated_spaces", REPEATED_SPACE_RE, "consider whitespace normalization", True),
        ("repeated_newlines", REPEATED_NEWLINE_RE, "consider deterministic newline normalization", True),
        ("curly_quote_or_apostrophe", CURLY_QUOTE_RE, "report only; preserve unless normalization is justified", False),
        ("unusual_dash_variant", DASH_VARIANT_RE, "report only; preserve unless normalization is justified", False),
    ]

    for record in records:
        text = record["text"]
        for issue_type, pattern, proposed_action, safe in regex_checks:
            result = regex_issue(text, pattern)
            if result:
                count, evidence = result
                add(record, issue_type, count, evidence, proposed_action, safe)

        if text != text.strip():
            add(
                record,
                "leading_or_trailing_whitespace",
                1,
                f"leading={len(text) - len(text.lstrip())}; trailing={len(text) - len(text.rstrip())}",
                "consider trimming outer whitespace",
                True,
            )
        if "\t" in text:
            add(record, "tab", text.count("\t"), compact_context(text, text.index("\t"), text.index("\t") + 1), "consider converting tabs to spaces", True)
        if "\r" in text:
            add(record, "carriage_return", text.count("\r"), compact_context(text, text.index("\r"), text.index("\r") + 1), "consider normalizing line endings", True)
        if "\u00a0" in text:
            add(record, "non_breaking_space", text.count("\u00a0"), compact_context(text, text.index("\u00a0"), text.index("\u00a0") + 1), "consider replacing with a regular space", True)

        unusual_whitespace_positions = [
            index
            for index, character in enumerate(text)
            if character.isspace() and character not in {" ", "\t", "\n", "\r", "\u00a0"}
        ]
        if unusual_whitespace_positions:
            position = unusual_whitespace_positions[0]
            names = sorted({unicodedata.name(text[index], "UNKNOWN") for index in unusual_whitespace_positions})
            add(record, "unusual_unicode_whitespace", len(unusual_whitespace_positions), f"characters={names}; context={compact_context(text, position, position + 1)}", "inspect and consider mapping to regular spaces", False)

        non_ascii_positions = [index for index, character in enumerate(text) if ord(character) > 127]
        if non_ascii_positions:
            position = non_ascii_positions[0]
            add(record, "non_ascii_character", len(non_ascii_positions), compact_context(text, position, position + 1), "report only; non-ASCII is not inherently dirty", False)
        if unicodedata.normalize("NFC", text) != text:
            add(record, "unicode_nfc_difference", 1, compact_context(text), "consider NFC only after reviewing affected records", False)
        if unicodedata.normalize("NFKC", text) != text:
            add(record, "unicode_nfkc_difference", 1, compact_context(text), "report compatibility normalization difference", False)
        if "\ufffd" in text:
            add(record, "replacement_character", text.count("\ufffd"), compact_context(text, text.index("\ufffd"), text.index("\ufffd") + 1), "manual source recovery review", False)

        control_positions = [
            index
            for index, character in enumerate(text)
            if unicodedata.category(character) == "Cc" and character not in {"\t", "\n", "\r"}
        ]
        if control_positions:
            position = control_positions[0]
            codes = sorted({f"U+{ord(text[index]):04X}" for index in control_positions})
            add(record, "control_character", len(control_positions), f"codes={codes}; context={compact_context(text, position, position + 1)}", "manual review before removal", False)

        for name, pattern in KNOWN_WEB_PATTERNS.items():
            result = regex_issue(text, pattern)
            if result:
                count, evidence = result
                add(record, f"web_or_navigation_fragment:{name}", count, evidence, "review as a repeated boilerplate/scraping candidate", False)

    issue_rows.sort(
        key=lambda row: (
            SPLIT_ORDER[row["split"]],
            row["row_number"],
            row["issue_type"],
        )
    )
    summary = {
        split: dict(sorted(counts_by_split[split].items()))
        for split in ("train", "validation", "test")
    }
    return issue_rows, summary


def candidate_fragments(text: str) -> set[tuple[str, str]]:
    fragments = re.split(r"(?:\r?\n)+|(?<=[.!?])\s+", text)
    candidates: set[tuple[str, str]] = set()
    for fragment in fragments:
        phrase = re.sub(r"\s+", " ", fragment).strip()
        normalized = comparison_normalize(phrase)
        word_count = len(re.findall(r"(?u)\b\w+\b", normalized))
        if not (BOILERPLATE_MIN_CHARS <= len(phrase) <= BOILERPLATE_MAX_CHARS):
            continue
        if not (BOILERPLATE_MIN_WORDS <= word_count <= BOILERPLATE_MAX_WORDS):
            continue
        candidates.add((normalized, phrase))
    return candidates


def boilerplate_audit(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int], set[int]]:
    document_members: dict[str, set[int]] = defaultdict(set)
    phrase_forms: dict[str, Counter[str]] = defaultdict(Counter)
    detection_methods: dict[str, set[str]] = defaultdict(set)

    for record in records:
        for normalized, phrase in candidate_fragments(record["text"]):
            document_members[normalized].add(record["index"])
            phrase_forms[normalized][phrase] += 1

        for name, pattern in KNOWN_WEB_PATTERNS.items():
            for match in pattern.finditer(record["text"]):
                phrase = match.group(0)
                normalized = comparison_normalize(phrase)
                document_members[normalized].add(record["index"])
                phrase_forms[normalized][phrase] += 1
                detection_methods[normalized].add(f"known_pattern:{name}")

    eligible = []
    for normalized, members in document_members.items():
        methods = detection_methods[normalized]
        if len(members) >= BOILERPLATE_MIN_DOCUMENTS:
            methods.add("repeated_sentence_or_line")
        if methods:
            eligible.append((normalized, members, methods))
    eligible.sort(key=lambda item: (-len(item[1]), item[0]))

    rows: list[dict[str, Any]] = []
    affected_records: set[int] = set()
    for number, (normalized, member_indices, methods) in enumerate(eligible, start=1):
        members = sorted((records[index] for index in member_indices), key=record_key)
        affected_records.update(member_indices)
        phrase = sorted(
            phrase_forms[normalized].items(), key=lambda item: (-item[1], item[0])
        )[0][0]
        examples = members[:5]
        contexts = []
        for member in examples[:3]:
            location = comparison_normalize(member["text"]).find(normalized)
            if location < 0:
                location = 0
            contexts.append(
                {
                    "split": member["split"],
                    "docid": member["docid"],
                    "context": compact_context(member["text"], location, location + len(phrase)),
                }
            )
        rows.append(
            {
                "candidate_id": f"B{number:05d}",
                "detection_method": ";".join(sorted(methods)),
                "phrase": phrase,
                "normalized_phrase": normalized,
                "affected_document_count": len(members),
                "affected_splits": ";".join(
                    sorted({member["split"] for member in members}, key=SPLIT_ORDER.get)
                ),
                "example_docids": json.dumps(
                    [f"{member['split']}:{member['docid']}" for member in examples],
                    ensure_ascii=False,
                ),
                "sample_contexts": json.dumps(contexts, ensure_ascii=False),
                "proposed_action": "manual review to distinguish boilerplate from repeated relevant content",
                "safe_for_automatic_cleaning": "false",
            }
        )

    counts = {
        split: sum(
            index in affected_records and records[index]["split"] == split
            for index in range(len(records))
        )
        for split in ("train", "validation", "test")
    }
    return rows, counts, affected_records


def word_shingles(text: str) -> frozenset[tuple[str, ...]]:
    tokens = re.findall(r"(?u)\b\w+\b", text)
    if not tokens:
        return frozenset()
    if len(tokens) < NEAR_DUPLICATE_SHINGLE_SIZE:
        return frozenset({tuple(tokens)})
    return frozenset(
        tuple(tokens[index : index + NEAR_DUPLICATE_SHINGLE_SIZE])
        for index in range(len(tokens) - NEAR_DUPLICATE_SHINGLE_SIZE + 1)
    )


def jaccard_similarity(
    left: frozenset[tuple[str, ...]], right: frozenset[tuple[str, ...]]
) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def near_duplicate_audit(
    records: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, int]],
    list[frozenset[tuple[str, ...]]],
]:
    shingle_sets = [word_shingles(record["normalized_text"]) for record in records]
    shingle_document_frequency: Counter[tuple[str, ...]] = Counter()
    for shingles in shingle_sets:
        shingle_document_frequency.update(shingles)

    postings: dict[tuple[str, ...], list[int]] = defaultdict(list)
    candidate_pairs: set[tuple[int, int]] = set()
    for record_index, shingles in enumerate(shingle_sets):
        for shingle in sorted(shingles):
            if shingle_document_frequency[shingle] > MAX_SHINGLE_DOCUMENT_FREQUENCY:
                continue
            for earlier_index in postings[shingle]:
                candidate_pairs.add((earlier_index, record_index))
            postings[shingle].append(record_index)

    # Ensure comparison-only exact-normalized duplicates are always evaluated,
    # including very short records whose shingles may be globally frequent.
    normalized_buckets: dict[str, list[int]] = defaultdict(list)
    for record in records:
        if record["normalized_text"]:
            normalized_buckets[record["normalized_text"]].append(record["index"])
    for members in normalized_buckets.values():
        if len(members) > 1:
            candidate_pairs.update(combinations(members, 2))

    all_pairs: list[dict[str, Any]] = []
    for left_index, right_index in sorted(candidate_pairs):
        left_shingles = shingle_sets[left_index]
        right_shingles = shingle_sets[right_index]
        if left_shingles and right_shingles:
            length_ratio_upper_bound = min(len(left_shingles), len(right_shingles)) / max(
                len(left_shingles), len(right_shingles)
            )
            if length_ratio_upper_bound + 1e-12 < NEAR_DUPLICATE_MIN_ANALYSIS_THRESHOLD:
                continue
        similarity = jaccard_similarity(left_shingles, right_shingles)
        if similarity + 1e-12 < NEAR_DUPLICATE_MIN_ANALYSIS_THRESHOLD:
            continue
        left = records[left_index]
        right = records[right_index]
        available, annotations_match, differing = annotation_comparison(left, right)
        all_pairs.append(
            {
                "left_index": left_index,
                "right_index": right_index,
                "split_a": left["split"],
                "docid_a": left["docid"],
                "row_number_a": left["row_number"],
                "split_b": right["split"],
                "docid_b": right["docid"],
                "row_number_b": right["row_number"],
                "word_5_shingle_jaccard": similarity,
                "exact_text_match": left["text"] == right["text"],
                "normalized_text_match": left["normalized_text"] == right["normalized_text"],
                "annotations_available": available,
                "annotations_match": annotations_match,
                "differing_annotation_fields": differing,
            }
        )
    all_pairs.sort(
        key=lambda row: (
            -row["word_5_shingle_jaccard"],
            SPLIT_ORDER[row["split_a"]],
            row["docid_a"],
            SPLIT_ORDER[row["split_b"]],
            row["docid_b"],
        )
    )

    report_rows: list[dict[str, Any]] = []
    for pair_number, pair in enumerate(
        (
            pair
            for pair in all_pairs
            if pair["word_5_shingle_jaccard"] + 1e-12
            >= NEAR_DUPLICATE_REPORT_THRESHOLD
        ),
        start=1,
    ):
        report_rows.append(
            {
                "pair_id": f"P{pair_number:06d}",
                **{
                    key: (
                        f"{value:.6f}"
                        if key == "word_5_shingle_jaccard"
                        else str(value).lower()
                        if isinstance(value, bool)
                        else value
                    )
                    for key, value in pair.items()
                    if key not in {"left_index", "right_index"}
                },
            }
        )

    threshold_counts: dict[str, dict[str, int]] = {}
    for threshold in NEAR_DUPLICATE_COUNT_THRESHOLDS:
        threshold_key = f"gte_{threshold:.2f}"
        threshold_counts[threshold_key] = {
            "all_pairs": sum(
                pair["word_5_shingle_jaccard"] + 1e-12 >= threshold
                for pair in all_pairs
            ),
            "non_identical_normalized_pairs": sum(
                pair["word_5_shingle_jaccard"] + 1e-12 >= threshold
                and not pair["normalized_text_match"]
                for pair in all_pairs
            ),
            "cross_split_non_identical_normalized_pairs": sum(
                pair["word_5_shingle_jaccard"] + 1e-12 >= threshold
                and pair["split_a"] != pair["split_b"]
                and not pair["normalized_text_match"]
                for pair in all_pairs
            ),
        }
        for split in ("train", "validation", "test"):
            threshold_counts[threshold_key][f"within_{split}_non_identical_normalized_pairs"] = sum(
                pair["word_5_shingle_jaccard"] + 1e-12 >= threshold
                and pair["split_a"] == split
                and pair["split_b"] == split
                and not pair["normalized_text_match"]
                for pair in all_pairs
            )
    threshold_counts["candidate_generation"] = {
        "candidate_pairs_evaluated": len(candidate_pairs),
        "shingles_ignored_when_document_frequency_exceeds": MAX_SHINGLE_DOCUMENT_FREQUENCY,
    }
    return report_rows, all_pairs, threshold_counts, shingle_sets


def cross_split_audit(
    records: list[dict[str, Any]],
    all_near_pairs: list[dict[str, Any]],
    shingle_sets: list[frozenset[tuple[str, ...]]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    pair_data: dict[tuple[int, int], dict[str, Any]] = {}

    def ensure_pair(left_index: int, right_index: int) -> dict[str, Any]:
        if left_index > right_index:
            left_index, right_index = right_index, left_index
        left = records[left_index]
        right = records[right_index]
        key = (left_index, right_index)
        if key not in pair_data:
            pair_data[key] = {
                "left_index": left_index,
                "right_index": right_index,
                "same_docid": left["docid"] == right["docid"] and left["docid"] != "",
                "exact_text_match": left["text"] == right["text"] and left["text"] != "",
                "normalized_text_match": (
                    left["normalized_text"] == right["normalized_text"]
                    and left["normalized_text"] != ""
                ),
                "strong_near_duplicate_match": False,
                "similarity": None,
            }
        return pair_data[key]

    for field in ("docid", "text", "normalized_text"):
        buckets: dict[str, list[int]] = defaultdict(list)
        for record in records:
            if record[field] != "":
                buckets[record[field]].append(record["index"])
        for members in buckets.values():
            for left_index, right_index in combinations(members, 2):
                if records[left_index]["split"] != records[right_index]["split"]:
                    ensure_pair(left_index, right_index)

    for pair in all_near_pairs:
        if pair["split_a"] == pair["split_b"]:
            continue
        if pair["word_5_shingle_jaccard"] + 1e-12 < NEAR_DUPLICATE_REPORT_THRESHOLD:
            continue
        item = ensure_pair(pair["left_index"], pair["right_index"])
        item["similarity"] = pair["word_5_shingle_jaccard"]
        item["strong_near_duplicate_match"] = not pair["normalized_text_match"]

    rows: list[dict[str, Any]] = []
    for key, item in pair_data.items():
        left = records[item["left_index"]]
        right = records[item["right_index"]]
        if item["similarity"] is None:
            item["similarity"] = jaccard_similarity(
                shingle_sets[left["index"]], shingle_sets[right["index"]]
            )
        overlap_types = []
        if item["same_docid"]:
            overlap_types.append("same_docid")
        if item["exact_text_match"]:
            overlap_types.append("exact_text")
        if item["normalized_text_match"]:
            overlap_types.append("normalized_text")
        if item["strong_near_duplicate_match"]:
            overlap_types.append("strong_near_duplicate")
        available, annotations_match, differing = annotation_comparison(left, right)
        rows.append(
            {
                "split_pair": f"{left['split']}-{right['split']}",
                "split_a": left["split"],
                "docid_a": left["docid"],
                "row_number_a": left["row_number"],
                "split_b": right["split"],
                "docid_b": right["docid"],
                "row_number_b": right["row_number"],
                "overlap_types": ";".join(overlap_types),
                "same_docid": str(item["same_docid"]).lower(),
                "exact_text_match": str(item["exact_text_match"]).lower(),
                "normalized_text_match": str(item["normalized_text_match"]).lower(),
                "strong_near_duplicate_match": str(item["strong_near_duplicate_match"]).lower(),
                "word_5_shingle_jaccard": f"{item['similarity']:.6f}",
                "annotations_available": available,
                "annotations_match": annotations_match,
                "differing_annotation_fields": differing,
            }
        )
    rows.sort(
        key=lambda row: (
            SPLIT_ORDER[row["split_a"]],
            SPLIT_ORDER[row["split_b"]],
            -float(row["word_5_shingle_jaccard"]),
            row["docid_a"],
            row["docid_b"],
        )
    )

    summaries = {}
    for left_split, right_split in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        name = f"{left_split}-{right_split}"
        matching = [row for row in rows if row["split_pair"] == name]
        summaries[name] = {
            "same_docid_pairs": sum(row["same_docid"] == "true" for row in matching),
            "exact_text_pairs": sum(row["exact_text_match"] == "true" for row in matching),
            "normalized_text_pairs": sum(
                row["normalized_text_match"] == "true" for row in matching
            ),
            "strong_near_duplicate_pairs_excluding_normalized_identical": sum(
                row["strong_near_duplicate_match"] == "true" for row in matching
            ),
            "any_overlap_pairs": len(matching),
        }
    return rows, summaries


def annotation_issue_checks(value: str, article_text: str) -> list[tuple[str, str, str, bool]]:
    issues: list[tuple[str, str, str, bool]] = []
    if is_missing_like(value):
        if value not in {"", "N/A"}:
            issues.append(("noncanonical_missing_like_representation", value_representation(value), "review missing-value representation", False))
        return issues
    if value != value.strip():
        issues.append(("leading_or_trailing_whitespace", f"leading={len(value) - len(value.lstrip())}; trailing={len(value) - len(value.rstrip())}", "consider trimming outer whitespace", True))
    repeated = regex_issue(value, REPEATED_SPACE_RE)
    if repeated:
        issues.append(("repeated_spaces", repeated[1], "consider whitespace normalization", True))
    if "\t" in value:
        issues.append(("tab", compact_context(value, value.index("\t"), value.index("\t") + 1), "consider converting tabs to spaces", True))
    if "\n" in value or "\r" in value:
        issues.append(("newline", compact_context(value), "review and consider whitespace normalization", True))
    for issue_type, pattern, action, safe in (
        ("html_entity", HTML_ENTITY_RE, "consider deterministic HTML entity decoding", True),
        ("html_tag", HTML_TAG_RE, "manual review of raw HTML markup", False),
        ("url", URL_RE, "manual review of URL used as an annotation", False),
        ("curly_quote_or_apostrophe", CURLY_QUOTE_RE, "report punctuation variant", False),
        ("unusual_dash_variant", DASH_VARIANT_RE, "report punctuation variant", False),
    ):
        result = regex_issue(value, pattern)
        if result:
            issues.append((issue_type, result[1], action, safe))
    if unicodedata.normalize("NFC", value) != value:
        issues.append(("unicode_nfc_difference", compact_context(value), "review NFC normalization", False))
    if unicodedata.normalize("NFKC", value) != value:
        issues.append(("unicode_nfkc_difference", compact_context(value), "report compatibility normalization difference", False))
    if "\ufffd" in value:
        issues.append(("replacement_character", compact_context(value), "manual source recovery review", False))
    control_codes = [f"U+{ord(character):04X}" for character in value if unicodedata.category(character) == "Cc" and character not in {"\t", "\n", "\r"}]
    if control_codes:
        issues.append(("control_character", ";".join(sorted(set(control_codes))), "manual review before removal", False))
    if value == article_text and value != "":
        issues.append(("annotation_identical_to_entire_article", f"{len(value)} characters", "manual annotation review", False))
    if len(value) > EXTREMELY_LONG_ANNOTATION_CHARS:
        issues.append(("extremely_long_annotation", f"{len(value)} characters", "manual annotation review", False))
    if value and not any(character.isalnum() for character in value):
        issues.append(("no_alphanumeric_characters", value_representation(value), "manual malformed-value review", False))
    for name, pattern in KNOWN_WEB_PATTERNS.items():
        if pattern.search(value):
            issues.append((f"boilerplate_like:{name}", compact_context(value), "manual annotation review", False))
    return issues


def annotation_audit(
    splits: dict[str, pd.DataFrame],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    issue_rows: list[dict[str, Any]] = []
    statistic_rows: list[dict[str, Any]] = []
    issue_summary: dict[str, dict[str, Any]] = {}

    for split in ("train", "validation"):
        frame = splits[split]
        field_issue_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for row_index, row in frame.iterrows():
            docid = report_docid(row["docid"])
            article_text = raw_text(row["text"])
            for field in LABEL_COLUMNS:
                value = raw_text(row[field])
                for issue_type, evidence, action, safe in annotation_issue_checks(value, article_text):
                    issue_rows.append(
                        {
                            "split": split,
                            "docid": docid,
                            "row_number": int(row_index) + 2,
                            "field": field,
                            "issue_type": issue_type,
                            "current_value": value,
                            "value_length": len(value),
                            "evidence": evidence,
                            "proposed_action": action,
                            "safe_for_automatic_cleaning": str(safe).lower(),
                        }
                    )
                    field_issue_counts[field][issue_type] += 1

        for field in LABEL_COLUMNS:
            values = [raw_text(value) for value in frame[field]]
            missing_flags = [is_missing_like(value) for value in values]
            non_missing_values = [
                value for value, missing in zip(values, missing_flags) if not missing
            ]
            stats = length_statistics(non_missing_values)
            counts = Counter(values)
            statistic_rows.append(
                {
                    "split": split,
                    "field": field,
                    "record_type": "summary",
                    "value": "",
                    "value_representation": "",
                    "count": len(values),
                    "percentage": "100.000000",
                    "is_missing_like": "",
                    "is_rare_count_le_2": "",
                    "unique_total": len(counts),
                    "unique_non_missing": len(set(non_missing_values)),
                    "non_missing_count": len(non_missing_values),
                    "missing_count": sum(missing_flags),
                    "length_min": stats["min"],
                    "length_max": stats["max"],
                    "length_mean": stats["mean"],
                    "length_median": stats["median"],
                    "length_std_dev_population": stats["std_dev_population"],
                    "length_p1": stats["p1"],
                    "length_p5": stats["p5"],
                    "length_p25": stats["p25"],
                    "length_p50": stats["p50"],
                    "length_p75": stats["p75"],
                    "length_p95": stats["p95"],
                    "length_p99": stats["p99"],
                }
            )
            for value, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
                statistic_rows.append(
                    {
                        "split": split,
                        "field": field,
                        "record_type": "value_frequency",
                        "value": value,
                        "value_representation": value_representation(value),
                        "count": count,
                        "percentage": f"{count / len(values) * 100:.6f}",
                        "is_missing_like": str(is_missing_like(value)).lower(),
                        "is_rare_count_le_2": str(count <= 2).lower(),
                        "unique_total": "",
                        "unique_non_missing": "",
                        "non_missing_count": "",
                        "missing_count": "",
                        "length_min": "",
                        "length_max": "",
                        "length_mean": "",
                        "length_median": "",
                        "length_std_dev_population": "",
                        "length_p1": "",
                        "length_p5": "",
                        "length_p25": "",
                        "length_p50": "",
                        "length_p75": "",
                        "length_p95": "",
                        "length_p99": "",
                    }
                )
        issue_summary[split] = {
            field: {
                "total_issue_rows": sum(field_issue_counts[field].values()),
                "by_issue_type": dict(sorted(field_issue_counts[field].items())),
            }
            for field in LABEL_COLUMNS
        }

    issue_rows.sort(
        key=lambda row: (
            SPLIT_ORDER[row["split"]],
            row["row_number"],
            LABEL_COLUMNS.index(row["field"]),
            row["issue_type"],
        )
    )
    return issue_rows, statistic_rows, issue_summary


def conflicting_annotations_audit(
    exact_groups: list[tuple[str, list[dict[str, Any]]]],
    normalized_groups: list[tuple[str, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int, str]] = set()
    group_sources = [
        ("exact_text", exact_groups, "E"),
        ("normalized_text", normalized_groups, "N"),
    ]
    for basis, groups, prefix in group_sources:
        for group_number, (_, members) in enumerate(groups, start=1):
            labelled = [member for member in members if member["annotations"] is not None]
            for left, right in combinations(labelled, 2):
                for field in LABEL_COLUMNS:
                    value_a = left["annotations"][field]
                    value_b = right["annotations"][field]
                    if value_a == value_b:
                        continue
                    pair_key = (min(left["index"], right["index"]), max(left["index"], right["index"]), field)
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    rows.append(
                        {
                            "duplicate_basis": basis,
                            "group_id": f"{prefix}{group_number:06d}",
                            "split_a": left["split"],
                            "docid_a": left["docid"],
                            "row_number_a": left["row_number"],
                            "split_b": right["split"],
                            "docid_b": right["docid"],
                            "row_number_b": right["row_number"],
                            "field": field,
                            "value_a": value_a,
                            "value_b": value_b,
                            "values_equal_after_strip": str(value_a.strip() == value_b.strip()).lower(),
                            "values_equal_casefolded": str(value_a.casefold() == value_b.casefold()).lower(),
                            "priority": "high",
                        }
                    )
    rows.sort(
        key=lambda row: (
            row["group_id"],
            row["docid_a"],
            row["docid_b"],
            LABEL_COLUMNS.index(row["field"]),
        )
    )
    return rows


def high_priority_issues(
    records: list[dict[str, Any]],
    structural_rows: list[dict[str, Any]],
    text_rows: list[dict[str, Any]],
    annotation_rows: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
    cross_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    priorities: list[dict[str, Any]] = []

    record_ref_007 = next(
        (
            record
            for record in records
            if record["split"] == "train" and record["docid"] == os.environ["FORCE_CASE_007"]
        ),
        None,
    )
    if record_ref_007:
        priorities.append(
            {
                "priority": "high",
                "issue_type": "extremely_short_likely_scraping_artifact",
                "split": "train",
                "docid": os.environ["FORCE_CASE_007"],
                "evidence": record_ref_007["text"],
                "recommended_next_step": "manual review; do not remove automatically",
            }
        )

    for row in conflicts[:10]:
        priorities.append(
            {
                "priority": "high",
                "issue_type": "duplicate_article_conflicting_annotation",
                "split": f"{row['split_a']}-{row['split_b']}",
                "docid": f"{row['docid_a']}|{row['docid_b']}",
                "evidence": f"{row['field']}: {row['value_a']!r} != {row['value_b']!r}",
                "recommended_next_step": "manual annotation review; no automatic correction",
            }
        )

    for row in cross_rows:
        if row["exact_text_match"] == "true" or row["normalized_text_match"] == "true":
            priorities.append(
                {
                    "priority": "high",
                    "issue_type": "cross_split_exact_or_normalized_overlap",
                    "split": row["split_pair"],
                    "docid": f"{row['docid_a']}|{row['docid_b']}",
                    "evidence": row["overlap_types"],
                    "recommended_next_step": "preserve validation/test; review training member later",
                }
            )
            if len(priorities) >= 20:
                break

    severe_text_types = {"replacement_character", "control_character"}
    for row in text_rows:
        if row["issue_type"] in severe_text_types:
            priorities.append(
                {
                    "priority": "high",
                    "issue_type": row["issue_type"],
                    "split": row["split"],
                    "docid": row["docid"],
                    "evidence": row["evidence"],
                    "recommended_next_step": "manual source review",
                }
            )

    severe_annotation_types = {
        "annotation_identical_to_entire_article",
        "replacement_character",
        "control_character",
        "extremely_long_annotation",
        "html_tag",
    }
    for row in annotation_rows:
        if row["issue_type"] in severe_annotation_types:
            priorities.append(
                {
                    "priority": "high",
                    "issue_type": f"annotation:{row['issue_type']}",
                    "split": row["split"],
                    "docid": row["docid"],
                    "evidence": f"{row['field']}: {row['evidence']}",
                    "recommended_next_step": "manual annotation review",
                }
            )

    for row in structural_rows:
        if row["issue_type"] in {"missing_docid", "missing_article_text", "duplicate_docid"}:
            priorities.append(
                {
                    "priority": "high",
                    "issue_type": row["issue_type"],
                    "split": row["split"],
                    "docid": row["docid"],
                    "evidence": row["evidence"],
                    "recommended_next_step": "manual structural review",
                }
            )

    deduplicated = []
    seen = set()
    for item in priorities:
        key = (item["issue_type"], item["split"], item["docid"], item["evidence"])
        if key not in seen:
            seen.add(key)
            deduplicated.append(item)
    return deduplicated[:50]


def atomic_write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows, columns=columns).to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    os.replace(temporary, path)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def create_source_manifest(
    splits: dict[str, pd.DataFrame],
    diagnostics: dict[str, dict[str, Any]],
    audit_timestamp: str,
    before_hashes: dict[str, dict[str, str]],
    after_hashes: dict[str, dict[str, str]],
) -> dict[str, Any]:
    script_path = Path(__file__).resolve()
    sources = []
    for split, path in SOURCE_PATHS.items():
        digest = before_hashes["raw"][split]
        sources.append(
            {
                "split": split,
                "relative_source_path": relative_path(path),
                "file_size_bytes": path.stat().st_size,
                "sha256": digest,
                "stage1_sha256": STAGE1_SOURCE_SHA256[split],
                "matches_stage1_sha256": digest == STAGE1_SOURCE_SHA256[split],
                "row_count": int(len(splits[split])),
                "source_loading_diagnostics": diagnostics[split],
                "audit_timestamp": audit_timestamp,
            }
        )
    protected = []
    for split, path in PROTECTED_PROCESSED_PATHS.items():
        digest = before_hashes["processed"][split]
        protected.append(
            {
                "split": split,
                "relative_path": relative_path(path),
                "file_size_bytes": path.stat().st_size,
                "sha256_before_audit": digest,
                "sha256_after_audit": after_hashes["processed"][split],
                "matches_stage1_sha256": digest == STAGE1_PROCESSED_SHA256[split],
                "unchanged_during_audit": digest == after_hashes["processed"][split],
            }
        )
    return {
        "audit_timestamp": audit_timestamp,
        "script": {
            "relative_path": relative_path(script_path),
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(script_path),
        },
        "runtime": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "openpyxl": openpyxl.__version__,
        },
        "sources": sources,
        "protected_existing_processed_files": protected,
        "all_raw_sources_unchanged_during_audit": all(
            before_hashes["raw"][split] == after_hashes["raw"][split]
            for split in SOURCE_PATHS
        ),
        "all_processed_files_unchanged_during_audit": all(
            before_hashes["processed"][split] == after_hashes["processed"][split]
            for split in PROTECTED_PROCESSED_PATHS
        ),
    }


def collect_hashes() -> dict[str, dict[str, str]]:
    return {
        "raw": {split: sha256_file(path) for split, path in SOURCE_PATHS.items()},
        "processed": {
            split: sha256_file(path)
            for split, path in PROTECTED_PROCESSED_PATHS.items()
        },
    }


def validate_stage1_hashes(hashes: dict[str, dict[str, str]]) -> None:
    mismatches = []
    for split, expected in STAGE1_SOURCE_SHA256.items():
        if hashes["raw"][split] != expected:
            mismatches.append(
                f"raw {split}: expected {expected}, found {hashes['raw'][split]}"
            )
    for split, expected in STAGE1_PROCESSED_SHA256.items():
        if hashes["processed"][split] != expected:
            mismatches.append(
                f"processed {split}: expected {expected}, found {hashes['processed'][split]}"
            )
    if mismatches:
        raise RuntimeError("Stage 1 hash mismatch; refusing to audit changed sources:\n" + "\n".join(mismatches))


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    audit_timestamp = args.audit_timestamp or datetime.now(timezone.utc).replace(
        microsecond=0
    ).isoformat()

    before_hashes = collect_hashes()
    validate_stage1_hashes(before_hashes)
    splits, diagnostics = load_source_splits()
    records = make_records(splits)

    exact_groups = group_records(records, "text")
    normalized_groups = group_records(records, "normalized_text")
    exact_rows, exact_group_by_record = exact_duplicate_rows(exact_groups)
    normalized_rows, normalized_group_by_record = normalized_duplicate_rows(
        normalized_groups
    )

    structural_rows, structural_summary = structural_audit(
        splits, records, exact_group_by_record, normalized_group_by_record
    )
    text_rows, text_summary = text_quality_audit(records)
    boilerplate_rows, boilerplate_counts, _ = boilerplate_audit(records)
    near_rows, all_near_pairs, near_threshold_counts, shingle_sets = near_duplicate_audit(
        records
    )
    cross_rows, cross_summary = cross_split_audit(
        records, all_near_pairs, shingle_sets
    )
    annotation_rows, annotation_statistics, annotation_issue_summary = annotation_audit(
        splits
    )
    conflict_rows = conflicting_annotations_audit(exact_groups, normalized_groups)

    near_within_split = {}
    for split in ("train", "validation", "test"):
        near_within_split[split] = {
            f"gte_{threshold:.2f}_non_identical_normalized_pairs": sum(
                pair["split_a"] == split
                and pair["split_b"] == split
                and not pair["normalized_text_match"]
                and pair["word_5_shingle_jaccard"] + 1e-12 >= threshold
                for pair in all_near_pairs
            )
            for threshold in NEAR_DUPLICATE_COUNT_THRESHOLDS
        }

    for split in ("train", "validation", "test"):
        structural_summary[split]["text_issue_documents_by_type"] = text_summary[split]
        structural_summary[split]["boilerplate_candidate_documents"] = boilerplate_counts[split]
        structural_summary[split]["near_duplicate_pairs_within_split"] = near_within_split[split]
        structural_summary[split]["annotation_format_issues_by_field"] = (
            annotation_issue_summary.get(split, {})
        )

    priority_rows = high_priority_issues(
        records,
        structural_rows,
        text_rows,
        annotation_rows,
        conflict_rows,
        cross_rows,
    )

    audit_summary = {
        "audit": {
            "timestamp": audit_timestamp,
            "script_version": SCRIPT_VERSION,
            "read_only_source_audit": True,
            "source_of_truth": "official FORCE raw XLSX workbooks",
        },
        "methodology": {
            "normalized_duplicate_representation": (
                "HTML entity decoding, Unicode NFKC, case folding, whitespace collapse, trim; "
                "comparison only and never written to the dataset"
            ),
            "near_duplicate_method": (
                "Word 5-shingle Jaccard similarity over comparison-normalized text, "
                "with deterministic inverted-index candidate generation"
            ),
            "near_duplicate_shingle_size_words": NEAR_DUPLICATE_SHINGLE_SIZE,
            "near_duplicate_candidate_generation_max_shingle_document_frequency": (
                MAX_SHINGLE_DOCUMENT_FREQUENCY
            ),
            "near_duplicate_analysis_minimum": NEAR_DUPLICATE_MIN_ANALYSIS_THRESHOLD,
            "near_duplicate_report_threshold": NEAR_DUPLICATE_REPORT_THRESHOLD,
            "near_duplicate_threshold_counts_are_pair_counts": True,
            "short_article_threshold_characters": SHORT_ARTICLE_CHAR_THRESHOLD,
            "long_article_threshold_characters": LONG_ARTICLE_CHAR_THRESHOLD,
            "boilerplate_discovery": {
                "method": "exact repeated normalized sentence/line fragments plus known web patterns",
                "minimum_documents": BOILERPLATE_MIN_DOCUMENTS,
                "character_range": [BOILERPLATE_MIN_CHARS, BOILERPLATE_MAX_CHARS],
                "word_range": [BOILERPLATE_MIN_WORDS, BOILERPLATE_MAX_WORDS],
                "automatic_removal_authorized": False,
            },
        },
        "splits": structural_summary,
        "duplicate_groups_across_all_splits": {
            "exact_text_groups": len(exact_groups),
            "normalized_text_groups": len(normalized_groups),
            "near_duplicate_threshold_pair_counts": near_threshold_counts,
        },
        "cross_split_overlap": cross_summary,
        "conflicting_duplicate_annotation_rows": len(conflict_rows),
        "conflicting_duplicate_article_pairs": len(
            {
                (row["split_a"], row["docid_a"], row["split_b"], row["docid_b"])
                for row in conflict_rows
            }
        ),
        "highest_priority_manual_review": priority_rows,
        "limitations": [
            "Word-shingle Jaccard is a lexical candidate detector, not a semantic equivalence judgment.",
            "The 0.85 primary near-duplicate threshold is a transparent review cutoff, not an objective truth.",
            "Inverted-index candidate generation ignores shingles occurring in more than 100 documents; this controls boilerplate-driven pair growth but could miss an unusual pair sharing only very common shingles.",
            "Repeated-fragment discovery can flag legitimate repeated reporting language as well as boilerplate.",
            "Formatting flags do not establish that an annotation is semantically wrong.",
            "The test split has no gold annotations, so annotation agreement cannot be checked for test overlaps.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("structural_issues.csv", structural_rows),
        ("text_issues.csv", text_rows),
        ("boilerplate_candidates.csv", boilerplate_rows),
        ("exact_duplicates.csv", exact_rows),
        ("normalized_duplicates.csv", normalized_rows),
        ("near_duplicate_candidates.csv", near_rows),
        ("cross_split_overlap.csv", cross_rows),
        ("annotation_format_issues.csv", annotation_rows),
        ("annotation_statistics.csv", annotation_statistics),
        ("conflicting_duplicate_annotations.csv", conflict_rows),
    ):
        atomic_write_csv(output_dir / filename, rows, CSV_SCHEMAS[filename])

    after_hashes = collect_hashes()
    if before_hashes != after_hashes:
        raise RuntimeError("A protected raw or processed dataset changed during the audit")
    source_manifest = create_source_manifest(
        splits, diagnostics, audit_timestamp, before_hashes, after_hashes
    )
    atomic_write_json(output_dir / "audit_summary.json", audit_summary)
    atomic_write_json(output_dir / "source_manifest.json", source_manifest)

    print(f"Audit complete: {output_dir}")
    for split in ("train", "validation", "test"):
        summary = structural_summary[split]
        print(
            f"{split}: rows={summary['row_count']}, "
            f"exact_duplicate_text_groups={summary['exact_duplicate_text_groups']}, "
            f"normalized_duplicate_text_groups={summary['normalized_duplicate_text_groups']}, "
            f"short_articles={summary['extremely_short_articles_lt_200_chars']}"
        )
    print(f"near_duplicate_candidates_gte_0.85={len(near_rows)}")
    print(f"conflicting_duplicate_annotation_rows={len(conflict_rows)}")
    print("Protected raw and processed dataset hashes are unchanged.")


if __name__ == "__main__":
    main()
