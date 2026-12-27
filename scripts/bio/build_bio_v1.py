"""Analyse FORCE compatibility with a single-label BIO formulation.

This is an analysis/dry-run utility. It does not create a training dataset or
modify the source CSVs. Annotation matching is imported from
``scripts/bio_audit/audit_force_spans.py`` so the audit and BIO analysis use
the same matching hierarchy and raw-offset mapping policy.
"""

from __future__ import annotations

import os
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.bio_audit.audit_force_spans import (  # noqa: E402
    BOUNDARY_REJECTED_COLUMNS,
    FIELD_ROLES,
    classify_match,
    file_sha256,
    is_missing,
    read_rows,
    resolve_columns,
)


DEFAULT_TRAIN = PROJECT_ROOT / "data/processed/force_2025/train.csv"
DEFAULT_VALIDATION = PROJECT_ROOT / "data/processed/force_2025/validation.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/bio_v1_analysis"
DEFAULT_TOKENIZER = "roberta-large"
DEFAULT_MAX_LENGTH = 512
DEFAULT_STRIDE = 128
DEFAULT_SEED = 42
ZERO_LENGTH_DIAGNOSTIC_LIMIT = 10

FIELD_TO_ENTITY = {
    "organization": "ORG",
    "product": "PRODUCT",
    "cause": "CAUSE",
    "disease": "DISEASE",
    "number_of_people_affected": "NUMBER",
    "location": "LOCATION",
}

BIO_LABELS = ["O"]
for _field in FIELD_ROLES:
    _entity = FIELD_TO_ENTITY[_field]
    BIO_LABELS.extend([f"B-{_entity}", f"I-{_entity}"])
BIO_LABEL_MAPPING = {label: index for index, label in enumerate(BIO_LABELS)}

MATCHING_POLICY = [
    "exact",
    "case_insensitive",
    "conservative_normalized",
    "html_unescaped_exact",
    "html_unescaped_conservative_normalized",
    "not_found",
]

ARTICLE_SUMMARY_COLUMNS = [
    "split",
    "docid",
    "food_safety_event",
    "non_na_field_count",
    "matched_field_count",
    "unrepresentable_field_count",
    "unrepresentable_fields",
    "fully_representable",
    "has_multiple_occurrence",
    "multiple_occurrence_fields",
    "has_overlap_conflict",
    "overlap_conflict_count",
    "requires_later_window",
    "no_visible_first_window_fields",
    "boundary_filter_affected_field_count",
    "boundary_filter_affected_fields",
    "boundary_not_found_field_count",
    "boundary_not_found_fields",
    "article_token_count",
    "zero_length_offset_token_count",
    "number_of_windows",
    "strict_bio_eligible",
]

FIELD_SUMMARY_COLUMNS = [
    "split",
    "field",
    "non_na_annotations",
    "matched_annotations",
    "not_found_annotations",
    "articles_affected_by_not_found",
    "annotations_retained_strict_filter",
    "annotations_lost_strict_filter",
    "retained_rate",
    "retained_percentage",
    "multiple_occurrence_annotations",
    "overlap_conflict_annotations",
    "no_visible_first_window_annotations",
    "candidate_occurrences_before_boundary_filtering",
    "occurrences_rejected_by_boundary",
    "annotations_affected_by_boundary_filtering",
    "annotations_where_some_occurrences_survived_boundary_filtering",
    "annotations_became_not_found_due_boundary_filtering",
]

EVENT_SUMMARY_COLUMNS = [
    "split",
    "food_safety_event",
    "total_articles",
    "fully_representable_articles",
    "articles_with_unrepresentable_gold",
    "articles_with_overlap_conflict",
    "strict_bio_eligible_articles",
    "strict_bio_eligible_rate",
    "strict_bio_eligible_percentage",
]

STRICT_IMPACT_COLUMNS = [
    "split",
    "total_articles",
    "fully_representable_articles",
    "articles_with_unrepresentable_annotation",
    "articles_with_overlap_conflict",
    "strict_bio_eligible_articles",
    "strict_bio_eligible_rate",
    "strict_bio_eligible_percentage",
    "articles_requiring_later_window",
    "articles_with_multiple_occurrences",
    "multiple_occurrence_annotations",
    "candidate_occurrences_before_boundary_filtering",
    "total_rejected_substring_occurrences",
    "annotations_affected_by_boundary_filtering",
    "annotations_where_some_occurrences_survived_boundary_filtering",
    "annotations_became_not_found_due_boundary_filtering",
    "articles_with_unrepresentable_and_overlap_conflict",
    "non_na_annotations_total",
    "matched_annotations",
    "unmatched_annotations",
    "entity_annotations_retained_strict_filter",
    "entity_annotations_lost_strict_filter",
    "entity_annotations_retained_rate",
    "entity_annotations_retained_percentage",
    "entity_annotations_lost_rate",
    "entity_annotations_lost_percentage",
]

OVERLAP_COLUMNS = [
    "split",
    "docid",
    "food_safety_event",
    "field_a",
    "gold_a",
    "status_a",
    "match_method_a",
    "span_a",
    "field_b",
    "gold_b",
    "status_b",
    "match_method_b",
    "span_b",
    "overlap_span",
    "fully_captured_window_indices",
    "surrounding_article_context",
]

UNREPRESENTABLE_COLUMNS = [
    "split",
    "docid",
    "food_safety_event",
    "field",
    "gold",
    "matching_status",
    "reason",
    "article_preview",
]

MANUAL_COLUMNS = [
    "sample_category",
    "split",
    "docid",
    "food_safety_event",
    "window_index",
    "number_of_windows",
    "full_article_text",
    "article_window_text",
    "window_character_range",
    "gold_fields",
    "matching_statuses",
    "character_spans",
    "fully_captured_spans_in_window",
    "partially_captured_spans_in_window",
    "tokens",
    "token_offsets",
    "bio_labels",
    "bio_label_ids",
    "token_label_candidates",
    "article_has_overlap_conflict",
    "article_overlap_conflicts",
    "window_has_conflict",
    "conflict_information",
    "unrepresentable_fields",
    "manual_diagnostic_note",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require tokenizer files to be present in the local Hugging Face cache.",
    )
    return parser.parse_args()


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def percentage(numerator: int, denominator: int) -> float:
    return 100.0 * rate(numerator, denominator)


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_fast_tokenizer(name: str, local_files_only: bool) -> tuple[Any, str]:
    try:
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "The 'transformers' package is required. Run this script in the "
            "existing research environment."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        name,
        use_fast=True,
        trust_remote_code=False,
        local_files_only=local_files_only,
    )
    if not tokenizer.is_fast:
        raise RuntimeError(f"Tokenizer {name!r} is not a fast tokenizer")
    return tokenizer, transformers.__version__


def normalize_encoding_windows(encoded: Any) -> list[dict[str, Any]]:
    """Convert a Hugging Face BatchEncoding into one dictionary per window."""
    input_ids = encoded["input_ids"]
    if input_ids and isinstance(input_ids[0], int):
        input_ids = [input_ids]

    offsets = encoded["offset_mapping"]
    if offsets and offsets[0] and isinstance(offsets[0][0], int):
        offsets = [offsets]

    special_masks = encoded["special_tokens_mask"]
    if special_masks and isinstance(special_masks[0], int):
        special_masks = [special_masks]

    attention_masks = encoded.get("attention_mask")
    if attention_masks is None:
        attention_masks = [[1] * len(ids) for ids in input_ids]
    elif attention_masks and isinstance(attention_masks[0], int):
        attention_masks = [attention_masks]

    if not (
        len(input_ids) == len(offsets) == len(special_masks) == len(attention_masks)
    ):
        raise RuntimeError("Tokenizer returned inconsistent overflow window arrays")

    windows = []
    for index in range(len(input_ids)):
        windows.append({
            "window_index": index,
            "input_ids": list(input_ids[index]),
            "offset_mapping": [tuple(value) for value in offsets[index]],
            "special_tokens_mask": list(special_masks[index]),
            "attention_mask": list(attention_masks[index]),
        })
    return windows


def tokenize_article(
    tokenizer: Any,
    article: str,
    max_length: int,
    stride: int,
) -> tuple[
    int,
    list[tuple[int, int]],
    list[dict[str, Any]],
    int,
    list[dict[str, Any]],
]:
    untruncated = tokenizer(
        article,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    article_token_count = len(untruncated["input_ids"])
    global_content_offsets = [
        tuple(offset) for offset in untruncated["offset_mapping"]
    ]
    if len(global_content_offsets) != article_token_count:
        raise RuntimeError(
            "Tokenizer input_ids and offset_mapping lengths do not match"
        )
    invalid_offsets = [
        (index, start, end)
        for index, (start, end) in enumerate(global_content_offsets)
        if end < start
    ]
    if invalid_offsets:
        index, start, end = invalid_offsets[0]
        raise RuntimeError(
            "Invalid tokenizer offset with end < start at token index "
            f"{index}: ({start}, {end})"
        )

    zero_length_indices = [
        index
        for index, (start, end) in enumerate(global_content_offsets)
        if start == end
    ]
    zero_length_diagnostics = []
    for token_index in zero_length_indices[:ZERO_LENGTH_DIAGNOSTIC_LIMIT]:
        token_id = untruncated["input_ids"][token_index]
        position = global_content_offsets[token_index][0]
        context_start = max(0, min(len(article), position) - 60)
        context_end = min(len(article), max(0, position) + 60)
        token_strings = tokenizer.convert_ids_to_tokens([token_id])
        zero_length_diagnostics.append({
            "token_index": token_index,
            "token_id": token_id,
            "token_string": token_strings[0],
            "offset": [position, position],
            "nearby_article_text": article[context_start:context_end],
        })
    encoded = tokenizer(
        article,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        padding=False,
        verbose=False,
    )
    windows = normalize_encoding_windows(encoded)
    if not windows:
        raise RuntimeError("Tokenizer returned no windows for an article")
    return (
        article_token_count,
        global_content_offsets,
        windows,
        len(zero_length_indices),
        zero_length_diagnostics,
    )


def content_offsets(window: dict[str, Any]) -> list[tuple[int, int]]:
    return [
        offset
        for offset, special, attended in zip(
            window["offset_mapping"],
            window["special_tokens_mask"],
            window["attention_mask"],
        )
        if attended and not special and offset[1] > offset[0]
    ]


def overlapping_offsets(
    offsets: Iterable[tuple[int, int]], span: tuple[int, int]
) -> list[tuple[int, int]]:
    start, end = span
    return [
        offset
        for offset in offsets
        if offset[1] > offset[0] and offset[1] > start and offset[0] < end
    ]


def span_fully_captured(
    span: tuple[int, int],
    global_content_offsets: list[tuple[int, int]],
    window: dict[str, Any],
) -> bool:
    entity_offsets = overlapping_offsets(global_content_offsets, span)
    if not entity_offsets:
        return False
    window_offset_set = set(content_offsets(window))
    return all(offset in window_offset_set for offset in entity_offsets)


def span_overlaps_window(span: tuple[int, int], window: dict[str, Any]) -> bool:
    return bool(overlapping_offsets(content_offsets(window), span))


def fully_captured_window_indices(
    span: tuple[int, int],
    global_content_offsets: list[tuple[int, int]],
    windows: list[dict[str, Any]],
) -> list[int]:
    return [
        window["window_index"]
        for window in windows
        if span_fully_captured(span, global_content_offsets, window)
    ]


def annotation_visibility(
    spans: list[tuple[int, int]],
    global_content_offsets: list[tuple[int, int]],
    windows: list[dict[str, Any]],
) -> dict[str, Any]:
    occurrence_windows = [
        fully_captured_window_indices(span, global_content_offsets, windows)
        for span in spans
    ]
    any_first = any(0 in indices for indices in occurrence_windows)
    any_later = any(
        any(index > 0 for index in indices) for indices in occurrence_windows
    )
    any_window = any(bool(indices) for indices in occurrence_windows)
    if any_first:
        category = "visible_in_first_window"
    elif any_later:
        category = "visible_only_in_later_window"
    else:
        category = "not_fully_captured_by_any_window"
    return {
        "category": category,
        "occurrence_window_indices": occurrence_windows,
        "any_first": any_first,
        "any_later": any_later,
        "any_window": any_window,
    }


def match_article_fields(
    source_row: dict[str, str],
    resolved: dict[str, str],
    article: str,
    global_content_offsets: list[tuple[int, int]],
    windows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    records = []
    for field in FIELD_ROLES:
        gold = source_row[resolved[field]]
        result = classify_match(article, gold)
        spans = [tuple(span) for span in result["raw_spans"]]
        status = result["status"]
        matched = status not in {"n_a", "not_found"}
        if matched and not spans:
            raise RuntimeError(
                f"Matched annotation has no raw spans: field={field!r}, gold={gold!r}"
            )
        visibility = (
            annotation_visibility(spans, global_content_offsets, windows)
            if matched
            else None
        )
        records.append({
            "field": field,
            "entity_type": FIELD_TO_ENTITY[field],
            "gold": gold,
            "status": status,
            "match_method": result["method"],
            "html_derived": bool(result["html_derived"]),
            "is_non_na": not is_missing(gold),
            "matched": matched,
            "spans": spans,
            "occurrences": len(spans),
            "visibility": visibility,
            "in_overlap_conflict": False,
            "candidate_occurrences_before_boundary_filtering": result[
                "candidate_occurrences_before_boundary_filtering"
            ],
            "occurrences_rejected_by_boundary": result[
                "occurrences_rejected_by_boundary"
            ],
            "boundary_filter_affected": result["boundary_filter_affected"],
            "some_occurrences_survived_boundary_filtering": result[
                "some_occurrences_survived_boundary_filtering"
            ],
            "became_not_found_due_boundary_filtering": result[
                "became_not_found_due_boundary_filtering"
            ],
            "boundary_rejected_occurrences": result[
                "boundary_rejected_occurrences"
            ],
        })
    return records


def build_overlap_conflicts(
    split: str,
    docid: str,
    event_type: str,
    article: str,
    field_records: list[dict[str, Any]],
    global_content_offsets: list[tuple[int, int]],
    windows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    matched_records = [record for record in field_records if record["matched"]]
    conflicts = []
    for left_index, left in enumerate(matched_records):
        for right in matched_records[left_index + 1:]:
            if left["field"] == right["field"]:
                continue
            for left_span in left["spans"]:
                for right_span in right["spans"]:
                    overlap_start = max(left_span[0], right_span[0])
                    overlap_end = min(left_span[1], right_span[1])
                    if overlap_start >= overlap_end:
                        continue
                    left["in_overlap_conflict"] = True
                    right["in_overlap_conflict"] = True
                    context_start = max(0, min(left_span[0], right_span[0]) - 100)
                    context_end = min(
                        len(article), max(left_span[1], right_span[1]) + 100
                    )
                    joint_windows = [
                        window["window_index"]
                        for window in windows
                        if span_fully_captured(
                            left_span, global_content_offsets, window
                        )
                        and span_fully_captured(
                            right_span, global_content_offsets, window
                        )
                    ]
                    conflicts.append({
                        "split": split,
                        "docid": docid,
                        "food_safety_event": event_type,
                        "field_a": left["field"],
                        "gold_a": left["gold"],
                        "status_a": left["status"],
                        "match_method_a": left["match_method"],
                        "span_a": json_text(list(left_span)),
                        "field_b": right["field"],
                        "gold_b": right["gold"],
                        "status_b": right["status"],
                        "match_method_b": right["match_method"],
                        "span_b": json_text(list(right_span)),
                        "overlap_span": json_text([overlap_start, overlap_end]),
                        "fully_captured_window_indices": json_text(joint_windows),
                        "surrounding_article_context": article[
                            context_start:context_end
                        ],
                    })
    return conflicts


def ordered_event_types(article_rows: list[dict[str, Any]]) -> list[str]:
    present = {row["food_safety_event"] for row in article_rows}
    preferred = ["Food Recall", "Foodborne Disease Outbreak", "Neither"]
    return [value for value in preferred if value in present] + sorted(
        present - set(preferred)
    )


def make_article_summary(
    split: str,
    docid: str,
    event_type: str,
    field_records: list[dict[str, Any]],
    overlap_count: int,
    article_token_count: int,
    zero_length_offset_token_count: int,
    number_of_windows: int,
) -> dict[str, Any]:
    non_na = [record for record in field_records if record["is_non_na"]]
    unmatched = [record for record in non_na if not record["matched"]]
    matched = [record for record in non_na if record["matched"]]
    multiple = [record for record in matched if record["occurrences"] > 1]
    no_first = [
        record
        for record in matched
        if not record["visibility"]["any_first"]
    ]
    boundary_affected = [
        record for record in non_na if record["boundary_filter_affected"]
    ]
    boundary_not_found = [
        record
        for record in non_na
        if record["became_not_found_due_boundary_filtering"]
    ]
    fully_representable = not unmatched
    has_overlap = overlap_count > 0
    return {
        "split": split,
        "docid": docid,
        "food_safety_event": event_type,
        "non_na_field_count": len(non_na),
        "matched_field_count": len(matched),
        "unrepresentable_field_count": len(unmatched),
        "unrepresentable_fields": json_text(
            [record["field"] for record in unmatched]
        ),
        "fully_representable": fully_representable,
        "has_multiple_occurrence": bool(multiple),
        "multiple_occurrence_fields": json_text(
            [record["field"] for record in multiple]
        ),
        "has_overlap_conflict": has_overlap,
        "overlap_conflict_count": overlap_count,
        "requires_later_window": bool(no_first),
        "no_visible_first_window_fields": json_text(
            [record["field"] for record in no_first]
        ),
        "boundary_filter_affected_field_count": len(boundary_affected),
        "boundary_filter_affected_fields": json_text(
            [record["field"] for record in boundary_affected]
        ),
        "boundary_not_found_field_count": len(boundary_not_found),
        "boundary_not_found_fields": json_text(
            [record["field"] for record in boundary_not_found]
        ),
        "article_token_count": article_token_count,
        "zero_length_offset_token_count": zero_length_offset_token_count,
        "number_of_windows": number_of_windows,
        "strict_bio_eligible": fully_representable and not has_overlap,
    }


def summarize_split(
    split: str,
    article_rows: list[dict[str, Any]],
    annotation_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    total_articles = len(article_rows)
    total_annotations = sum(row["is_non_na"] for row in annotation_rows)
    matched_annotations = sum(row["matched"] for row in annotation_rows)
    strict_docids = {
        row["docid"] for row in article_rows if row["strict_bio_eligible"]
    }
    retained = sum(
        row["is_non_na"] and row["docid"] in strict_docids
        for row in annotation_rows
    )
    lost = total_annotations - retained
    strict_articles = len(strict_docids)
    impact = {
        "split": split,
        "total_articles": total_articles,
        "fully_representable_articles": sum(
            row["fully_representable"] for row in article_rows
        ),
        "articles_with_unrepresentable_annotation": sum(
            not row["fully_representable"] for row in article_rows
        ),
        "articles_with_overlap_conflict": sum(
            row["has_overlap_conflict"] for row in article_rows
        ),
        "strict_bio_eligible_articles": strict_articles,
        "strict_bio_eligible_rate": rate(strict_articles, total_articles),
        "strict_bio_eligible_percentage": percentage(
            strict_articles, total_articles
        ),
        "articles_requiring_later_window": sum(
            row["requires_later_window"] for row in article_rows
        ),
        "articles_with_multiple_occurrences": sum(
            row["has_multiple_occurrence"] for row in article_rows
        ),
        "multiple_occurrence_annotations": sum(
            row["matched"] and row["occurrences"] > 1
            for row in annotation_rows
        ),
        "candidate_occurrences_before_boundary_filtering": sum(
            row["candidate_occurrences_before_boundary_filtering"]
            for row in annotation_rows
        ),
        "total_rejected_substring_occurrences": sum(
            row["occurrences_rejected_by_boundary"]
            for row in annotation_rows
        ),
        "annotations_affected_by_boundary_filtering": sum(
            row["boundary_filter_affected"] for row in annotation_rows
        ),
        "annotations_where_some_occurrences_survived_boundary_filtering": sum(
            row["some_occurrences_survived_boundary_filtering"]
            for row in annotation_rows
        ),
        "annotations_became_not_found_due_boundary_filtering": sum(
            row["became_not_found_due_boundary_filtering"]
            for row in annotation_rows
        ),
        "articles_with_unrepresentable_and_overlap_conflict": sum(
            (not row["fully_representable"]) and row["has_overlap_conflict"]
            for row in article_rows
        ),
        "non_na_annotations_total": total_annotations,
        "matched_annotations": matched_annotations,
        "unmatched_annotations": total_annotations - matched_annotations,
        "entity_annotations_retained_strict_filter": retained,
        "entity_annotations_lost_strict_filter": lost,
        "entity_annotations_retained_rate": rate(retained, total_annotations),
        "entity_annotations_retained_percentage": percentage(
            retained, total_annotations
        ),
        "entity_annotations_lost_rate": rate(lost, total_annotations),
        "entity_annotations_lost_percentage": percentage(lost, total_annotations),
    }

    field_summary = []
    for field in FIELD_ROLES:
        selected = [row for row in annotation_rows if row["field"] == field]
        non_na = [row for row in selected if row["is_non_na"]]
        field_retained = sum(row["docid"] in strict_docids for row in non_na)
        field_lost = len(non_na) - field_retained
        field_summary.append({
            "split": split,
            "field": field,
            "non_na_annotations": len(non_na),
            "matched_annotations": sum(row["matched"] for row in non_na),
            "not_found_annotations": sum(not row["matched"] for row in non_na),
            "articles_affected_by_not_found": len({
                row["docid"] for row in non_na if not row["matched"]
            }),
            "annotations_retained_strict_filter": field_retained,
            "annotations_lost_strict_filter": field_lost,
            "retained_rate": rate(field_retained, len(non_na)),
            "retained_percentage": percentage(field_retained, len(non_na)),
            "multiple_occurrence_annotations": sum(
                row["matched"] and row["occurrences"] > 1 for row in non_na
            ),
            "overlap_conflict_annotations": sum(
                row["in_overlap_conflict"] for row in non_na
            ),
            "no_visible_first_window_annotations": sum(
                row["matched"] and not row["visibility"]["any_first"]
                for row in non_na
            ),
            "candidate_occurrences_before_boundary_filtering": sum(
                row["candidate_occurrences_before_boundary_filtering"]
                for row in non_na
            ),
            "occurrences_rejected_by_boundary": sum(
                row["occurrences_rejected_by_boundary"] for row in non_na
            ),
            "annotations_affected_by_boundary_filtering": sum(
                row["boundary_filter_affected"] for row in non_na
            ),
            "annotations_where_some_occurrences_survived_boundary_filtering": sum(
                row["some_occurrences_survived_boundary_filtering"]
                for row in non_na
            ),
            "annotations_became_not_found_due_boundary_filtering": sum(
                row["became_not_found_due_boundary_filtering"]
                for row in non_na
            ),
        })

    event_summary = []
    for event_type in ordered_event_types(article_rows):
        selected = [
            row for row in article_rows
            if row["food_safety_event"] == event_type
        ]
        eligible = sum(row["strict_bio_eligible"] for row in selected)
        event_summary.append({
            "split": split,
            "food_safety_event": event_type,
            "total_articles": len(selected),
            "fully_representable_articles": sum(
                row["fully_representable"] for row in selected
            ),
            "articles_with_unrepresentable_gold": sum(
                not row["fully_representable"] for row in selected
            ),
            "articles_with_overlap_conflict": sum(
                row["has_overlap_conflict"] for row in selected
            ),
            "strict_bio_eligible_articles": eligible,
            "strict_bio_eligible_rate": rate(eligible, len(selected)),
            "strict_bio_eligible_percentage": percentage(
                eligible, len(selected)
            ),
        })
    return impact, field_summary, event_summary


def summarize_windows(
    article_rows: list[dict[str, Any]],
    annotation_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    window_counts = [row["number_of_windows"] for row in article_rows]
    matched = [row for row in annotation_rows if row["matched"]]
    visibility_counts = Counter(
        row["visibility"]["category"] for row in matched
    )
    occurrence_counts: Counter[str] = Counter()
    for row in matched:
        for indices in row["visibility"]["occurrence_window_indices"]:
            if 0 in indices:
                occurrence_counts["visible_in_first_window"] += 1
            elif any(index > 0 for index in indices):
                occurrence_counts["visible_only_in_later_window"] += 1
            else:
                occurrence_counts["not_fully_captured_by_any_window"] += 1
    return {
        "total_articles": len(article_rows),
        "total_zero_length_offset_tokens": sum(
            row["zero_length_offset_token_count"] for row in article_rows
        ),
        "articles_with_zero_length_offset_tokens": sum(
            row["zero_length_offset_token_count"] > 0 for row in article_rows
        ),
        "articles_fitting_one_window": sum(count == 1 for count in window_counts),
        "articles_requiring_more_than_one_window": sum(
            count > 1 for count in window_counts
        ),
        "total_windows_generated": sum(window_counts),
        "maximum_windows_for_one_article": max(window_counts, default=0),
        "average_windows_per_article": (
            sum(window_counts) / len(window_counts) if window_counts else 0.0
        ),
        "matched_annotations": len(matched),
        "matched_annotations_visible_in_first_window": visibility_counts[
            "visible_in_first_window"
        ],
        "matched_annotations_visible_only_in_later_windows": visibility_counts[
            "visible_only_in_later_window"
        ],
        "matched_annotations_not_fully_captured_by_any_window": visibility_counts[
            "not_fully_captured_by_any_window"
        ],
        "matched_occurrence_spans": sum(occurrence_counts.values()),
        "matched_occurrence_spans_visible_in_first_window": occurrence_counts[
            "visible_in_first_window"
        ],
        "matched_occurrence_spans_visible_only_in_later_windows": occurrence_counts[
            "visible_only_in_later_window"
        ],
        "matched_occurrence_spans_not_fully_captured_by_any_window": occurrence_counts[
            "not_fully_captured_by_any_window"
        ],
    }


def make_unrepresentable_row(
    split: str,
    docid: str,
    event_type: str,
    record: dict[str, Any],
    article: str,
) -> dict[str, Any]:
    if record["became_not_found_due_boundary_filtering"]:
        reason = "non_na_gold_all_candidates_rejected_by_lexical_boundary"
    else:
        reason = "non_na_gold_not_found_after_audit_matching_hierarchy"
    return {
        "split": split,
        "docid": docid,
        "food_safety_event": event_type,
        "field": record["field"],
        "gold": record["gold"],
        "matching_status": record["status"],
        "reason": reason,
        "article_preview": " ".join(article.split())[:500],
    }


def labels_for_window(
    tokenizer: Any,
    window: dict[str, Any],
    field_records: list[dict[str, Any]],
    global_content_offsets: list[tuple[int, int]],
) -> dict[str, Any]:
    candidates: list[list[str]] = [[] for _ in window["input_ids"]]
    fully_captured = []
    partially_captured = []

    for record in field_records:
        if not record["matched"]:
            continue
        entity = record["entity_type"]
        for occurrence_index, span in enumerate(record["spans"]):
            if not span_overlaps_window(span, window):
                continue
            if not span_fully_captured(span, global_content_offsets, window):
                partially_captured.append({
                    "field": record["field"],
                    "gold": record["gold"],
                    "span": list(span),
                    "occurrence_index": occurrence_index,
                })
                continue

            token_indices = [
                index
                for index, (offset, special, attended) in enumerate(zip(
                    window["offset_mapping"],
                    window["special_tokens_mask"],
                    window["attention_mask"],
                ))
                if attended
                and not special
                and offset[1] > offset[0]
                and offset[1] > span[0]
                and offset[0] < span[1]
            ]
            if not token_indices:
                continue
            fully_captured.append({
                "field": record["field"],
                "gold": record["gold"],
                "span": list(span),
                "occurrence_index": occurrence_index,
            })
            for position, token_index in enumerate(token_indices):
                prefix = "B" if position == 0 else "I"
                candidates[token_index].append(f"{prefix}-{entity}")

    labels: list[str] = []
    label_ids: list[int | None] = []
    conflicts = []
    for index, (special, attended, token_candidates) in enumerate(zip(
        window["special_tokens_mask"],
        window["attention_mask"],
        candidates,
    )):
        unique_candidates = list(dict.fromkeys(token_candidates))
        candidates[index] = unique_candidates
        if not attended or special:
            labels.append("-100")
            label_ids.append(-100)
        elif not unique_candidates:
            labels.append("O")
            label_ids.append(BIO_LABEL_MAPPING["O"])
        elif len({label.split("-", 1)[1] for label in unique_candidates}) == 1:
            # Same-type occurrences may share tokens. Their union remains
            # single-label BIO; use B if any occurrence starts at this token.
            label = next(
                (value for value in unique_candidates if value.startswith("B-")),
                unique_candidates[0],
            )
            labels.append(label)
            label_ids.append(BIO_LABEL_MAPPING[label])
        else:
            labels.append("CONFLICT")
            label_ids.append(None)
            conflicts.append({
                "token_index": index,
                "token_id": window["input_ids"][index],
                "offset": list(window["offset_mapping"][index]),
                "candidate_labels": unique_candidates,
            })

    return {
        "tokens": tokenizer.convert_ids_to_tokens(window["input_ids"]),
        "labels": labels,
        "label_ids": label_ids,
        "candidates": candidates,
        "conflicts": conflicts,
        "fully_captured": fully_captured,
        "partially_captured": partially_captured,
    }


def choose_window_for_category(
    category: str,
    article: dict[str, Any],
) -> int:
    if category == "later_window":
        later_indices = []
        for record in article["field_records"]:
            visibility = record["visibility"]
            if not record["matched"] or visibility["any_first"]:
                continue
            for indices in visibility["occurrence_window_indices"]:
                later_indices.extend(index for index in indices if index > 0)
        if later_indices:
            return min(later_indices)

    if category == "overlap_conflict":
        joint_indices = []
        for conflict in article["overlap_rows"]:
            joint_indices.extend(
                json.loads(conflict["fully_captured_window_indices"])
            )
        if joint_indices:
            return min(joint_indices)
    return 0


def manual_row(
    tokenizer: Any,
    category: str,
    article: dict[str, Any],
) -> dict[str, Any]:
    window_index = choose_window_for_category(category, article)
    window = article["windows"][window_index]
    diagnostics = labels_for_window(
        tokenizer,
        window,
        article["field_records"],
        article["global_content_offsets"],
    )
    offsets = content_offsets(window)
    if offsets:
        character_range: list[int] = [
            min(offset[0] for offset in offsets),
            max(offset[1] for offset in offsets),
        ]
        window_text = article["article"][character_range[0]:character_range[1]]
    else:
        character_range = [0, 0]
        window_text = ""

    gold_fields = {
        record["field"]: record["gold"] for record in article["field_records"]
    }
    statuses = {
        record["field"]: {
            "status": record["status"],
            "method": record["match_method"],
            "occurrences": record["occurrences"],
            "candidate_occurrences_before_boundary_filtering": record[
                "candidate_occurrences_before_boundary_filtering"
            ],
            "occurrences_rejected_by_boundary": record[
                "occurrences_rejected_by_boundary"
            ],
            "became_not_found_due_boundary_filtering": record[
                "became_not_found_due_boundary_filtering"
            ],
        }
        for record in article["field_records"]
    }
    character_spans = {
        record["field"]: [list(span) for span in record["spans"]]
        for record in article["field_records"]
    }
    unrepresentable = [
        record["field"]
        for record in article["field_records"]
        if record["is_non_na"] and not record["matched"]
    ]
    return {
        "sample_category": category,
        "split": article["split"],
        "docid": article["docid"],
        "food_safety_event": article["food_safety_event"],
        "window_index": window_index,
        "number_of_windows": len(article["windows"]),
        "full_article_text": article["article"],
        "article_window_text": window_text,
        "window_character_range": json_text(character_range),
        "gold_fields": json_text(gold_fields),
        "matching_statuses": json_text(statuses),
        "character_spans": json_text(character_spans),
        "fully_captured_spans_in_window": json_text(
            diagnostics["fully_captured"]
        ),
        "partially_captured_spans_in_window": json_text(
            diagnostics["partially_captured"]
        ),
        "tokens": json_text(diagnostics["tokens"]),
        "token_offsets": json_text([
            list(offset) for offset in window["offset_mapping"]
        ]),
        "bio_labels": json_text(diagnostics["labels"]),
        "bio_label_ids": json_text(diagnostics["label_ids"]),
        "token_label_candidates": json_text(diagnostics["candidates"]),
        "article_has_overlap_conflict": bool(article["overlap_rows"]),
        "article_overlap_conflicts": json_text(article["overlap_rows"]),
        "window_has_conflict": bool(diagnostics["conflicts"]),
        "conflict_information": json_text(diagnostics["conflicts"]),
        "unrepresentable_fields": json_text(unrepresentable),
        "manual_diagnostic_note": (
            "Fully captured spans receive BIO labels. Partial boundary spans are "
            "reported but not labelled. Conflict tokens use diagnostic label "
            "CONFLICT with null label id and preserve every candidate label."
        ),
    }


def deterministic_manual_sample(
    tokenizer: Any,
    articles: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    candidate_rules = {
        "clean_single_occurrence": lambda item: (
            item["summary"]["fully_representable"]
            and not item["summary"]["has_overlap_conflict"]
            and not item["summary"]["has_multiple_occurrence"]
            and not item["summary"]["requires_later_window"]
            and item["summary"]["non_na_field_count"] > 0
        ),
        "multiple_occurrence": lambda item: item["summary"][
            "has_multiple_occurrence"
        ],
        "later_window": lambda item: item["summary"]["requires_later_window"],
        "overlap_conflict": lambda item: item["summary"]["has_overlap_conflict"],
        "unrepresentable": lambda item: not item["summary"][
            "fully_representable"
        ],
    }
    selected_articles = []
    used_keys: set[tuple[str, str]] = set()
    for category_index, (category, rule) in enumerate(candidate_rules.items()):
        candidates = sorted(
            [item for item in articles if rule(item)],
            key=lambda item: (item["split"], str(item["docid"])),
        )
        random.Random(seed + category_index).shuffle(candidates)
        chosen = [
            item for item in candidates
            if (item["split"], str(item["docid"])) not in used_keys
        ][:4]
        if len(chosen) < 4:
            already_chosen = {
                (item["split"], str(item["docid"])) for item in chosen
            }
            chosen.extend(
                item for item in candidates
                if (item["split"], str(item["docid"])) not in already_chosen
            )
            chosen = chosen[:4]
        for item in chosen:
            used_keys.add((item["split"], str(item["docid"])))
            selected_articles.append((category, item))
    return [manual_row(tokenizer, category, item) for category, item in selected_articles]


def analyse_dataset(
    split: str,
    input_path: Path,
    tokenizer: Any,
    max_length: int,
    stride: int,
) -> dict[str, Any]:
    rows, columns = read_rows(input_path)
    resolved = resolve_columns(columns)
    article_summaries = []
    annotation_records = []
    overlap_rows = []
    boundary_rejected_rows = []
    unrepresentable_rows = []
    article_details = []
    zero_length_debug_records = []
    seen_docids: set[str] = set()

    for row_index, source_row in enumerate(rows):
        docid = source_row[resolved["docid"]]
        if docid in seen_docids:
            raise ValueError(f"Duplicate {split} docid: {docid}")
        seen_docids.add(docid)
        article = source_row[resolved["text"]]
        event_type = source_row[resolved["food_safety_event"]]
        try:
            (
                article_token_count,
                global_content_offsets,
                windows,
                zero_length_offset_token_count,
                zero_length_diagnostics,
            ) = tokenize_article(tokenizer, article, max_length, stride)
        except RuntimeError as exc:
            raise RuntimeError(f"{exc}: {split} docid {docid}") from exc

        if split == "train" and str(docid) == os.environ["FORCE_CASE_006"]:
            debug_record = {
                "split": split,
                "docid": docid,
                "zero_length_offset_token_count": zero_length_offset_token_count,
                "shown_token_count": len(zero_length_diagnostics),
                "diagnostic_limit": ZERO_LENGTH_DIAGNOSTIC_LIMIT,
                "tokens": zero_length_diagnostics,
            }
            zero_length_debug_records.append(debug_record)
            print(
                json.dumps(
                    {"zero_length_offset_diagnostic": debug_record},
                    indent=2,
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )

        field_records = match_article_fields(
            source_row,
            resolved,
            article,
            global_content_offsets,
            windows,
        )
        conflicts = build_overlap_conflicts(
            split,
            docid,
            event_type,
            article,
            field_records,
            global_content_offsets,
            windows,
        )
        summary = make_article_summary(
            split,
            docid,
            event_type,
            field_records,
            len(conflicts),
            article_token_count,
            zero_length_offset_token_count,
            len(windows),
        )
        article_summaries.append(summary)
        overlap_rows.extend(conflicts)

        for record in field_records:
            annotation_record = {
                **record,
                "split": split,
                "row_index": row_index,
                "docid": docid,
                "food_safety_event": event_type,
            }
            annotation_records.append(annotation_record)
            for rejection in record["boundary_rejected_occurrences"]:
                boundary_rejected_rows.append({
                    "split": split,
                    "docid": docid,
                    "event": event_type,
                    "field": record["field"],
                    "gold": record["gold"],
                    "match_method": rejection["match_method"],
                    "rejected_span": json_text(list(rejection["raw_span"])),
                    "rejected_raw_text": rejection["rejected_raw_text"],
                    "preceding_character": rejection["preceding_character"],
                    "following_character": rejection["following_character"],
                    "raw_preceding_character": rejection[
                        "raw_preceding_character"
                    ],
                    "raw_following_character": rejection[
                        "raw_following_character"
                    ],
                    "surrounding_context": rejection["surrounding_context"],
                    "rejection_reason": rejection["rejection_reason"],
                })
            if record["is_non_na"] and not record["matched"]:
                unrepresentable_rows.append(make_unrepresentable_row(
                    split, docid, event_type, record, article
                ))

        article_details.append({
            "split": split,
            "docid": docid,
            "food_safety_event": event_type,
            "article": article,
            "field_records": field_records,
            "overlap_rows": conflicts,
            "summary": summary,
            "windows": windows,
            "global_content_offsets": global_content_offsets,
            "zero_length_offset_token_count": zero_length_offset_token_count,
        })

    impact, field_summary, event_summary = summarize_split(
        split, article_summaries, annotation_records
    )
    return {
        "input_path": input_path,
        "source_columns": columns,
        "resolved_columns": resolved,
        "article_summaries": article_summaries,
        "annotation_records": annotation_records,
        "overlap_rows": overlap_rows,
        "boundary_rejected_rows": boundary_rejected_rows,
        "unrepresentable_rows": unrepresentable_rows,
        "article_details": article_details,
        "zero_length_offset_debug_records": zero_length_debug_records,
        "strict_impact": impact,
        "field_summary": field_summary,
        "event_summary": event_summary,
        "window_summary": summarize_windows(
            article_summaries, annotation_records
        ),
    }


def output_metadata(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
    }


def main() -> None:
    args = parse_args()
    if args.max_length <= 2:
        raise ValueError("--max-length must leave room for content tokens")
    if args.stride < 0:
        raise ValueError("--stride must be non-negative")
    if args.stride >= args.max_length - 2:
        raise ValueError("--stride must be smaller than the usable content window")

    train_path = args.train.resolve()
    validation_path = args.validation.resolve()
    output_dir = args.output.resolve()
    tokenizer, transformers_version = load_fast_tokenizer(
        args.tokenizer, args.local_files_only
    )
    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    usable_content_tokens = args.max_length - special_tokens
    if args.stride >= usable_content_tokens:
        raise ValueError("--stride must be smaller than usable content tokens")

    train = analyse_dataset(
        "train", train_path, tokenizer, args.max_length, args.stride
    )
    validation = analyse_dataset(
        "validation", validation_path, tokenizer, args.max_length, args.stride
    )
    combined_articles = train["article_details"] + validation["article_details"]
    manual_rows = deterministic_manual_sample(tokenizer, combined_articles, args.seed)

    output_paths = {
        "article_summary_train": output_dir / "article_summary_train.csv",
        "article_summary_validation": output_dir / "article_summary_validation.csv",
        "field_summary_train": output_dir / "field_summary_train.csv",
        "field_summary_validation": output_dir / "field_summary_validation.csv",
        "event_summary_train": output_dir / "event_summary_train.csv",
        "event_summary_validation": output_dir / "event_summary_validation.csv",
        "strict_filter_impact": output_dir / "strict_filter_impact.csv",
        "overlap_conflicts": output_dir / "overlap_conflicts.csv",
        "unrepresentable_annotations": output_dir / "unrepresentable_annotations.csv",
        "manual_bio_check": output_dir / "manual_bio_check.csv",
        "boundary_rejected_occurrences": (
            output_dir / "boundary_rejected_occurrences.csv"
        ),
    }
    write_csv(
        output_paths["article_summary_train"],
        train["article_summaries"],
        ARTICLE_SUMMARY_COLUMNS,
    )
    write_csv(
        output_paths["article_summary_validation"],
        validation["article_summaries"],
        ARTICLE_SUMMARY_COLUMNS,
    )
    write_csv(
        output_paths["field_summary_train"],
        train["field_summary"],
        FIELD_SUMMARY_COLUMNS,
    )
    write_csv(
        output_paths["field_summary_validation"],
        validation["field_summary"],
        FIELD_SUMMARY_COLUMNS,
    )
    write_csv(
        output_paths["event_summary_train"],
        train["event_summary"],
        EVENT_SUMMARY_COLUMNS,
    )
    write_csv(
        output_paths["event_summary_validation"],
        validation["event_summary"],
        EVENT_SUMMARY_COLUMNS,
    )
    write_csv(
        output_paths["strict_filter_impact"],
        [train["strict_impact"], validation["strict_impact"]],
        STRICT_IMPACT_COLUMNS,
    )
    write_csv(
        output_paths["overlap_conflicts"],
        train["overlap_rows"] + validation["overlap_rows"],
        OVERLAP_COLUMNS,
    )
    write_csv(
        output_paths["unrepresentable_annotations"],
        train["unrepresentable_rows"] + validation["unrepresentable_rows"],
        UNREPRESENTABLE_COLUMNS,
    )
    write_csv(
        output_paths["manual_bio_check"], manual_rows, MANUAL_COLUMNS
    )
    write_csv(
        output_paths["boundary_rejected_occurrences"],
        train["boundary_rejected_rows"] + validation["boundary_rejected_rows"],
        BOUNDARY_REJECTED_COLUMNS,
    )

    window_summary = {
        "tokenizer_name": args.tokenizer,
        "max_length": args.max_length,
        "special_tokens_per_window": special_tokens,
        "usable_content_tokens_per_window": usable_content_tokens,
        "stride": args.stride,
        "stride_semantics": "Hugging Face overflow overlap in content tokens",
        "train": train["window_summary"],
        "validation": validation["window_summary"],
    }
    window_summary_path = output_dir / "window_summary.json"
    window_summary_path.write_text(
        json.dumps(window_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_paths["window_summary"] = window_summary_path

    script_path = Path(__file__).resolve()
    audit_script_path = (
        PROJECT_ROOT / "scripts/bio_audit/audit_force_spans.py"
    ).resolve()
    summary = {
        "analysis": "FORCE BIO V1 single-label conversion dry run",
        "analysis_only": True,
        "training_dataset_created": False,
        "model_training_started": False,
        "input_paths": {
            "train": str(train_path),
            "validation": str(validation_path),
        },
        "input_sha256": {
            "train": file_sha256(train_path),
            "validation": file_sha256(validation_path),
        },
        "script": {
            "path": str(script_path),
            "sha256": file_sha256(script_path),
        },
        "matching_implementation": {
            "imported_from": str(audit_script_path),
            "audit_script_sha256": file_sha256(audit_script_path),
            "function": "classify_match",
        },
        "tokenizer": {
            "requested_name": args.tokenizer,
            "resolved_name_or_path": tokenizer.name_or_path,
            "class": tokenizer.__class__.__name__,
            "is_fast": bool(tokenizer.is_fast),
            "transformers_version": transformers_version,
            "commit_hash": tokenizer.init_kwargs.get("_commit_hash"),
            "local_files_only": args.local_files_only,
        },
        "max_length": args.max_length,
        "number_of_tokenizer_special_tokens": special_tokens,
        "usable_content_tokens_per_window": usable_content_tokens,
        "stride": args.stride,
        "deterministic_seed": args.seed,
        "bio_label_mapping": BIO_LABEL_MAPPING,
        "matching_policy": MATCHING_POLICY,
        "boundary_policy": {
            "unicode_aware": True,
            "check": (
                "When the first or last comparison-needle character is "
                "alphanumeric, the adjacent comparison-text character must "
                "not be alphanumeric."
            ),
            "comparison_representation_specific": True,
            "raw_offsets_preserved": True,
            "diagnostic_counting": (
                "Unique mapped raw candidate spans encountered in precedence "
                "order, stopping after the first method with a surviving match."
            ),
        },
        "multiple_occurrence_policy": "tag_all_reliable_mapped_occurrences",
        "overlap_policy": (
            "detect across all matched fields with mapped raw offsets; flag "
            "article and never overwrite competing token labels"
        ),
        "partial_window_span_policy": (
            "report but do not label spans that are not fully captured by a window"
        ),
        "strict_bio_eligible_definition": (
            "fully_representable AND NOT has_overlap_conflict"
        ),
        "train_statistics": train["strict_impact"],
        "validation_statistics": validation["strict_impact"],
        "strict_filter_impact": [
            train["strict_impact"], validation["strict_impact"]
        ],
        "per_field_retained_lost_counts": {
            "train": train["field_summary"],
            "validation": validation["field_summary"],
        },
        "event_type_eligibility": {
            "train": train["event_summary"],
            "validation": validation["event_summary"],
        },
        "windowing_statistics": window_summary,
        "zero_length_offset_statistics": {
            "train": {
                "total_zero_length_offset_tokens": train["window_summary"][
                    "total_zero_length_offset_tokens"
                ],
                "articles_with_zero_length_offset_tokens": train["window_summary"][
                    "articles_with_zero_length_offset_tokens"
                ],
            },
            "validation": {
                "total_zero_length_offset_tokens": validation["window_summary"][
                    "total_zero_length_offset_tokens"
                ],
                "articles_with_zero_length_offset_tokens": validation[
                    "window_summary"
                ]["articles_with_zero_length_offset_tokens"],
            },
            "train_case_diagnostic": train[
                "zero_length_offset_debug_records"
            ],
        },
        "boundary_filter_statistics": {
            "train": {
                "candidate_occurrences_before_boundary_filtering": train[
                    "strict_impact"
                ]["candidate_occurrences_before_boundary_filtering"],
                "total_rejected_substring_occurrences": len(
                    train["boundary_rejected_rows"]
                ),
                "annotations_affected_by_boundary_filtering": train[
                    "strict_impact"
                ]["annotations_affected_by_boundary_filtering"],
                "annotations_where_some_occurrences_survived_boundary_filtering": train[
                    "strict_impact"
                ]["annotations_where_some_occurrences_survived_boundary_filtering"],
                "annotations_became_not_found_due_boundary_filtering": train[
                    "strict_impact"
                ]["annotations_became_not_found_due_boundary_filtering"],
            },
            "validation": {
                "candidate_occurrences_before_boundary_filtering": validation[
                    "strict_impact"
                ]["candidate_occurrences_before_boundary_filtering"],
                "total_rejected_substring_occurrences": len(
                    validation["boundary_rejected_rows"]
                ),
                "annotations_affected_by_boundary_filtering": validation[
                    "strict_impact"
                ]["annotations_affected_by_boundary_filtering"],
                "annotations_where_some_occurrences_survived_boundary_filtering": validation[
                    "strict_impact"
                ]["annotations_where_some_occurrences_survived_boundary_filtering"],
                "annotations_became_not_found_due_boundary_filtering": validation[
                    "strict_impact"
                ]["annotations_became_not_found_due_boundary_filtering"],
            },
            "total_rejected_substring_occurrences": (
                len(train["boundary_rejected_rows"])
                + len(validation["boundary_rejected_rows"])
            ),
        },
        "number_of_overlap_conflicts": {
            "train": len(train["overlap_rows"]),
            "validation": len(validation["overlap_rows"]),
            "total": len(train["overlap_rows"]) + len(validation["overlap_rows"]),
        },
        "number_of_unrepresentable_annotations": {
            "train": len(train["unrepresentable_rows"]),
            "validation": len(validation["unrepresentable_rows"]),
            "total": (
                len(train["unrepresentable_rows"])
                + len(validation["unrepresentable_rows"])
            ),
        },
        "manual_bio_check": {
            "rows": len(manual_rows),
            "requested_categories": {
                "clean_single_occurrence": 4,
                "multiple_occurrence": 4,
                "later_window": 4,
                "overlap_conflict": 4,
                "unrepresentable": 4,
            },
            "actual_category_counts": dict(Counter(
                row["sample_category"] for row in manual_rows
            )),
            "conflict_label_policy": (
                "diagnostic CONFLICT label plus all candidate labels; no overwrite"
            ),
        },
        "source_columns": {
            "train": train["source_columns"],
            "validation": validation["source_columns"],
        },
        "resolved_columns": {
            "train": train["resolved_columns"],
            "validation": validation["resolved_columns"],
        },
        "output_files": {
            name: output_metadata(path) for name, path in output_paths.items()
        },
    }
    conversion_summary_path = output_dir / "conversion_summary.json"
    conversion_summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    console_summary = {
        "status": "ok",
        "analysis_only": True,
        "tokenizer": args.tokenizer,
        "transformers_version": transformers_version,
        "max_length": args.max_length,
        "stride": args.stride,
        "train": train["strict_impact"],
        "validation": validation["strict_impact"],
        "windowing": {
            "train": train["window_summary"],
            "validation": validation["window_summary"],
        },
        "overlap_conflicts": summary["number_of_overlap_conflicts"],
        "unrepresentable_annotations": summary[
            "number_of_unrepresentable_annotations"
        ],
        "boundary_filtering": summary["boundary_filter_statistics"],
        "manual_bio_check_rows": len(manual_rows),
        "output": str(output_dir),
    }
    print(json.dumps(console_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
