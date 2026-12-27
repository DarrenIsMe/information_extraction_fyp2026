"""Create the conservative FORCE Cleaned V1 dataset.

The script reads the official raw FORCE workbooks, applies only the Stage 3
approved deterministic transformations, and writes a separate cleaned dataset.
It never writes to the raw or existing processed FORCE directories.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from . import audit_force_dataset as audit
except ImportError:
    import audit_force_dataset as audit


SCRIPT_VERSION = "1.1.0"
DEFAULT_OUTPUT_DIR = audit.PROJECT_ROOT / "data" / "cleaned" / "force_v1"

MANUAL_EXCLUSIONS = {
    os.environ["FORCE_CASE_013"]: (
        "Entire source record consists only of removable subscription boilerplate; "
        "cleaned article contains no substantive text."
    ),
    os.environ["FORCE_CASE_007"]: (
        "Source record contains only website-domain text and no substantive article "
        "content."
    ),
}

SUBSCRIPTION_PHRASE = "To sign up for a free subscription to Food Safety News, click here"
SUBSCRIPTION_FOOTER_RE = re.compile(
    r"\(\s*"
    + re.escape(SUBSCRIPTION_PHRASE)
    + r"\.?\s*\)|"
    + re.escape(SUBSCRIPTION_PHRASE)
    + r"\.?(?!\w)"
)
HORIZONTAL_WHITESPACE_RE = re.compile(r"[^\S\n]+")

TRAIN_OUTPUT_COLUMNS = [
    "docid",
    "text_original",
    "text_clean",
    *audit.LABEL_COLUMNS,
]
VALIDATION_OUTPUT_COLUMNS = TRAIN_OUTPUT_COLUMNS
TEST_OUTPUT_COLUMNS = ["docid", "text_original", "text_clean"]

CHANGE_LOG_COLUMNS = [
    "change_id",
    "docid",
    "split",
    "source_row_number",
    "field",
    "change_type",
    "old_value",
    "new_value",
    "reason",
    "method",
    "automatic_or_manual",
    "related_docids",
]

MANUAL_REVIEW_COLUMNS = [
    "review_id",
    "priority",
    "split",
    "docid",
    "related_split",
    "related_docid",
    "field",
    "reason",
    "current_value",
    "cleaned_value",
    "annotations_json",
    "evidence",
    "recommended_action",
    "source",
    "resolution_status",
    "resolution_action",
    "resolution_reason",
]

COMPACT_CHANGE_LOG_COLUMNS = [
    "change_id",
    "docid",
    "split",
    "source_row_number",
    "field",
    "change_type",
    "reason",
    "method",
    "automatic_or_manual",
    "old_value",
    "new_value",
    "related_docids",
]

CHANGE_TYPE_ORDER = {
    "TEXT_STRIP": 0,
    "TEXT_HTML_ENTITY_DECODE": 1,
    "TEXT_LINE_ENDING_NORMALIZATION": 2,
    "TEXT_HORIZONTAL_WHITESPACE_NORMALIZATION": 3,
    "SUBSCRIPTION_FOOTER_REMOVAL": 4,
    "ANNOTATION_STRIP": 5,
    "ANNOTATION_HTML_ENTITY_DECODE": 6,
    "TRAIN_TEST_LEAKAGE_EXCLUSION": 7,
    "WITHIN_TRAIN_DUPLICATE_EXCLUSION": 8,
    "UNUSABLE_SCRAPING_ARTIFACT_EXCLUSION": 9,
}

REQUIRED_NEAR_DUPLICATE_REFERENCES = {
    frozenset({("train", os.environ["FORCE_CASE_009"]), ("train", os.environ["FORCE_CASE_015"])}),
    frozenset({("train", os.environ["FORCE_CASE_015"]), ("validation", os.environ["FORCE_CASE_016"])}),
    frozenset({("train", os.environ["FORCE_CASE_017"]), ("train", os.environ["FORCE_CASE_018"])}),
    frozenset({("train", os.environ["FORCE_CASE_019"]), ("train", os.environ["FORCE_CASE_020"])}),
}

VALID_ARTICLE_UPDATE_REFERENCE = frozenset(
    {("train", os.environ["FORCE_CASE_017"]), ("train", os.environ["FORCE_CASE_018"])}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for Cleaned FORCE V1.",
    )
    parser.add_argument(
        "--cleaning-timestamp",
        help=(
            "ISO-8601 timestamp. Supply this for byte-identical reruns; "
            "otherwise the current UTC time is recorded."
        ),
    )
    return parser.parse_args()


def add_change(
    changes: list[dict[str, Any]],
    *,
    docid: str,
    split: str,
    source_row_number: int,
    field: str,
    change_type: str,
    old_value: str,
    new_value: str,
    reason: str,
    method: str,
    related_docids: str = "",
    automatic_or_manual: str = "automatic",
) -> None:
    changes.append(
        {
            "change_id": "",
            "docid": docid,
            "split": split,
            "source_row_number": source_row_number,
            "field": field,
            "change_type": change_type,
            "old_value": old_value,
            "new_value": new_value,
            "reason": reason,
            "method": method,
            "automatic_or_manual": automatic_or_manual,
            "related_docids": related_docids,
        }
    )


def normalize_horizontal_whitespace(text: str) -> str:
    return "\n".join(HORIZONTAL_WHITESPACE_RE.sub(" ", line) for line in text.split("\n"))


def clean_article_text(
    value: Any,
    *,
    docid: str,
    split: str,
    source_row_number: int,
    changes: list[dict[str, Any]],
) -> str:
    current = audit.raw_text(value)

    updated = current.strip()
    if updated != current:
        add_change(
            changes,
            docid=docid,
            split=split,
            source_row_number=source_row_number,
            field="text",
            change_type="TEXT_STRIP",
            old_value=current,
            new_value=updated,
            reason="Remove leading and trailing whitespace without changing article wording.",
            method="str.strip",
        )
        current = updated

    updated = html.unescape(current)
    if updated != current:
        add_change(
            changes,
            docid=docid,
            split=split,
            source_row_number=source_row_number,
            field="text",
            change_type="TEXT_HTML_ENTITY_DECODE",
            old_value=current,
            new_value=updated,
            reason="Decode standard HTML entities detected in the Stage 2 audit.",
            method="html.unescape",
        )
        current = updated

    updated = current.replace("\r\n", "\n").replace("\r", "\n")
    if updated != current:
        add_change(
            changes,
            docid=docid,
            split=split,
            source_row_number=source_row_number,
            field="text",
            change_type="TEXT_LINE_ENDING_NORMALIZATION",
            old_value=current,
            new_value=updated,
            reason="Use LF line endings consistently while preserving paragraph boundaries.",
            method="str.replace CRLF/CR with LF",
        )
        current = updated

    updated = normalize_horizontal_whitespace(current)
    if updated != current:
        add_change(
            changes,
            docid=docid,
            split=split,
            source_row_number=source_row_number,
            field="text",
            change_type="TEXT_HORIZONTAL_WHITESPACE_NORMALIZATION",
            old_value=current,
            new_value=updated,
            reason="Collapse repeated horizontal spaces or tabs inside lines.",
            method="regex [^\\S\\n]+ -> one space per line",
        )
        current = updated

    updated, removed_count = SUBSCRIPTION_FOOTER_RE.subn("", current)
    if removed_count:
        # Removing a standalone parenthetical sentence can leave adjacent spaces.
        updated = normalize_horizontal_whitespace(updated).strip()
        add_change(
            changes,
            docid=docid,
            split=split,
            source_row_number=source_row_number,
            field="text",
            change_type="SUBSCRIPTION_FOOTER_REMOVAL",
            old_value=current,
            new_value=updated,
            reason=(
                "Remove only the verified Food Safety News subscription sentence; "
                "preserve all other recurring article language."
            ),
            method="exact case-sensitive bounded phrase regex",
        )
        current = updated

    return current


def clean_training_annotation(
    value: Any,
    *,
    docid: str,
    source_row_number: int,
    field: str,
    changes: list[dict[str, Any]],
) -> str:
    current = audit.raw_text(value)
    updated = current.strip()
    if updated != current:
        add_change(
            changes,
            docid=docid,
            split="train",
            source_row_number=source_row_number,
            field=field,
            change_type="ANNOTATION_STRIP",
            old_value=current,
            new_value=updated,
            reason="Remove annotation leading/trailing whitespace only.",
            method="str.strip",
        )
        current = updated

    updated = html.unescape(current)
    if updated != current:
        add_change(
            changes,
            docid=docid,
            split="train",
            source_row_number=source_row_number,
            field=field,
            change_type="ANNOTATION_HTML_ENTITY_DECODE",
            old_value=current,
            new_value=updated,
            reason="Decode standard HTML entities without semantic rewriting.",
            method="html.unescape",
        )
        current = updated
    return current


def prepare_all_rows(
    splits: dict[str, pd.DataFrame],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    changes: list[dict[str, Any]] = []
    prepared: dict[str, list[dict[str, Any]]] = {split: [] for split in splits}

    for split in ("train", "validation", "test"):
        frame = splits[split]
        for source_index, source_row in frame.iterrows():
            docid = audit.report_docid(source_row["docid"])
            source_row_number = int(source_index) + 2
            original_text = audit.raw_text(source_row["text"])
            clean_text = clean_article_text(
                original_text,
                docid=docid,
                split=split,
                source_row_number=source_row_number,
                changes=changes,
            )
            prepared_row: dict[str, Any] = {
                "docid": docid,
                "source_row_number": source_row_number,
                "text_original": original_text,
                "text_clean": clean_text,
            }
            if split == "train":
                for field in audit.LABEL_COLUMNS:
                    prepared_row[field] = clean_training_annotation(
                        source_row[field],
                        docid=docid,
                        source_row_number=source_row_number,
                        field=field,
                        changes=changes,
                    )
            elif split == "validation":
                # Official validation gold annotations remain byte-for-byte values.
                for field in audit.LABEL_COLUMNS:
                    prepared_row[field] = audit.raw_text(source_row[field])
            prepared[split].append(prepared_row)
    return prepared, changes


def record_annotation_signature(record: dict[str, Any]) -> tuple[str, ...]:
    return tuple(record[field] for field in audit.LABEL_COLUMNS)


def docid_sort_key(docid: str) -> tuple[int, int | str, str]:
    if docid.isdigit():
        return (0, int(docid), docid)
    return (1, docid.casefold(), docid)


def find_train_test_leakage(
    train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    test_exact: dict[str, list[str]] = defaultdict(list)
    test_normalized: dict[str, list[str]] = defaultdict(list)
    for row in test_rows:
        test_exact[row["text_original"]].append(row["docid"])
        normalized = audit.comparison_normalize(row["text_original"])
        if normalized:
            test_normalized[normalized].append(row["docid"])

    exclusions: dict[str, dict[str, Any]] = {}
    for row in train_rows:
        exact_matches = sorted(
            test_exact.get(row["text_original"], []), key=docid_sort_key
        )
        normalized = audit.comparison_normalize(row["text_original"])
        normalized_matches = sorted(
            test_normalized.get(normalized, []) if normalized else [],
            key=docid_sort_key,
        )
        if exact_matches:
            exclusions[row["docid"]] = {
                "basis": "exact",
                "test_docids": exact_matches,
            }
        elif normalized_matches:
            exclusions[row["docid"]] = {
                "basis": "normalized-identical",
                "test_docids": normalized_matches,
            }
    return exclusions


def normalized_train_groups(
    rows: list[dict[str, Any]], text_field: str = "text_original"
) -> list[tuple[str, list[dict[str, Any]]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        normalized = audit.comparison_normalize(row[text_field])
        if normalized:
            groups[normalized].append(row)
    duplicates = [
        (normalized, sorted(members, key=lambda row: docid_sort_key(row["docid"])))
        for normalized, members in groups.items()
        if len(members) > 1
    ]
    duplicates.sort(key=lambda item: audit.sha256_text(item[0]))
    return duplicates


def apply_exclusion_policies(
    prepared: dict[str, list[dict[str, Any]]],
    changes: list[dict[str, Any]],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[str, str],
    dict[str, str],
    list[dict[str, Any]],
]:
    leakage = find_train_test_leakage(prepared["train"], prepared["test"])
    after_leakage = []
    for row in prepared["train"]:
        if row["docid"] not in leakage:
            after_leakage.append(row)
            continue
        match = leakage[row["docid"]]
        related = ";".join(f"test:{docid}" for docid in match["test_docids"])
        add_change(
            changes,
            docid=row["docid"],
            split="train",
            source_row_number=row["source_row_number"],
            field="__row__",
            change_type="TRAIN_TEST_LEAKAGE_EXCLUSION",
            old_value="included in official source training split",
            new_value="",
            reason=(
                f"Exclude training row because its article is {match['basis']} "
                f"with official test article(s): {related}. Test remains unchanged."
            ),
            method="programmatic exact/Stage-2 comparison-normalized text match",
            related_docids=related,
        )

    duplicate_exclusions: dict[str, str] = {}
    conflicting_groups: list[dict[str, Any]] = []
    for normalized, members in normalized_train_groups(after_leakage):
        signatures = {record_annotation_signature(member) for member in members}
        if len(signatures) != 1:
            conflicting_groups.append(
                {
                    "normalized_text_sha256": audit.sha256_text(normalized),
                    "members": members,
                }
            )
            continue
        canonical = members[0]
        for redundant in members[1:]:
            duplicate_exclusions[redundant["docid"]] = canonical["docid"]
            add_change(
                changes,
                docid=redundant["docid"],
                split="train",
                source_row_number=redundant["source_row_number"],
                field="__row__",
                change_type="WITHIN_TRAIN_DUPLICATE_EXCLUSION",
                old_value="included in official source training split",
                new_value="",
                reason=(
                    "Exclude redundant normalized-identical training article with "
                    f"identical safely formatted annotations; retain canonical train:{canonical['docid']}."
                ),
                method="lowest numeric/lexical docid representative",
                related_docids=f"train:{canonical['docid']}",
            )

    after_duplicates = [
        row for row in after_leakage if row["docid"] not in duplicate_exclusions
    ]
    manual_exclusions: dict[str, str] = {}
    for row in after_duplicates:
        reason = MANUAL_EXCLUSIONS.get(row["docid"])
        if reason is None:
            continue
        manual_exclusions[row["docid"]] = reason
        add_change(
            changes,
            docid=row["docid"],
            split="train",
            source_row_number=row["source_row_number"],
            field="__row__",
            change_type="UNUSABLE_SCRAPING_ARTIFACT_EXCLUSION",
            old_value="included after automatic Cleaned V1 exclusion policies",
            new_value="",
            reason=reason,
            method="approved Stage 3.6 human review decision",
            automatic_or_manual="manual",
        )

    cleaned_train = [
        row for row in after_duplicates if row["docid"] not in manual_exclusions
    ]
    cleaned = {
        "train": cleaned_train,
        "validation": list(prepared["validation"]),
        "test": list(prepared["test"]),
    }
    return cleaned, leakage, duplicate_exclusions, manual_exclusions, conflicting_groups


def annotations_json(row: dict[str, Any]) -> str:
    return json.dumps(
        {field: row[field] for field in audit.LABEL_COLUMNS},
        ensure_ascii=False,
        sort_keys=True,
    )


def add_manual_review(
    rows: list[dict[str, Any]],
    *,
    priority: str,
    split: str,
    docid: str,
    field: str,
    reason: str,
    current_value: str,
    cleaned_value: str,
    annotations: str,
    evidence: str,
    recommended_action: str,
    source: str,
    related_split: str = "",
    related_docid: str = "",
    resolution_status: str = "",
    resolution_action: str = "",
    resolution_reason: str = "",
) -> None:
    rows.append(
        {
            "review_id": "",
            "priority": priority,
            "split": split,
            "docid": docid,
            "related_split": related_split,
            "related_docid": related_docid,
            "field": field,
            "reason": reason,
            "current_value": current_value,
            "cleaned_value": cleaned_value,
            "annotations_json": annotations,
            "evidence": evidence,
            "recommended_action": recommended_action,
            "source": source,
            "resolution_status": resolution_status,
            "resolution_action": resolution_action,
            "resolution_reason": resolution_reason,
        }
    )


def build_manual_review(
    prepared: dict[str, list[dict[str, Any]]],
    cleaned: dict[str, list[dict[str, Any]]],
    conflicting_groups: list[dict[str, Any]],
    near_duplicate_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    reviews: list[dict[str, Any]] = []
    prepared_lookup = {
        (split, row["docid"]): row
        for split, rows in prepared.items()
        for row in rows
    }

    for docid in (os.environ["FORCE_CASE_021"], os.environ["FORCE_CASE_022"], os.environ["FORCE_CASE_023"]):
        row = prepared_lookup[("train", docid)]
        add_manual_review(
            reviews,
            priority="medium",
            split="train",
            docid=docid,
            field="cause",
            reason="NONCANONICAL_MISSING_OR_SEMANTIC_UNKNOWN",
            current_value=row["cause"],
            cleaned_value=row["cause"],
            annotations=annotations_json(row),
            evidence="The raw cause value is 'Unknown'; it was deliberately not mapped to N/A.",
            recommended_action="Decide the missing-value policy manually; do not infer semantic equivalence.",
            source="Stage 2 annotation audit",
            resolution_status="KEEP_AS_SEMANTIC_UNKNOWN",
            resolution_action="Preserve the exact cause value 'Unknown'; no annotation change.",
            resolution_reason=(
                "Stage 3.5 confirmed that the article explicitly states that the cause "
                "or source is unknown or could not be determined."
            ),
        )

    for docid in (os.environ["FORCE_CASE_007"], os.environ["FORCE_CASE_013"]):
        row = prepared_lookup[("train", docid)]
        add_manual_review(
            reviews,
            priority="high",
            split="train",
            docid=docid,
            field="text",
            reason="SHORT_OR_SCRAPING_ARTIFACT_CANDIDATE",
            current_value=row["text_original"],
            cleaned_value=row["text_clean"],
            annotations=annotations_json(row),
            evidence=f"Original article length: {len(row['text_original'])} characters.",
            recommended_action="Inspect manually; the record remains included unless excluded by an approved rule.",
            source="Stage 2 structural audit",
            resolution_status="RESOLVED_BY_EXCLUSION",
            resolution_action="Exclude this training record from final Cleaned FORCE V1.",
            resolution_reason=MANUAL_EXCLUSIONS[docid],
        )
        if row["text_clean"] == "":
            add_manual_review(
                reviews,
                priority="high",
                split="train",
                docid=docid,
                field="text",
                reason="EMPTY_AFTER_CLEANING",
                current_value=row["text_original"],
                cleaned_value="",
                annotations=annotations_json(row),
                evidence="The exact subscription sentence was the entire article text.",
                recommended_action="Make a manual inclusion/exclusion decision; no automatic removal was applied.",
                source="Stage 3 deterministic cleaning",
                resolution_status="RESOLVED_BY_EXCLUSION",
                resolution_action="Exclude this training record from final Cleaned FORCE V1.",
                resolution_reason=MANUAL_EXCLUSIONS[docid],
            )

    for group in conflicting_groups:
        members = group["members"]
        member_refs = ";".join(f"train:{member['docid']}" for member in members)
        for member in members:
            related = [other for other in members if other["docid"] != member["docid"]]
            add_manual_review(
                reviews,
                priority="high",
                split="train",
                docid=member["docid"],
                field="all_annotations",
                reason="WITHIN_TRAIN_NORMALIZED_DUPLICATE_CONFLICT",
                current_value=annotations_json(member),
                cleaned_value=annotations_json(member),
                annotations=annotations_json(member),
                evidence=f"Normalized duplicate group {group['normalized_text_sha256']}: {member_refs}",
                recommended_action="Adjudicate labels manually; all conflicting records were retained.",
                source="Stage 3 within-train duplicate policy",
                related_split="train",
                related_docid=";".join(other["docid"] for other in related),
                resolution_status="UNRESOLVED_POSSIBLE_ANNOTATION_INCONSISTENCY",
                resolution_action="Preserve all records and existing annotations.",
                resolution_reason=(
                    "No reliable reference establishes which existing gold annotation "
                    "should be replaced."
                ),
            )

    near = pd.DataFrame(
        near_duplicate_rows, columns=audit.CSV_SCHEMAS["near_duplicate_candidates.csv"]
    )
    labelled_mismatches = near[
        (near["annotations_available"] == "true")
        & (near["annotations_match"] == "false")
    ].copy()
    included_references: set[frozenset[tuple[str, str]]] = set()
    for _, pair in labelled_mismatches.iterrows():
        left_key = (pair["split_a"], pair["docid_a"])
        right_key = (pair["split_b"], pair["docid_b"])
        left = prepared_lookup[left_key]
        right = prepared_lookup[right_key]
        included_references.add(frozenset({left_key, right_key}))
        differing_fields = pair["differing_annotation_fields"]
        differing_values = {
            field: {"a": left[field], "b": right[field]}
            for field in differing_fields.split(";")
            if field
        }
        reference = frozenset({left_key, right_key})
        if reference == VALID_ARTICLE_UPDATE_REFERENCE:
            resolution_status = "RESOLVED_VALID_ARTICLE_UPDATE"
            resolution_reason = (
                "The differing number_of_people_affected values are supported by factual "
                "differences in the respective article versions."
            )
        else:
            resolution_status = "UNRESOLVED_POSSIBLE_ANNOTATION_INCONSISTENCY"
            resolution_reason = (
                "Review found a possible annotation inconsistency, but no reliable "
                "reference establishes which existing gold annotation should be replaced."
            )
        add_manual_review(
            reviews,
            priority="medium",
            split=left_key[0],
            docid=left_key[1],
            related_split=right_key[0],
            related_docid=right_key[1],
            field=differing_fields,
            reason="NEAR_DUPLICATE_DIFFERING_ANNOTATIONS",
            current_value=json.dumps(differing_values, ensure_ascii=False, sort_keys=True),
            cleaned_value=json.dumps(differing_values, ensure_ascii=False, sort_keys=True),
            annotations=json.dumps(
                {"a": json.loads(annotations_json(left)), "b": json.loads(annotations_json(right))},
                ensure_ascii=False,
                sort_keys=True,
            ),
            evidence=(
                f"Stage 2 word-5-shingle Jaccard={pair['word_5_shingle_jaccard']}; "
                "lexical similarity does not establish label error."
            ),
            recommended_action="Review manually without changing either gold annotation automatically.",
            source="Stage 2 near-duplicate logic recomputed from official raw splits",
            resolution_status=resolution_status,
            resolution_action="Preserve both records and their existing annotations.",
            resolution_reason=resolution_reason,
        )

    missing_required = REQUIRED_NEAR_DUPLICATE_REFERENCES - included_references
    if missing_required:
        raise RuntimeError(
            "Required Stage 2 near-duplicate references were not retained: "
            + repr(sorted([sorted(group) for group in missing_required]))
        )

    reviews.sort(
        key=lambda row: (
            {"high": 0, "medium": 1, "low": 2}.get(row["priority"], 9),
            audit.SPLIT_ORDER.get(row["split"], 9),
            docid_sort_key(row["docid"]),
            row["reason"],
            row["related_split"],
            docid_sort_key(row["related_docid"]) if row["related_docid"] else (9, "", ""),
        )
    )
    for number, row in enumerate(reviews, start=1):
        row["review_id"] = f"R{number:05d}"
    return reviews


def quality_counts(rows: list[dict[str, Any]], text_field: str) -> dict[str, int]:
    texts = [audit.raw_text(row[text_field]) for row in rows]
    return {
        "documents": len(texts),
        "leading_or_trailing_whitespace_documents": sum(
            text != text.strip() for text in texts
        ),
        "html_entity_documents": sum(bool(audit.HTML_ENTITY_RE.search(text)) for text in texts),
        "repeated_space_documents": sum(bool(audit.REPEATED_SPACE_RE.search(text)) for text in texts),
        "tab_documents": sum("\t" in text for text in texts),
        "carriage_return_documents": sum("\r" in text for text in texts),
        "subscription_footer_documents": sum(
            bool(SUBSCRIPTION_FOOTER_RE.search(text)) for text in texts
        ),
        "empty_text_documents": sum(text == "" for text in texts),
    }


def annotation_html_entity_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_field = {
        field: sum(bool(audit.HTML_ENTITY_RE.search(row[field])) for row in rows)
        for field in audit.LABEL_COLUMNS
    }
    return {"documents": sum(any(audit.HTML_ENTITY_RE.search(row[field]) for field in audit.LABEL_COLUMNS) for row in rows), "by_field": by_field}


def train_test_overlap_counts(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    text_field: str = "text_original",
) -> dict[str, int]:
    exact_pairs = 0
    normalized_pairs = 0
    normalized_test: Counter[str] = Counter()
    exact_test: Counter[str] = Counter()
    for row in test_rows:
        exact_test[row[text_field]] += 1
        normalized = audit.comparison_normalize(row[text_field])
        if normalized:
            normalized_test[normalized] += 1
    for row in train_rows:
        exact_pairs += exact_test[row[text_field]]
        normalized = audit.comparison_normalize(row[text_field])
        if normalized:
            normalized_pairs += normalized_test[normalized]
    return {
        "exact_text_pairs": exact_pairs,
        "normalized_identical_pairs_including_exact": normalized_pairs,
    }


def duplicate_group_counts(
    rows: list[dict[str, Any]], text_field: str = "text_original"
) -> dict[str, int]:
    groups = normalized_train_groups(rows, text_field=text_field)
    return {
        "groups": len(groups),
        "documents": sum(len(members) for _, members in groups),
        "redundant_rows_beyond_one_per_group": sum(len(members) - 1 for _, members in groups),
    }


def sort_and_number_changes(changes: list[dict[str, Any]]) -> None:
    changes.sort(
        key=lambda row: (
            1 if row["automatic_or_manual"] == "manual" else 0,
            audit.SPLIT_ORDER[row["split"]],
            row["source_row_number"],
            CHANGE_TYPE_ORDER[row["change_type"]],
            row["field"],
        )
    )
    for number, row in enumerate(changes, start=1):
        row["change_id"] = f"C{number:06d}"


def change_counts(changes: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for change_type in CHANGE_TYPE_ORDER:
        matching = [row for row in changes if row["change_type"] == change_type]
        result[change_type] = {
            "change_log_rows": len(matching),
            "affected_documents": len(
                {(row["split"], row["docid"]) for row in matching}
            ),
            "by_split": {
                split: len({row["docid"] for row in matching if row["split"] == split})
                for split in ("train", "validation", "test")
            },
        }
    return result


def compact_change_log_rows(
    changes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for change in changes:
        is_article_text_transformation = change["field"] == "text"
        rows.append(
            {
                "change_id": change["change_id"],
                "docid": change["docid"],
                "split": change["split"],
                "source_row_number": change["source_row_number"],
                "field": change["field"],
                "change_type": change["change_type"],
                "reason": change["reason"],
                "method": change["method"],
                "automatic_or_manual": change["automatic_or_manual"],
                "old_value": "" if is_article_text_transformation else change["old_value"],
                "new_value": "" if is_article_text_transformation else change["new_value"],
                "related_docids": change["related_docids"],
            }
        )
    return rows


def validate_compact_change_log(
    changes: list[dict[str, Any]], compact_rows: list[dict[str, Any]]
) -> None:
    if len(changes) != len(compact_rows):
        raise RuntimeError("Compact change log row count differs from full change log")
    for full, compact in zip(changes, compact_rows):
        for field in (
            "change_id",
            "docid",
            "split",
            "source_row_number",
            "field",
            "change_type",
            "reason",
            "method",
            "automatic_or_manual",
            "related_docids",
        ):
            if full[field] != compact[field]:
                raise RuntimeError(
                    f"Compact change log changed {field} for {full['change_id']}"
                )
        if full["field"] == "text":
            if compact["old_value"] or compact["new_value"]:
                raise RuntimeError("Compact log retained a full article body")
        elif (
            full["old_value"] != compact["old_value"]
            or full["new_value"] != compact["new_value"]
        ):
            raise RuntimeError(
                f"Compact log changed old/new values for {full['change_id']}"
            )


def without_internal_fields(
    rows: list[dict[str, Any]], columns: list[str]
) -> list[dict[str, Any]]:
    return [{column: row[column] for column in columns} for row in rows]


def validate_cleaned_data(
    splits: dict[str, pd.DataFrame],
    prepared: dict[str, list[dict[str, Any]]],
    cleaned: dict[str, list[dict[str, Any]]],
    leakage: dict[str, dict[str, Any]],
    duplicate_exclusions: dict[str, str],
    manual_exclusions: dict[str, str],
    reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(cleaned["validation"]) != audit.EXPECTED_ROWS["validation"]:
        raise RuntimeError("Cleaned validation does not retain every official row")
    if len(cleaned["test"]) != audit.EXPECTED_ROWS["test"]:
        raise RuntimeError("Cleaned test does not retain every official row")

    for split in ("validation", "test"):
        source_ids = [audit.report_docid(value) for value in splits[split]["docid"]]
        cleaned_ids = [row["docid"] for row in cleaned[split]]
        if source_ids != cleaned_ids:
            raise RuntimeError(f"{split} docid membership/order changed")

    for source_row, output_row in zip(
        splits["validation"].to_dict("records"), cleaned["validation"]
    ):
        for field in audit.LABEL_COLUMNS:
            if audit.raw_text(source_row[field]) != output_row[field]:
                raise RuntimeError(
                    f"Validation gold annotation changed: docid={output_row['docid']} field={field}"
                )

    source_train = {
        audit.report_docid(row["docid"]): row
        for row in splits["train"].to_dict("records")
    }
    for output_row in cleaned["train"]:
        source_row = source_train[output_row["docid"]]
        for field in audit.LABEL_COLUMNS:
            expected = html.unescape(audit.raw_text(source_row[field]).strip())
            if output_row[field] != expected:
                raise RuntimeError(
                    f"Training annotation changed beyond approved formatting: docid={output_row['docid']} field={field}"
                )

    expected_train_ids = [
        row["docid"]
        for row in prepared["train"]
        if row["docid"] not in leakage
        and row["docid"] not in duplicate_exclusions
        and row["docid"] not in manual_exclusions
    ]
    if [row["docid"] for row in cleaned["train"]] != expected_train_ids:
        raise RuntimeError("Cleaned training membership/order differs from exclusion policy")

    remaining_overlap = train_test_overlap_counts(
        cleaned["train"], cleaned["test"], text_field="text_clean"
    )
    if any(remaining_overlap.values()):
        raise RuntimeError(f"Train-test exact/normalized overlap remains: {remaining_overlap}")

    for _, members in normalized_train_groups(
        cleaned["train"], text_field="text_clean"
    ):
        if len({record_annotation_signature(member) for member in members}) == 1:
            raise RuntimeError("Redundant within-train normalized duplicate remains")

    for docid in (os.environ["FORCE_CASE_021"], os.environ["FORCE_CASE_022"], os.environ["FORCE_CASE_023"]):
        row = next(row for row in cleaned["train"] if row["docid"] == docid)
        if row["cause"] != "Unknown":
            raise RuntimeError(f"Unknown cause value changed for train:{docid}")

    if len(cleaned["train"]) != 3165:
        raise RuntimeError(
            f"Expected 3165 final training rows, found {len(cleaned['train'])}"
        )
    if set(manual_exclusions) != set(MANUAL_EXCLUSIONS):
        raise RuntimeError(
            f"Manual exclusions differ from approval: {sorted(manual_exclusions)}"
        )
    cleaned_train_ids = {row["docid"] for row in cleaned["train"]}
    if cleaned_train_ids & set(MANUAL_EXCLUSIONS):
        raise RuntimeError("An approved unusable scraping record remains in training")
    if any(row["text_clean"] == "" for row in cleaned["train"]):
        raise RuntimeError("Empty cleaned training text remains after manual exclusions")

    expected_review_statuses = {
        os.environ["FORCE_CASE_021"]: "KEEP_AS_SEMANTIC_UNKNOWN",
        os.environ["FORCE_CASE_022"]: "KEEP_AS_SEMANTIC_UNKNOWN",
        os.environ["FORCE_CASE_023"]: "KEEP_AS_SEMANTIC_UNKNOWN",
        os.environ["FORCE_CASE_013"]: "RESOLVED_BY_EXCLUSION",
        os.environ["FORCE_CASE_007"]: "RESOLVED_BY_EXCLUSION",
    }
    for docid, expected_status in expected_review_statuses.items():
        matching = [row for row in reviews if row["docid"] == docid]
        if not matching or any(
            row["resolution_status"] != expected_status for row in matching
        ):
            raise RuntimeError(
                f"Manual review resolution missing or incorrect for train:{docid}"
            )

    near_reviews = [
        row for row in reviews if row["reason"] == "NEAR_DUPLICATE_DIFFERING_ANNOTATIONS"
    ]
    if len(near_reviews) != 8:
        raise RuntimeError("Expected eight near-duplicate manual review rows")
    if sum(
        row["resolution_status"] == "RESOLVED_VALID_ARTICLE_UPDATE"
        for row in near_reviews
    ) != 1:
        raise RuntimeError("Expected one valid article-update resolution")
    if sum(
        row["resolution_status"]
        == "UNRESOLVED_POSSIBLE_ANNOTATION_INCONSISTENCY"
        for row in near_reviews
    ) != 7:
        raise RuntimeError("Expected seven unresolved annotation-inconsistency reviews")

    return {
        "official_source_row_counts_confirmed": audit.EXPECTED_ROWS,
        "validation_all_rows_retained": True,
        "test_all_rows_retained": True,
        "validation_annotations_unchanged": True,
        "training_annotations_only_safe_formatting": True,
        "unknown_cause_values_unchanged": True,
        "no_semantic_gold_annotations_corrected": True,
        "train_test_exact_and_normalized_overlap_removed": True,
        "no_redundant_identical_label_within_train_normalized_duplicates": True,
        "approved_unusable_scraping_records_excluded": True,
        "no_empty_cleaned_training_text": True,
    }


def atomic_write_csv(
    path: Path, rows: list[dict[str, Any]], columns: list[str]
) -> None:
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows, columns=columns).to_csv(
        temporary,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    os.replace(temporary, path)


def atomic_write_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )


def readme_text(summary: dict[str, Any]) -> str:
    source_lines = "\n".join(
        f"- `{item['relative_path']}` — SHA-256 `{item['sha256']}`"
        for item in summary["sources"]
    )
    counts = summary["row_counts"]
    changes = summary["changes_by_type"]
    freeze = summary["freeze"]
    split_hash_lines = "\n".join(
        f"- `{filename}` — SHA-256 `{digest}`"
        for filename, digest in freeze["dataset_file_sha256"].items()
    )
    return f"""# FORCE Cleaned V1

## Purpose

FORCE Cleaned V1 is a reproducible, conservative derivative of the official FORCE / SMM4H 2025 Task 5 dataset. The cleaning procedure addresses systematic text artifacts, duplication/leakage, and verified formatting inconsistencies while preserving the semantic content and expert-provided annotations.

The official raw workbooks were never overwritten.

## Sources

{source_lines}

## Dataset layers

- `data/raw/force_2025/` contains the immutable official XLSX source files.
- `data/processed/force_2025/` contains the earlier format-prepared CSV export. It is not treated as a cleaned corpus.
- `data/cleaned/force_v1/` contains this traceable cleaned derivative and its change/review records.
- Model-specific and model-ready formats are outside the scope of this version.

## Output schema

Each cleaned split retains `docid`, `text_original`, and `text_clean`. Training and validation also retain the seven FORCE annotation fields. Training annotations contain only approved formatting cleanup. Validation annotations are unchanged from the official source. Annotation provenance is recorded in `change_log.csv`, avoiding duplicate original/clean columns for every label.

## Deterministic text transformations

The same text procedure is evaluated for train, validation, and test:

1. Strip leading and trailing whitespace.
2. Decode HTML entities once with Python `html.unescape`.
3. Normalize CRLF and CR line endings to LF.
4. Collapse repeated horizontal whitespace within each line while preserving line breaks.
5. Remove only the exact, case-sensitive subscription sentence `To sign up for a free subscription to Food Safety News, click here`, allowing only its observed optional period and surrounding parentheses. The rule removes that bounded sentence without deleting surrounding corrections or editor notes.

Affected document counts across the official source rows:

- Outer whitespace: {changes['TEXT_STRIP']['affected_documents']}
- HTML entity decoding: {changes['TEXT_HTML_ENTITY_DECODE']['affected_documents']}
- Line-ending normalization: {changes['TEXT_LINE_ENDING_NORMALIZATION']['affected_documents']}
- Horizontal-whitespace normalization: {changes['TEXT_HORIZONTAL_WHITESPACE_NORMALIZATION']['affected_documents']}
- Exact subscription sentence removal: {changes['SUBSCRIPTION_FOOTER_REMOVAL']['affected_documents']}

## Annotation policy

Training annotations receive only leading/trailing whitespace stripping and one-pass HTML entity decoding. The official validation annotations are not changed. No label is paraphrased, semantically corrected, lowercased, or inferred.

The three training `cause` values recorded as `Unknown` were manually reviewed. Their articles explicitly communicate that the source or cause is unknown or undetermined, so `Unknown` remains distinct from `N/A` and is preserved without change. No semantic gold annotation was corrected.

## Duplicate and leakage policy

Training rows whose original article text is exact or comparison-normalized identical to an official test article are excluded. Comparison normalization is used only for matching: HTML entity decoding, Unicode NFKC, case folding, whitespace collapse, and outer trimming. It is never written into the cleaned text.

After leakage exclusion, normalized-identical training groups are deduplicated only when their safely formatted annotations are identical. The canonical representative is the lowest numeric docid, falling back to lexical order. Conflicting groups would be retained and sent to manual review. Near-duplicate similarity alone never causes exclusion.

- Train–test leakage exclusions: {counts['train_excluded_leakage']}
- Within-train duplicate exclusions: {counts['train_excluded_duplicate']}
- Unusable scraping-only manual exclusions: {counts['train_excluded_unusable_scraping']}

## Row counts

| Split | Official source | Cleaned V1 |
|---|---:|---:|
| Train | {counts['train_source']} | {counts['train_clean']} |
| Validation | {counts['validation_source']} | {counts['validation_clean']} |
| Test | {counts['test_source']} | {counts['test_clean']} |

Training membership is finalized as:

`3172 raw → 4 train–test leakage exclusions → 1 redundant within-training duplicate exclusion → 2 unusable scraping-only exclusions = 3165 final records`.

Validation and test membership are unchanged. The two manual exclusions are recorded in the local change log.

## Transformations deliberately not performed

This version does not lowercase article text, remove punctuation, stopwords, URLs, or email addresses, stem, lemmatize, shorten long articles, normalize Unicode, paraphrase text, semantically reannotate labels, remove near-duplicates, or alter official validation gold annotations. Repeated regulatory, recall, FDA, FSIS, and public-health wording is preserved.

## Manual review

`manual_review.csv` contains {summary['manual_review']['review_rows']} historical review rows covering {summary['manual_review']['unique_primary_records']} unique primary split/docid records. The original issue descriptions remain present, with added resolution fields.

- `RESOLVED_BY_EXCLUSION`: scraping-only records excluded from training.
- `KEEP_AS_SEMANTIC_UNKNOWN`: three meaningful `Unknown` causes preserved.
- Resolved article updates retain both versions when their counts differ.
- `UNRESOLVED_POSSIBLE_ANNOTATION_INCONSISTENCY`: seven reviewed near-duplicate conflicts remain documented with records and labels unchanged. Semantic reannotation without a reliable reference is outside Cleaned FORCE V1.

The cleaning script recomputes Stage 2 word-5-shingle near-duplicate candidates directly from the official raw splits, so reproduction does not depend on a pre-existing or Git-ignored audit report.

## Frozen baseline

FORCE Cleaned V1 is frozen. Future modifications require an explicitly versioned FORCE V2 or later dataset.

{split_hash_lines}

## Reproduction

From the repository root:

```powershell
python scripts/data_cleaning/clean_force_dataset.py
```

For byte-identical metadata and outputs, supply a fixed timestamp:

```powershell
python scripts/data_cleaning/clean_force_dataset.py --cleaning-timestamp "{summary['cleaning']['timestamp']}"
```
"""


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    timestamp = args.cleaning_timestamp or datetime.now(timezone.utc).replace(
        microsecond=0
    ).isoformat()

    before_hashes = audit.collect_hashes()
    audit.validate_stage1_hashes(before_hashes)
    splits, loading_diagnostics = audit.load_source_splits()

    prepared, changes = prepare_all_rows(splits)
    leakage_before = train_test_overlap_counts(prepared["train"], prepared["test"])
    duplicates_before = duplicate_group_counts(prepared["train"])
    (
        cleaned,
        leakage,
        duplicate_exclusions,
        manual_exclusions,
        conflicting_groups,
    ) = apply_exclusion_policies(prepared, changes)
    audit_records = audit.make_records(splits)
    near_duplicate_rows, _, _, _ = audit.near_duplicate_audit(audit_records)
    reviews = build_manual_review(
        prepared, cleaned, conflicting_groups, near_duplicate_rows
    )
    sort_and_number_changes(changes)
    compact_changes = compact_change_log_rows(changes)
    validate_compact_change_log(changes, compact_changes)

    validation = validate_cleaned_data(
        splits,
        prepared,
        cleaned,
        leakage,
        duplicate_exclusions,
        manual_exclusions,
        reviews,
    )

    raw_quality = {
        split: quality_counts(prepared[split], "text_original")
        for split in ("train", "validation", "test")
    }
    retained_source_quality = {
        split: quality_counts(cleaned[split], "text_original")
        for split in ("train", "validation", "test")
    }
    cleaned_quality = {
        split: quality_counts(cleaned[split], "text_clean")
        for split in ("train", "validation", "test")
    }

    source_entries = [
        {
            "split": split,
            "relative_path": audit.relative_path(path),
            "sha256": before_hashes["raw"][split],
            "file_size_bytes": path.stat().st_size,
            "row_count": len(splits[split]),
            "loading_diagnostics": loading_diagnostics[split],
        }
        for split, path in audit.SOURCE_PATHS.items()
    ]
    source_train_annotation_rows = [
        {field: audit.raw_text(row[field]) for field in audit.LABEL_COLUMNS}
        for row in splits["train"].to_dict("records")
    ]

    summary: dict[str, Any] = {
        "cleaning": {
            "name": "FORCE Cleaned V1",
            "stage": "3.6 finalization and freeze",
            "timestamp": timestamp,
            "script_version": SCRIPT_VERSION,
            "script_relative_path": audit.relative_path(Path(__file__).resolve()),
            "script_sha256": audit.sha256_file(Path(__file__).resolve()),
            "source_of_truth": "official FORCE raw XLSX workbooks",
        },
        "sources": source_entries,
        "row_counts": {
            "train_source": len(prepared["train"]),
            "train_clean": len(cleaned["train"]),
            "train_excluded_leakage": len(leakage),
            "train_excluded_duplicate": len(duplicate_exclusions),
            "train_excluded_unusable_scraping": len(manual_exclusions),
            "validation_source": len(prepared["validation"]),
            "validation_clean": len(cleaned["validation"]),
            "test_source": len(prepared["test"]),
            "test_clean": len(cleaned["test"]),
        },
        "quality_before_all_source_rows": raw_quality,
        "quality_before_on_retained_rows": retained_source_quality,
        "quality_after": cleaned_quality,
        "changes_by_type": change_counts(changes),
        "annotations": {
            "training_html_entities_before": annotation_html_entity_counts(
                source_train_annotation_rows
            ),
            "training_html_entities_after": annotation_html_entity_counts(
                cleaned["train"]
            ),
            "validation_gold_changed": False,
            "unknown_cause_values_changed": False,
            "semantic_unknown_values_reviewed_and_preserved": 3,
            "semantic_gold_annotations_corrected": 0,
        },
        "train_test_overlap": {
            "before": leakage_before,
            "after": train_test_overlap_counts(
                cleaned["train"], cleaned["test"], text_field="text_clean"
            ),
            "excluded_training_records": [
                {
                    "docid": docid,
                    "basis": details["basis"],
                    "test_docids": details["test_docids"],
                }
                for docid, details in sorted(
                    leakage.items(), key=lambda item: docid_sort_key(item[0])
                )
            ],
        },
        "within_train_normalized_duplicates": {
            "before": duplicates_before,
            "after": duplicate_group_counts(
                cleaned["train"], text_field="text_clean"
            ),
            "excluded_training_records": [
                {"docid": docid, "canonical_docid": canonical}
                for docid, canonical in sorted(
                    duplicate_exclusions.items(),
                    key=lambda item: docid_sort_key(item[0]),
                )
            ],
            "conflicting_groups_retained_for_review": len(conflicting_groups),
        },
        "manual_review": {
            "review_rows": len(reviews),
            "unique_primary_records": len(
                {(row["split"], row["docid"]) for row in reviews}
            ),
            "by_reason": dict(sorted(Counter(row["reason"] for row in reviews).items())),
            "by_resolution_status": dict(
                sorted(Counter(row["resolution_status"] for row in reviews).items())
            ),
            "unique_cases_by_resolution_status": {
                status: len(
                    {
                        (
                            row["split"],
                            row["docid"],
                            row["related_split"],
                            row["related_docid"],
                        )
                        for row in reviews
                        if row["resolution_status"] == status
                    }
                )
                for status in sorted({row["resolution_status"] for row in reviews})
            },
            "near_duplicate_candidates_recomputed_from_raw": True,
        },
        "manual_exclusions": {
            "count": len(manual_exclusions),
            "records": [
                {"docid": docid, "reason": reason}
                for docid, reason in sorted(
                    manual_exclusions.items(), key=lambda item: docid_sort_key(item[0])
                )
            ],
        },
        "unresolved_annotation_reviews": {
            "count": sum(
                row["resolution_status"]
                == "UNRESOLVED_POSSIBLE_ANNOTATION_INCONSISTENCY"
                for row in reviews
            ),
            "policy": (
                "Preserve records and existing gold annotations because no reliable "
                "reference establishes a replacement."
            ),
        },
        "validation": validation,
        "limitations": [
            "Exact subscription-sentence removal is formatting cleanup, not a judgment about other repeated language.",
            "Comparison normalization is used only for duplicate detection and is not written into article text.",
            "Near-duplicate review flags do not establish semantic annotation errors.",
            "Possible semantic annotation inconsistencies remain documented and unchanged.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(
        output_dir / "train_clean.csv",
        without_internal_fields(cleaned["train"], TRAIN_OUTPUT_COLUMNS),
        TRAIN_OUTPUT_COLUMNS,
    )
    atomic_write_csv(
        output_dir / "validation_clean.csv",
        without_internal_fields(cleaned["validation"], VALIDATION_OUTPUT_COLUMNS),
        VALIDATION_OUTPUT_COLUMNS,
    )
    atomic_write_csv(
        output_dir / "test_clean.csv",
        without_internal_fields(cleaned["test"], TEST_OUTPUT_COLUMNS),
        TEST_OUTPUT_COLUMNS,
    )
    atomic_write_csv(output_dir / "change_log.csv", changes, CHANGE_LOG_COLUMNS)
    atomic_write_csv(
        output_dir / "change_log_compact.csv",
        compact_changes,
        COMPACT_CHANGE_LOG_COLUMNS,
    )
    atomic_write_csv(
        output_dir / "manual_review.csv", reviews, MANUAL_REVIEW_COLUMNS
    )

    split_hashes = {
        filename: audit.sha256_file(output_dir / filename)
        for filename in ("train_clean.csv", "validation_clean.csv", "test_clean.csv")
    }
    summary["freeze"] = {
        "status": "FROZEN",
        "version": "FORCE Cleaned V1",
        "timestamp": timestamp,
        "dataset_file_sha256": split_hashes,
        "future_changes_require_new_version": "FORCE V2 or later",
    }
    atomic_write_json(output_dir / "cleaning_summary.json", summary)
    atomic_write_text(output_dir / "README.md", readme_text(summary))

    after_hashes = audit.collect_hashes()
    if before_hashes != after_hashes:
        raise RuntimeError("A protected raw or existing processed file changed")

    print(f"Cleaned FORCE V1 created: {output_dir}")
    print(
        f"rows: train {len(prepared['train'])} -> {len(cleaned['train'])}; "
        f"validation {len(cleaned['validation'])}; test {len(cleaned['test'])}"
    )
    print(
        f"excluded: leakage={len(leakage)}; "
        f"within_train_duplicate={len(duplicate_exclusions)}; "
        f"unusable_scraping={len(manual_exclusions)}"
    )
    print(f"change_log_rows={len(changes)}; manual_review_rows={len(reviews)}")
    print("Cleaned FORCE V1 status: FROZEN")
    for filename, digest in split_hashes.items():
        print(f"SHA256 {filename}: {digest}")
    print("Protected raw and existing processed hashes are unchanged.")


if __name__ == "__main__":
    main()
