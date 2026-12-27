"""Analyze revised FORCE text lineage and build a human-audit sample.

This is deterministic dataset-quality analysis only. It does not train models,
run inference, submit jobs, or modify any source or existing entity_only_v1 file.
"""

from __future__ import annotations

import difflib
import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from build_entity_only_dataset import (
    FIELDS,
    is_missing,
    normalize_docid,
    normalize_lineage_text,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_FORCE_PATH = PROJECT_ROOT / "data" / "processed" / "force_2025" / "train.csv"
REVISED_WORKBOOK_PATH = PROJECT_ROOT / "data" / "raw" / "Training_Dataset_ver3.xlsx"
ENTITY_ONLY_DIR = PROJECT_ROOT / "data" / "revised_force" / "entity_only_v1"
COMPARISON_PATH = ENTITY_ONLY_DIR / "force_vs_revised_entity_comparison.csv"
EXISTING_CANDIDATES_PATH = ENTITY_ONLY_DIR / "manual_audit_candidates.csv"

TEXT_ANALYSIS_PATH = ENTITY_ONLY_DIR / "text_lineage_analysis.csv"
TEXT_SUMMARY_PATH = ENTITY_ONLY_DIR / "text_lineage_summary.csv"
TEXT_REPORT_PATH = ENTITY_ONLY_DIR / "text_lineage_report.md"
AUDIT_SAMPLE_PATH = ENTITY_ONLY_DIR / "manual_audit_sample.csv"
AUDIT_READABLE_PATH = ENTITY_ONLY_DIR / "manual_audit_sample_readable.md"

EXPECTED_RECORDS = 3_172
EXPECTED_CONSERVATIVE_TEXT_DIFFERENCES = 296
EXPECTED_COMPLETENESS_GAINS = 959
TARGET_SAMPLE_SIZE = 150
SAMPLE_SEED = "revised_force_entity_quality_manual_audit_v1_20260830"

FIELD_ORDER = {field: index for index, field in enumerate(FIELDS)}
STRATUM_ORDER = {
    "FORCE_NA_REVISED_NONEMPTY": 0,
    "FORCE_VALUE_REVISED_EMPTY": 1,
    "FORCE_VALUE_NOT_IN_REVISED": 2,
    "REVISED_MULTI_MENTION": 3,
    "TEXT_CHANGED": 4,
    "UNSUPPORTED_REVISED_MENTION": 5,
}

# Exact primary-stratum and field quotas after resolving overlapping eligibility.
# These retain the requested emphasis while producing 150 unique rows.
SAMPLE_QUOTAS: dict[str, dict[str, int]] = {
    "FORCE_NA_REVISED_NONEMPTY": {
        "organization": 7,
        "product": 7,
        "cause": 10,
        "disease": 10,
        "number_of_people_affected": 11,
        "location": 10,
    },
    "FORCE_VALUE_REVISED_EMPTY": {
        "organization": 4,
        "product": 1,
        "cause": 4,
        "disease": 5,
        "number_of_people_affected": 3,
        "location": 5,
    },
    "FORCE_VALUE_NOT_IN_REVISED": {
        "organization": 2,
        "product": 3,
        "cause": 5,
        "disease": 4,
        "number_of_people_affected": 4,
        "location": 4,
    },
    "REVISED_MULTI_MENTION": {
        "organization": 3,
        "product": 4,
        "cause": 4,
        "disease": 4,
        "number_of_people_affected": 7,
        "location": 4,
    },
    "TEXT_CHANGED": {
        "organization": 4,
        "product": 5,
        "cause": 4,
        "disease": 4,
        "number_of_people_affected": 3,
        "location": 5,
    },
}

STRATUM_FLAG_COLUMNS = {
    "FORCE_NA_REVISED_NONEMPTY": "force_na_revised_nonempty",
    "FORCE_VALUE_REVISED_EMPTY": "force_value_revised_empty",
    "FORCE_VALUE_NOT_IN_REVISED": "force_value_not_in_revised",
    "REVISED_MULTI_MENTION": "revised_multi_mention",
    "UNSUPPORTED_REVISED_MENTION": "has_unsupported_revised_mention",
}

QUALITY_LABEL_VALUES = ["BETTER", "SAME", "WORSE", "AMBIGUOUS"]
REASON_CATEGORY_VALUES = [
    "VALID_MISSING_ENTITY_RECOVERED",
    "VALID_ADDITIONAL_ENTITY",
    "HISTORICAL_OR_BACKGROUND_ENTITY",
    "WRONG_INCIDENT",
    "WRONG_SEMANTIC_ROLE",
    "WRONG_GRANULARITY",
    "OVER_ANNOTATION",
    "UNDER_ANNOTATION",
    "MULTIPLE_VALID_CANDIDATES",
    "TEXT_VERSION_DIFFERENCE",
    "ANNOTATION_POLICY_DIFFERENCE",
    "OTHER",
]


def raw_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def recursive_html_unescape(value: str) -> str:
    result = value
    for _ in range(4):
        decoded = html.unescape(result)
        if decoded == result:
            break
        result = decoded
    return result


def strong_normalize_text(value: Any) -> str:
    """Strong representation normalization without spelling/semantic rewriting."""
    normalized = recursive_html_unescape(raw_text(value))
    normalized = unicodedata.normalize("NFKC", normalized).casefold()
    normalized = normalized.replace("&", " and ")
    normalized = re.sub(r"[’'`]", "", normalized)
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def html_unescaped_equal(left: str, right: str) -> bool:
    return recursive_html_unescape(left) == recursive_html_unescape(right)


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() == "true"


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def stable_hash(*parts: str) -> str:
    joined = "|".join([SAMPLE_SEED, *parts])
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def token_edit_counts(
    original_tokens: list[str], revised_tokens: list[str]
) -> tuple[int, int, list[tuple[str, int, int, int, int]]]:
    matcher = difflib.SequenceMatcher(
        None, original_tokens, revised_tokens, autojunk=False
    )
    additions = 0
    deletions = 0
    opcodes = matcher.get_opcodes()
    for tag, original_start, original_end, revised_start, revised_end in opcodes:
        if tag in {"insert", "replace"}:
            additions += revised_end - revised_start
        if tag in {"delete", "replace"}:
            deletions += original_end - original_start
    return additions, deletions, opcodes


def token_overlap_metrics(
    original_tokens: list[str], revised_tokens: list[str]
) -> tuple[int, int, float, float]:
    original_counter = Counter(original_tokens)
    revised_counter = Counter(revised_tokens)
    multiset_intersection = sum((original_counter & revised_counter).values())
    multiset_union = sum((original_counter | revised_counter).values())
    multiset_jaccard = (
        multiset_intersection / multiset_union if multiset_union else 1.0
    )
    original_set = set(original_tokens)
    revised_set = set(revised_tokens)
    set_intersection = len(original_set & revised_set)
    set_union = len(original_set | revised_set)
    set_jaccard = set_intersection / set_union if set_union else 1.0
    return multiset_intersection, set_intersection, multiset_jaccard, set_jaccard


def token_prefix_or_suffix(
    shorter: list[str], longer: list[str]
) -> tuple[bool, bool]:
    if len(shorter) > len(longer):
        return False, False
    prefix = shorter == longer[: len(shorter)]
    suffix = shorter == longer[len(longer) - len(shorter) :] if shorter else True
    return prefix, suffix


def raw_diff_excerpts(original: str, revised: str, context: int = 140) -> tuple[str, str]:
    if original == revised:
        return "", ""
    limit = min(len(original), len(revised))
    first_difference = 0
    while (
        first_difference < limit
        and original[first_difference] == revised[first_difference]
    ):
        first_difference += 1
    start = max(0, first_difference - context)
    original_end = min(len(original), first_difference + context)
    revised_end = min(len(revised), first_difference + context)
    original_excerpt = original[start:original_end]
    revised_excerpt = revised[start:revised_end]
    if start:
        original_excerpt = "..." + original_excerpt
        revised_excerpt = "..." + revised_excerpt
    if original_end < len(original):
        original_excerpt += "..."
    if revised_end < len(revised):
        revised_excerpt += "..."
    return original_excerpt, revised_excerpt


def token_diff_excerpts(
    original_tokens: list[str],
    revised_tokens: list[str],
    opcodes: list[tuple[str, int, int, int, int]],
    context_tokens: int = 14,
) -> tuple[str, str]:
    changed = next((opcode for opcode in opcodes if opcode[0] != "equal"), None)
    if changed is None:
        return "", ""
    _, original_start, original_end, revised_start, revised_end = changed
    original_left = max(0, original_start - context_tokens)
    original_right = min(len(original_tokens), original_end + context_tokens)
    revised_left = max(0, revised_start - context_tokens)
    revised_right = min(len(revised_tokens), revised_end + context_tokens)

    original_before = " ".join(original_tokens[original_left:original_start])
    original_change = " ".join(original_tokens[original_start:original_end]) or "<none>"
    original_after = " ".join(original_tokens[original_end:original_right])
    revised_before = " ".join(revised_tokens[revised_left:revised_start])
    revised_change = " ".join(revised_tokens[revised_start:revised_end]) or "<none>"
    revised_after = " ".join(revised_tokens[revised_end:revised_right])
    return (
        f"{original_before} <<< {original_change} >>> {original_after}".strip(),
        f"{revised_before} <<< {revised_change} >>> {revised_after}".strip(),
    )


def classify_text_difference(
    exact_equal: bool,
    conservative_equal: bool,
    strong_equal: bool,
    additions: int,
    deletions: int,
    original_token_count: int,
    revised_token_count: int,
    multiset_jaccard: float,
    original_prefix_or_suffix: bool,
    revised_prefix_or_suffix: bool,
) -> str:
    """Heuristic text-lineage class; this is not human adjudication."""
    if exact_equal:
        return "EXACT_MATCH"
    if conservative_equal or strong_equal:
        return "FORMAT_OR_ENCODING_ONLY"

    total_edits = additions + deletions
    maximum_length = max(original_token_count, revised_token_count, 1)
    edit_fraction = total_edits / maximum_length
    one_sided_prefix_or_suffix = (
        (additions == 0 or deletions == 0)
        and (original_prefix_or_suffix or revised_prefix_or_suffix)
    )
    if one_sided_prefix_or_suffix and max(additions, deletions) >= 10:
        return "TRUNCATION_OR_EXTENSION"
    if total_edits <= 4 or (
        total_edits <= 6
        and abs(revised_token_count - original_token_count) <= 1
    ) or (
        total_edits <= 10 and edit_fraction <= 0.005 and multiset_jaccard >= 0.995
    ):
        return "MINOR_TEXT_EDIT"
    if additions > 0 and deletions == 0:
        return "CONTENT_ADDED"
    if deletions > 0 and additions == 0:
        return "CONTENT_REMOVED"
    if total_edits >= 20 or edit_fraction >= 0.02 or multiset_jaccard < 0.98:
        return "POTENTIALLY_SUBSTANTIVE"
    return "UNCLEAR"


def analyze_text_pair(docid: str, original: str, revised: str) -> dict[str, Any]:
    original_conservative = normalize_lineage_text(original)
    revised_conservative = normalize_lineage_text(revised)
    original_strong = strong_normalize_text(original)
    revised_strong = strong_normalize_text(revised)
    original_tokens = original_strong.split()
    revised_tokens = revised_strong.split()

    additions, deletions, opcodes = token_edit_counts(original_tokens, revised_tokens)
    multiset_overlap, set_overlap, multiset_jaccard, set_jaccard = token_overlap_metrics(
        original_tokens, revised_tokens
    )
    original_prefix, original_suffix = token_prefix_or_suffix(
        original_tokens, revised_tokens
    )
    revised_prefix, revised_suffix = token_prefix_or_suffix(
        revised_tokens, original_tokens
    )
    original_counter = Counter(original_tokens)
    revised_counter = Counter(revised_tokens)
    original_subset = not (original_counter - revised_counter)
    revised_subset = not (revised_counter - original_counter)

    exact_equal = original == revised
    stripped_equal = original.strip() == revised.strip()
    conservative_equal = original_conservative == revised_conservative
    alphanumeric_compact_equal = (
        original_strong.replace(" ", "") == revised_strong.replace(" ", "")
    )
    # Strong equivalence is intentionally monotonic: it retains every
    # conservative match and adds representation-only matches, including
    # restored/missing word-boundary whitespace with identical character order.
    strong_equal = (
        conservative_equal
        or original_strong == revised_strong
        or alphanumeric_compact_equal
    )
    category = classify_text_difference(
        exact_equal=exact_equal,
        conservative_equal=conservative_equal,
        strong_equal=strong_equal,
        additions=additions,
        deletions=deletions,
        original_token_count=len(original_tokens),
        revised_token_count=len(revised_tokens),
        multiset_jaccard=multiset_jaccard,
        original_prefix_or_suffix=original_prefix or original_suffix,
        revised_prefix_or_suffix=revised_prefix or revised_suffix,
    )
    raw_original_excerpt, raw_revised_excerpt = raw_diff_excerpts(original, revised)
    token_original_excerpt, token_revised_excerpt = token_diff_excerpts(
        original_tokens, revised_tokens, opcodes
    )

    format_explanation = "LEXICAL_DIFFERENCE_REMAINS"
    if exact_equal:
        format_explanation = "EXACT_MATCH"
    elif conservative_equal:
        format_explanation = "CONSERVATIVE_PUNCTUATION_OR_ENCODING_NORMALIZATION"
    elif original_strong == revised_strong:
        format_explanation = "STRONG_HTML_AMPERSAND_OR_APOSTROPHE_NORMALIZATION"
    elif alphanumeric_compact_equal:
        format_explanation = "ALPHANUMERIC_SEQUENCE_EQUAL_AFTER_WHITESPACE_BOUNDARY_NORMALIZATION"

    return {
        "docid": docid,
        "exact_text_equal": exact_equal,
        "stripped_text_equal": stripped_equal,
        "conservative_normalized_equal": conservative_equal,
        "strong_normalized_equal": strong_equal,
        "alphanumeric_compact_equal": alphanumeric_compact_equal,
        "original_character_count": len(original),
        "revised_character_count": len(revised),
        "character_count_difference_revised_minus_original": len(revised) - len(original),
        "original_token_count": len(original_tokens),
        "revised_token_count": len(revised_tokens),
        "token_count_difference_revised_minus_original": len(revised_tokens) - len(original_tokens),
        "token_multiset_overlap_count": multiset_overlap,
        "token_set_overlap_count": set_overlap,
        "token_multiset_jaccard": round(multiset_jaccard, 8),
        "token_set_jaccard": round(set_jaccard, 8),
        "token_additions_count": additions,
        "token_deletions_count": deletions,
        "original_is_token_prefix_of_revised": original_prefix,
        "revised_is_token_prefix_of_original": revised_prefix,
        "original_is_token_suffix_of_revised": original_suffix,
        "revised_is_token_suffix_of_original": revised_suffix,
        "original_token_multiset_is_subset_of_revised": original_subset,
        "revised_token_multiset_is_subset_of_original": revised_subset,
        "one_text_is_apparent_prefix_or_subset_of_other": any([
            original_prefix,
            revised_prefix,
            original_suffix,
            revised_suffix,
            original_subset,
            revised_subset,
        ]),
        "html_unescape_alone_explains_difference": (
            not exact_equal and html_unescaped_equal(original, revised)
        ),
        "format_or_encoding_normalization_explains_difference": (
            not exact_equal and strong_equal
        ),
        "format_explanation": format_explanation,
        "text_difference_category": category,
        "classification_is_heuristic": True,
        "revised_has_any_new_or_replacement_tokens": additions > 0,
        "revised_has_net_additional_tokens": additions > deletions,
        "revised_has_pure_one_sided_addition": additions > 0 and deletions == 0,
        "revised_has_substantive_addition_heuristic": (
            additions > deletions
            and category in {
                "CONTENT_ADDED",
                "TRUNCATION_OR_EXTENSION",
                "POTENTIALLY_SUBSTANTIVE",
            }
        ),
        "original_has_content_absent_from_revised": deletions > 0,
        "raw_original_diff_excerpt": raw_original_excerpt,
        "raw_revised_diff_excerpt": raw_revised_excerpt,
        "normalized_original_diff_excerpt": token_original_excerpt,
        "normalized_revised_diff_excerpt": token_revised_excerpt,
        "original_text_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
        "revised_text_sha256": hashlib.sha256(revised.encode("utf-8")).hexdigest(),
    }


def comparison_subset_summary(
    comparison: pd.DataFrame,
    subset_name: str,
    docids: set[str],
) -> list[dict[str, Any]]:
    subset = comparison[comparison["docid"].isin(docids)].copy()
    rows: list[dict[str, Any]] = []
    for field in [*FIELDS, "ALL_FIELDS"]:
        field_rows = subset if field == "ALL_FIELDS" else subset[subset["field"] == field]
        force_populated = int((~field_rows["force_is_missing_bool"]).sum())
        revised_nonempty = int((~field_rows["revised_list_is_empty_bool"]).sum())
        force_na_revised_nonempty = int(field_rows["force_na_revised_nonempty_bool"].sum())
        force_populated_revised_empty = int(field_rows["force_value_revised_empty_bool"].sum())
        rows.append({
            "summary_type": "COMPLETENESS",
            "subset": subset_name,
            "field_or_category": field,
            "document_count": len(docids),
            "field_record_count": len(field_rows),
            "force_populated_count": force_populated,
            "revised_nonempty_count": revised_nonempty,
            "net_revised_populated_gain": revised_nonempty - force_populated,
            "force_na_revised_nonempty_count": force_na_revised_nonempty,
            "force_populated_revised_empty_count": force_populated_revised_empty,
            "force_value_found_in_revised_count": int(
                field_rows["force_value_in_revised_bool"].sum()
            ),
            "force_value_not_found_in_nonempty_revised_count": int(
                field_rows["force_value_not_in_revised_bool"].sum()
            ),
            "revised_multi_mention_count": int(
                field_rows["revised_multi_mention_bool"].sum()
            ),
        })
    return rows


def field_distribution_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Field | FORCE populated | Revised non-empty | Net gain | FORCE N/A -> revised non-empty | FORCE populated -> revised empty |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["field_or_category"] == "ALL_FIELDS":
            continue
        lines.append(
            f"| `{row['field_or_category']}` | {row['force_populated_count']:,} | "
            f"{row['revised_nonempty_count']:,} | {row['net_revised_populated_gain']:+,} | "
            f"{row['force_na_revised_nonempty_count']:,} | "
            f"{row['force_populated_revised_empty_count']:,} |"
        )
    return lines


def select_manual_audit_sample(
    candidates: pd.DataFrame,
    lineage_by_docid: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    candidates = candidates.copy()
    candidates["text_changed_flag"] = candidates["docid"].map(
        lambda docid: not lineage_by_docid[str(docid)]["conservative_normalized_equal"]
    )
    candidates["has_unsupported_revised_mention"] = (
        candidates["revised_unsupported_mention_count"].astype(int) > 0
    )
    for flag_column in STRATUM_FLAG_COLUMNS.values():
        if flag_column in candidates.columns:
            candidates[flag_column] = candidates[flag_column].map(bool_value)

    selected_keys: set[tuple[str, str]] = set()
    selected_rows: list[dict[str, Any]] = []

    # Select comparison-problem strata first, preferring unchanged-text rows so
    # changed-text candidates remain available for their explicit lineage quota.
    selection_order = [
        "FORCE_VALUE_REVISED_EMPTY",
        "FORCE_VALUE_NOT_IN_REVISED",
        "FORCE_NA_REVISED_NONEMPTY",
        "REVISED_MULTI_MENTION",
    ]
    for stratum in selection_order:
        flag_column = STRATUM_FLAG_COLUMNS[stratum]
        for field in FIELDS:
            quota = SAMPLE_QUOTAS[stratum][field]
            eligible = candidates[
                (candidates["field"] == field) & candidates[flag_column]
            ].copy()
            eligible["_already_selected"] = eligible.apply(
                lambda row: (str(row["docid"]), field) in selected_keys, axis=1
            )
            eligible = eligible[~eligible["_already_selected"]]
            eligible["_selection_hash"] = eligible["docid"].map(
                lambda docid: stable_hash(stratum, field, str(docid))
            )
            eligible = eligible.sort_values(
                ["text_changed_flag", "_selection_hash", "docid"],
                ascending=[True, True, True],
            )
            if len(eligible) < quota:
                raise ValueError(
                    f"Insufficient candidates for {stratum}/{field}: "
                    f"needed {quota}, found {len(eligible)}"
                )
            for row in eligible.head(quota).to_dict(orient="records"):
                key = (str(row["docid"]), field)
                selected_keys.add(key)
                row["sampling_stratum"] = stratum
                selected_rows.append(row)

    # Select the explicit text-changed quota from remaining candidates.
    stratum = "TEXT_CHANGED"
    for field in FIELDS:
        quota = SAMPLE_QUOTAS[stratum][field]
        eligible = candidates[
            (candidates["field"] == field) & candidates["text_changed_flag"]
        ].copy()
        eligible["_already_selected"] = eligible.apply(
            lambda row: (str(row["docid"]), field) in selected_keys, axis=1
        )
        eligible = eligible[~eligible["_already_selected"]]
        eligible["_selection_hash"] = eligible["docid"].map(
            lambda docid: stable_hash(stratum, field, str(docid))
        )
        eligible = eligible.sort_values(["_selection_hash", "docid"])
        if len(eligible) < quota:
            raise ValueError(
                f"Insufficient remaining text-changed candidates for {field}: "
                f"needed {quota}, found {len(eligible)}"
            )
        for row in eligible.head(quota).to_dict(orient="records"):
            key = (str(row["docid"]), field)
            selected_keys.add(key)
            row["sampling_stratum"] = stratum
            selected_rows.append(row)

    sample = pd.DataFrame(selected_rows)
    if len(sample) != TARGET_SAMPLE_SIZE or len(selected_keys) != TARGET_SAMPLE_SIZE:
        raise ValueError(
            f"Expected {TARGET_SAMPLE_SIZE} unique selected rows, found "
            f"rows={len(sample)}, unique={len(selected_keys)}"
        )

    expected_strata = {
        stratum_name: sum(field_quotas.values())
        for stratum_name, field_quotas in SAMPLE_QUOTAS.items()
    }
    actual_strata = sample["sampling_stratum"].value_counts().to_dict()
    if actual_strata != expected_strata:
        raise ValueError(f"Sampling-stratum totals differ: {actual_strata}")
    expected_fields = {
        field: sum(SAMPLE_QUOTAS[stratum][field] for stratum in SAMPLE_QUOTAS)
        for field in FIELDS
    }
    actual_fields = sample["field"].value_counts().to_dict()
    if actual_fields != expected_fields:
        raise ValueError(f"Sampling field totals differ: {actual_fields}")

    return sample


def relevant_article_excerpt(
    article: str,
    terms: list[str],
    full_limit: int = 6_000,
    context: int = 600,
    maximum_output: int = 7_500,
) -> str:
    clean = re.sub(r"\s+", " ", article).strip()
    if len(clean) <= full_limit:
        return clean

    intervals: list[tuple[int, int]] = [(0, min(len(clean), 850))]
    lower = clean.casefold()
    for term in terms:
        term_clean = re.sub(r"\s+", " ", str(term)).strip()
        if not term_clean or is_missing(term_clean):
            continue
        start_at = 0
        while True:
            position = lower.find(term_clean.casefold(), start_at)
            if position < 0:
                break
            intervals.append((
                max(0, position - context),
                min(len(clean), position + len(term_clean) + context),
            ))
            start_at = position + max(1, len(term_clean))

    intervals.sort()
    merged: list[list[int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 80:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    pieces: list[str] = []
    used = 0
    for start, end in merged:
        piece = clean[start:end]
        if start:
            piece = "..." + piece
        if end < len(clean):
            piece += "..."
        if used + len(piece) > maximum_output:
            remaining = maximum_output - used
            if remaining > 200:
                pieces.append(piece[: remaining - 3] + "...")
            break
        pieces.append(piece)
        used += len(piece)
    return "\n\n".join(pieces)


def blockquote(text: str) -> list[str]:
    return ["> " + line if line else ">" for line in text.splitlines()]


def build_readable_audit(sample: pd.DataFrame) -> str:
    lines = [
        "# Revised FORCE Entity-Quality Manual Audit Sample",
        "",
        f"Deterministic sample: {len(sample)} unique docid-field cases. This document is for human adjudication; no quality labels have been pre-filled.",
        "",
        "Allowed `QUALITY` values: " + ", ".join(f"`{value}`" for value in QUALITY_LABEL_VALUES) + ".",
        "",
        "Suggested `REASON` categories: " + ", ".join(f"`{value}`" for value in REASON_CATEGORY_VALUES) + ".",
        "",
    ]
    for index, row in enumerate(sample.to_dict(orient="records"), start=1):
        mentions = json.loads(row["revised_entity_mentions"])
        terms = [row["original_force_value"], *mentions]
        original_excerpt = relevant_article_excerpt(row["article_text_original"], terms)
        revised_excerpt = relevant_article_excerpt(row["article_text_revised"], terms)
        lines.extend([
            f"## Case {index:03d}: DOCID {row['docid']} — {row['field']}",
            "",
            f"- Sampling stratum: `{row['sampling_stratum']}`",
            f"- Original FORCE value: `{row['original_force_value']}`",
            f"- Revised entity mentions: `{row['revised_entity_mentions']}`",
            f"- Text-difference status: `{row['text_changed_flag']}` — `{row['text_difference_category']}` (heuristic)",
            "",
        ])
        if bool_value(row["text_changed_flag"]):
            lines.extend(["### Original FORCE article excerpt", ""])
            lines.extend(blockquote(original_excerpt))
            lines.extend(["", "### Revised-workbook article excerpt", ""])
            lines.extend(blockquote(revised_excerpt))
        else:
            lines.extend(["### Article excerpt", ""])
            lines.extend(blockquote(revised_excerpt))
        lines.extend([
            "",
            "QUALITY:",
            "",
            "REASON:",
            "",
            "NOTES:",
            "",
            "---",
            "",
        ])
    return "\n".join(lines)


def build_text_report(
    lineage: pd.DataFrame,
    summary_rows: list[dict[str, Any]],
    comparison: pd.DataFrame,
    sample: pd.DataFrame,
) -> str:
    conservative_changed = lineage[~lineage["conservative_normalized_equal"]]
    category_counts = conservative_changed["text_difference_category"].value_counts()
    likely_format_or_minor = int(category_counts.get("FORMAT_OR_ENCODING_ONLY", 0)) + int(
        category_counts.get("MINOR_TEXT_EDIT", 0)
    )
    substantive_add_remove = sum(
        int(category_counts.get(category, 0))
        for category in ["CONTENT_ADDED", "CONTENT_REMOVED", "POTENTIALLY_SUBSTANTIVE"]
    )
    truncation_count = int(category_counts.get("TRUNCATION_OR_EXTENSION", 0))

    changed_docids = set(conservative_changed["docid"])
    strong_equivalent_docids = set(lineage.loc[lineage["strong_normalized_equal"], "docid"])
    non_equivalent_docids = set(lineage.loc[~lineage["strong_normalized_equal"], "docid"])
    gain_rows = comparison[comparison["force_na_revised_nonempty_bool"]]
    changed_gain_rows = gain_rows[gain_rows["docid"].isin(changed_docids)]
    changed_gain_docids = set(changed_gain_rows["docid"])

    pure_addition_docids = set(
        conservative_changed.loc[
            conservative_changed["revised_has_pure_one_sided_addition"], "docid"
        ]
    )
    pure_addition_gain_rows = changed_gain_rows[
        changed_gain_rows["docid"].isin(pure_addition_docids)
    ]
    substantive_addition_docids = set(
        conservative_changed.loc[
            conservative_changed["revised_has_substantive_addition_heuristic"], "docid"
        ]
    )
    substantively_confounded_gain_rows = changed_gain_rows[
        changed_gain_rows["docid"].isin(substantive_addition_docids)
    ]

    completeness_rows = [
        row for row in summary_rows if row["summary_type"] == "COMPLETENESS"
    ]
    all_rows = [row for row in completeness_rows if row["subset"] == "ALL_RECORDS"]
    conservative_equivalent_rows = [
        row
        for row in completeness_rows
        if row["subset"] == "CONSERVATIVE_NORMALIZED_EQUIVALENT_TEXT"
    ]
    equivalent_rows = [
        row
        for row in completeness_rows
        if row["subset"] == "STRONG_NORMALIZED_EQUIVALENT_TEXT"
    ]
    non_equivalent_rows = [
        row
        for row in completeness_rows
        if row["subset"] == "NON_EQUIVALENT_TEXT"
    ]
    all_total = next(row for row in all_rows if row["field_or_category"] == "ALL_FIELDS")
    conservative_equivalent_total = next(
        row
        for row in conservative_equivalent_rows
        if row["field_or_category"] == "ALL_FIELDS"
    )
    equivalent_total = next(
        row for row in equivalent_rows if row["field_or_category"] == "ALL_FIELDS"
    )
    non_equivalent_total = next(
        row for row in non_equivalent_rows if row["field_or_category"] == "ALL_FIELDS"
    )
    retained_gain_percentage = (
        100.0
        * equivalent_total["force_na_revised_nonempty_count"]
        / all_total["force_na_revised_nonempty_count"]
    )
    conservative_retained_gain_percentage = (
        100.0
        * conservative_equivalent_total["force_na_revised_nonempty_count"]
        / all_total["force_na_revised_nonempty_count"]
    )

    sample_field_counts = sample["field"].value_counts()
    sample_stratum_counts = sample["sampling_stratum"].value_counts()
    sample_changed_count = int(sample["text_changed_flag"].sum())

    lines = [
        "# Revised FORCE Text-Lineage and Manual-Audit Sampling Report",
        "",
        "This is deterministic dataset-quality analysis. Text-difference classes are heuristics, not human adjudications, and no conclusion about whether the revised annotations are cleaner is made here.",
        "",
        "## Text-comparison definitions",
        "",
        "- Exact equality compares the source strings byte-for-text after file decoding, with no stripping.",
        "- Conservative normalization applies the existing entity-only lineage rule: HTML unescape, Unicode NFKC, case folding, punctuation-to-space conversion, and whitespace collapse.",
        "- Strong normalization additionally recursively unescapes HTML, equates `&` with `and`, removes apostrophes, and treats missing/restored word-boundary whitespace as equivalent only when the complete ordered alphanumeric character sequence is unchanged. It does not rewrite spelling or meaning.",
        "- Token additions/deletions are deterministic sequence-diff counts. Jaccard is reported for token multisets and token sets.",
        "- `FORMAT_OR_ENCODING_ONLY`, `MINOR_TEXT_EDIT`, `CONTENT_ADDED`, `CONTENT_REMOVED`, `TRUNCATION_OR_EXTENSION`, `POTENTIALLY_SUBSTANTIVE`, and `UNCLEAR` are heuristic routing labels only.",
        "",
        "## 1. Breakdown of the 296 conservative-normalized text differences",
        "",
        f"Strict raw text matches: **{int(lineage['exact_text_equal'].sum()):,}** of {len(lineage):,}. After trimming only leading/trailing whitespace: **{int(lineage['stripped_text_equal'].sum()):,}**.",
        "",
        f"Conservative-normalized matches/differences: **{int(lineage['conservative_normalized_equal'].sum()):,} / {len(conservative_changed):,}**.",
        "",
        f"Strong-normalized matches/differences: **{int(lineage['strong_normalized_equal'].sum()):,} / {int((~lineage['strong_normalized_equal']).sum()):,}**.",
        "",
        "| Heuristic category within the 296 | Documents |",
        "|---|---:|",
    ]
    for category in [
        "FORMAT_OR_ENCODING_ONLY",
        "MINOR_TEXT_EDIT",
        "CONTENT_ADDED",
        "CONTENT_REMOVED",
        "TRUNCATION_OR_EXTENSION",
        "POTENTIALLY_SUBSTANTIVE",
        "UNCLEAR",
    ]:
        lines.append(f"| `{category}` | {int(category_counts.get(category, 0)):,} |")
    lines.extend([
        "",
        f"Likely formatting/minor only: **{likely_format_or_minor:,}**. Content-added/removed or potentially substantive: **{substantive_add_remove:,}**. Apparent truncation/extension: **{truncation_count:,}**.",
        "",
        "Lexical differences are not automatically annotation errors. The CSV contains counts, overlap measures, subset/prefix flags, hashes, and raw/normalized diff excerpts for inspection.",
        "",
        "## 2. Interaction with completeness gains",
        "",
        f"The 296 changed-text documents contain **{len(changed_gain_rows):,}** FORCE-N/A -> revised-non-empty field-record gains across **{len(changed_gain_docids):,}** documents.",
        "",
        f"Pure one-sided revised-text additions occur in **{len(pure_addition_docids):,}** of the 296 documents and overlap **{len(pure_addition_gain_rows):,}** FORCE-N/A -> revised-non-empty field-record gains.",
        "",
        f"The substantive-addition heuristic flags **{len(substantive_addition_docids):,}** documents and **{len(substantively_confounded_gain_rows):,}** overlapping completeness gains. These are routing flags, not proof that text changes caused or invalidated an annotation.",
        "",
        "## 3. Completeness on effectively equivalent article text",
        "",
        f"If all 296 conservative-normalized differences are excluded, the remaining 2,876 documents retain **{conservative_equivalent_total['force_na_revised_nonempty_count']:,}** of 959 completeness gains (**{conservative_retained_gain_percentage:.1f}%**) and show **{conservative_equivalent_total['force_populated_revised_empty_count']:,}** reverse cases. FORCE has **{conservative_equivalent_total['force_populated_count']:,}** populated field-records versus **{conservative_equivalent_total['revised_nonempty_count']:,}** revised, a net gain of **{conservative_equivalent_total['net_revised_populated_gain']:+,}**.",
        "",
        f"Strong-normalized equivalent documents: **{len(strong_equivalent_docids):,}**; non-equivalent documents: **{len(non_equivalent_docids):,}**.",
        "",
    ])
    lines.extend(field_distribution_table(equivalent_rows))
    lines.extend([
        "",
        f"On strong-normalized equivalent text, FORCE has **{equivalent_total['force_populated_count']:,}** populated field-records and revised entities have **{equivalent_total['revised_nonempty_count']:,}**, a net gain of **{equivalent_total['net_revised_populated_gain']:+,}**.",
        "",
        f"The equivalent-text subset retains **{equivalent_total['force_na_revised_nonempty_count']:,}** of the original **{all_total['force_na_revised_nonempty_count']:,}** FORCE-N/A -> revised-non-empty gains (**{retained_gain_percentage:.1f}%**), with **{equivalent_total['force_populated_revised_empty_count']:,}** reverse cases.",
        "",
        f"The non-equivalent-text subset contributes a net populated-field gain of **{non_equivalent_total['net_revised_populated_gain']:+,}**. Therefore the overall completeness result does not depend solely on text-version differences if the equivalent-text subset remains positive across the reported fields.",
        "",
        "## 4. Manual-audit sample",
        "",
        f"Final sample: **{len(sample):,} unique docid-field cases** drawn only from the existing 541 candidates using fixed seed `{SAMPLE_SEED}` and fixed field/primary-stratum quotas.",
        "",
        "### Distribution by field",
        "",
        "| Field | Cases |",
        "|---|---:|",
    ])
    for field in FIELDS:
        lines.append(f"| `{field}` | {int(sample_field_counts.get(field, 0)):,} |")
    lines.extend([
        "",
        "### Distribution by primary sampling stratum",
        "",
        "| Sampling stratum | Cases |",
        "|---|---:|",
    ])
    for stratum in sorted(sample_stratum_counts.index, key=lambda value: STRATUM_ORDER[value]):
        lines.append(f"| `{stratum}` | {int(sample_stratum_counts[stratum]):,} |")
    lines.extend([
        "",
        f"Sampled cases with conservative-normalized text changes: **{sample_changed_count:,}**.",
        "",
        "The CSV leaves `quality_label`, `reason_category`, and `human_notes` empty. Overlapping eligibility flags remain present even though each row has one primary `sampling_stratum`.",
        "",
        "Unsupported revised mentions were not sampled because the existing candidate count is zero.",
        "",
        "## 5. Concerns and interpretation boundary",
        "",
        "- Text classes are deterministic heuristics and must not be read as adjudicated error labels.",
        "- The sample is a balanced qualitative audit sample, not a population-proportional estimator. It is a second-stage sample from the existing 541 candidate file.",
        "- Article-string support does not establish that a mention belongs to the correct incident, semantic role, time frame, or annotation policy.",
        "- Multi-mention annotations can be more complete while still being over-inclusive or ambiguous.",
        "- Text-version changes can confound individual gains; the equivalent-text subset is reported specifically to isolate the main completeness comparison.",
        "",
        "No claim that the revised dataset is cleaner should be made until the human columns are completed and adjudicated.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    original = pd.read_csv(ORIGINAL_FORCE_PATH, dtype=str, keep_default_na=False)
    revised = pd.read_excel(REVISED_WORKBOOK_PATH, dtype=str)
    comparison = pd.read_csv(COMPARISON_PATH, dtype=str, keep_default_na=False)
    candidates = pd.read_csv(EXISTING_CANDIDATES_PATH, dtype=str, keep_default_na=False)

    original["docid"] = original["docid"].map(normalize_docid)
    revised["docid"] = revised["docid"].map(normalize_docid)
    comparison["docid"] = comparison["docid"].map(normalize_docid)
    candidates["docid"] = candidates["docid"].map(normalize_docid)

    if len(original) != EXPECTED_RECORDS or len(revised) != EXPECTED_RECORDS:
        raise ValueError("Source row counts differ from the expected 3,172")
    if original["docid"].duplicated().any() or revised["docid"].duplicated().any():
        raise ValueError("Source docids are not unique")
    if set(original["docid"]) != set(revised["docid"]):
        raise ValueError("Original and revised docid sets differ")
    if len(comparison) != EXPECTED_RECORDS * len(FIELDS):
        raise ValueError("Existing comparison does not contain 3,172 x 6 rows")
    if len(candidates) != 541:
        raise ValueError(f"Expected 541 existing candidates, found {len(candidates)}")

    original_by_docid = original.set_index("docid").to_dict(orient="index")
    revised_by_docid = revised.set_index("docid").to_dict(orient="index")

    lineage_rows: list[dict[str, Any]] = []
    for docid in original["docid"]:
        original_text = raw_text(original_by_docid[docid]["text"])
        revised_text = raw_text(revised_by_docid[docid]["text"])
        lineage_rows.append(analyze_text_pair(docid, original_text, revised_text))
    lineage = pd.DataFrame(lineage_rows)

    conservative_difference_count = int(
        (~lineage["conservative_normalized_equal"]).sum()
    )
    if conservative_difference_count != EXPECTED_CONSERVATIVE_TEXT_DIFFERENCES:
        raise ValueError(
            f"Expected {EXPECTED_CONSERVATIVE_TEXT_DIFFERENCES} conservative text differences, "
            f"found {conservative_difference_count}"
        )

    bool_columns = [
        "force_is_missing",
        "revised_list_is_empty",
        "force_na_revised_nonempty",
        "force_value_revised_empty",
        "force_value_in_revised",
        "force_value_not_in_revised",
        "revised_multi_mention",
    ]
    for column in bool_columns:
        comparison[column + "_bool"] = comparison[column].map(bool_value)

    all_docids = set(lineage["docid"])
    conservative_equivalent_docids = set(
        lineage.loc[lineage["conservative_normalized_equal"], "docid"]
    )
    conservative_different_docids = all_docids - conservative_equivalent_docids
    strong_equivalent_docids = set(
        lineage.loc[lineage["strong_normalized_equal"], "docid"]
    )
    non_equivalent_docids = all_docids - strong_equivalent_docids
    summary_rows: list[dict[str, Any]] = []
    summary_rows.extend(comparison_subset_summary(comparison, "ALL_RECORDS", all_docids))
    summary_rows.extend(comparison_subset_summary(
        comparison,
        "CONSERVATIVE_NORMALIZED_EQUIVALENT_TEXT",
        conservative_equivalent_docids,
    ))
    summary_rows.extend(comparison_subset_summary(
        comparison,
        "CONSERVATIVE_NORMALIZED_DIFFERENT_TEXT",
        conservative_different_docids,
    ))
    summary_rows.extend(comparison_subset_summary(
        comparison,
        "STRONG_NORMALIZED_EQUIVALENT_TEXT",
        strong_equivalent_docids,
    ))
    summary_rows.extend(comparison_subset_summary(
        comparison,
        "NON_EQUIVALENT_TEXT",
        non_equivalent_docids,
    ))

    conservative_changed = lineage[~lineage["conservative_normalized_equal"]]
    for category, count in conservative_changed["text_difference_category"].value_counts().items():
        summary_rows.append({
            "summary_type": "TEXT_CLASSIFICATION",
            "subset": "CONSERVATIVE_NORMALIZED_DIFFERENCES",
            "field_or_category": category,
            "document_count": int(count),
        })
    summary_rows.extend([
        {
            "summary_type": "TEXT_NORMALIZATION",
            "subset": "ALL_RECORDS",
            "field_or_category": "EXACT_TEXT_EQUAL",
            "document_count": int(lineage["exact_text_equal"].sum()),
        },
        {
            "summary_type": "TEXT_NORMALIZATION",
            "subset": "ALL_RECORDS",
            "field_or_category": "STRIPPED_TEXT_EQUAL",
            "document_count": int(lineage["stripped_text_equal"].sum()),
        },
        {
            "summary_type": "TEXT_NORMALIZATION",
            "subset": "ALL_RECORDS",
            "field_or_category": "CONSERVATIVE_NORMALIZED_EQUAL",
            "document_count": int(lineage["conservative_normalized_equal"].sum()),
        },
        {
            "summary_type": "TEXT_NORMALIZATION",
            "subset": "ALL_RECORDS",
            "field_or_category": "STRONG_NORMALIZED_EQUAL",
            "document_count": int(lineage["strong_normalized_equal"].sum()),
        },
    ])

    total_gains = int(comparison["force_na_revised_nonempty_bool"].sum())
    if total_gains != EXPECTED_COMPLETENESS_GAINS:
        raise ValueError(
            f"Expected {EXPECTED_COMPLETENESS_GAINS} completeness gains, found {total_gains}"
        )

    changed_docids = set(conservative_changed["docid"])
    changed_gain_rows = comparison[
        comparison["force_na_revised_nonempty_bool"]
        & comparison["docid"].isin(changed_docids)
    ]
    pure_addition_docids = set(
        conservative_changed.loc[
            conservative_changed["revised_has_pure_one_sided_addition"], "docid"
        ]
    )
    substantive_addition_docids = set(
        conservative_changed.loc[
            conservative_changed["revised_has_substantive_addition_heuristic"], "docid"
        ]
    )
    summary_rows.extend([
        {
            "summary_type": "TEXT_COMPLETENESS_OVERLAP",
            "subset": "CONSERVATIVE_NORMALIZED_DIFFERENCES",
            "field_or_category": "CHANGED_TEXT_DOCUMENTS_WITH_ANY_FORCE_NA_REVISED_NONEMPTY",
            "document_count": changed_gain_rows["docid"].nunique(),
            "field_record_count": len(changed_gain_rows),
        },
        {
            "summary_type": "TEXT_COMPLETENESS_OVERLAP",
            "subset": "CONSERVATIVE_NORMALIZED_DIFFERENCES",
            "field_or_category": "PURE_ONE_SIDED_REVISED_ADDITION",
            "document_count": len(pure_addition_docids),
            "field_record_count": int(
                comparison[
                    comparison["force_na_revised_nonempty_bool"]
                    & comparison["docid"].isin(pure_addition_docids)
                ].shape[0]
            ),
        },
        {
            "summary_type": "TEXT_COMPLETENESS_OVERLAP",
            "subset": "CONSERVATIVE_NORMALIZED_DIFFERENCES",
            "field_or_category": "SUBSTANTIVE_REVISED_ADDITION_HEURISTIC",
            "document_count": len(substantive_addition_docids),
            "field_record_count": int(
                comparison[
                    comparison["force_na_revised_nonempty_bool"]
                    & comparison["docid"].isin(substantive_addition_docids)
                ].shape[0]
            ),
        },
    ])

    lineage_by_docid = {
        str(row["docid"]): row for row in lineage.to_dict(orient="records")
    }
    selected = select_manual_audit_sample(candidates, lineage_by_docid)

    selected_output_rows: list[dict[str, Any]] = []
    for row in selected.to_dict(orient="records"):
        docid = str(row["docid"])
        lineage_row = lineage_by_docid[docid]
        eligibility = []
        for stratum, flag_column in STRATUM_FLAG_COLUMNS.items():
            if flag_column in row and bool_value(row[flag_column]):
                eligibility.append(stratum)
        if not lineage_row["conservative_normalized_equal"]:
            eligibility.append("TEXT_CHANGED")
        selected_output_rows.append({
            "docid": docid,
            "field": row["field"],
            "article_text_original": raw_text(original_by_docid[docid]["text"]),
            "article_text_revised": raw_text(revised_by_docid[docid]["text"]),
            "text_changed_flag": not lineage_row["conservative_normalized_equal"],
            "text_difference_category": lineage_row["text_difference_category"],
            "original_force_value": row["original_force_value"],
            "revised_entity_mentions": row["revised_mentions"],
            "revised_mention_count": int(row["revised_mention_count"]),
            "force_is_na": bool_value(row["force_is_missing"]),
            "revised_is_empty": bool_value(row["revised_list_is_empty"]),
            "force_value_in_revised": bool_value(row["force_value_in_revised"]),
            "revised_multi_mention": bool_value(row["revised_multi_mention"]),
            "sampling_stratum": row["sampling_stratum"],
            "sampling_eligibility_strata": compact_json(sorted(
                set(eligibility), key=lambda value: STRATUM_ORDER[value]
            )),
            "quality_label": "",
            "reason_category": "",
            "human_notes": "",
        })
    sample = pd.DataFrame(selected_output_rows)
    sample["_stratum_order"] = sample["sampling_stratum"].map(STRATUM_ORDER)
    sample["_field_order"] = sample["field"].map(FIELD_ORDER)
    sample["_stable_order"] = sample.apply(
        lambda row: stable_hash(row["sampling_stratum"], row["field"], row["docid"]),
        axis=1,
    )
    sample = sample.sort_values(
        ["_stratum_order", "_field_order", "_stable_order"]
    ).drop(columns=["_stratum_order", "_field_order", "_stable_order"])
    sample = sample.reset_index(drop=True)

    if sample.duplicated(["docid", "field"]).any():
        raise ValueError("Manual sample contains duplicate docid-field rows")
    if any(sample[column].ne("").any() for column in [
        "quality_label", "reason_category", "human_notes"
    ]):
        raise ValueError("Human-annotation columns were not left empty")
    if int(sample["text_changed_flag"].sum()) < 25:
        raise ValueError("Manual sample contains fewer than 25 text-changed cases")

    summary = pd.DataFrame(summary_rows)
    summary_count_columns = [
        "document_count",
        "field_record_count",
        "force_populated_count",
        "revised_nonempty_count",
        "net_revised_populated_gain",
        "force_na_revised_nonempty_count",
        "force_populated_revised_empty_count",
        "force_value_found_in_revised_count",
        "force_value_not_found_in_nonempty_revised_count",
        "revised_multi_mention_count",
    ]
    for column in summary_count_columns:
        if column in summary.columns:
            summary[column] = pd.to_numeric(summary[column], errors="coerce").astype("Int64")
    report = build_text_report(lineage, summary_rows, comparison, sample)
    readable = build_readable_audit(sample)

    # Write only the five new analysis outputs requested for this continuation.
    lineage.to_csv(TEXT_ANALYSIS_PATH, index=False, encoding="utf-8", lineterminator="\n")
    summary.to_csv(TEXT_SUMMARY_PATH, index=False, encoding="utf-8", lineterminator="\n")
    sample.to_csv(AUDIT_SAMPLE_PATH, index=False, encoding="utf-8", lineterminator="\n")
    TEXT_REPORT_PATH.write_text(report, encoding="utf-8")
    AUDIT_READABLE_PATH.write_text(readable, encoding="utf-8")

    print(json.dumps({
        "records_analyzed": len(lineage),
        "conservative_text_differences": conservative_difference_count,
        "strong_normalized_equivalent_records": len(strong_equivalent_docids),
        "manual_audit_sample_rows": len(sample),
        "sample_text_changed_rows": int(sample["text_changed_flag"].sum()),
        "sample_field_distribution": sample["field"].value_counts().to_dict(),
        "sample_stratum_distribution": sample["sampling_stratum"].value_counts().to_dict(),
    }, indent=2))


if __name__ == "__main__":
    main()
