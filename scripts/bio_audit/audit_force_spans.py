"""Audit whether original FORCE extraction annotations are recoverable as text spans.

The audit is deliberately conservative. It uses literal matching in this order:
exact case-sensitive, case-insensitive, Unicode/whitespace/punctuation normalized,
HTML-decoded literal, HTML-decoded normalized, then not found. It never edits the
source data or chooses one occurrence when several matches exist.
Every candidate must also satisfy Unicode-aware lexical boundaries so a gold
value cannot match inside a larger alphanumeric word or number.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data/processed/force_2025/train.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/bio_audit"
DEFAULT_TOKENIZER = "roberta-large"
DEFAULT_MAX_LENGTH = 512
DEFAULT_SEED = 42

FIELD_ROLES = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

COLUMN_ALIASES = {
    "docid": ["docid", "doc_id", "document_id", "id"],
    "text": ["text", "article", "article_text", "content"],
    "food_safety_event": [
        "food_safety_event",
        "food safety event",
        "event_type",
        "event",
    ],
    "organization": [
        "organization",
        "organisation",
        "target_organization",
        "target_organisation",
    ],
    "product": ["product", "food_product", "food product"],
    "cause": ["cause", "reason"],
    "disease": ["disease", "illness"],
    "number_of_people_affected": [
        "number_of_people_affected",
        "number of people affected",
        "people_affected",
        "number_affected",
    ],
    "location": ["location", "place"],
}

MISSING_VALUES = {"", "n/a", "na", "none", "null", "nan"}
STATUS_ORDER = [
    "n_a",
    "exact_once",
    "exact_multiple",
    "case_insensitive",
    "normalized_match",
    "html_unescaped_match",
    "html_unescaped_normalized_match",
    "not_found",
]

HTML_ENTITY_CANDIDATE_RE = re.compile(
    r"&(#[0-9]{1,7};?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)"
)

ANNOTATION_COLUMNS = [
    "row_index",
    "docid",
    "food_safety_event",
    "field",
    "gold",
    "status",
    "status_before_html_unescape",
    "match_method",
    "candidate_occurrences_before_boundary_filtering",
    "occurrences_rejected_by_boundary",
    "boundary_filter_affected",
    "some_occurrences_survived_boundary_filtering",
    "became_not_found_due_boundary_filtering",
    "boundary_rejected_spans",
    "html_derived",
    "raw_offsets_available",
    "raw_span_is_literal_gold",
    "decoded_match_spans",
    "bio_span_caveat",
    "occurrences",
    "match_spans",
    "visibility_states",
    "article_token_count",
    "any_fully_visible_512",
    "any_partially_cut_512",
    "any_starts_after_512",
    "any_outside_512",
    "has_any_match",
    "no_fully_visible_occurrence_512",
    "all_occurrences_outside_512",
    "not_token_mapped",
    "outside_span_count_512",
    "match_contexts",
    "article_preview",
]

FIELD_SUMMARY_COLUMNS = [
    "field",
    "total_rows",
    "n_a",
    "non_na",
    "exact_once",
    "exact_multiple",
    "case_insensitive",
    "normalized_match",
    "html_unescaped_match",
    "html_unescaped_normalized_match",
    "not_found",
    "not_found_before_html",
    "total_matched_annotations",
    "multiple_match_any_method",
    "exact_match_rate_non_na",
    "exact_match_pct_non_na",
    "matchable_after_simple_normalization_rate_non_na",
    "matchable_after_simple_normalization_pct_non_na",
    "matchable_after_html_rate_non_na",
    "matchable_after_html_pct_non_na",
    "not_found_rate_non_na",
    "not_found_pct_non_na",
    "not_found_before_html_rate_non_na",
    "not_found_before_html_pct_non_na",
    "multiple_match_rate_non_na",
    "multiple_match_pct_non_na",
    "any_fully_visible_512",
    "any_fully_visible_512_rate_non_na",
    "any_fully_visible_512_pct_non_na",
    "any_partially_cut_512",
    "any_partially_cut_512_rate_non_na",
    "any_partially_cut_512_pct_non_na",
    "any_starts_after_512",
    "any_starts_after_512_rate_non_na",
    "any_starts_after_512_pct_non_na",
    "any_outside_512",
    "any_outside_512_rate_non_na",
    "any_outside_512_pct_non_na",
    "no_fully_visible_occurrence_512",
    "no_fully_visible_occurrence_512_rate_matched",
    "no_fully_visible_occurrence_512_pct_matched",
    "all_occurrences_outside_512",
    "all_occurrences_outside_512_rate_matched",
    "all_occurrences_outside_512_pct_matched",
    "not_token_mapped",
    "outside_span_count_512",
]

EVENT_SUMMARY_COLUMNS = [
    "food_safety_event",
    "field",
    "total_rows",
    "n_a",
    "non_na",
    "field_presence_rate",
    "field_presence_pct",
    "exact_match_count",
    "exact_match_rate_non_na",
    "exact_match_pct_non_na",
    "case_insensitive_count",
    "case_insensitive_rate_non_na",
    "case_insensitive_pct_non_na",
    "normalized_only_count",
    "normalized_only_rate_non_na",
    "normalized_only_pct_non_na",
    "html_unescaped_match_count",
    "html_unescaped_match_rate_non_na",
    "html_unescaped_match_pct_non_na",
    "html_unescaped_normalized_match_count",
    "html_unescaped_normalized_match_rate_non_na",
    "html_unescaped_normalized_match_pct_non_na",
    "not_found_count",
    "not_found_rate_non_na",
    "not_found_pct_non_na",
    "not_found_before_html_count",
    "not_found_before_html_rate_non_na",
    "not_found_before_html_pct_non_na",
    "multiple_match_count",
    "multiple_match_rate_non_na",
    "multiple_match_pct_non_na",
    "annotations_any_outside_512",
    "annotations_any_outside_512_rate_non_na",
    "annotations_any_outside_512_pct_non_na",
    "total_matched_annotations",
    "no_fully_visible_occurrence_512",
    "no_fully_visible_occurrence_512_rate_matched",
    "no_fully_visible_occurrence_512_pct_matched",
    "all_occurrences_outside_512",
    "all_occurrences_outside_512_rate_matched",
    "all_occurrences_outside_512_pct_matched",
    "entity_spans_outside_512",
]

MANUAL_REVIEW_COLUMNS = [
    "docid",
    "food_safety_event",
    "field",
    "gold",
    "status",
    "occurrences",
    "match_spans",
    "matched_contexts",
    "full_article",
    "review_reason",
]

OVERLAP_COLUMNS = [
    "docid",
    "food_safety_event",
    "field_a",
    "gold_a",
    "span_a",
    "field_b",
    "gold_b",
    "span_b",
    "surrounding_article_context",
]

BOUNDARY_REJECTED_COLUMNS = [
    "split",
    "docid",
    "event",
    "field",
    "gold",
    "match_method",
    "rejected_span",
    "rejected_raw_text",
    "preceding_character",
    "following_character",
    "raw_preceding_character",
    "raw_following_character",
    "surrounding_context",
    "rejection_reason",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--split",
        default=None,
        help="Split name for diagnostics; defaults to the input filename stem.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require the tokenizer to exist in the local Hugging Face cache.",
    )
    return parser.parse_args()


def normalized_column_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def resolve_columns(columns: list[str]) -> dict[str, str]:
    by_normalized: dict[str, list[str]] = defaultdict(list)
    for column in columns:
        by_normalized[normalized_column_name(column)].append(column)

    resolved = {}
    for role, aliases in COLUMN_ALIASES.items():
        matches = []
        for alias in aliases:
            matches.extend(by_normalized.get(normalized_column_name(alias), []))
        matches = list(dict.fromkeys(matches))
        if len(matches) != 1:
            raise ValueError(
                f"Could not resolve exactly one column for {role!r}. "
                f"Candidates={matches}; available={columns}"
            )
        resolved[role] = matches[0]
    return resolved


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        rows = list(reader)
        return rows, list(reader.fieldnames)


def is_missing(value: str) -> bool:
    return value.strip().casefold() in MISSING_VALUES


def find_literal_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """Return all overlapping case-sensitive literal occurrences."""
    spans = []
    start = 0
    while True:
        found = text.find(needle, start)
        if found < 0:
            return spans
        spans.append((found, found + len(needle)))
        start = found + 1


def find_case_insensitive_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    return [
        (match.start(), match.end())
        for match in re.finditer(re.escape(needle), text, flags=re.IGNORECASE)
    ]


def normalize_with_mapping(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize conservatively while retaining a map to original offsets.

    Unicode NFKC and lowercase are applied character by character. Whitespace
    and Unicode punctuation become one separator. Each normalized character
    stores the original half-open character range that produced it.
    """
    normalized: list[str] = []
    mapping: list[tuple[int, int]] = []
    for index, original_character in enumerate(text):
        expanded = unicodedata.normalize("NFKC", original_character).lower()
        for character in expanded:
            is_separator = character.isspace() or unicodedata.category(character).startswith("P")
            if is_separator:
                if not normalized:
                    continue
                if normalized[-1] == " ":
                    mapping[-1] = (mapping[-1][0], index + 1)
                else:
                    normalized.append(" ")
                    mapping.append((index, index + 1))
            else:
                normalized.append(character)
                mapping.append((index, index + 1))
    while normalized and normalized[-1] == " ":
        normalized.pop()
        mapping.pop()
    return "".join(normalized), mapping


def find_normalized_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """Return pre-boundary candidate spans mapped to the input text."""
    _, _, _, original_spans = normalized_occurrence_details(text, needle)
    return original_spans


def normalized_occurrence_details(
    text: str, needle: str
) -> tuple[
    str,
    str,
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Return normalized candidates in comparison and source coordinates."""
    normalized_text, mapping = normalize_with_mapping(text)
    normalized_needle, _ = normalize_with_mapping(needle)
    if not normalized_needle:
        return normalized_text, normalized_needle, [], []
    normalized_spans = find_literal_occurrences(normalized_text, normalized_needle)
    original_spans = [
        (mapping[start][0], mapping[end - 1][1])
        for start, end in normalized_spans
    ]
    return normalized_text, normalized_needle, normalized_spans, original_spans


def html_unescape_with_mapping(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Decode HTML references and map every decoded character to raw offsets.

    Literal regions map character-for-character. Within an entity candidate,
    sequence alignment preserves any unchanged suffix and maps replacement
    characters to the raw entity range that produced them.
    """
    decoded_characters: list[str] = []
    mapping: list[tuple[int, int]] = []

    def append_literal(value: str, raw_start: int) -> None:
        for offset, character in enumerate(value):
            decoded_characters.append(character)
            mapping.append((raw_start + offset, raw_start + offset + 1))

    cursor = 0
    for match in HTML_ENTITY_CANDIDATE_RE.finditer(text):
        append_literal(text[cursor:match.start()], cursor)
        raw_candidate = match.group(0)
        decoded_candidate = html.unescape(raw_candidate)
        if decoded_candidate == raw_candidate:
            append_literal(raw_candidate, match.start())
        else:
            matcher = difflib.SequenceMatcher(
                a=raw_candidate, b=decoded_candidate, autojunk=False
            )
            for tag, raw_start, raw_end, decoded_start, decoded_end in matcher.get_opcodes():
                if tag == "equal":
                    for index in range(decoded_start, decoded_end):
                        raw_index = raw_start + (index - decoded_start)
                        decoded_characters.append(decoded_candidate[index])
                        mapping.append(
                            (match.start() + raw_index, match.start() + raw_index + 1)
                        )
                elif tag in {"replace", "insert"}:
                    absolute_start = match.start() + raw_start
                    absolute_end = match.start() + raw_end
                    if absolute_end == absolute_start:
                        absolute_end = min(len(text), absolute_start + 1)
                    for index in range(decoded_start, decoded_end):
                        decoded_characters.append(decoded_candidate[index])
                        mapping.append((absolute_start, absolute_end))
                # Deleted raw characters produce no decoded character.
        cursor = match.end()
    append_literal(text[cursor:], cursor)

    decoded = "".join(decoded_characters)
    expected = html.unescape(text)
    if decoded != expected or len(mapping) != len(decoded):
        raise RuntimeError("HTML decoding offset map does not reproduce html.unescape")
    return decoded, mapping


def decoded_spans_to_raw(
    decoded_spans: list[tuple[int, int]], mapping: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    return [(mapping[start][0], mapping[end - 1][1]) for start, end in decoded_spans]


def boundary_rejection_reason(
    comparison_text: str,
    comparison_needle: str,
    span: tuple[int, int],
) -> tuple[str, str, str]:
    """Return a rejection reason and adjacent comparison characters."""
    if not comparison_needle:
        return "", "", ""
    start, end = span
    preceding = comparison_text[start - 1] if start > 0 else ""
    following = comparison_text[end] if end < len(comparison_text) else ""
    reasons = []
    if comparison_needle[0].isalnum() and preceding and preceding.isalnum():
        reasons.append("preceding_character_is_alphanumeric")
    if comparison_needle[-1].isalnum() and following and following.isalnum():
        reasons.append("following_character_is_alphanumeric")
    return ";".join(reasons), preceding, following


def evaluate_boundary_candidates(
    *,
    comparison_text: str,
    comparison_needle: str,
    comparison_spans: list[tuple[int, int]],
    source_spans: list[tuple[int, int]],
    raw_spans: list[tuple[int, int]],
    raw_article: str,
    method: str,
) -> tuple[
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[dict[str, Any]],
]:
    """Filter candidates lexically while retaining source/raw coordinates."""
    if not (len(comparison_spans) == len(source_spans) == len(raw_spans)):
        raise RuntimeError("Boundary candidate coordinate arrays are inconsistent")

    valid_source_spans = []
    valid_raw_spans = []
    seen_valid_raw_spans: set[tuple[int, int]] = set()
    rejected = []
    for comparison_span, source_span, raw_span in zip(
        comparison_spans, source_spans, raw_spans
    ):
        reason, preceding, following = boundary_rejection_reason(
            comparison_text, comparison_needle, comparison_span
        )
        if not reason:
            if raw_span in seen_valid_raw_spans:
                continue
            seen_valid_raw_spans.add(raw_span)
            valid_source_spans.append(source_span)
            valid_raw_spans.append(raw_span)
            continue

        raw_start, raw_end = raw_span
        context_start = max(0, raw_start - 80)
        context_end = min(len(raw_article), raw_end + 80)
        rejected.append({
            "match_method": method,
            "raw_span": raw_span,
            "comparison_span": comparison_span,
            "rejected_raw_text": raw_article[raw_start:raw_end],
            "preceding_character": preceding,
            "following_character": following,
            "raw_preceding_character": (
                raw_article[raw_start - 1] if raw_start > 0 else ""
            ),
            "raw_following_character": (
                raw_article[raw_end] if raw_end < len(raw_article) else ""
            ),
            "surrounding_context": raw_article[context_start:context_end],
            "rejection_reason": reason,
        })
    return valid_source_spans, valid_raw_spans, rejected


def match_result(
    status: str,
    method: str,
    raw_spans: list[tuple[int, int]],
    *,
    html_derived: bool = False,
    decoded_spans: list[tuple[int, int]] | None = None,
    candidate_raw_spans: set[tuple[int, int]] | None = None,
    boundary_rejections: dict[tuple[int, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    candidate_raw_spans = candidate_raw_spans or set()
    boundary_rejections = boundary_rejections or {}
    return {
        "status": status,
        "method": method,
        "raw_spans": raw_spans,
        "html_derived": html_derived,
        "decoded_spans": decoded_spans or [],
        "candidate_occurrences_before_boundary_filtering": len(
            candidate_raw_spans
        ),
        "occurrences_rejected_by_boundary": len(boundary_rejections),
        "boundary_filter_affected": bool(boundary_rejections),
        "some_occurrences_survived_boundary_filtering": bool(
            raw_spans and boundary_rejections
        ),
        "became_not_found_due_boundary_filtering": bool(
            status == "not_found" and boundary_rejections
        ),
        "boundary_rejected_occurrences": list(boundary_rejections.values()),
    }


def classify_match(article: str, gold: str) -> dict[str, Any]:
    if is_missing(gold):
        return match_result("n_a", "not_applicable", [])

    candidate_raw_spans: set[tuple[int, int]] = set()
    boundary_rejections: dict[tuple[int, int], dict[str, Any]] = {}

    def evaluate(
        comparison_text: str,
        comparison_needle: str,
        comparison_spans: list[tuple[int, int]],
        source_spans: list[tuple[int, int]],
        raw_spans: list[tuple[int, int]],
        method: str,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        candidate_raw_spans.update(raw_spans)
        valid_source, valid_raw, rejected = evaluate_boundary_candidates(
            comparison_text=comparison_text,
            comparison_needle=comparison_needle,
            comparison_spans=comparison_spans,
            source_spans=source_spans,
            raw_spans=raw_spans,
            raw_article=article,
            method=method,
        )
        for raw_span in valid_raw:
            boundary_rejections.pop(raw_span, None)
        for rejection in rejected:
            boundary_rejections.setdefault(rejection["raw_span"], rejection)
        return valid_source, valid_raw

    exact_candidates = find_literal_occurrences(article, gold)
    _, exact = evaluate(
        article,
        gold,
        exact_candidates,
        exact_candidates,
        exact_candidates,
        "exact",
    )
    if exact:
        status = "exact_once" if len(exact) == 1 else "exact_multiple"
        return match_result(
            status,
            "exact",
            exact,
            candidate_raw_spans=candidate_raw_spans,
            boundary_rejections=boundary_rejections,
        )

    insensitive_candidates = find_case_insensitive_occurrences(article, gold)
    _, insensitive = evaluate(
        article,
        gold,
        insensitive_candidates,
        insensitive_candidates,
        insensitive_candidates,
        "case_insensitive",
    )
    if insensitive:
        return match_result(
            "case_insensitive",
            "case_insensitive",
            insensitive,
            candidate_raw_spans=candidate_raw_spans,
            boundary_rejections=boundary_rejections,
        )

    (
        normalized_article,
        normalized_gold,
        normalized_candidates,
        normalized_raw_candidates,
    ) = normalized_occurrence_details(article, gold)
    _, normalized = evaluate(
        normalized_article,
        normalized_gold,
        normalized_candidates,
        normalized_raw_candidates,
        normalized_raw_candidates,
        "normalized",
    )
    if normalized:
        return match_result(
            "normalized_match",
            "normalized",
            normalized,
            candidate_raw_spans=candidate_raw_spans,
            boundary_rejections=boundary_rejections,
        )

    decoded_article, article_mapping = html_unescape_with_mapping(article)
    decoded_gold = html.unescape(gold)
    html_changed = decoded_article != article or decoded_gold != gold
    if html_changed:
        decoded_exact_candidates = find_literal_occurrences(
            decoded_article, decoded_gold
        )
        decoded_exact_raw_candidates = decoded_spans_to_raw(
            decoded_exact_candidates, article_mapping
        )
        decoded_exact, decoded_exact_raw = evaluate(
            decoded_article,
            decoded_gold,
            decoded_exact_candidates,
            decoded_exact_candidates,
            decoded_exact_raw_candidates,
            "html_unescape_exact",
        )
        if decoded_exact_raw:
            return match_result(
                "html_unescaped_match",
                "html_unescape_exact",
                decoded_exact_raw,
                html_derived=True,
                decoded_spans=decoded_exact,
                candidate_raw_spans=candidate_raw_spans,
                boundary_rejections=boundary_rejections,
            )

        (
            normalized_decoded_article,
            normalized_decoded_gold,
            decoded_normalized_candidates,
            decoded_source_candidates,
        ) = normalized_occurrence_details(decoded_article, decoded_gold)
        decoded_normalized_raw_candidates = decoded_spans_to_raw(
            decoded_source_candidates, article_mapping
        )
        decoded_normalized, decoded_normalized_raw = evaluate(
            normalized_decoded_article,
            normalized_decoded_gold,
            decoded_normalized_candidates,
            decoded_source_candidates,
            decoded_normalized_raw_candidates,
            "html_unescape_normalized",
        )
        if decoded_normalized_raw:
            return match_result(
                "html_unescaped_normalized_match",
                "html_unescape_normalized",
                decoded_normalized_raw,
                html_derived=True,
                decoded_spans=decoded_normalized,
                candidate_raw_spans=candidate_raw_spans,
                boundary_rejections=boundary_rejections,
            )

    return match_result(
        "not_found",
        "none",
        [],
        candidate_raw_spans=candidate_raw_spans,
        boundary_rejections=boundary_rejections,
    )


def context_for_span(text: str, span: tuple[int, int], radius: int = 90) -> dict[str, Any]:
    start, end = span
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return {
        "span": [start, end],
        "context_start": left,
        "context_end": right,
        "text": text[left:right],
    }


def visibility_for_span(
    span: tuple[int, int],
    token_offsets: list[tuple[int, int]],
    usable_article_tokens: int,
) -> dict[str, Any]:
    start, end = span
    token_indices = [
        index
        for index, (token_start, token_end) in enumerate(token_offsets)
        if token_end > token_start and token_end > start and token_start < end
    ]
    if not token_indices:
        return {
            "span": [start, end],
            "state": "not_token_mapped",
            "token_start": None,
            "token_end_exclusive": None,
        }

    first = token_indices[0]
    last = token_indices[-1]
    if last < usable_article_tokens:
        state = "fully_visible"
    elif first >= usable_article_tokens:
        state = "starts_after_512"
    else:
        state = "partially_cut"
    return {
        "span": [start, end],
        "state": state,
        "token_start": first,
        "token_end_exclusive": last + 1,
    }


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


def summarize_field(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    selected = [record for record in records if record["field"] == field]
    counts = Counter(record["status"] for record in selected)
    non_na = len(selected) - counts["n_a"]
    exact = counts["exact_once"] + counts["exact_multiple"]
    matchable = exact + counts["case_insensitive"] + counts["normalized_match"]
    matched = sum(bool(record["has_any_match"]) for record in selected)
    not_found_before_html = (
        counts["not_found"]
        + counts["html_unescaped_match"]
        + counts["html_unescaped_normalized_match"]
    )
    multiple_any = sum(record["occurrences"] > 1 for record in selected)
    no_fully_visible = sum(
        bool(record["no_fully_visible_occurrence_512"]) for record in selected
    )
    all_outside = sum(
        bool(record["all_occurrences_outside_512"]) for record in selected
    )
    visibility = {
        name: sum(bool(record[name]) for record in selected)
        for name in [
            "any_fully_visible_512",
            "any_partially_cut_512",
            "any_starts_after_512",
            "any_outside_512",
            "not_token_mapped",
        ]
    }
    row: dict[str, Any] = {
        "field": field,
        "total_rows": len(selected),
        "n_a": counts["n_a"],
        "non_na": non_na,
        **{status: counts[status] for status in STATUS_ORDER[1:]},
        "total_matched_annotations": matched,
        "multiple_match_any_method": multiple_any,
        "exact_match_rate_non_na": rate(exact, non_na),
        "exact_match_pct_non_na": percentage(exact, non_na),
        "matchable_after_simple_normalization_rate_non_na": rate(matchable, non_na),
        "matchable_after_simple_normalization_pct_non_na": percentage(matchable, non_na),
        "matchable_after_html_rate_non_na": rate(matched, non_na),
        "matchable_after_html_pct_non_na": percentage(matched, non_na),
        "not_found_rate_non_na": rate(counts["not_found"], non_na),
        "not_found_pct_non_na": percentage(counts["not_found"], non_na),
        "not_found_before_html": not_found_before_html,
        "not_found_before_html_rate_non_na": rate(not_found_before_html, non_na),
        "not_found_before_html_pct_non_na": percentage(not_found_before_html, non_na),
        "multiple_match_rate_non_na": rate(multiple_any, non_na),
        "multiple_match_pct_non_na": percentage(multiple_any, non_na),
        "outside_span_count_512": sum(record["outside_span_count_512"] for record in selected),
        "no_fully_visible_occurrence_512": no_fully_visible,
        "no_fully_visible_occurrence_512_rate_matched": rate(no_fully_visible, matched),
        "no_fully_visible_occurrence_512_pct_matched": percentage(no_fully_visible, matched),
        "all_occurrences_outside_512": all_outside,
        "all_occurrences_outside_512_rate_matched": rate(all_outside, matched),
        "all_occurrences_outside_512_pct_matched": percentage(all_outside, matched),
    }
    for name, count in visibility.items():
        row[name] = count
        if name != "not_token_mapped":
            row[f"{name}_rate_non_na"] = rate(count, non_na)
            row[f"{name}_pct_non_na"] = percentage(count, non_na)
    return row


def ordered_event_types(records: list[dict[str, Any]]) -> list[str]:
    present = {record["food_safety_event"] for record in records}
    preferred = ["Food Recall", "Foodborne Disease Outbreak", "Neither"]
    return [value for value in preferred if value in present] + sorted(present - set(preferred))


def summarize_event_field(
    records: list[dict[str, Any]], event_type: str, field: str
) -> dict[str, Any]:
    selected = [
        record for record in records
        if record["food_safety_event"] == event_type and record["field"] == field
    ]
    counts = Counter(record["status"] for record in selected)
    non_na = len(selected) - counts["n_a"]
    exact = counts["exact_once"] + counts["exact_multiple"]
    matched = sum(bool(record["has_any_match"]) for record in selected)
    not_found_before_html = (
        counts["not_found"]
        + counts["html_unescaped_match"]
        + counts["html_unescaped_normalized_match"]
    )
    multiple = sum(record["occurrences"] > 1 for record in selected)
    outside_annotations = sum(bool(record["any_outside_512"]) for record in selected)
    outside_spans = sum(record["outside_span_count_512"] for record in selected)
    no_fully_visible = sum(
        bool(record["no_fully_visible_occurrence_512"]) for record in selected
    )
    all_outside = sum(
        bool(record["all_occurrences_outside_512"]) for record in selected
    )
    return {
        "food_safety_event": event_type,
        "field": field,
        "total_rows": len(selected),
        "n_a": counts["n_a"],
        "non_na": non_na,
        "field_presence_rate": rate(non_na, len(selected)),
        "field_presence_pct": percentage(non_na, len(selected)),
        "exact_match_count": exact,
        "exact_match_rate_non_na": rate(exact, non_na),
        "exact_match_pct_non_na": percentage(exact, non_na),
        "case_insensitive_count": counts["case_insensitive"],
        "case_insensitive_rate_non_na": rate(counts["case_insensitive"], non_na),
        "case_insensitive_pct_non_na": percentage(counts["case_insensitive"], non_na),
        "normalized_only_count": counts["normalized_match"],
        "normalized_only_rate_non_na": rate(counts["normalized_match"], non_na),
        "normalized_only_pct_non_na": percentage(counts["normalized_match"], non_na),
        "html_unescaped_match_count": counts["html_unescaped_match"],
        "html_unescaped_match_rate_non_na": rate(counts["html_unescaped_match"], non_na),
        "html_unescaped_match_pct_non_na": percentage(counts["html_unescaped_match"], non_na),
        "html_unescaped_normalized_match_count": counts["html_unescaped_normalized_match"],
        "html_unescaped_normalized_match_rate_non_na": rate(
            counts["html_unescaped_normalized_match"], non_na
        ),
        "html_unescaped_normalized_match_pct_non_na": percentage(
            counts["html_unescaped_normalized_match"], non_na
        ),
        "not_found_count": counts["not_found"],
        "not_found_rate_non_na": rate(counts["not_found"], non_na),
        "not_found_pct_non_na": percentage(counts["not_found"], non_na),
        "not_found_before_html_count": not_found_before_html,
        "not_found_before_html_rate_non_na": rate(not_found_before_html, non_na),
        "not_found_before_html_pct_non_na": percentage(not_found_before_html, non_na),
        "multiple_match_count": multiple,
        "multiple_match_rate_non_na": rate(multiple, non_na),
        "multiple_match_pct_non_na": percentage(multiple, non_na),
        "annotations_any_outside_512": outside_annotations,
        "annotations_any_outside_512_rate_non_na": rate(outside_annotations, non_na),
        "annotations_any_outside_512_pct_non_na": percentage(outside_annotations, non_na),
        "total_matched_annotations": matched,
        "no_fully_visible_occurrence_512": no_fully_visible,
        "no_fully_visible_occurrence_512_rate_matched": rate(no_fully_visible, matched),
        "no_fully_visible_occurrence_512_pct_matched": percentage(no_fully_visible, matched),
        "all_occurrences_outside_512": all_outside,
        "all_occurrences_outside_512_rate_matched": rate(all_outside, matched),
        "all_occurrences_outside_512_pct_matched": percentage(all_outside, matched),
        "entity_spans_outside_512": outside_spans,
    }


def balanced_sample(
    candidates: list[dict[str, Any]], quota: int, seed: int
) -> list[dict[str, Any]]:
    """Select deterministically while cycling across fields before repeating one."""
    by_field: dict[str, list[dict[str, Any]]] = {field: [] for field in FIELD_ROLES}
    for candidate in candidates:
        by_field[candidate["field"]].append(candidate)
    randomizer = random.Random(seed)
    for field in FIELD_ROLES:
        by_field[field].sort(key=lambda row: (str(row["docid"]), row["gold"]))
        randomizer.shuffle(by_field[field])

    selected = []
    while len(selected) < quota:
        progressed = False
        for field in FIELD_ROLES:
            if by_field[field] and len(selected) < quota:
                selected.append(by_field[field].pop())
                progressed = True
        if not progressed:
            break
    return selected


def build_manual_review(
    records: list[dict[str, Any]], articles_by_docid: dict[str, str], seed: int
) -> list[dict[str, Any]]:
    not_found = [record for record in records if record["status"] == "not_found"]
    multiple = [
        record for record in records
        if record["status"] != "n_a" and record["occurrences"] > 1
    ]
    selected = [
        (record, "annotation_not_found_after_conservative_matching")
        for record in balanced_sample(not_found, 10, seed)
    ]
    selected.extend(
        (record, "multiple_literal_or_normalized_occurrences_require_human_review")
        for record in balanced_sample(multiple, 10, seed + 1)
    )
    return [
        {
            "docid": record["docid"],
            "food_safety_event": record["food_safety_event"],
            "field": record["field"],
            "gold": record["gold"],
            "status": record["status"],
            "occurrences": record["occurrences"],
            "match_spans": record["match_spans"],
            "matched_contexts": record["match_contexts"],
            "full_article": articles_by_docid[record["docid"]],
            "review_reason": reason,
        }
        for record, reason in selected
    ]


def build_overlap_rows(
    article_records: list[dict[str, Any]], article: str
) -> list[dict[str, Any]]:
    """Report overlaps across fields using only reliable exact literal spans."""
    exact_records = [record for record in article_records if record["match_method"] == "exact"]
    overlaps = []
    for left_index, left in enumerate(exact_records):
        left_spans = json.loads(left["match_spans"])
        for right in exact_records[left_index + 1:]:
            if left["field"] == right["field"]:
                continue
            right_spans = json.loads(right["match_spans"])
            for left_span in left_spans:
                for right_span in right_spans:
                    if max(left_span[0], right_span[0]) >= min(left_span[1], right_span[1]):
                        continue
                    context_start = max(0, min(left_span[0], right_span[0]) - 100)
                    context_end = min(len(article), max(left_span[1], right_span[1]) + 100)
                    overlaps.append({
                        "docid": left["docid"],
                        "food_safety_event": left["food_safety_event"],
                        "field_a": left["field"],
                        "gold_a": left["gold"],
                        "span_a": json_text(left_span),
                        "field_b": right["field"],
                        "gold_b": right["gold"],
                        "span_b": json_text(right_span),
                        "surrounding_article_context": article[context_start:context_end],
                    })
    return overlaps


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_fast_tokenizer(name: str, local_files_only: bool) -> tuple[Any, str]:
    try:
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "The 'transformers' package is required for the RoBERTa offset audit. "
            "Run this script in the project's research environment."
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


def main() -> None:
    args = parse_args()
    if args.max_length != 512:
        raise ValueError("This audit's *_512 output columns require --max-length 512")

    input_path = args.input.resolve()
    output_dir = args.output.resolve()
    split_name = args.split or input_path.stem
    rows, columns = read_rows(input_path)
    resolved = resolve_columns(columns)
    tokenizer, transformers_version = load_fast_tokenizer(
        args.tokenizer, args.local_files_only
    )
    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    usable_article_tokens = args.max_length - special_tokens
    if usable_article_tokens <= 0:
        raise ValueError("Tokenizer special tokens leave no usable article-token capacity")

    annotation_records: list[dict[str, Any]] = []
    overlap_records: list[dict[str, Any]] = []
    boundary_rejected_records: list[dict[str, Any]] = []
    articles_by_docid: dict[str, str] = {}

    for row_index, source_row in enumerate(rows):
        docid = source_row[resolved["docid"]]
        article = source_row[resolved["text"]]
        event_type = source_row[resolved["food_safety_event"]]
        articles_by_docid[docid] = article
        encoded = tokenizer(
            article,
            return_offsets_mapping=True,
            truncation=False,
            add_special_tokens=False,
            verbose=False,
        )
        token_offsets = [tuple(offset) for offset in encoded["offset_mapping"]]
        article_token_count = len(encoded["input_ids"])
        article_records = []

        for field in FIELD_ROLES:
            gold = source_row[resolved[field]]
            result = classify_match(article, gold)
            status = result["status"]
            method = result["method"]
            spans = result["raw_spans"]
            decoded_spans = result["decoded_spans"]
            occurrences = len(decoded_spans) if result["html_derived"] else len(spans)
            has_any_match = status not in {"n_a", "not_found"}
            raw_offsets_available = has_any_match and len(spans) == occurrences
            visibility = [
                visibility_for_span(span, token_offsets, usable_article_tokens)
                for span in spans
            ]
            states = [item["state"] for item in visibility]
            contexts = [context_for_span(article, span) for span in spans]
            no_fully_visible = has_any_match and "fully_visible" not in states
            all_outside = (
                has_any_match
                and len(states) == occurrences
                and all(
                    state in {"partially_cut", "starts_after_512"}
                    for state in states
                )
            )
            if result["html_derived"]:
                bio_span_caveat = (
                    "html_derived_match_raw_span_contains_encoded_text_not_literal_gold"
                )
            elif method == "normalized":
                bio_span_caveat = "normalized_match_raw_text_not_literal_gold"
            elif method == "case_insensitive":
                bio_span_caveat = "case_insensitive_match_raw_text_case_differs"
            else:
                bio_span_caveat = ""
            record = {
                "row_index": row_index,
                "docid": docid,
                "food_safety_event": event_type,
                "field": field,
                "gold": gold,
                "status": status,
                "status_before_html_unescape": (
                    "not_found" if result["html_derived"] else status
                ),
                "match_method": method,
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
                "boundary_rejected_spans": json_text([
                    list(item["raw_span"])
                    for item in result["boundary_rejected_occurrences"]
                ]),
                "html_derived": result["html_derived"],
                "raw_offsets_available": raw_offsets_available,
                "raw_span_is_literal_gold": method == "exact",
                "decoded_match_spans": json_text(
                    [list(span) for span in decoded_spans]
                ),
                "bio_span_caveat": bio_span_caveat,
                "occurrences": occurrences,
                "match_spans": json_text([list(span) for span in spans]),
                "visibility_states": json_text(visibility),
                "article_token_count": article_token_count,
                "any_fully_visible_512": "fully_visible" in states,
                "any_partially_cut_512": "partially_cut" in states,
                "any_starts_after_512": "starts_after_512" in states,
                "any_outside_512": bool(
                    {"partially_cut", "starts_after_512"}.intersection(states)
                ),
                "has_any_match": has_any_match,
                "no_fully_visible_occurrence_512": no_fully_visible,
                "all_occurrences_outside_512": all_outside,
                "not_token_mapped": "not_token_mapped" in states,
                "outside_span_count_512": sum(
                    state in {"partially_cut", "starts_after_512"} for state in states
                ),
                "match_contexts": json_text(contexts),
                "article_preview": re.sub(r"\s+", " ", article).strip()[:300],
            }
            annotation_records.append(record)
            article_records.append(record)
            for rejection in result["boundary_rejected_occurrences"]:
                boundary_rejected_records.append({
                    "split": split_name,
                    "docid": docid,
                    "event": event_type,
                    "field": field,
                    "gold": gold,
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
        overlap_records.extend(build_overlap_rows(article_records, article))

    field_summary = [
        summarize_field(annotation_records, field) for field in FIELD_ROLES
    ]
    event_summary = [
        summarize_event_field(annotation_records, event_type, field)
        for event_type in ordered_event_types(annotation_records)
        for field in FIELD_ROLES
    ]
    manual_review = build_manual_review(annotation_records, articles_by_docid, args.seed)

    output_paths = {
        "annotation_audit": output_dir / "annotation_audit.csv",
        "field_summary": output_dir / "field_summary.csv",
        "event_type_summary": output_dir / "event_type_summary.csv",
        "manual_review_20": output_dir / "manual_review_20.csv",
        "overlap_cases": output_dir / "overlap_cases.csv",
        "boundary_rejected_occurrences": (
            output_dir / "boundary_rejected_occurrences.csv"
        ),
    }
    write_csv(output_paths["annotation_audit"], annotation_records, ANNOTATION_COLUMNS)
    write_csv(output_paths["field_summary"], field_summary, FIELD_SUMMARY_COLUMNS)
    write_csv(output_paths["event_type_summary"], event_summary, EVENT_SUMMARY_COLUMNS)
    write_csv(output_paths["manual_review_20"], manual_review, MANUAL_REVIEW_COLUMNS)
    write_csv(output_paths["overlap_cases"], overlap_records, OVERLAP_COLUMNS)
    write_csv(
        output_paths["boundary_rejected_occurrences"],
        boundary_rejected_records,
        BOUNDARY_REJECTED_COLUMNS,
    )

    status_counts = Counter(record["status"] for record in annotation_records)
    not_found_before_html = (
        status_counts["not_found"]
        + status_counts["html_unescaped_match"]
        + status_counts["html_unescaped_normalized_match"]
    )
    total_matched = sum(bool(record["has_any_match"]) for record in annotation_records)
    total_multiple = sum(record["occurrences"] > 1 for record in annotation_records)
    annotations_outside = sum(bool(record["any_outside_512"]) for record in annotation_records)
    no_fully_visible = sum(
        bool(record["no_fully_visible_occurrence_512"])
        for record in annotation_records
    )
    all_occurrences_outside = sum(
        bool(record["all_occurrences_outside_512"])
        for record in annotation_records
    )
    spans_outside = sum(record["outside_span_count_512"] for record in annotation_records)
    annotations_boundary_affected = sum(
        bool(record["boundary_filter_affected"])
        for record in annotation_records
    )
    annotations_some_survived_boundary = sum(
        bool(record["some_occurrences_survived_boundary_filtering"])
        for record in annotation_records
    )
    annotations_became_not_found_boundary = sum(
        bool(record["became_not_found_due_boundary_filtering"])
        for record in annotation_records
    )
    total_boundary_candidates = sum(
        record["candidate_occurrences_before_boundary_filtering"]
        for record in annotation_records
    )
    event_distribution = Counter(
        source_row[resolved["food_safety_event"]] for source_row in rows
    )
    summary = {
        "audit": "Original FORCE annotation-span BIO compatibility audit",
        "input_path": str(input_path),
        "input_sha256": file_sha256(input_path),
        "number_of_articles": len(rows),
        "source_columns": columns,
        "resolved_columns": resolved,
        "food_safety_event_distribution": dict(event_distribution),
        "fields_audited": FIELD_ROLES,
        "annotation_rows": len(annotation_records),
        "matching_precedence": [
            "exact",
            "case_insensitive",
            "conservative_normalized",
            "html_unescaped_exact",
            "html_unescaped_conservative_normalized",
            "not_found",
        ],
        "boundary_policy": {
            "unicode_aware": True,
            "check": (
                "When the first or last comparison-needle character is "
                "alphanumeric, the adjacent comparison-text character must "
                "not be alphanumeric."
            ),
            "applied_to": [
                "exact",
                "case_insensitive",
                "conservative_normalized",
                "html_unescaped_exact",
                "html_unescaped_conservative_normalized",
            ],
            "diagnostic_counting": (
                "Unique mapped raw candidate spans encountered in precedence "
                "order, stopping after the first method with a surviving match."
            ),
        },
        "conservative_normalization": [
            "Unicode NFKC",
            "lowercase",
            "whitespace collapse",
            "Unicode punctuation treated as separators",
        ],
        "tokenizer": {
            "requested_name": args.tokenizer,
            "resolved_name_or_path": tokenizer.name_or_path,
            "class": tokenizer.__class__.__name__,
            "is_fast": bool(tokenizer.is_fast),
            "transformers_version": transformers_version,
            "commit_hash": tokenizer.init_kwargs.get("_commit_hash"),
            "local_files_only": args.local_files_only,
        },
        "max_sequence_length": args.max_length,
        "number_of_tokenizer_special_tokens": special_tokens,
        "usable_article_token_capacity": usable_article_tokens,
        "not_found_annotations_before_html_aware_matching": not_found_before_html,
        "not_found_annotations": status_counts["not_found"],
        "html_unescaped_match_annotations": status_counts["html_unescaped_match"],
        "html_unescaped_normalized_match_annotations": status_counts[
            "html_unescaped_normalized_match"
        ],
        "html_rescued_annotations": (
            status_counts["html_unescaped_match"]
            + status_counts["html_unescaped_normalized_match"]
        ),
        "total_matched_annotations": total_matched,
        "candidate_occurrences_before_boundary_filtering": total_boundary_candidates,
        "total_rejected_substring_occurrences": len(
            boundary_rejected_records
        ),
        "annotations_affected_by_boundary_filtering": annotations_boundary_affected,
        "annotations_where_some_occurrences_survived_boundary_filtering": (
            annotations_some_survived_boundary
        ),
        "annotations_became_not_found_due_boundary_filtering": (
            annotations_became_not_found_boundary
        ),
        "exact_multiple_annotations": status_counts["exact_multiple"],
        "multiple_match_annotations_any_method": total_multiple,
        "overlap_cases": len(overlap_records),
        "annotations_affected_by_context_window": annotations_outside,
        "no_fully_visible_occurrence_512": no_fully_visible,
        "no_fully_visible_occurrence_512_pct_of_matched": percentage(
            no_fully_visible, total_matched
        ),
        "all_occurrences_outside_512": all_occurrences_outside,
        "all_occurrences_outside_512_pct_of_matched": percentage(
            all_occurrences_outside, total_matched
        ),
        "spans_beyond_context_window": spans_outside,
        "not_token_mapped_annotations": sum(
            bool(record["not_token_mapped"]) for record in annotation_records
        ),
        "html_match_offset_policy": {
            "decoded_matches_mapped_to_original_article_offsets": True,
            "mapping_method": "HTML entity candidate decoding plus deterministic sequence alignment",
            "bio_caveat": (
                "HTML-derived raw spans contain encoded source text and are not literal "
                "gold strings; annotation_audit.csv flags every such row."
            ),
        },
        "manual_review": {
            "seed": args.seed,
            "requested_not_found": 10,
            "requested_multiple_match": 10,
            "rows_written": len(manual_review),
        },
        "output_files": {
            name: {
                "path": str(path),
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
            for name, path in output_paths.items()
        },
        "script": {
            "path": str(Path(__file__).resolve()),
            "sha256": file_sha256(Path(__file__).resolve()),
        },
    }
    summary_path = output_dir / "audit_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "status": "ok",
        "articles": len(rows),
        "resolved_columns": resolved,
        "not_found_annotations_before_html_aware_matching": not_found_before_html,
        "not_found_annotations": status_counts["not_found"],
        "html_unescaped_match_annotations": status_counts["html_unescaped_match"],
        "html_unescaped_normalized_match_annotations": status_counts[
            "html_unescaped_normalized_match"
        ],
        "html_rescued_annotations": (
            status_counts["html_unescaped_match"]
            + status_counts["html_unescaped_normalized_match"]
        ),
        "total_matched_annotations": total_matched,
        "candidate_occurrences_before_boundary_filtering": total_boundary_candidates,
        "total_rejected_substring_occurrences": len(
            boundary_rejected_records
        ),
        "annotations_affected_by_boundary_filtering": annotations_boundary_affected,
        "annotations_where_some_occurrences_survived_boundary_filtering": (
            annotations_some_survived_boundary
        ),
        "annotations_became_not_found_due_boundary_filtering": (
            annotations_became_not_found_boundary
        ),
        "no_fully_visible_occurrence_512": no_fully_visible,
        "no_fully_visible_occurrence_512_pct_of_matched": percentage(
            no_fully_visible, total_matched
        ),
        "multiple_match_annotations_any_method": total_multiple,
        "overlap_cases": len(overlap_records),
        "annotations_affected_by_context_window": annotations_outside,
        "spans_beyond_context_window": spans_outside,
        "output": str(output_dir),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
