"""Build and compare a relationship-free entity view of revised FORCE.

This script performs dataset-quality analysis only. It does not train a model,
run inference, submit jobs, or modify either source dataset.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import statistics
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_FORCE_PATH = PROJECT_ROOT / "data" / "processed" / "force_2025" / "train.csv"
REVISED_WORKBOOK_PATH = PROJECT_ROOT / "data" / "raw" / "Training_Dataset_ver3.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "data" / "revised_force" / "entity_only_v1"

ENTITY_ONLY_PATH = OUTPUT_DIR / "revised_entity_only.csv"
BUILD_SUMMARY_PATH = OUTPUT_DIR / "build_summary.json"
README_PATH = OUTPUT_DIR / "README.md"
COMPARISON_PATH = OUTPUT_DIR / "force_vs_revised_entity_comparison.csv"
COMPARISON_SUMMARY_PATH = OUTPUT_DIR / "comparison_summary.csv"
AUDIT_PATH = OUTPUT_DIR / "manual_audit_candidates.csv"
QUALITY_REPORT_PATH = OUTPUT_DIR / "dataset_quality_report.md"

EXPECTED_RECORDS = 3_172
EXPECTED_EVENT_CHANGES = 233
AUDIT_QUOTA_PER_FIELD_PER_STRATUM = 25
AUDIT_SELECTION_SEED = "entity_only_v1_manual_audit"

FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
ENTITY_FIELDS = FIELDS + ["event_trigger"]

ENTITY_OUTPUT_COLUMNS = [
    "docid",
    "article_text",
    "revised_event_type",
] + [f"{field}_mentions" for field in ENTITY_FIELDS]

COMPARISON_COLUMNS = [
    "docid",
    "field",
    "original_force_value",
    "force_is_missing",
    "revised_mentions",
    "revised_mention_count",
    "revised_unique_normalized_mention_count",
    "revised_list_is_empty",
    "force_exact_matches_revised",
    "force_normalized_matches_revised",
    "force_containment_matches_revised",
    "force_substantial_token_overlap_matches_revised",
    "force_max_token_jaccard",
    "force_value_in_revised",
    "force_value_not_in_revised",
    "revised_contains_multiple_mentions",
    "revised_contains_normalized_duplicate_mentions",
    "revised_exact_article_supported_mention_count",
    "revised_normalized_article_supported_mention_count",
    "revised_unsupported_mention_count",
    "unsupported_revised_mentions",
    "agree",
    "force_na_revised_empty",
    "force_na_revised_nonempty",
    "force_value_revised_empty",
    "revised_multi_mention",
]

MISSING_TOKENS = {"", "n/a", "na", "none", "null", "nan", "unknown"}
AUDIT_STRATA = [
    ("FORCE_NA_REVISED_NONEMPTY", "force_na_revised_nonempty"),
    ("FORCE_VALUE_REVISED_EMPTY", "force_value_revised_empty"),
    ("FORCE_VALUE_NOT_IN_REVISED", "force_value_not_in_revised"),
    ("REVISED_MULTI_MENTION", "revised_multi_mention"),
    ("UNSUPPORTED_REVISED_MENTION", "has_unsupported_revised_mention"),
]


def text_value(value: Any) -> str:
    """Return a stripped string while treating spreadsheet nulls as empty."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def normalize_docid(value: Any) -> str:
    value_text = text_value(value)
    if value_text.endswith(".0") and value_text[:-2].isdigit():
        return value_text[:-2]
    return value_text


def is_missing(value: Any) -> bool:
    return html.unescape(text_value(value)).casefold() in MISSING_TOKENS


def normalize_text(value: Any) -> str:
    """Normalize storage/case/punctuation without fuzzy spelling changes."""
    normalized = html.unescape(text_value(value))
    normalized = unicodedata.normalize("NFKC", normalized).casefold()
    normalized = normalized.replace("&", " and ")
    normalized = re.sub(r"[’'`]", "", normalized)
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_lineage_text(value: Any) -> str:
    """Conservative article comparison that ignores punctuation representation."""
    normalized = html.unescape(text_value(value))
    normalized = unicodedata.normalize("NFKC", normalized).casefold()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def normalized_target(value: Any) -> str:
    return "" if is_missing(value) else normalize_text(value)


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_jaccard(left: str, right: str) -> tuple[float, int]:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0, 0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return intersection / union, intersection


def contains_normalized_phrase(container: str, phrase: str) -> bool:
    """Check normalized containment on token boundaries, not inside tokens."""
    if not container or not phrase:
        return False
    return f" {phrase} " in f" {container} "


def parse_xml_record(docid: str, xml_output: Any) -> tuple[dict[str, list[str]], str, dict[str, Any]]:
    """Parse only entities and event type while validating omitted structures."""
    xml_text = text_value(xml_output)
    if not xml_text:
        raise ValueError("xml_output is empty")

    root = ET.fromstring(xml_text)
    if root.tag != "output":
        raise ValueError(f"unexpected XML root: {root.tag!r}")

    required_paths = ["NER/entities", "RE/relationships", "ED/event"]
    missing_paths = [path for path in required_paths if root.find(path) is None]
    if missing_paths:
        raise ValueError(f"missing required XML paths: {missing_paths}")

    entities = json.loads(root.findtext("NER/entities") or "")
    relationships = json.loads(root.findtext("RE/relationships") or "")
    event = json.loads(root.findtext("ED/event") or "")
    if not isinstance(entities, dict):
        raise TypeError("NER/entities is not a JSON object")
    if not isinstance(relationships, dict):
        raise TypeError("RE/relationships is not a JSON object")
    if not isinstance(event, dict):
        raise TypeError("ED/event is not a JSON object")

    unexpected_entity_keys = sorted(set(entities) - set(ENTITY_FIELDS))
    missing_entity_keys = sorted(set(ENTITY_FIELDS) - set(entities))
    if unexpected_entity_keys or missing_entity_keys:
        raise ValueError(
            f"entity schema mismatch; missing={missing_entity_keys}, unexpected={unexpected_entity_keys}"
        )

    preserved_entities: dict[str, list[str]] = {}
    for field in ENTITY_FIELDS:
        mentions = entities[field]
        if not isinstance(mentions, list):
            raise TypeError(f"{field} is not a list")
        if any(not isinstance(mention, str) for mention in mentions):
            raise TypeError(f"{field} contains a non-string mention")
        if any(mention == "" for mention in mentions):
            raise ValueError(f"{field} contains an empty-string mention")
        # Copy the list exactly: no normalization, deduplication, or reordering.
        preserved_entities[field] = list(mentions)

    if set(event) != {"event_type"}:
        raise ValueError(f"ED/event keys differ from ['event_type']: {sorted(event)}")
    event_type = text_value(event["event_type"])
    if not event_type:
        raise ValueError("ED/event event_type is empty")

    source_metadata = {
        "relationship_keys": sorted(relationships),
        "reasoning_present": {
            section: bool(text_value(root.findtext(f"{section}/reasoning")))
            for section in ["NER", "RE", "ED"]
        },
    }
    return preserved_entities, event_type, source_metadata


def mention_comparison(force_value: Any, mentions: list[str], article_text: str) -> dict[str, Any]:
    force_missing = is_missing(force_value)
    force_raw = "" if force_missing else text_value(force_value)
    force_normalized = normalized_target(force_value)
    mention_normalized = [normalize_text(mention) for mention in mentions]

    exact_match = bool(force_raw) and any(
        force_raw == text_value(mention) for mention in mentions
    )
    normalized_match = bool(force_normalized) and any(
        force_normalized == mention for mention in mention_normalized
    )
    containment_match = bool(force_normalized) and any(
        force_normalized != mention
        and (
            contains_normalized_phrase(mention, force_normalized)
            or contains_normalized_phrase(force_normalized, mention)
        )
        for mention in mention_normalized
        if mention
    )

    token_scores = [token_jaccard(force_normalized, mention) for mention in mention_normalized]
    max_token_jaccard = max((score for score, _ in token_scores), default=0.0)
    substantial_overlap = any(
        score >= 0.5 and shared_tokens >= 2
        for score, shared_tokens in token_scores
    )
    value_in_revised = (
        not force_missing
        and bool(mentions)
        and (exact_match or normalized_match or containment_match or substantial_overlap)
    )

    article_normalized = normalize_text(article_text)
    exact_article_support = [mention in article_text for mention in mentions]
    normalized_article_support = [
        contains_normalized_phrase(article_normalized, normalize_text(mention))
        for mention in mentions
    ]
    unsupported_mentions = [
        mention
        for mention, exact_supported, normalized_supported in zip(
            mentions, exact_article_support, normalized_article_support
        )
        if not exact_supported and not normalized_supported
    ]

    unique_normalized_count = len({mention for mention in mention_normalized if mention})
    revised_empty = len(mentions) == 0
    force_na_revised_empty = force_missing and revised_empty
    force_na_revised_nonempty = force_missing and not revised_empty
    force_value_revised_empty = not force_missing and revised_empty
    force_value_not_in_revised = (
        not force_missing and not revised_empty and not value_in_revised
    )
    revised_multi_mention = len(mentions) > 1

    return {
        "original_force_value": text_value(force_value) or "N/A",
        "force_is_missing": force_missing,
        "revised_mentions": json_cell(mentions),
        "revised_mention_count": len(mentions),
        "revised_unique_normalized_mention_count": unique_normalized_count,
        "revised_list_is_empty": revised_empty,
        "force_exact_matches_revised": exact_match,
        "force_normalized_matches_revised": normalized_match,
        "force_containment_matches_revised": containment_match,
        "force_substantial_token_overlap_matches_revised": substantial_overlap,
        "force_max_token_jaccard": round(max_token_jaccard, 6),
        "force_value_in_revised": value_in_revised,
        "force_value_not_in_revised": force_value_not_in_revised,
        "revised_contains_multiple_mentions": revised_multi_mention,
        "revised_contains_normalized_duplicate_mentions": (
            len(mentions) > unique_normalized_count
        ),
        "revised_exact_article_supported_mention_count": sum(exact_article_support),
        "revised_normalized_article_supported_mention_count": sum(normalized_article_support),
        "revised_unsupported_mention_count": len(unsupported_mentions),
        "unsupported_revised_mentions": json_cell(unsupported_mentions),
        "agree": force_na_revised_empty or (not force_missing and normalized_match),
        "force_na_revised_empty": force_na_revised_empty,
        "force_na_revised_nonempty": force_na_revised_nonempty,
        "force_value_revised_empty": force_value_revised_empty,
        "revised_multi_mention": revised_multi_mention,
    }


def percent(numerator: int | float, denominator: int | float) -> float:
    return round(100.0 * numerator / denominator, 4) if denominator else 0.0


def build_comparison_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for field in FIELDS:
        field_rows = comparison[comparison["field"] == field]
        record_count = len(field_rows)
        force_missing_count = int(field_rows["force_is_missing"].sum())
        force_populated_count = record_count - force_missing_count
        revised_empty_count = int(field_rows["revised_list_is_empty"].sum())
        revised_nonempty_count = record_count - revised_empty_count
        mention_counts = [int(value) for value in field_rows["revised_mention_count"]]
        total_mentions = sum(mention_counts)
        exact_article_supported = int(
            field_rows["revised_exact_article_supported_mention_count"].sum()
        )
        normalized_article_supported = int(
            field_rows["revised_normalized_article_supported_mention_count"].sum()
        )
        unsupported_mentions = int(field_rows["revised_unsupported_mention_count"].sum())

        rows.append({
            "field": field,
            "records": record_count,
            "force_missing_count": force_missing_count,
            "force_populated_count": force_populated_count,
            "force_populated_percentage": percent(force_populated_count, record_count),
            "revised_empty_entity_list_count": revised_empty_count,
            "revised_nonempty_entity_list_count": revised_nonempty_count,
            "revised_populated_percentage": percent(revised_nonempty_count, record_count),
            "revised_total_mentions": total_mentions,
            "revised_mean_mentions_per_record": round(total_mentions / record_count, 6),
            "revised_median_mentions_per_record": statistics.median(mention_counts),
            "revised_records_with_more_than_one_mention": int(
                field_rows["revised_multi_mention"].sum()
            ),
            "revised_multiple_mention_frequency_percentage": percent(
                int(field_rows["revised_multi_mention"].sum()), record_count
            ),
            "force_na_revised_nonempty_count": int(
                field_rows["force_na_revised_nonempty"].sum()
            ),
            "force_populated_revised_empty_count": int(
                field_rows["force_value_revised_empty"].sum()
            ),
            "force_value_exact_match_count": int(
                field_rows["force_exact_matches_revised"].sum()
            ),
            "force_value_normalized_match_count": int(
                field_rows["force_normalized_matches_revised"].sum()
            ),
            "force_value_found_in_revised_count": int(
                field_rows["force_value_in_revised"].sum()
            ),
            "force_value_not_found_in_revised_count": int(
                field_rows["force_value_not_in_revised"].sum()
            ),
            "agree_count": int(field_rows["agree"].sum()),
            "revised_exact_article_supported_mentions": exact_article_supported,
            "revised_exact_article_support_percentage": percent(
                exact_article_supported, total_mentions
            ),
            "revised_normalized_article_supported_mentions": normalized_article_supported,
            "revised_normalized_article_support_percentage": percent(
                normalized_article_supported, total_mentions
            ),
            "revised_unsupported_mentions": unsupported_mentions,
            "revised_unsupported_mention_percentage": percent(
                unsupported_mentions, total_mentions
            ),
            "records_with_unsupported_revised_mentions": int(
                (field_rows["revised_unsupported_mention_count"] > 0).sum()
            ),
            "records_with_normalized_duplicate_mentions": int(
                field_rows["revised_contains_normalized_duplicate_mentions"].sum()
            ),
        })
    return pd.DataFrame(rows)


def stable_audit_key(field: str, stratum: str, docid: str) -> str:
    value = f"{AUDIT_SELECTION_SEED}|{field}|{stratum}|{docid}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_manual_audit_candidates(
    comparison: pd.DataFrame,
    article_by_docid: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    comparison = comparison.copy()
    comparison["has_unsupported_revised_mention"] = (
        comparison["revised_unsupported_mention_count"] > 0
    )

    selected_strata: dict[tuple[str, str], set[str]] = defaultdict(set)
    population_counts: dict[str, dict[str, int]] = {field: {} for field in FIELDS}
    selected_counts: dict[str, dict[str, int]] = {field: {} for field in FIELDS}

    for field in FIELDS:
        field_rows = comparison[comparison["field"] == field]
        for stratum_name, flag_column in AUDIT_STRATA:
            eligible = field_rows[field_rows[flag_column]].copy()
            population_counts[field][stratum_name] = len(eligible)
            eligible["_selection_key"] = eligible["docid"].map(
                lambda docid: stable_audit_key(field, stratum_name, str(docid))
            )
            selected = eligible.sort_values(["_selection_key", "docid"]).head(
                AUDIT_QUOTA_PER_FIELD_PER_STRATUM
            )
            selected_counts[field][stratum_name] = len(selected)
            for docid in selected["docid"]:
                selected_strata[(str(docid), field)].add(stratum_name)

    candidate_rows: list[dict[str, Any]] = []
    comparison_by_key = {
        (str(row["docid"]), str(row["field"])): row
        for row in comparison.to_dict(orient="records")
    }
    priority = {name: index for index, (name, _) in enumerate(AUDIT_STRATA)}
    for key, strata in selected_strata.items():
        docid, field = key
        source = comparison_by_key[key]
        ordered_strata = sorted(strata, key=lambda name: priority[name])
        candidate_rows.append({
            "docid": docid,
            "field": field,
            "article_text": article_by_docid[docid],
            "original_force_value": source["original_force_value"],
            "revised_mentions": source["revised_mentions"],
            "revised_mention_count": source["revised_mention_count"],
            "unsupported_revised_mentions": source["unsupported_revised_mentions"],
            "selection_strata": json_cell(ordered_strata),
            "force_is_missing": source["force_is_missing"],
            "revised_list_is_empty": source["revised_list_is_empty"],
            "force_exact_matches_revised": source["force_exact_matches_revised"],
            "force_normalized_matches_revised": source["force_normalized_matches_revised"],
            "force_containment_matches_revised": source["force_containment_matches_revised"],
            "force_substantial_token_overlap_matches_revised": source[
                "force_substantial_token_overlap_matches_revised"
            ],
            "force_value_in_revised": source["force_value_in_revised"],
            "force_value_not_in_revised": source["force_value_not_in_revised"],
            "agree": source["agree"],
            "force_na_revised_empty": source["force_na_revised_empty"],
            "force_na_revised_nonempty": source["force_na_revised_nonempty"],
            "force_value_revised_empty": source["force_value_revised_empty"],
            "revised_multi_mention": source["revised_multi_mention"],
            "revised_contains_normalized_duplicate_mentions": source[
                "revised_contains_normalized_duplicate_mentions"
            ],
            "revised_exact_article_supported_mention_count": source[
                "revised_exact_article_supported_mention_count"
            ],
            "revised_normalized_article_supported_mention_count": source[
                "revised_normalized_article_supported_mention_count"
            ],
            "revised_unsupported_mention_count": source[
                "revised_unsupported_mention_count"
            ],
        })

    field_order = {field: index for index, field in enumerate(FIELDS)}
    candidate_rows.sort(
        key=lambda row: (
            field_order[row["field"]],
            min(priority[name] for name in json.loads(row["selection_strata"])),
            stable_audit_key(row["field"], row["selection_strata"], row["docid"]),
        )
    )
    audit = pd.DataFrame(candidate_rows)
    audit_summary = {
        "selection_method": (
            "Independent deterministic SHA-256 sampling within each field/stratum, "
            "followed by union of selected docid-field pairs."
        ),
        "selection_seed": AUDIT_SELECTION_SEED,
        "quota_per_field_per_stratum": AUDIT_QUOTA_PER_FIELD_PER_STRATUM,
        "population_counts": population_counts,
        "selected_before_union_counts": selected_counts,
        "unique_candidate_rows_after_union": len(audit),
    }
    return audit, audit_summary


def markdown_table(summary: pd.DataFrame, columns: list[tuple[str, str]]) -> list[str]:
    headers = [label for _, label in columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in summary.to_dict(orient="records"):
        values: list[str] = []
        for column, _ in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:,.2f}")
            elif isinstance(value, int):
                values.append(f"{value:,}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def build_readme() -> str:
    return "\n".join([
        "# Revised FORCE entity-only dataset v1",
        "",
        "This directory is a derived dataset-quality and annotation-analysis artifact built from the supervisor-provided `Training_Dataset_ver3.xlsx`. It is named `entity_only_v1` because the source workbook is already version 3.",
        "",
        "## Definition",
        "",
        "`revised_entity_only.csv` contains one row per supervisor-workbook record, in supervisor-workbook row order. Entity-list cells are compact JSON arrays. Mention strings, order, and duplicates are preserved exactly from `NER/entities`; lists are not collapsed to a primary target.",
        "",
        "Retained columns: `docid`, workbook `text` as `article_text`, top-level revised `event_type` as `revised_event_type`, and mention arrays for organization, product, cause, disease, number of people affected, location, and event trigger.",
        "",
        "Removed completely: `RE/relationships`, relationship triples, all NER/RE/ED reasoning, the raw `xml_output`, and every other free-text rationale. The output schema contains no relationship or reasoning columns.",
        "",
        "## Comparison semantics",
        "",
        "- Exact match is stripped, case-sensitive string equality.",
        "- Normalized match applies HTML unescaping, Unicode NFKC, case folding, apostrophe removal, punctuation-to-space conversion, and whitespace collapse.",
        "- Containment is normalized token-boundary phrase containment in either direction.",
        "- Substantial token overlap is a descriptive flag requiring token Jaccard >= 0.5 and at least two shared tokens. It is not an accuracy judgment.",
        "- `force_value_in_revised` is true when any exact, normalized, containment, or substantial-overlap check succeeds.",
        "- `force_value_not_in_revised` requires a populated FORCE value and a non-empty revised list with no reported match; populated-FORCE/empty-revised cases have their own flag.",
        "- `agree` is deliberately narrower: both sides empty, or a populated FORCE value normalized-matches a revised mention.",
        "- Article support uses literal substring first and normalized substring second. No fuzzy matching declares article support.",
        "",
        "## Rebuild",
        "",
        "From the repository root, run:",
        "",
        "```powershell",
        "python scripts/revised_force/build_entity_only_dataset.py",
        "```",
        "",
        "The script checks source hashes and lineage in `build_summary.json`. It creates no training data and runs no inference.",
        "",
    ])


def build_quality_report(
    build_summary: dict[str, Any],
    comparison_summary: pd.DataFrame,
    audit_summary: dict[str, Any],
) -> str:
    total_force_populated = int(comparison_summary["force_populated_count"].sum())
    total_revised_nonempty = int(comparison_summary["revised_nonempty_entity_list_count"].sum())
    all_fields_at_least_as_complete = all(
        comparison_summary["revised_nonempty_entity_list_count"]
        >= comparison_summary["force_populated_count"]
    )
    any_field_more_complete = any(
        comparison_summary["revised_nonempty_entity_list_count"]
        > comparison_summary["force_populated_count"]
    )
    if all_fields_at_least_as_complete and any_field_more_complete:
        completeness_claim = (
            "Supported for annotation coverage across all six fields: revised entity lists are "
            "at least as often populated in every field and more often populated in at least one."
        )
    elif total_revised_nonempty > total_force_populated:
        completeness_claim = (
            "Supported only in aggregate, not uniformly by field; field-level exceptions must be stated."
        )
    else:
        completeness_claim = "Not supported by the observed populated-record counts."

    unsupported_total = int(comparison_summary["revised_unsupported_mentions"].sum())
    multi_total = int(comparison_summary["revised_records_with_more_than_one_mention"].sum())
    force_not_found_total = int(comparison_summary["force_value_not_found_in_revised_count"].sum())
    placeholder_total = len(
        build_summary["entity_preservation"]["placeholder_mentions_preserved_and_flagged"]
    )
    text = build_summary["lineage"]["article_text_correspondence"]

    lines = [
        "# Revised FORCE Entity Annotation Dataset Quality Report",
        "",
        "This is dataset-quality and annotation analysis. No model training, inference, or model-error analysis was performed.",
        "",
        "## 1. Exact derived dataset definition",
        "",
        "One output row corresponds to one supervisor-workbook record. The article text and revised top-level event label are retained, and each NER type is stored as its original ordered JSON list of mention strings. Multiple mentions and duplicates are preserved; no primary entity is inferred and no FORCE flat target is replaced.",
        "",
        "## 2. What was removed",
        "",
        "All RE relationships/triples, NER reasoning, RE reasoning, ED reasoning, other rationale text, and raw XML were omitted. Output-schema validation found no relationship or reasoning columns.",
        "",
        "## 3. What was retained",
        "",
        "`docid`, supervisor-workbook article text, revised `event_type`, six requested entity-mention lists, and `event_trigger` mentions were retained. Mention text, order, and duplication match the parsed source arrays exactly.",
        "",
        "## 4. Dataset lineage verification",
        "",
        f"- Original FORCE rows: {build_summary['lineage']['original_force_records']:,}",
        f"- Supervisor workbook rows: {build_summary['lineage']['revised_source_records']:,}",
        f"- Unique docids in each source: {build_summary['lineage']['original_unique_docids']:,} / {build_summary['lineage']['revised_unique_docids']:,}",
        f"- Docid overlap: {build_summary['lineage']['docid_overlap_count']:,}; identical docid sets: {build_summary['lineage']['docid_sets_identical']}",
        f"- XML parse successes/failures: {build_summary['xml']['parse_success_count']:,} / {build_summary['xml']['parse_failure_count']:,}",
        f"- Embedded ED event vs top-level revised event mismatches: {build_summary['xml']['embedded_event_top_level_mismatch_count']:,}",
        f"- Event-label changes vs original FORCE: {build_summary['lineage']['event_label_change_count']:,}",
        f"- Article text exact matches: {text['exact_match_count']:,}; punctuation-insensitive normalized matches: {text['normalized_match_count']:,}; normalized mismatches: {text['normalized_mismatch_count']:,}",
        "",
        "The workbook article text is therefore not treated as byte-identical to FORCE. Mention support is measured against the supervisor-workbook text that accompanied the XML annotations.",
        "",
        "## 5. Per-field completeness comparison",
        "",
    ]
    lines.extend(markdown_table(comparison_summary, [
        ("field", "Field"),
        ("force_populated_count", "FORCE populated"),
        ("force_populated_percentage", "FORCE populated %"),
        ("revised_nonempty_entity_list_count", "Revised non-empty"),
        ("revised_populated_percentage", "Revised populated %"),
        ("revised_total_mentions", "Revised mentions"),
        ("revised_mean_mentions_per_record", "Mean mentions/record"),
        ("revised_median_mentions_per_record", "Median"),
    ]))
    lines.extend([
        "",
        "Lower missingness is coverage evidence only; it does not by itself establish accuracy or appropriateness.",
        "",
        "## 6. FORCE N/A -> revised populated counts",
        "",
    ])
    lines.extend(markdown_table(comparison_summary, [
        ("field", "Field"),
        ("force_na_revised_nonempty_count", "FORCE N/A, revised non-empty"),
    ]))
    lines.extend([
        "",
        "## 7. FORCE populated -> revised empty counts",
        "",
    ])
    lines.extend(markdown_table(comparison_summary, [
        ("field", "Field"),
        ("force_populated_revised_empty_count", "FORCE populated, revised empty"),
    ]))
    lines.extend([
        "",
        "## 8. Agreement with FORCE targets",
        "",
        "`Found` includes exact, normalized, normalized-containment, or the separately flagged substantial token-overlap condition. `Agree` is narrower: both empty, or normalized equality for a populated FORCE target.",
        "",
    ])
    lines.extend(markdown_table(comparison_summary, [
        ("field", "Field"),
        ("force_value_exact_match_count", "Raw exact"),
        ("force_value_normalized_match_count", "Normalized match"),
        ("force_value_found_in_revised_count", "FORCE value found"),
        ("force_value_not_found_in_revised_count", "FORCE value not found"),
        ("agree_count", "Agree"),
    ]))
    lines.extend([
        "",
        "Agreement with a FORCE target is correspondence evidence, not proof that either annotation is correct.",
        "",
        "## 9. Multi-mention ambiguity",
        "",
    ])
    lines.extend(markdown_table(comparison_summary, [
        ("field", "Field"),
        ("revised_records_with_more_than_one_mention", "Records with >1 mention"),
        ("revised_multiple_mention_frequency_percentage", "Multi-mention %"),
        ("records_with_normalized_duplicate_mentions", "Rows with normalized duplicates"),
    ]))
    lines.extend([
        "",
        f"Across field-record pairs there are {multi_total:,} multi-mention cases. These remain mention sets; the build makes no primary-entity decision.",
        "",
        "## 10. Article-support statistics",
        "",
        "Exact support is case-sensitive literal substring presence. Normalized support is punctuation/case-insensitive token-boundary phrase presence after the documented normalization. A mention is unsupported only when neither check succeeds. No fuzzy match is counted as support.",
        "",
    ])
    lines.extend(markdown_table(comparison_summary, [
        ("field", "Field"),
        ("revised_total_mentions", "Mentions"),
        ("revised_exact_article_supported_mentions", "Exact-supported"),
        ("revised_exact_article_support_percentage", "Exact-supported %"),
        ("revised_normalized_article_supported_mentions", "Normalized-supported"),
        ("revised_normalized_article_support_percentage", "Normalized-supported %"),
        ("revised_unsupported_mentions", "Unsupported"),
    ]))
    lines.extend([
        "",
        "## 11. Suspicious patterns",
        "",
        f"- {unsupported_total:,} mention instances are not normalized substrings of the supervisor-workbook article text.",
        f"- {force_not_found_total:,} populated FORCE field-values are not represented by the revised mention lists under any reported comparison condition.",
        f"- {multi_total:,} field-record pairs contain multiple mentions and may refer to secondary, historical, or contextually distinct entities.",
        f"- {text['normalized_mismatch_count']:,} article texts differ even after punctuation-insensitive normalization; their docids are listed in `build_summary.json` for lineage review.",
        f"- {placeholder_total:,} source entity mention uses a missing-value-like token such as `Unknown`; it is preserved and explicitly listed in `build_summary.json` rather than silently removed.",
        "- Normalized duplicate mention entries are retained rather than silently deduplicated and are counted in `comparison_summary.csv`.",
        "",
        "## 12. What still requires manual inspection",
        "",
        "Manual review is still required to determine relevance, boundary quality, primary-vs-secondary status, historical-vs-current context, and whether unsupported strings are harmless representation differences or annotation errors. The audit file uses independent deterministic sampling within each field and priority stratum.",
        "",
        f"Manual-audit candidate rows after union: {audit_summary['unique_candidate_rows_after_union']:,} (quota {audit_summary['quota_per_field_per_stratum']} per field/stratum before overlap).",
        "",
        "## 13. Claims supported by current evidence",
        "",
        f"- **Revised is more complete:** {completeness_claim}",
        "- **Revised is cleaner:** Not established. Parseability and article-substring support are useful structural checks, but accuracy, consistency, relevance, and appropriateness require manual adjudication, especially for multi-mention and disagreement cases.",
        "",
        "The two claims are intentionally separate: annotation coverage does not imply annotation quality.",
        "",
    ])
    return "\n".join(lines)


def verify_written_entity_dataset(
    path: Path,
    expected_entities_by_docid: dict[str, dict[str, list[str]]],
) -> dict[str, Any]:
    written = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(written.columns) != ENTITY_OUTPUT_COLUMNS:
        raise ValueError(f"Entity output schema differs: {list(written.columns)}")
    if len(written) != len(expected_entities_by_docid):
        raise ValueError("Entity output row count differs after writing")

    mention_list_mismatches: list[dict[str, str]] = []
    nested_structure_count = 0
    for row in written.to_dict(orient="records"):
        docid = normalize_docid(row["docid"])
        for field in ENTITY_FIELDS:
            output_mentions = json.loads(row[f"{field}_mentions"])
            source_mentions = expected_entities_by_docid[docid][field]
            if output_mentions != source_mentions:
                mention_list_mismatches.append({"docid": docid, "field": field})
            if not isinstance(output_mentions, list) or any(
                not isinstance(mention, str) for mention in output_mentions
            ):
                nested_structure_count += 1

    forbidden_columns = [
        column
        for column in written.columns
        if any(token in column.casefold() for token in ["relationship", "reasoning", "rationale", "xml_output"])
    ]
    if mention_list_mismatches or nested_structure_count or forbidden_columns:
        raise ValueError(
            "Written entity-only verification failed: "
            f"mention mismatches={len(mention_list_mismatches)}, "
            f"nested structures={nested_structure_count}, forbidden columns={forbidden_columns}"
        )
    return {
        "output_records": len(written),
        "output_columns": list(written.columns),
        "forbidden_relationship_reasoning_or_xml_columns": forbidden_columns,
        "mention_lists_differing_from_source_after_round_trip": len(mention_list_mismatches),
        "non_list_or_non_string_entity_cells_after_round_trip": nested_structure_count,
        "relationship_structures_present": False,
        "free_text_reasoning_present": False,
    }


def main() -> None:
    original = pd.read_csv(ORIGINAL_FORCE_PATH, dtype=str, keep_default_na=False)
    revised = pd.read_excel(REVISED_WORKBOOK_PATH, dtype=str)
    original["docid"] = original["docid"].map(normalize_docid)
    revised["docid"] = revised["docid"].map(normalize_docid)

    required_original_columns = {"docid", "text", "food_safety_event", *FIELDS}
    required_revised_columns = {"docid", "text", "event_type", "xml_output", *FIELDS}
    missing_original_columns = sorted(required_original_columns - set(original.columns))
    missing_revised_columns = sorted(required_revised_columns - set(revised.columns))
    if missing_original_columns or missing_revised_columns:
        raise ValueError(
            f"Missing source columns: FORCE={missing_original_columns}, revised={missing_revised_columns}"
        )
    if len(original) != EXPECTED_RECORDS or len(revised) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS} rows in each source; found FORCE={len(original)}, revised={len(revised)}"
        )
    if original["docid"].duplicated().any() or revised["docid"].duplicated().any():
        raise ValueError("Source data contains duplicate docids")

    original_ids = set(original["docid"])
    revised_ids = set(revised["docid"])
    overlap_ids = original_ids & revised_ids
    if original_ids != revised_ids:
        raise ValueError(
            f"Source docid sets differ; FORCE-only={len(original_ids - revised_ids)}, "
            f"revised-only={len(revised_ids - original_ids)}"
        )

    original_by_docid = original.set_index("docid").to_dict(orient="index")
    parsed_entities_by_docid: dict[str, dict[str, list[str]]] = {}
    embedded_events_by_docid: dict[str, str] = {}
    parse_failures: list[dict[str, str]] = []
    relationship_key_counts: Counter[str] = Counter()
    reasoning_present_counts: Counter[str] = Counter()

    for row in revised.to_dict(orient="records"):
        docid = row["docid"]
        try:
            entities, embedded_event, source_metadata = parse_xml_record(docid, row["xml_output"])
            parsed_entities_by_docid[docid] = entities
            embedded_events_by_docid[docid] = embedded_event
            relationship_key_counts.update(source_metadata["relationship_keys"])
            for section, present in source_metadata["reasoning_present"].items():
                reasoning_present_counts[section] += int(present)
        except Exception as exc:
            parse_failures.append({
                "docid": docid,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

    if parse_failures:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        failure_summary = {
            "build_status": "failed_before_dataset_write",
            "reason": "Malformed XML/entity records were found; no partial dataset was written.",
            "parse_failures": parse_failures,
        }
        BUILD_SUMMARY_PATH.write_text(
            json.dumps(failure_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        raise ValueError(f"Found {len(parse_failures)} malformed XML/entity records")

    embedded_event_mismatches = [
        row["docid"]
        for row in revised.to_dict(orient="records")
        if embedded_events_by_docid[row["docid"]] != text_value(row["event_type"])
    ]
    if embedded_event_mismatches:
        raise ValueError(
            f"Embedded ED event differs from top-level revised event for {len(embedded_event_mismatches)} rows"
        )

    article_exact_mismatch_docids: list[str] = []
    article_normalized_mismatch_docids: list[str] = []
    top_level_field_correspondence: dict[str, dict[str, int]] = {}
    event_change_docids: list[str] = []
    for row in revised.to_dict(orient="records"):
        docid = row["docid"]
        original_row = original_by_docid[docid]
        if text_value(original_row["text"]) != text_value(row["text"]):
            article_exact_mismatch_docids.append(docid)
        if normalize_lineage_text(original_row["text"]) != normalize_lineage_text(row["text"]):
            article_normalized_mismatch_docids.append(docid)
        if text_value(original_row["food_safety_event"]) != text_value(row["event_type"]):
            event_change_docids.append(docid)

    for field in FIELDS:
        raw_differences = 0
        missing_aware_normalized_differences = 0
        for row in revised.to_dict(orient="records"):
            original_value = original_by_docid[row["docid"]][field]
            revised_value = row[field]
            raw_differences += text_value(original_value) != text_value(revised_value)
            missing_aware_normalized_differences += (
                normalized_target(original_value) != normalized_target(revised_value)
            )
        top_level_field_correspondence[field] = {
            "raw_storage_differences": raw_differences,
            "missing_aware_normalized_differences": missing_aware_normalized_differences,
        }

    if len(event_change_docids) != EXPECTED_EVENT_CHANGES:
        raise ValueError(
            f"Expected {EXPECTED_EVENT_CHANGES} revised event labels, found {len(event_change_docids)}"
        )
    if any(
        values["missing_aware_normalized_differences"]
        for values in top_level_field_correspondence.values()
    ):
        raise ValueError(
            "The six revised top-level extraction fields are not equivalent to original FORCE"
        )

    entity_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    article_by_docid: dict[str, str] = {}
    mention_inventory: dict[str, Counter[str]] = {
        field: Counter() for field in ENTITY_FIELDS
    }
    placeholder_mentions: list[dict[str, str]] = []

    for row in revised.to_dict(orient="records"):
        docid = row["docid"]
        article_text = text_value(row["text"])
        article_by_docid[docid] = article_text
        entities = parsed_entities_by_docid[docid]
        entity_row: dict[str, Any] = {
            "docid": docid,
            "article_text": article_text,
            "revised_event_type": text_value(row["event_type"]),
        }
        for field in ENTITY_FIELDS:
            mentions = entities[field]
            entity_row[f"{field}_mentions"] = json_cell(mentions)
            mention_inventory[field]["total_mentions"] += len(mentions)
            mention_inventory[field]["nonempty_records"] += bool(mentions)
            mention_inventory[field]["multi_mention_records"] += len(mentions) > 1
            mention_inventory[field]["normalized_duplicate_records"] += (
                len(mentions) > len({normalize_text(mention) for mention in mentions})
            )
            for mention in mentions:
                if is_missing(mention):
                    placeholder_mentions.append({
                        "docid": docid,
                        "field": field,
                        "mention": mention,
                    })
        entity_rows.append(entity_row)

        original_row = original_by_docid[docid]
        for field in FIELDS:
            comparison_row = {"docid": docid, "field": field}
            comparison_row.update(
                mention_comparison(original_row[field], entities[field], article_text)
            )
            comparison_rows.append(comparison_row)

    entity_only = pd.DataFrame(entity_rows, columns=ENTITY_OUTPUT_COLUMNS)
    comparison = pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)
    comparison_summary = build_comparison_summary(comparison)
    audit, audit_summary = build_manual_audit_candidates(comparison, article_by_docid)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    entity_only.to_csv(ENTITY_ONLY_PATH, index=False, encoding="utf-8", lineterminator="\n")
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8", lineterminator="\n")
    comparison_summary.to_csv(
        COMPARISON_SUMMARY_PATH, index=False, encoding="utf-8", lineterminator="\n"
    )
    audit.to_csv(AUDIT_PATH, index=False, encoding="utf-8", lineterminator="\n")
    README_PATH.write_text(build_readme(), encoding="utf-8")

    output_verification = verify_written_entity_dataset(
        ENTITY_ONLY_PATH, parsed_entities_by_docid
    )
    build_summary: dict[str, Any] = {
        "build_status": "passed",
        "dataset_name": "revised_force/entity_only_v1",
        "dataset_definition": (
            "Relationship-free, reasoning-free ordered entity mention lists from "
            "Training_Dataset_ver3.xlsx, with workbook article text and revised event type."
        ),
        "sources": {
            "original_force": {
                "path": str(ORIGINAL_FORCE_PATH.relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(ORIGINAL_FORCE_PATH),
            },
            "revised_workbook": {
                "path": str(REVISED_WORKBOOK_PATH.relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(REVISED_WORKBOOK_PATH),
            },
        },
        "lineage": {
            "expected_records_per_source": EXPECTED_RECORDS,
            "original_force_records": len(original),
            "revised_source_records": len(revised),
            "original_unique_docids": original["docid"].nunique(),
            "revised_unique_docids": revised["docid"].nunique(),
            "docid_overlap_count": len(overlap_ids),
            "docid_sets_identical": original_ids == revised_ids,
            "article_text_correspondence": {
                "comparison_definition": (
                    "Exact stripped text and secondary Unicode-NFKC/casefold/alphanumeric/whitespace normalization."
                ),
                "exact_match_count": len(revised) - len(article_exact_mismatch_docids),
                "exact_mismatch_count": len(article_exact_mismatch_docids),
                "normalized_match_count": len(revised) - len(article_normalized_mismatch_docids),
                "normalized_mismatch_count": len(article_normalized_mismatch_docids),
                "normalized_mismatch_docids": article_normalized_mismatch_docids,
            },
            "event_label_change_count": len(event_change_docids),
            "event_label_change_docids": event_change_docids,
            "top_level_extraction_field_correspondence": top_level_field_correspondence,
        },
        "xml": {
            "parse_success_count": len(parsed_entities_by_docid),
            "parse_failure_count": len(parse_failures),
            "parse_failures": parse_failures,
            "expected_entity_fields": ENTITY_FIELDS,
            "relationship_keys_observed_in_source_and_removed": dict(relationship_key_counts),
            "source_records_with_reasoning_by_section_removed": dict(reasoning_present_counts),
            "embedded_event_top_level_mismatch_count": len(embedded_event_mismatches),
            "embedded_event_top_level_mismatch_docids": embedded_event_mismatches,
        },
        "entity_preservation": {
            "policy": "Preserve mention strings, list order, and duplicate entries exactly.",
            "placeholder_mentions_preserved_and_flagged": placeholder_mentions,
            "inventory": {field: dict(counts) for field, counts in mention_inventory.items()},
        },
        "output_verification": output_verification,
        "comparison": {
            "field_record_rows": len(comparison),
            "fields": FIELDS,
            "article_support_definition": (
                "Case-sensitive literal substring, followed by normalized token-boundary phrase containment. "
                "Unsupported means neither check succeeds; no fuzzy matching is counted as article support."
            ),
            "substantial_overlap_definition": (
                "Token Jaccard >= 0.5 with at least two shared normalized tokens; descriptive only."
            ),
        },
        "manual_audit": audit_summary,
        "outputs": [
            str(path.relative_to(PROJECT_ROOT))
            for path in [
                ENTITY_ONLY_PATH,
                BUILD_SUMMARY_PATH,
                README_PATH,
                COMPARISON_PATH,
                COMPARISON_SUMMARY_PATH,
                AUDIT_PATH,
                QUALITY_REPORT_PATH,
            ]
        ],
        "prohibited_actions_confirmation": {
            "model_training_run": False,
            "inference_run": False,
            "sbatch_submitted": False,
            "source_files_modified": False,
        },
    }
    QUALITY_REPORT_PATH.write_text(
        build_quality_report(build_summary, comparison_summary, audit_summary),
        encoding="utf-8",
    )
    BUILD_SUMMARY_PATH.write_text(
        json.dumps(build_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "build_status": build_summary["build_status"],
        "entity_only_rows": len(entity_only),
        "comparison_rows": len(comparison),
        "manual_audit_rows": len(audit),
        "xml_parse_failures": len(parse_failures),
        "output_dir": str(OUTPUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
