"""Prepare deterministic evidence for unresolved FORCE Cleaned V1 reviews.

This Stage 3.5 script is deliberately read-only with respect to the official
source data and the existing Cleaned V1 dataset. It creates only:

* a detailed Markdown manual-review report; and
* a compact projection of the existing Stage 3 change log.

It does not decide annotation correctness or modify labels, article text, or
row inclusion. All evidence classifications use disclosed literal rules.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import html
import os
import re
from pathlib import Path
from typing import Any, Iterable

try:
    from . import audit_force_dataset as audit
    from . import clean_force_dataset as clean
except ImportError:
    import audit_force_dataset as audit
    import clean_force_dataset as clean


SCRIPT_VERSION = "1.0.0"
DEFAULT_REPORT_PATH = (
    audit.PROJECT_ROOT
    / "outputs"
    / "data_cleaning"
    / "force_v1"
    / "manual_review_detailed.md"
)
DEFAULT_CLEAN_DIR = audit.PROJECT_ROOT / "data" / "cleaned" / "force_v1"
DEFAULT_COMPACT_LOG_PATH = DEFAULT_CLEAN_DIR / "change_log_compact.csv"
FULL_CHANGE_LOG_PATH = DEFAULT_CLEAN_DIR / "change_log.csv"

SINGLE_CASES = [
    ("train", os.environ["FORCE_CASE_013"], "Potential unusable/scraping record"),
    ("train", os.environ["FORCE_CASE_007"], "Potential unusable/scraping record"),
    ("train", os.environ["FORCE_CASE_021"], 'Noncanonical cause value: "Unknown"'),
    ("train", os.environ["FORCE_CASE_022"], 'Noncanonical cause value: "Unknown"'),
    ("train", os.environ["FORCE_CASE_023"], 'Noncanonical cause value: "Unknown"'),
]

PAIR_CASES = [
    (("train", os.environ["FORCE_CASE_019"]), ("train", os.environ["FORCE_CASE_020"])),
    (("train", os.environ["FORCE_CASE_009"]), ("train", os.environ["FORCE_CASE_015"])),
    (("train", os.environ["FORCE_CASE_009"]), ("train", os.environ["FORCE_CASE_024"])),
    (("train", os.environ["FORCE_CASE_009"]), ("train", os.environ["FORCE_CASE_010"])),
    (("train", os.environ["FORCE_CASE_015"]), ("validation", os.environ["FORCE_CASE_016"])),
    (("train", os.environ["FORCE_CASE_024"]), ("validation", os.environ["FORCE_CASE_016"])),
    (("train", os.environ["FORCE_CASE_010"]), ("validation", os.environ["FORCE_CASE_016"])),
    (("train", os.environ["FORCE_CASE_017"]), ("train", os.environ["FORCE_CASE_018"])),
]

COMPACT_LOG_COLUMNS = [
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

PROTECTED_CLEANED_FILES = [
    DEFAULT_CLEAN_DIR / "train_clean.csv",
    DEFAULT_CLEAN_DIR / "validation_clean.csv",
    DEFAULT_CLEAN_DIR / "test_clean.csv",
    DEFAULT_CLEAN_DIR / "change_log.csv",
    DEFAULT_CLEAN_DIR / "manual_review.csv",
    DEFAULT_CLEAN_DIR / "cleaning_summary.json",
    DEFAULT_CLEAN_DIR / "README.md",
]

SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")
UNKNOWN_LANGUAGE_RE = re.compile(
    r"(?i)\b(?:unknown|undetermined|unidentified)\b|"
    r"\bunable to determine\b|"
    r"\b(?:not|has not|have not|had not) (?:yet )?(?:been )?"
    r"(?:known|determined|identified)\b|"
    r"\bmore information is needed to identify\b"
)
UNKNOWN_SUBJECT_RE = re.compile(
    r"(?i)\b(?:source|cause|origin|responsible|investigation)\b"
)

FIELD_KEYWORDS = {
    "food_safety_event": re.compile(
        r"(?i)\b(?:outbreak|recall|recalled|illness|illnesses|sickened|cases?|"
        r"hospitali[sz]|deaths?|foodborne)\b"
    ),
    "organization": re.compile(
        r"(?i)\b(?:company|restaurant|agency|department|officials?|producer|"
        r"manufacturer|distributor|retailer)\b"
    ),
    "product": re.compile(
        r"(?i)\b(?:product|food|sold|distributed|package|packages|lot|lots)\b"
    ),
    "cause": re.compile(
        r"(?i)\b(?:cause|source|contaminat|pathogen|bacteria|virus|toxin|"
        r"salmonella|listeria|coli|cyclospora|hepatitis|norovirus)\b"
    ),
    "disease": re.compile(
        r"(?i)\b(?:disease|infection|symptoms?|diagnos|illness|illnesses)\b"
    ),
    "number_of_people_affected": re.compile(
        r"(?i)(?:\b\d[\d,]*\b|\b(?:people|persons?|patients?|cases?|illnesses|"
        r"sickened|hospitali[sz]|deaths?)\b)"
    ),
    "location": re.compile(
        r"(?i)\b(?:state|states|county|city|nationwide|country|region|district|"
        r"province|located|location)\b"
    ),
}

GENERIC_ANNOTATION_TOKENS = {
    "contamination",
    "infection",
    "outbreak",
    "illness",
    "illnesses",
    "disease",
    "recall",
    "recalled",
    "product",
    "products",
    "case",
    "cases",
}
EVENT_BEARING_CHANGE_RE = re.compile(
    r"(?i)\b(?:outbreak|recall|recalled|illness|illnesses|sickened|cases?|"
    r"hospitali[sz]|deaths?|foodborne)\b"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--compact-log-path", type=Path, default=DEFAULT_COMPACT_LOG_PATH
    )
    return parser.parse_args()


def sha256_existing(paths: Iterable[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required existing Stage 3 file is missing: {path}")
        hashes[str(path.resolve())] = audit.sha256_file(path)
    return hashes


def atomic_write_csv(
    path: Path, rows: list[dict[str, str]], columns: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_compact_change_log(full_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    compact_rows: list[dict[str, str]] = []
    for row in full_rows:
        is_large_text_transformation = row["field"] == "text"
        compact_rows.append(
            {
                "change_id": row["change_id"],
                "docid": row["docid"],
                "split": row["split"],
                "source_row_number": row["source_row_number"],
                "field": row["field"],
                "change_type": row["change_type"],
                "reason": row["reason"],
                "method": row["method"],
                "automatic_or_manual": row["automatic_or_manual"],
                # Full article bodies already exist in text_original/text_clean.
                "old_value": "" if is_large_text_transformation else row["old_value"],
                "new_value": "" if is_large_text_transformation else row["new_value"],
                "related_docids": row["related_docids"],
            }
        )
    return compact_rows


def validate_compact_log(
    full_rows: list[dict[str, str]], compact_rows: list[dict[str, str]]
) -> None:
    if len(full_rows) != len(compact_rows):
        raise AssertionError("Compact log row count differs from the full change log.")
    for full, compact in zip(full_rows, compact_rows):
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
                raise AssertionError(
                    f"Compact log changed {field} for {full['change_id']}."
                )
        if full["field"] == "text":
            if compact["old_value"] or compact["new_value"]:
                raise AssertionError("Article bodies were retained in compact text rows.")
        elif (
            full["old_value"] != compact["old_value"]
            or full["new_value"] != compact["new_value"]
        ):
            raise AssertionError(
                f"Useful old/new values changed for {full['change_id']}."
            )


def markdown_cell(value: Any) -> str:
    text = str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def inline_code(value: Any) -> str:
    text = str(value)
    delimiter = "``" if "`" in text else "`"
    return f"{delimiter}{text}{delimiter}"


def article_table(
    row_a: dict[str, Any], row_b: dict[str, Any] | None = None
) -> str:
    if row_b is None:
        return (
            '<table style="table-layout: fixed; width: 100%;">\n'
            "<tr><th>Original text</th><th>Cleaned text</th></tr>\n"
            '<tr><td style="vertical-align: top; width: 50%;"><pre '
            'style="white-space: pre-wrap; word-break: break-word;">'
            f"{html.escape(row_a['text_original'])}</pre></td>"
            '<td style="vertical-align: top; width: 50%;"><pre '
            'style="white-space: pre-wrap; word-break: break-word;">'
            f"{html.escape(row_a['text_clean'])}</pre></td></tr>\n</table>"
        )
    return (
        '<table style="table-layout: fixed; width: 100%;">\n'
        "<tr><th>Version</th><th>Document A</th><th>Document B</th></tr>\n"
        '<tr><th>Original</th><td style="vertical-align: top; width: 46%;"><pre '
        'style="white-space: pre-wrap; word-break: break-word;">'
        f"{html.escape(row_a['text_original'])}</pre></td>"
        '<td style="vertical-align: top; width: 46%;"><pre '
        'style="white-space: pre-wrap; word-break: break-word;">'
        f"{html.escape(row_b['text_original'])}</pre></td></tr>\n"
        '<tr><th>Cleaned</th><td style="vertical-align: top;"><pre '
        'style="white-space: pre-wrap; word-break: break-word;">'
        f"{html.escape(row_a['text_clean'])}</pre></td>"
        '<td style="vertical-align: top;"><pre '
        'style="white-space: pre-wrap; word-break: break-word;">'
        f"{html.escape(row_b['text_clean'])}</pre></td></tr>\n</table>"
    )


def annotation_table(
    row_a: dict[str, Any], row_b: dict[str, Any] | None = None
) -> str:
    if row_b is None:
        lines = ["| Annotation field | Value |", "|---|---|"]
        for field in audit.LABEL_COLUMNS:
            lines.append(f"| {field} | {markdown_cell(row_a[field])} |")
        return "\n".join(lines)

    differing = {
        field for field in audit.LABEL_COLUMNS if row_a[field] != row_b[field]
    }
    lines = [
        "| Annotation field | Document A | Document B | Result |",
        "|---|---|---|---|",
    ]
    for field in audit.LABEL_COLUMNS:
        left = markdown_cell(row_a[field])
        right = markdown_cell(row_b[field])
        if field in differing:
            left = f"**{left}**"
            right = f"**{right}**"
            result = "**DIFFERS**"
        else:
            result = "same"
        lines.append(f"| {field} | {left} | {right} | {result} |")
    return "\n".join(lines)


def split_sentences(text: str) -> list[str]:
    return [piece.strip() for piece in SENTENCE_BOUNDARY_RE.split(text) if piece.strip()]


def unknown_evidence(text: str) -> list[str]:
    matches = []
    for sentence in split_sentences(text):
        if UNKNOWN_LANGUAGE_RE.search(sentence) and UNKNOWN_SUBJECT_RE.search(sentence):
            matches.append(sentence)
    return matches


def normalize_for_literal(value: str) -> str:
    return audit.comparison_normalize(value)


def literal_value_found(value: str, text: str) -> bool | None:
    if audit.is_missing_like(value):
        return None
    normalized_value = normalize_for_literal(value)
    return bool(normalized_value) and normalized_value in audit.comparison_normalize(text)


def annotation_anchor(value: str) -> str:
    """Return a conservative content anchor for a non-missing annotation.

    Generic annotation suffixes are removed only when at least one more specific
    token remains. For example, ``E. coli contamination`` becomes ``e coli``.
    """
    if audit.is_missing_like(value):
        return ""
    tokens = re.findall(r"(?u)\b\w+\b", normalize_for_literal(value))
    specific = [token for token in tokens if token not in GENERIC_ANNOTATION_TOKENS]
    return " ".join(specific if specific else tokens)


def anchor_found(value: str, text: str) -> bool | None:
    anchor = annotation_anchor(value)
    if not anchor:
        return None
    anchor_tokens = re.findall(r"(?u)\b\w+\b", anchor)
    text_tokens = re.findall(r"(?u)\b\w+\b", audit.comparison_normalize(text))
    width = len(anchor_tokens)
    return any(
        text_tokens[index : index + width] == anchor_tokens
        for index in range(len(text_tokens) - width + 1)
    )


def yes_no_na(value: bool | None) -> str:
    if value is None:
        return "not applicable (missing-like annotation)"
    return "yes" if value else "no"


def relevant_passages(field: str, text: str, values: tuple[str, str]) -> list[str]:
    normalized_values = [
        normalize_for_literal(value)
        for value in values
        if not audit.is_missing_like(value) and normalize_for_literal(value)
    ]
    passages = []
    for sentence in split_sentences(text):
        normalized_sentence = audit.comparison_normalize(sentence)
        value_hit = any(value in normalized_sentence for value in normalized_values)
        keyword_hit = bool(FIELD_KEYWORDS[field].search(sentence))
        if value_hit or keyword_hit:
            passages.append(sentence)
    return passages


def normalized_passage_set(passages: list[str]) -> set[str]:
    return {audit.comparison_normalize(passage) for passage in passages}


def changed_core_text(text_a: str, text_b: str) -> str:
    tokens_a = text_a.split()
    tokens_b = text_b.split()
    matcher = difflib.SequenceMatcher(a=tokens_a, b=tokens_b, autojunk=False)
    changed_tokens: list[str] = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag != "equal":
            changed_tokens.extend(tokens_a[a1:a2])
            changed_tokens.extend(tokens_b[b1:b2])
    return " ".join(changed_tokens)


def field_evidence_assessment(
    field: str,
    row_a: dict[str, Any],
    row_b: dict[str, Any],
) -> tuple[str, list[str], list[str]]:
    value_a = row_a[field]
    value_b = row_b[field]
    passages_a = relevant_passages(
        field, row_a["text_original"], (value_a, value_b)
    )
    passages_b = relevant_passages(
        field, row_b["text_original"], (value_a, value_b)
    )
    text_a = audit.comparison_normalize(row_a["text_original"])
    text_b = audit.comparison_normalize(row_b["text_original"])
    anchor_a_own = anchor_found(value_a, row_a["text_original"])
    anchor_a_cross = anchor_found(value_a, row_b["text_original"])
    anchor_b_own = anchor_found(value_b, row_b["text_original"])
    anchor_b_cross = anchor_found(value_b, row_a["text_original"])
    shared_anchor = (
        (anchor_a_own is True and anchor_a_cross is True)
        or (anchor_b_own is True and anchor_b_cross is True)
    )
    own_only_anchor = (
        (anchor_a_own is True and anchor_a_cross is False)
        or (anchor_b_own is True and anchor_b_cross is False)
    )

    if text_a == text_b:
        result = (
            "Relevant source text is Stage-2 comparison-normalized identical while "
            "the labels differ. Flag as a possible annotation inconsistency for "
            "human decision; this is not an automatic error finding."
        )
    elif field == "food_safety_event" and not EVENT_BEARING_CHANGE_RE.search(
        changed_core_text(row_a["text_original"], row_b["text_original"])
    ):
        result = (
            "The changed token spans do not add or remove event-bearing facts under "
            "the fixed event keyword rule. The relevant event content is effectively "
            "shared while the labels differ. Flag as a possible annotation inconsistency "
            "for human decision; this is not an automatic error finding."
        )
    elif own_only_anchor:
        result = (
            "At least one distinct non-missing annotation anchor appears only in its "
            "own article. The changed annotation is plausibly explained by "
            "a factual article difference, but correctness still requires human review."
        )
    elif shared_anchor:
        result = (
            "The disputed non-missing annotation anchor appears in both articles. "
            "Incidental article differences do not explain why that shared evidence is "
            "labelled differently. Flag as a possible annotation inconsistency for human "
            "decision; this is not an automatic error finding."
        )
    elif normalized_passage_set(passages_a) == normalized_passage_set(passages_b):
        result = (
            "The field-relevant passages are effectively identical while the labels "
            "differ. Flag as a possible annotation inconsistency for human decision; "
            "this is not an automatic error finding."
        )
    elif normalized_passage_set(passages_a) != normalized_passage_set(passages_b):
        result = (
            "The articles contain different field-relevant passages. This is a "
            "plausible factual explanation candidate for the changed annotation, "
            "not a correctness decision."
        )
    else:
        result = (
            "The disclosed literal checks are inconclusive. Human comparison of the "
            "full text and diff is required."
        )
    return result, passages_a[:4], passages_b[:4]


def token_diff(text_a: str, text_b: str, max_blocks: int = 16) -> tuple[list[str], int]:
    tokens_a = text_a.split()
    tokens_b = text_b.split()
    matcher = difflib.SequenceMatcher(a=tokens_a, b=tokens_b, autojunk=False)
    changed = [opcode for opcode in matcher.get_opcodes() if opcode[0] != "equal"]
    lines: list[str] = []
    context = 12
    for number, (tag, a1, a2, b1, b2) in enumerate(changed[:max_blocks], start=1):
        a_start = max(0, a1 - context)
        a_end = min(len(tokens_a), a2 + context)
        b_start = max(0, b1 - context)
        b_end = min(len(tokens_b), b2 + context)
        a_snippet = " ".join(tokens_a[a_start:a_end]) or "∅"
        b_snippet = " ".join(tokens_b[b_start:b_end]) or "∅"
        lines.extend(
            [
                f"{number}. `{tag}`",
                f"   - A: {a_snippet}",
                f"   - B: {b_snippet}",
            ]
        )
    return lines, max(0, len(changed) - max_blocks)


def status_for(
    key: tuple[str, str],
    included: dict[str, set[str]],
    exclusions: dict[tuple[str, str], dict[str, str]],
) -> str:
    split, docid = key
    if docid in included[split]:
        return f"Included in Cleaned V1 `{split}_clean.csv`"
    exclusion = exclusions.get(key)
    if exclusion:
        return (
            "Excluded from Cleaned V1 — "
            f"{exclusion['change_type']}: {exclusion['reason']}"
        )
    return "Not present in the current cleaned split; no exclusion log entry found"


def blockquote(passages: list[str]) -> str:
    if not passages:
        return "> No matching passage found by the disclosed literal rule."
    return "\n\n".join(f"> {passage}" for passage in passages)


def single_case_section(
    key: tuple[str, str],
    issue: str,
    row: dict[str, Any],
    status: str,
) -> str:
    split, docid = key
    lines = [
        f"### {split} docid {docid}",
        "",
        f"- Current status: {status}",
        f"- Issue detected: {issue}",
    ]
    if docid == os.environ["FORCE_CASE_013"]:
        only_boilerplate = not row["text_clean"].strip()
        lines.extend(
            [
                "- Why review is required: the source contains no substantive article "
                "after the approved subscription-footer removal, so a human must decide "
                "whether the row itself is usable.",
                "- Specific question — is the entire source only subscription boilerplate? "
                f"**{'Yes' if only_boilerplate else 'No'}**. The Stage 3 deterministic "
                "cleaner removes the whole source and leaves an empty cleaned text.",
                "- Is there textual evidence supporting the annotations? **No substantive "
                "factual evidence.** The boilerplate contains no event, organization, "
                "product, cause, disease, affected-count, or location facts. The `N/A` "
                "values are consistent with absence, but are not positively supported by "
                "article evidence; `Neither` cannot be independently verified from an article.",
            ]
        )
    elif docid == os.environ["FORCE_CASE_007"]:
        only_domain = row["text_original"].strip().casefold() == "www.foodsafetynews.com"
        lines.extend(
            [
                "- Why review is required: the source is only a bare website domain and "
                "contains no substantive article, so a human must decide whether the row "
                "itself is usable.",
                "- Specific question — is the entire source only "
                f"`www.foodsafetynews.com`? **{'Yes' if only_domain else 'No'}**.",
                "- Is there textual evidence supporting the annotations? **No substantive "
                "factual evidence.** The domain contains no event or extraction facts. "
                "The `N/A` values are consistent with absence, but are not positively "
                "supported by article evidence; `Neither` cannot be independently verified "
                "from an article.",
            ]
        )
    else:
        evidence = unknown_evidence(row["text_original"])
        if evidence:
            conclusion = (
                "**Explicit unknown/undetermined language is present.** Under the disclosed "
                "literal rule, `Unknown` is not acting only as an unsupported missing-value "
                "placeholder in this row. This does not normalize or approve the label."
            )
        else:
            conclusion = (
                "**No explicit unknown/undetermined language was found by the disclosed "
                "literal rule.** `Unknown` may be acting as a missing-value placeholder; "
                "human review is required."
            )
        lines.extend(
            [
                "- Why review is required: `Unknown` is a noncanonical cause value and "
                "Stage 3 intentionally preserved it pending a human decision.",
                f"- Evidence result: {conclusion}",
                "",
                "Relevant nearby source sentence(s):",
                "",
                blockquote(evidence),
            ]
        )
    lines.extend(
        [
            "",
            "Annotations:",
            "",
            annotation_table(row),
            "",
            "Original and cleaned article text:",
            "",
            article_table(row),
        ]
    )
    return "\n".join(lines)


def pair_section(
    number: int,
    key_a: tuple[str, str],
    key_b: tuple[str, str],
    row_a: dict[str, Any],
    row_b: dict[str, Any],
    pair: dict[str, Any],
    status_a: str,
    status_b: str,
) -> str:
    differing = [
        field for field in audit.LABEL_COLUMNS if row_a[field] != row_b[field]
    ]
    score = float(pair["word_5_shingle_jaccard"])
    lines = [
        f"### Pair {number}: {key_a[0]} {key_a[1]} ↔ {key_b[0]} {key_b[1]}",
        "",
        "| Item | Document A | Document B |",
        "|---|---|---|",
        f"| docid | {key_a[1]} | {key_b[1]} |",
        f"| split | {key_a[0]} | {key_b[0]} |",
        f"| current status | {markdown_cell(status_a)} | {markdown_cell(status_b)} |",
        f"| word-5-shingle Jaccard similarity | {score:.6f} | {score:.6f} |",
        "",
        "Differing annotation fields: "
        + ", ".join(f"**{field}**" for field in differing),
        "",
        annotation_table(row_a, row_b),
        "",
        "#### Deterministic field-evidence assessment",
        "",
        "These statements are evidence flags, not correctness decisions.",
    ]
    for field in differing:
        assessment, passages_a, passages_b = field_evidence_assessment(
            field, row_a, row_b
        )
        lines.extend(
            [
                "",
                f"**{field}**",
                "",
                f"- A label appears literally in A: {yes_no_na(literal_value_found(row_a[field], row_a['text_original']))}",
                f"- B label appears literally in B: {yes_no_na(literal_value_found(row_b[field], row_b['text_original']))}",
                f"- A annotation anchor in A / B: {yes_no_na(anchor_found(row_a[field], row_a['text_original']))} / {yes_no_na(anchor_found(row_a[field], row_b['text_original']))}",
                f"- B annotation anchor in B / A: {yes_no_na(anchor_found(row_b[field], row_b['text_original']))} / {yes_no_na(anchor_found(row_b[field], row_a['text_original']))}",
                f"- Assessment: {assessment}",
                "- A field-relevant passage(s):",
                "",
                blockquote(passages_a),
                "",
                "- B field-relevant passage(s):",
                "",
                blockquote(passages_b),
            ]
        )

    diff_lines, omitted = token_diff(row_a["text_original"], row_b["text_original"])
    lines.extend(
        [
            "",
            "#### Concise textual diff / differing passages",
            "",
        ]
    )
    if diff_lines:
        lines.extend(diff_lines)
        if omitted:
            lines.append(f"\n{omitted} additional small diff block(s) omitted for compactness.")
    else:
        lines.append("No whitespace-token differences; the original texts are identical.")
    lines.extend(
        [
            "",
            "#### Full original and cleaned text, side by side",
            "",
            article_table(row_a, row_b),
        ]
    )
    return "\n".join(lines)


def report_text(
    lookup: dict[tuple[str, str], dict[str, Any]],
    included: dict[str, set[str]],
    exclusions: dict[tuple[str, str], dict[str, str]],
    near_lookup: dict[frozenset[tuple[str, str]], dict[str, Any]],
    compact_size: int,
    full_size: int,
    change_count: int,
) -> str:
    lines = [
        "# FORCE Cleaned V1 — Stage 3.5 detailed manual review",
        "",
        "> Evidence-preparation artifact only. No label, article text, row inclusion, "
        "> or Cleaned V1 dataset file was modified. No LLM judgment was used to decide "
        "> annotation correctness.",
        "",
        "## How to read this report",
        "",
        "- Current inclusion status is read from the existing `train_clean.csv`, "
        "`validation_clean.csv`, and `test_clean.csv`; exclusion explanations are "
        "read from the existing full `change_log.csv`.",
        "- Similarity is the Stage 2 comparison-normalized word-5-shingle Jaccard score.",
        "- Annotation support checks are literal, case/whitespace/punctuation-normalized "
        "substring checks. Missing-like values such as `N/A` are not treated as literal "
        "article claims.",
        "- Annotation anchors remove only generic suffixes when a more specific token "
        "remains (for example, `E. coli contamination` → `e coli`). This checks whether "
        "the disputed factual core is shared across both articles.",
        "- Field-relevant passages are selected by fixed field keywords and literal "
        "annotation values. A “plausible explanation candidate” means only that the "
        "articles differ in relevant evidence; it does not establish which label is correct.",
        "- “Possible annotation inconsistency” is a human-review flag when relevant text "
        "is effectively identical but labels differ; it is not an automatic error finding.",
        "",
        "## Review index and current status",
        "",
        "| Case | Current status |",
        "|---|---|",
    ]
    for split, docid, issue in SINGLE_CASES:
        status = status_for((split, docid), included, exclusions)
        lines.append(
            f"| {split} {docid} — {markdown_cell(issue)} | {markdown_cell(status)} |"
        )
    for key_a, key_b in PAIR_CASES:
        lines.append(
            f"| {key_a[0]} {key_a[1]} ↔ {key_b[0]} {key_b[1]} | "
            f"A: {markdown_cell(status_for(key_a, included, exclusions))}<br>"
            f"B: {markdown_cell(status_for(key_b, included, exclusions))} |"
        )

    lines.extend(["", "## A–B. Single-document cases", ""])
    for split, docid, issue in SINGLE_CASES:
        key = (split, docid)
        lines.extend(
            [
                single_case_section(
                    key, issue, lookup[key], status_for(key, included, exclusions)
                ),
                "",
            ]
        )

    lines.extend(["## C. Near-duplicate pairs with differing annotations", ""])
    for number, (key_a, key_b) in enumerate(PAIR_CASES, start=1):
        pair_key = frozenset({key_a, key_b})
        if pair_key not in near_lookup:
            raise AssertionError(f"Required near-duplicate pair not found: {key_a}, {key_b}")
        lines.extend(
            [
                pair_section(
                    number,
                    key_a,
                    key_b,
                    lookup[key_a],
                    lookup[key_b],
                    near_lookup[pair_key],
                    status_for(key_a, included, exclusions),
                    status_for(key_b, included, exclusions),
                ),
                "",
            ]
        )

    ratio = compact_size / full_size if full_size else 0.0
    lines.extend(
        [
            "## Compact change-log result",
            "",
            f"- Source full log: `{audit.relative_path(FULL_CHANGE_LOG_PATH)}`",
            f"- Compact log: `{audit.relative_path(DEFAULT_COMPACT_LOG_PATH)}`",
            f"- Rows preserved: {change_count:,}",
            f"- Full log size: {full_size:,} bytes",
            f"- Compact log size: {compact_size:,} bytes",
            f"- Compact/full size ratio: {ratio:.2%}",
            "- Full article bodies are blanked only in compact-log rows where `field=text`; "
            "they remain preserved in the existing split files as `text_original` and "
            "`text_clean`.",
            "- Old/new values remain present for annotation changes and row exclusions.",
            "",
            "## Decision boundary",
            "",
            "This report stops at evidence preparation. It does not exclude reviewed records, "
            "normalise unknown values, change near-duplicate labels, process further data, "
            "or train any model.",
            "",
        ]
    )
    return "\n".join(lines)


def load_included_docids() -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        rows = read_csv_rows(DEFAULT_CLEAN_DIR / f"{split}_clean.csv")
        result[split] = {row["docid"] for row in rows}
    return result


def validate_report_content(value: str) -> None:
    required = [f"{split} docid {docid}" for split, docid, _ in SINGLE_CASES]
    required.extend(
        f"{a[0]} {a[1]} ↔ {b[0]} {b[1]}" for a, b in PAIR_CASES
    )
    missing = [item for item in required if item not in value]
    if missing:
        raise AssertionError(f"Report is missing required case headings: {missing}")


def main() -> None:
    args = parse_args()
    report_path = args.report_path.resolve()
    compact_log_path = args.compact_log_path.resolve()
    if compact_log_path != DEFAULT_COMPACT_LOG_PATH.resolve():
        # The report records the requested canonical path and size; keep that accurate.
        raise ValueError(
            "Stage 3.5 compact log must be written to the requested canonical path: "
            f"{DEFAULT_COMPACT_LOG_PATH}"
        )

    protected_before = sha256_existing(PROTECTED_CLEANED_FILES)
    source_before = audit.collect_hashes()
    audit.validate_stage1_hashes(source_before)

    full_change_rows = read_csv_rows(FULL_CHANGE_LOG_PATH)
    compact_rows = build_compact_change_log(full_change_rows)
    validate_compact_log(full_change_rows, compact_rows)
    atomic_write_csv(compact_log_path, compact_rows, COMPACT_LOG_COLUMNS)

    # Re-read the compact artifact to verify serialization preserved every row.
    written_compact_rows = read_csv_rows(compact_log_path)
    validate_compact_log(full_change_rows, written_compact_rows)

    splits, _ = audit.load_source_splits()
    prepared, _ = clean.prepare_all_rows(splits)
    lookup = {
        (split, row["docid"]): row
        for split, rows in prepared.items()
        for row in rows
    }
    required_keys = {(split, docid) for split, docid, _ in SINGLE_CASES}
    required_keys.update(key for pair in PAIR_CASES for key in pair)
    missing_keys = sorted(required_keys - lookup.keys())
    if missing_keys:
        raise AssertionError(f"Required raw review rows were not found: {missing_keys}")

    included = load_included_docids()
    exclusions = {
        (row["split"], row["docid"]): row
        for row in full_change_rows
        if row["field"] == "__row__"
    }
    audit_records = audit.make_records(splits)
    near_rows, _, _, _ = audit.near_duplicate_audit(audit_records)
    near_lookup = {
        frozenset(
            {
                (row["split_a"], row["docid_a"]),
                (row["split_b"], row["docid_b"]),
            }
        ): row
        for row in near_rows
    }

    report = report_text(
        lookup,
        included,
        exclusions,
        near_lookup,
        compact_log_path.stat().st_size,
        FULL_CHANGE_LOG_PATH.stat().st_size,
        len(full_change_rows),
    )
    validate_report_content(report)
    atomic_write_text(report_path, report)

    protected_after = sha256_existing(PROTECTED_CLEANED_FILES)
    if protected_before != protected_after:
        raise AssertionError("An existing Stage 3 Cleaned V1 artifact was modified.")
    source_after = audit.collect_hashes()
    audit.validate_stage1_hashes(source_after)
    if source_before != source_after:
        raise AssertionError("A protected raw or processed source file was modified.")

    print(f"Wrote detailed review report: {report_path}")
    print(f"Wrote compact change log: {compact_log_path}")
    print(f"Compact log rows: {len(compact_rows):,}")
    print(f"Compact log size: {compact_log_path.stat().st_size:,} bytes")
    print("Verified: existing Cleaned V1, raw, and processed files are unchanged.")


if __name__ == "__main__":
    main()
