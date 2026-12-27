"""Finalize the revised FORCE entity-quality audit without changing source data.

This script applies the researcher-supplied adjudications to a copy of the
deterministic 150-case audit sample, validates the existing quantitative
findings, and rebuilds the final audit summaries and report.
"""

from __future__ import annotations

import os
import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd


FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

QUALITY_ORDER = ["BETTER", "SAME", "WORSE", "AMBIGUOUS"]
EXPECTED_QUALITY_COUNTS = {
    "BETTER": 47,
    "SAME": 18,
    "WORSE": 64,
    "AMBIGUOUS": 21,
}

REASON_ORDER = [
    "OVER_ANNOTATION",
    "WRONG_SEMANTIC_ROLE",
    "HISTORICAL_OR_BACKGROUND_ENTITY",
    "WRONG_INCIDENT",
    "UNDER_ANNOTATION",
    "WRONG_GRANULARITY",
    "MULTIPLE_VALID_CANDIDATES",
    "ANNOTATION_POLICY_DIFFERENCE",
    "VALID_MISSING_ENTITY_RECOVERED",
    "VALID_ADDITIONAL_ENTITY",
]

STRATUM_ORDER = [
    "FORCE_NA_REVISED_NONEMPTY",
    "FORCE_VALUE_REVISED_EMPTY",
    "FORCE_VALUE_NOT_IN_REVISED",
    "REVISED_MULTI_MENTION",
    "TEXT_CHANGED",
]

EXPECTED_BLANK_SAMPLE_SHA256 = (
    "64c035a02fefd73c689432a652a26775b81ea94ea9fab9a232f239e6ddad6fcf"
)
# Local adjudications must be supplied separately.
ADJUDICATION_CSV = Path(os.environ["FORCE_ADJUDICATION_CSV"]).read_text(encoding="utf-8-sig")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_adjudications() -> pd.DataFrame:
    rows = []
    for line in ADJUDICATION_CSV.strip().splitlines()[1:]:
        case, quality, reason = line.split(",")
        rows.append(
            {
                "case": int(case),
                "quality_label": quality,
                "reason_category": reason,
            }
        )
    labels = pd.DataFrame(rows)
    assert labels["case"].tolist() == list(range(1, 151))
    assert labels["quality_label"].isin(QUALITY_ORDER).all()
    assert labels["reason_category"].isin(REASON_ORDER).all()
    counts = labels["quality_label"].value_counts().to_dict()
    assert counts == EXPECTED_QUALITY_COUNTS, counts
    return labels


def parse_readable_order(path: Path) -> list[tuple[int, str, str]]:
    heading_pattern = re.compile(
        r"^## Case (\d{3}): DOCID (\S+) — (\S+)\s*$", re.MULTILINE
    )
    headings = heading_pattern.findall(path.read_text(encoding="utf-8"))
    parsed = [(int(case), docid, field) for case, docid, field in headings]
    assert len(parsed) == 150, f"Expected 150 readable cases, found {len(parsed)}"
    assert [case for case, _, _ in parsed] == list(range(1, 151))
    return parsed


def validate_source_sample(
    source_path: Path, readable_path: Path
) -> tuple[pd.DataFrame, str]:
    source_hash = file_sha256(source_path)
    assert source_hash == EXPECTED_BLANK_SAMPLE_SHA256, (
        "The protected blank sample hash changed: " + source_hash
    )

    source = pd.read_csv(source_path, dtype={"docid": str})
    assert len(source) == 150
    required = {"docid", "field", "quality_label", "reason_category", "human_notes"}
    assert required.issubset(source.columns)
    for column in ["quality_label", "reason_category", "human_notes"]:
        assert source[column].isna().all(), f"Protected source column is not blank: {column}"
    assert not source.duplicated(["docid", "field"]).any()
    assert source["field"].isin(FIELDS).all()

    readable_order = parse_readable_order(readable_path)
    csv_order = [
        (case, row.docid, row.field)
        for case, row in enumerate(source.itertuples(index=False), start=1)
    ]
    assert csv_order == readable_order, "CSV order differs from readable audit order"
    return source, source_hash


def create_adjudicated_copy(source: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    adjudicated = source.copy(deep=True)
    adjudicated["quality_label"] = labels["quality_label"].tolist()
    adjudicated["reason_category"] = labels["reason_category"].tolist()
    assert adjudicated["human_notes"].isna().all()
    assert adjudicated["quality_label"].value_counts().to_dict() == EXPECTED_QUALITY_COUNTS
    assert adjudicated["reason_category"].isin(REASON_ORDER).all()
    return adjudicated


def ordered_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["quality_label"].value_counts()
    return {quality: int(counts.get(quality, 0)) for quality in QUALITY_ORDER}


def build_quality_summary(adjudicated: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(level: str, field: str, stratum: str, subset: pd.DataFrame) -> None:
        row: dict[str, object] = {
            "summary_level": level,
            "field": field,
            "sampling_stratum": stratum,
            "total_audited": len(subset),
        }
        row.update(ordered_counts(subset))
        rows.append(row)

    add("OVERALL", "ALL_FIELDS", "ALL_STRATA", adjudicated)
    for field in FIELDS:
        add("FIELD", field, "ALL_STRATA", adjudicated[adjudicated["field"] == field])
    for stratum in STRATUM_ORDER:
        add(
            "SAMPLING_STRATUM",
            "ALL_FIELDS",
            stratum,
            adjudicated[adjudicated["sampling_stratum"] == stratum],
        )
    for field in FIELDS:
        for stratum in STRATUM_ORDER:
            subset = adjudicated[
                (adjudicated["field"] == field)
                & (adjudicated["sampling_stratum"] == stratum)
            ]
            add("FIELD_X_SAMPLING_STRATUM", field, stratum, subset)

    summary = pd.DataFrame(rows)
    assert int(summary.iloc[0]["total_audited"]) == 150
    return summary


def build_reason_summary(adjudicated: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(level: str, quality: str, field: str, reason: str, count: int) -> None:
        rows.append(
            {
                "summary_level": level,
                "quality_label": quality,
                "field": field,
                "reason_category": reason,
                "count": int(count),
            }
        )

    for reason in REASON_ORDER:
        add(
            "OVERALL",
            "ALL_QUALITY_LABELS",
            "ALL_FIELDS",
            reason,
            (adjudicated["reason_category"] == reason).sum(),
        )
    for quality in QUALITY_ORDER:
        quality_subset = adjudicated[adjudicated["quality_label"] == quality]
        for reason in REASON_ORDER:
            add(
                "QUALITY_LABEL",
                quality,
                "ALL_FIELDS",
                reason,
                (quality_subset["reason_category"] == reason).sum(),
            )
    for field in FIELDS:
        field_subset = adjudicated[adjudicated["field"] == field]
        for reason in REASON_ORDER:
            add(
                "FIELD",
                "ALL_QUALITY_LABELS",
                field,
                reason,
                (field_subset["reason_category"] == reason).sum(),
            )

    summary = pd.DataFrame(rows)
    overall_total = summary.loc[summary["summary_level"] == "OVERALL", "count"].sum()
    assert int(overall_total) == 150
    return summary


def get_row(frame: pd.DataFrame, **filters: object) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column, value in filters.items():
        mask &= frame[column] == value
    matches = frame[mask]
    assert len(matches) == 1, f"Expected one row for {filters}, found {len(matches)}"
    return matches.iloc[0]


def as_int(row: pd.Series, column: str) -> int:
    return int(round(float(row[column])))


def validate_quantitative_inputs(
    comparison: pd.DataFrame,
    text_summary: pd.DataFrame,
    text_analysis: pd.DataFrame,
) -> dict[str, object]:
    assert comparison["field"].tolist() == FIELDS
    assert len(text_analysis) == 3172

    overall = get_row(
        text_summary,
        summary_type="COMPLETENESS",
        subset="ALL_RECORDS",
        field_or_category="ALL_FIELDS",
    )
    expected_overall = {
        "force_populated_count": 14504,
        "revised_nonempty_count": 15348,
        "net_revised_populated_gain": 844,
        "force_na_revised_nonempty_count": 959,
        "force_populated_revised_empty_count": 115,
        "revised_multi_mention_count": 4524,
    }
    for column, expected in expected_overall.items():
        actual = as_int(overall, column)
        assert actual == expected, f"{column}: expected {expected}, found {actual}"

    unsupported = int(comparison["revised_unsupported_mentions"].sum())
    assert unsupported == 0

    overall_field_completeness = comparison[
        [
            "field",
            "force_populated_count",
            "revised_nonempty_entity_list_count",
            "force_na_revised_nonempty_count",
            "force_populated_revised_empty_count",
            "revised_records_with_more_than_one_mention",
        ]
    ].copy()
    overall_field_completeness["net_revised_populated_gain"] = (
        overall_field_completeness["revised_nonempty_entity_list_count"]
        - overall_field_completeness["force_populated_count"]
    )
    overall_field_completeness = overall_field_completeness[
        [
            "field",
            "force_populated_count",
            "revised_nonempty_entity_list_count",
            "net_revised_populated_gain",
            "force_na_revised_nonempty_count",
            "force_populated_revised_empty_count",
            "revised_records_with_more_than_one_mention",
        ]
    ]
    assert int(overall_field_completeness["force_populated_count"].sum()) == 14504
    assert (
        int(overall_field_completeness["revised_nonempty_entity_list_count"].sum())
        == 15348
    )

    strong = get_row(
        text_summary,
        summary_type="COMPLETENESS",
        subset="STRONG_NORMALIZED_EQUIVALENT_TEXT",
        field_or_category="ALL_FIELDS",
    )
    expected_strong = {
        "document_count": 3135,
        "force_populated_count": 14324,
        "revised_nonempty_count": 15160,
        "net_revised_populated_gain": 836,
        "force_na_revised_nonempty_count": 951,
        "force_populated_revised_empty_count": 115,
    }
    for column, expected in expected_strong.items():
        actual = as_int(strong, column)
        assert actual == expected, f"Strong subset {column}: {actual} != {expected}"

    strong_field_gains: dict[str, int] = {}
    expected_gains = {
        "organization": 81,
        "product": 192,
        "cause": 217,
        "disease": 65,
        "number_of_people_affected": 225,
        "location": 56,
    }
    for field in FIELDS:
        row = get_row(
            text_summary,
            summary_type="COMPLETENESS",
            subset="STRONG_NORMALIZED_EQUIVALENT_TEXT",
            field_or_category=field,
        )
        gain = as_int(row, "net_revised_populated_gain")
        assert gain == expected_gains[field]
        strong_field_gains[field] = gain

    category_counts = text_analysis["text_difference_category"].value_counts().to_dict()
    assert int(text_analysis["strong_normalized_equal"].sum()) == 3135
    assert category_counts.get("MINOR_TEXT_EDIT", 0) == 37
    assert set(category_counts) == {
        "EXACT_MATCH",
        "FORMAT_OR_ENCODING_ONLY",
        "MINOR_TEXT_EDIT",
    }
    assert int(text_analysis["revised_has_substantive_addition_heuristic"].sum()) == 0

    return {
        "overall": expected_overall,
        "unsupported_mentions": unsupported,
        "strong": expected_strong,
        "strong_field_gains": strong_field_gains,
        "overall_field_completeness": overall_field_completeness,
        "strong_gain_share": 951 / 959,
        "minor_text_edits": 37,
    }


def markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    columns = [str(column) for column in display.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in display.itertuples(index=False, name=None):
        values = [str(value).replace("|", "\\|") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def quality_table(summary: pd.DataFrame, level: str) -> pd.DataFrame:
    columns = [
        "field",
        "sampling_stratum",
        "total_audited",
        "BETTER",
        "SAME",
        "WORSE",
        "AMBIGUOUS",
    ]
    return summary[summary["summary_level"] == level][columns].reset_index(drop=True)


def top_reasons(reason_summary: pd.DataFrame, quality: str | None = None) -> pd.DataFrame:
    if quality is None:
        subset = reason_summary[reason_summary["summary_level"] == "OVERALL"]
    else:
        subset = reason_summary[
            (reason_summary["summary_level"] == "QUALITY_LABEL")
            & (reason_summary["quality_label"] == quality)
        ]
    return (
        subset[["reason_category", "count"]]
        .sort_values(["count", "reason_category"], ascending=[False, True])
        .reset_index(drop=True)
    )


def build_report(
    quality_summary: pd.DataFrame,
    reason_summary: pd.DataFrame,
    metrics: dict[str, object],
) -> str:
    overall_quality = quality_table(quality_summary, "OVERALL")
    by_field = quality_table(quality_summary, "FIELD")
    by_stratum = quality_table(quality_summary, "SAMPLING_STRATUM")
    overall_reasons = top_reasons(reason_summary)
    worse_reasons = top_reasons(reason_summary, "WORSE")

    field_reasons = reason_summary[reason_summary["summary_level"] == "FIELD"].copy()
    field_reasons = field_reasons.sort_values(
        ["field", "count", "reason_category"], ascending=[True, False, True]
    )
    dominant_by_field = field_reasons.groupby("field", sort=False).head(3)[
        ["field", "reason_category", "count"]
    ]

    overall = metrics["overall"]
    strong = metrics["strong"]
    gains = metrics["strong_field_gains"]
    overall_field_completeness = metrics["overall_field_completeness"].copy()
    overall_field_completeness.columns = [
        "field",
        "FORCE populated",
        "revised populated",
        "net gain",
        "FORCE N/A -> revised nonempty",
        "FORCE populated -> revised empty",
        "revised multi-mention",
    ]
    gain_table = pd.DataFrame(
        {
            "field": FIELDS,
            "net_revised_populated_gain": [gains[field] for field in FIELDS],
        }
    )

    return f"""# Original FORCE vs Revised Entity Annotation Quality Study

## 1. Objective

This study compares original FORCE document-level annotations with revised entity annotations after removing relations and free-text reasoning. It is dataset-quality and annotation analysis. No model was trained, no inference was run, and no batch job was submitted.

## 2. Derived revised dataset

The entity-only dataset was derived from the supervisor-provided `Training_Dataset_ver3.xlsx`. It retains document identifiers, article text, revised event labels, and structured organization, product, cause, disease, number-of-people-affected, location, and structurally available event-trigger mentions. Multiple mentions remain separate; no primary entity is inferred and original FORCE flat targets are not automatically replaced.

Relationship annotations and triples, NER/RE/ED reasoning, and all other free-text rationale were removed. The original FORCE data and supervisor workbook remain unchanged.

## 3. Dataset lineage

The prior deterministic build verified 3,172 source records, 3,172 matched unique docids with FORCE, XML parsing, source-text preservation, and absence of retained relationship or reasoning structures. The finalization process protected the blank 150-row audit source by SHA-256, verified its blank adjudication columns, and matched every docid/field pair in order to `manual_audit_sample_readable.md` before applying the supplied labels.

Article-text differences do not materially explain the completeness gain. Strong normalization classified {strong['document_count']:,} of 3,172 document pairs as equivalent. Only {metrics['minor_text_edits']} minor lexical differences remained, and the deterministic heuristic detected no substantive additions or removals. In this strong-equivalent subset, FORCE populated {strong['force_populated_count']:,} pairs and revised populated {strong['revised_nonempty_count']:,}, a net gain of {strong['net_revised_populated_gain']:,}. It retains {strong['force_na_revised_nonempty_count']:,} of the {overall['force_na_revised_nonempty_count']:,} total FORCE-missing/revised-nonempty gains ({metrics['strong_gain_share']:.1%}).

All six fields remain net-positive in the strong-equivalent subset:

{markdown_table(gain_table)}

## 4. Quantitative completeness analysis

Across 19,032 document-field pairs, original FORCE populated {overall['force_populated_count']:,} and revised entities populated {overall['revised_nonempty_count']:,}, a net increase of {overall['net_revised_populated_gain']:,}. There were {overall['force_na_revised_nonempty_count']:,} FORCE-missing/revised-nonempty pairs and {overall['force_populated_revised_empty_count']:,} FORCE-populated/revised-empty pairs. Revised annotations had multiple mentions in {overall['revised_multi_mention_count']:,} document-field pairs.

{markdown_table(overall_field_completeness)}

**The revised annotations are more complete.** They contain more entity annotations, have lower missingness overall, and retain positive gains in every field after controlling for article-text lineage. This does not establish that every additional mention is accurate, incident-specific, or suitable as a document-level FORCE target.

## 5. Article-text support

All revised mentions passed exact or normalized article-text support checks; the deterministic analysis found {metrics['unsupported_mentions']} unsupported mentions. Article support is a lineage check, not a semantic correctness test: a phrase can occur in the article while referring to a historical event, secondary incident, wrong semantic role, or inappropriate document-level target.

## 6. LLM-assisted qualitative audit methodology

The audit contains 150 unique docid-field cases. It was an **LLM-assisted qualitative audit reviewed interactively with the researcher**, using a deterministic stratified sample intentionally focused on difficult and high-risk comparison cases. It is not population proportional and is not an independent human annotation study.

The adjudication categories are BETTER, SAME, WORSE, and AMBIGUOUS. The counts describe this stratified set only. It is valid to say that 64 audit cases were judged worse; it is not valid to infer that 42.7% of the revised dataset is worse.

## 7. Qualitative audit results

Overall:

{markdown_table(overall_quality)}

By field:

{markdown_table(by_field)}

By sampling stratum:

{markdown_table(by_stratum)}

The strata deliberately overrepresent disagreements, missingness transitions, multi-mention cases, and changed-text cases. The field-by-stratum counts are provided in `manual_audit_quality_summary.csv`; neither those counts nor the tables above should be converted into population-wide error estimates.

Dominant reasons overall:

{markdown_table(overall_reasons)}

Failure reasons within the 64 WORSE cases:

{markdown_table(worse_reasons)}

Top three reasons within each field:

{markdown_table(dominant_by_field.reset_index(drop=True))}

## 8. Qualitative findings

The revised annotations show real strengths: they recover genuine missing entities, add valid and sometimes more specific entity information, sometimes remove or correct questionable FORCE targets, and provide richer candidate/entity coverage.

Their recurring weaknesses are over-annotation, wrong semantic roles, historical/background entities, wrong or secondary incidents, under-annotation, and cases with multiple plausible targets. The reviewed cases indicate that number-of-people-affected mentions can mix incident totals with hospitalizations, deaths, and regional sub-counts. Surveillance and roundup articles can mix several incidents, while location annotations can collect supported places that are not the focal incident target. Some valid FORCE targets are also lost through under-annotation.

These patterns show why higher article-supported mention coverage can be less appropriate as direct document-level supervision unless incident identity, semantic role, and target-selection policy are explicit.

## 9. Final conclusion

The revised entity annotations are substantially more complete than the original FORCE annotations, and this completeness gain remains after controlling for article-text lineage. They also correct a number of apparent omissions and questionable target assignments in FORCE.

However, the stratified qualitative audit does not support a blanket claim that the revised annotations are cleaner for the document-level FORCE extraction objective. Their principal weakness is over-inclusive mention annotation: valid article entities can come from secondary incidents, historical/background information, outcome subgroups, or alternative semantic roles. The revised dataset therefore appears stronger for candidate/entity coverage, but additional incident-aware target-selection supervision is required to reliably convert this richer annotation into cleaner FORCE-style extraction targets.

The 64 WORSE judgments are evidence about this deliberately difficult audit set, not evidence that the revised dataset is globally worse. Manual inspection remains necessary for policy boundaries, multiple valid candidates, granularity, incident identity, and outcome-role selection.

## 10. Connection to R2

The dataset-level finding is consistent with R2's model-level result: richer entity/relation supervision produced limited candidate-recognition improvements but did not improve overall FORCE extraction, with target-selection regressions especially visible in disease and location. This is a supporting interpretation, not causal proof that the revised annotations produced R2's behavior.

## 11. Implication for the next experiment

The dataset-quality analysis is complete. The next branch should be a controlled model experiment testing whether a carefully defined revised supervision target improves extraction accuracy relative to the locked original FORCE baseline. That experiment is not started here.
"""


def assert_round_trip_preservation(
    source: pd.DataFrame, output_path: Path, source_hash: str, source_path: Path
) -> None:
    rebuilt = pd.read_csv(output_path, dtype={"docid": str})
    assert len(rebuilt) == 150
    protected_columns = [
        column
        for column in source.columns
        if column not in {"quality_label", "reason_category"}
    ]
    left = source[protected_columns].fillna("").astype(str)
    right = rebuilt[protected_columns].fillna("").astype(str)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
    assert file_sha256(source_path) == source_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("data/revised_force/entity_only_v1"),
        help="Directory containing the existing entity-quality analysis files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = args.base_dir
    source_path = base_dir / "manual_audit_sample.csv"
    readable_path = base_dir / "manual_audit_sample_readable.md"
    adjudicated_path = base_dir / "manual_audit_sample_adjudicated.csv"
    quality_path = base_dir / "manual_audit_quality_summary.csv"
    reason_path = base_dir / "manual_audit_reason_summary.csv"
    report_path = base_dir / "final_dataset_quality_report.md"

    source, source_hash = validate_source_sample(source_path, readable_path)
    labels = parse_adjudications()
    adjudicated = create_adjudicated_copy(source, labels)

    comparison = pd.read_csv(base_dir / "comparison_summary.csv")
    text_summary = pd.read_csv(base_dir / "text_lineage_summary.csv")
    text_analysis = pd.read_csv(base_dir / "text_lineage_analysis.csv")
    metrics = validate_quantitative_inputs(comparison, text_summary, text_analysis)

    adjudicated.to_csv(adjudicated_path, index=False, encoding="utf-8")
    assert_round_trip_preservation(source, adjudicated_path, source_hash, source_path)
    adjudicated = pd.read_csv(adjudicated_path, dtype={"docid": str})

    quality_summary = build_quality_summary(adjudicated)
    reason_summary = build_reason_summary(adjudicated)
    report = build_report(quality_summary, reason_summary, metrics)

    quality_summary.to_csv(quality_path, index=False, encoding="utf-8")
    reason_summary.to_csv(reason_path, index=False, encoding="utf-8")
    report_path.write_text(report, encoding="utf-8", newline="\n")

    assert file_sha256(source_path) == EXPECTED_BLANK_SAMPLE_SHA256

    print(f"Protected source SHA-256: {source_hash}")
    print(f"Adjudicated rows: {len(adjudicated)}")
    print(f"Quality counts: {ordered_counts(adjudicated)}")
    print(f"Wrote: {adjudicated_path}")
    print(f"Wrote: {quality_path}")
    print(f"Wrote: {reason_path}")
    print(f"Wrote: {report_path}")


if __name__ == "__main__":
    main()
