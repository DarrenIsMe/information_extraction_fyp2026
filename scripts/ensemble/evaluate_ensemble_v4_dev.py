"""Reconstruct and evaluate Ensemble V4 against the controlled V1 and V3 baselines."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ensemble.analyze_llama_qwen_gemma_majority_dev import (  # noqa: E402
    INVALID_DOCID,
    metric_summary,
)
from scripts.ensemble.evaluate_ensemble_v3_dev import (  # noqa: E402
    DEFAULT_V1_DECISIONS,
    DEFAULT_V1_PREDICTIONS,
    build_gold,
    file_sha256,
    load_csv,
    parse_bool,
    require_columns,
    resolve_path,
    validate_v1,
    validate_verifier as validate_v3_verifier,
)
from scripts.ensemble.run_ensemble_v4_reasoning_adjudicator import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    DEFAULT_V3_PREDICTIONS,
    EXPECTED_CASES,
    MODEL_ORDER,
    POSITION_LABELS,
)
from src.evaluate import EVAL_FIELDS, evaluate_predictions, value_to_string  # noqa: E402


EXPECTED_ROWS = 317
EXPECTED_V1_METRICS = {
    "task1_food_safety_event_exact_f1": 0.946372239748,
    "task2_six_field_average_exact_f1": 0.724494758351,
    "seven_field_average_exact_f1": 0.756191541408,
}
EXPECTED_V3_METRICS = {
    "task1_food_safety_event_exact_f1": 0.946372239748,
    "task2_six_field_average_exact_f1": 0.725883321997,
    "seven_field_average_exact_f1": 0.757381738819,
}
DEFAULT_V4_PREDICTIONS = f"{DEFAULT_OUTPUT_DIR}/verifier_predictions.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-predictions", default=DEFAULT_V1_PREDICTIONS)
    parser.add_argument("--v1-decisions", default=DEFAULT_V1_DECISIONS)
    parser.add_argument("--v3-predictions", default=DEFAULT_V3_PREDICTIONS)
    parser.add_argument("--v4-predictions", default=DEFAULT_V4_PREDICTIONS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def validate_v4(
    v4: pd.DataFrame,
    v3: pd.DataFrame,
    all_different: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        v4,
        [
            "sample_index",
            "docid",
            "field",
            "gold",
            "candidate_A",
            "candidate_B",
            "candidate_C",
            "source_A",
            "source_B",
            "source_C",
            "candidate_A_verdict",
            "candidate_A_assessment",
            "candidate_B_verdict",
            "candidate_B_assessment",
            "candidate_C_verdict",
            "candidate_C_assessment",
            "selected_candidate",
            "selected_source",
            "selected_value",
            "parse_success",
            "schema_success",
            "candidate_mapping_matches_v3",
            "gold_used_for_verification",
            "extraction_adapter_loaded",
            "structured_reasoning_used",
            "unrestricted_chain_of_thought_requested",
        ],
        "V4 verifier predictions",
    )
    if len(v4) != EXPECTED_CASES or v4[["docid", "field"]].duplicated().any():
        raise ValueError("V4 must contain exactly 65 unique docid/field decisions")
    expected_keys = set(zip(all_different["docid"], all_different["field"]))
    actual_keys = set(zip(v4["docid"], v4["field"]))
    if actual_keys != expected_keys:
        raise ValueError("V4 case scope differs from V1 all-three-different scope")
    for column, expected in [
        ("parse_success", True),
        ("schema_success", True),
        ("candidate_mapping_matches_v3", True),
        ("gold_used_for_verification", False),
        ("extraction_adapter_loaded", False),
        ("structured_reasoning_used", True),
        ("unrestricted_chain_of_thought_requested", False),
    ]:
        if any(parse_bool(value, column) != expected for value in v4[column]):
            raise ValueError(f"V4 control column {column} is not uniformly {expected}")

    v1_index = all_different.set_index(["docid", "field"], drop=False)
    v3_index = v3.set_index(["docid", "field"], drop=False)
    for row in v4.itertuples(index=False):
        key = (value_to_string(row.docid), value_to_string(row.field))
        v1_row = v1_index.loc[key]
        v3_row = v3_index.loc[key]
        if value_to_string(row.gold) != value_to_string(v1_row["gold"]):
            raise ValueError(f"V4 gold mismatch for {key}")
        selected_position = value_to_string(row.selected_candidate)
        if selected_position not in POSITION_LABELS:
            raise ValueError(f"Invalid V4 selected position for {key}")
        sources = {
            position: value_to_string(getattr(row, f"source_{position}"))
            for position in POSITION_LABELS
        }
        if set(sources.values()) != set(MODEL_ORDER):
            raise ValueError(f"Incomplete V4 source mapping for {key}")
        for position in POSITION_LABELS:
            v4_source = sources[position]
            v4_candidate = value_to_string(getattr(row, f"candidate_{position}"))
            if v4_source != value_to_string(v3_row[f"source_{position}"]):
                raise ValueError(f"V4 source position differs from V3 for {key}")
            if v4_candidate != value_to_string(v3_row[f"candidate_{position}"]):
                raise ValueError(f"V4 candidate position differs from V3 for {key}")
            if v4_candidate != value_to_string(v1_row[f"{v4_source}_candidate"]):
                raise ValueError(f"V4 candidate differs from frozen extractor for {key}")
        expected_source = sources[selected_position]
        expected_value = value_to_string(getattr(row, f"candidate_{selected_position}"))
        if value_to_string(row.selected_source) != expected_source:
            raise ValueError(f"V4 selected source disagrees with mapping for {key}")
        if value_to_string(row.selected_value) != expected_value:
            raise ValueError(f"V4 selected value disagrees with position for {key}")
    return v4


def reconstruct(
    v1: pd.DataFrame,
    decisions: pd.DataFrame,
    verifier: pd.DataFrame,
    label: str,
) -> tuple[pd.DataFrame, int]:
    result = v1.copy()
    row_by_docid = {docid: index for index, docid in result["docid"].items()}
    verifier_index = verifier.set_index(["docid", "field"])
    verifier_keys = set(verifier_index.index)
    value_changes = 0
    for key in verifier_keys:
        docid, field = key
        row_index = row_by_docid[docid]
        old_value = value_to_string(result.at[row_index, field])
        new_value = value_to_string(verifier_index.loc[key, "selected_value"])
        value_changes += int(old_value != new_value)
        result.at[row_index, field] = new_value

    for row in decisions.itertuples(index=False):
        key = (value_to_string(row.docid), value_to_string(row.field))
        row_index = row_by_docid[key[0]]
        expected = (
            value_to_string(verifier_index.loc[key, "selected_value"])
            if key in verifier_keys
            else value_to_string(v1.at[row_index, key[1]])
        )
        if value_to_string(result.at[row_index, key[1]]) != expected:
            raise RuntimeError(f"{label} reconstruction changed an unauthorized field: {key}")
    if not result[result["docid"] == INVALID_DOCID].iloc[0].equals(
        v1[v1["docid"] == INVALID_DOCID].iloc[0]
    ):
        raise RuntimeError(f"{label} changed invalid docid {INVALID_DOCID}")
    return result, value_changes


def evaluate(frame: pd.DataFrame, gold: pd.DataFrame) -> dict[str, Any]:
    return evaluate_predictions(
        frame[["docid", *EVAL_FIELDS]],
        gold,
        fields=EVAL_FIELDS,
        id_col="docid",
        require_all_gold=True,
    )


def assert_reference(
    name: str, summary: dict[str, Any], expected: dict[str, float]
) -> None:
    for metric, expected_value in expected.items():
        actual = summary[metric]
        if not math.isclose(actual, expected_value, rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError(
                f"{name} reference changed: {metric}={actual}, expected {expected_value}"
            )


def build_comparisons(
    summaries: dict[str, dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    headline_rows = []
    for metric in EXPECTED_V1_METRICS:
        v1 = summaries["ensemble_v1"][metric]
        v3 = summaries["ensemble_v3"][metric]
        v4 = summaries["ensemble_v4"][metric]
        headline_rows.append(
            {
                "metric": metric,
                "ensemble_v1": v1,
                "ensemble_v3": v3,
                "ensemble_v4": v4,
                "v4_minus_v1": v4 - v1,
                "v4_minus_v3": v4 - v3,
            }
        )
    field_rows = []
    for field in EVAL_FIELDS:
        row: dict[str, Any] = {"field": field}
        for metric in [
            "exact_precision",
            "exact_recall",
            "exact_f1",
            "token_f1",
            "jaccard_similarity",
        ]:
            v1 = summaries["ensemble_v1"]["per_field"][field][metric]
            v3 = summaries["ensemble_v3"]["per_field"][field][metric]
            v4 = summaries["ensemble_v4"]["per_field"][field][metric]
            row[f"v1_{metric}"] = v1
            row[f"v3_{metric}"] = v3
            row[f"v4_{metric}"] = v4
            row[f"v4_minus_v1_{metric}"] = v4 - v1
            row[f"v4_minus_v3_{metric}"] = v4 - v3
        field_rows.append(row)
    return pd.DataFrame(headline_rows), pd.DataFrame(field_rows)


def main() -> None:
    args = parse_args()
    paths = {
        "v1_predictions": resolve_path(args.v1_predictions),
        "v1_decisions": resolve_path(args.v1_decisions),
        "v3_predictions": resolve_path(args.v3_predictions),
        "v4_predictions": resolve_path(args.v4_predictions),
    }
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    v1, decisions = validate_v1(
        load_csv(paths["v1_predictions"], "Ensemble V1 predictions"),
        load_csv(paths["v1_decisions"], "Ensemble V1 decisions"),
    )
    all_different = decisions[decisions["agreement_pattern"] == "all_three_different"].copy()
    v3 = validate_v3_verifier(
        load_csv(paths["v3_predictions"], "V3 verifier predictions"),
        all_different,
    )
    v4 = validate_v4(
        load_csv(paths["v4_predictions"], "V4 verifier predictions"),
        v3,
        all_different,
    )
    ensemble_v3, v3_changes = reconstruct(v1, decisions, v3, "V3")
    ensemble_v4, v4_changes = reconstruct(v1, decisions, v4, "V4")
    gold = build_gold(v1)
    results = {
        "ensemble_v1": evaluate(v1, gold),
        "ensemble_v3": evaluate(ensemble_v3, gold),
        "ensemble_v4": evaluate(ensemble_v4, gold),
    }
    summaries = {name: metric_summary(result) for name, result in results.items()}
    assert_reference("V1", summaries["ensemble_v1"], EXPECTED_V1_METRICS)
    assert_reference("V3", summaries["ensemble_v3"], EXPECTED_V3_METRICS)

    headline, per_field = build_comparisons(summaries)
    ensemble_v4.to_csv(
        output_dir / "ensemble_v4_predictions.csv", index=False, encoding="utf-8"
    )
    headline.to_csv(
        output_dir / "ensemble_v4_metric_comparison.csv", index=False, encoding="utf-8"
    )
    per_field.to_csv(
        output_dir / "ensemble_v4_per_field_metrics.csv", index=False, encoding="utf-8"
    )
    summary = {
        "experiment": "Ensemble V4 structured adjudication reconstruction on SFT DEV",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "official_validation_used": False,
        "gold_used_for_verifier_selection": False,
        "v2_confidence_used": False,
        "v1_unchanged_outside_65_case_scope": True,
        "v3_and_v4_candidate_mappings_identical": True,
        "verifier_case_count": len(v4),
        "v3_actual_prediction_value_change_count": v3_changes,
        "v4_actual_prediction_value_change_count": v4_changes,
        "invalid_docid": INVALID_DOCID,
        "invalid_docid_preserved": True,
        "metrics": summaries,
        "v4_minus_v1": {
            metric: summaries["ensemble_v4"][metric] - summaries["ensemble_v1"][metric]
            for metric in EXPECTED_V1_METRICS
        },
        "v4_minus_v3": {
            metric: summaries["ensemble_v4"][metric] - summaries["ensemble_v3"][metric]
            for metric in EXPECTED_V1_METRICS
        },
        "input_paths": {name: str(path) for name, path in paths.items()},
        "input_sha256": {name: file_sha256(path) for name, path in paths.items()},
        "output_files": [
            "ensemble_v4_predictions.csv",
            "ensemble_v4_metric_comparison.csv",
            "ensemble_v4_per_field_metrics.csv",
            "ensemble_v4_summary.json",
        ],
    }
    (output_dir / "ensemble_v4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved Ensemble V4 reconstruction/evaluation to: {output_dir}")
    for row in headline.itertuples(index=False):
        print(
            f"{row.metric}: V1={row.ensemble_v1:.12f} "
            f"V3={row.ensemble_v3:.12f} V4={row.ensemble_v4:.12f} "
            f"V4-V1={row.v4_minus_v1:+.12f} V4-V3={row.v4_minus_v3:+.12f}"
        )


if __name__ == "__main__":
    main()
