"""Reconstruct Ensemble V5 only after all 65 field-aware outputs are valid."""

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
from scripts.ensemble.evaluate_ensemble_v4_dev import reconstruct  # noqa: E402
from scripts.ensemble.run_ensemble_v5_field_aware_adjudicator import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    DEFAULT_V3_PREDICTIONS,
    EXPECTED_CASES,
    FIELD_RUBRIC_IDS,
    MODEL_ORDER,
    POSITION_LABELS,
    rubric_sha256,
)
from src.evaluate import EVAL_FIELDS, evaluate_predictions, value_to_string  # noqa: E402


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
DEFAULT_V5_PREDICTIONS = f"{DEFAULT_OUTPUT_DIR}/verifier_predictions.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-predictions", default=DEFAULT_V1_PREDICTIONS)
    parser.add_argument("--v1-decisions", default=DEFAULT_V1_DECISIONS)
    parser.add_argument("--v3-predictions", default=DEFAULT_V3_PREDICTIONS)
    parser.add_argument("--v5-predictions", default=DEFAULT_V5_PREDICTIONS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def validate_v5(
    v5: pd.DataFrame,
    v3: pd.DataFrame,
    all_different: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        v5,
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
            "field_rubric_id",
            "field_rubric_sha256",
            "selected_candidate",
            "selected_source",
            "selected_value",
            "parse_success",
            "schema_success",
            "candidate_mapping_matches_v3",
            "gold_used_for_verification",
            "extraction_adapter_loaded",
            "do_sample",
            "max_new_tokens",
            "prompt_truncated",
        ],
        "V5 predictions",
    )
    if len(v5) != EXPECTED_CASES or v5[["docid", "field"]].duplicated().any():
        raise ValueError("V5 must contain exactly 65 unique docid/field rows")
    expected_keys = set(zip(all_different["docid"], all_different["field"]))
    if set(zip(v5["docid"], v5["field"])) != expected_keys:
        raise ValueError("V5 scope differs from V1 all-three-different cases")
    controls = [
        ("parse_success", True),
        ("schema_success", True),
        ("candidate_mapping_matches_v3", True),
        ("gold_used_for_verification", False),
        ("extraction_adapter_loaded", False),
        ("do_sample", False),
        ("prompt_truncated", False),
    ]
    for column, expected in controls:
        if any(parse_bool(value, column) != expected for value in v5[column]):
            raise ValueError(
                f"LOCKED V5 RECONSTRUCTION GATE FAILED: {column} is not uniformly {expected}"
            )
    if set(v5["max_new_tokens"]) != {"512"}:
        raise ValueError("LOCKED V5 RECONSTRUCTION GATE FAILED: max_new_tokens is not 512")

    v1_index = all_different.set_index(["docid", "field"], drop=False)
    v3_index = v3.set_index(["docid", "field"], drop=False)
    for row in v5.itertuples(index=False):
        key = (value_to_string(row.docid), value_to_string(row.field))
        v1_row = v1_index.loc[key]
        v3_row = v3_index.loc[key]
        field = key[1]
        if value_to_string(row.field_rubric_id) != FIELD_RUBRIC_IDS[field]:
            raise ValueError(f"V5 rubric id mismatch for {key}")
        if value_to_string(row.field_rubric_sha256) != rubric_sha256(field):
            raise ValueError(f"V5 rubric hash mismatch for {key}")
        if value_to_string(row.gold) != value_to_string(v1_row["gold"]):
            raise ValueError(f"V5 gold mismatch for {key}")
        selected_position = value_to_string(row.selected_candidate)
        if selected_position not in POSITION_LABELS:
            raise ValueError(f"V5 selected position is invalid for {key}")
        sources = {
            position: value_to_string(getattr(row, f"source_{position}"))
            for position in POSITION_LABELS
        }
        if set(sources.values()) != set(MODEL_ORDER):
            raise ValueError(f"V5 source mapping is incomplete for {key}")
        for position in POSITION_LABELS:
            candidate = value_to_string(getattr(row, f"candidate_{position}"))
            source = sources[position]
            if source != value_to_string(v3_row[f"source_{position}"]):
                raise ValueError(f"V5/V3 source mapping differs for {key} {position}")
            if candidate != value_to_string(v3_row[f"candidate_{position}"]):
                raise ValueError(f"V5/V3 candidate mapping differs for {key} {position}")
            if candidate != value_to_string(v1_row[f"{source}_candidate"]):
                raise ValueError(f"V5 candidate differs from frozen extractor for {key}")
        if value_to_string(row.selected_source) != sources[selected_position]:
            raise ValueError(f"V5 selected source/mapping mismatch for {key}")
        if value_to_string(row.selected_value) != value_to_string(
            getattr(row, f"candidate_{selected_position}")
        ):
            raise ValueError(f"V5 selected value/mapping mismatch for {key}")
    return v5


def evaluate(frame: pd.DataFrame, gold: pd.DataFrame) -> dict[str, Any]:
    return evaluate_predictions(
        frame[["docid", *EVAL_FIELDS]],
        gold,
        fields=EVAL_FIELDS,
        id_col="docid",
        require_all_gold=True,
    )


def assert_reference(name: str, summary: dict[str, Any], expected: dict[str, float]) -> None:
    for metric, expected_value in expected.items():
        if not math.isclose(
            summary[metric], expected_value, rel_tol=0.0, abs_tol=1e-9
        ):
            raise RuntimeError(
                f"{name} reference changed: {metric}={summary[metric]}, "
                f"expected {expected_value}"
            )


def comparison_tables(
    summaries: dict[str, dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    headline = []
    for metric in EXPECTED_V1_METRICS:
        v1 = summaries["ensemble_v1"][metric]
        v3 = summaries["ensemble_v3"][metric]
        v5 = summaries["ensemble_v5"][metric]
        headline.append(
            {
                "metric": metric,
                "ensemble_v1": v1,
                "ensemble_v3": v3,
                "ensemble_v5": v5,
                "v5_minus_v1": v5 - v1,
                "v5_minus_v3": v5 - v3,
                "ensemble_v4": "NOT_RECONSTRUCTED_SCHEMA_GATE_FAILED",
            }
        )
    per_field = []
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
            v5 = summaries["ensemble_v5"]["per_field"][field][metric]
            row[f"v1_{metric}"] = v1
            row[f"v3_{metric}"] = v3
            row[f"v5_{metric}"] = v5
            row[f"v5_minus_v1_{metric}"] = v5 - v1
            row[f"v5_minus_v3_{metric}"] = v5 - v3
        per_field.append(row)
    return pd.DataFrame(headline), pd.DataFrame(per_field)


def main() -> None:
    args = parse_args()
    paths = {
        "v1_predictions": resolve_path(args.v1_predictions),
        "v1_decisions": resolve_path(args.v1_decisions),
        "v3_predictions": resolve_path(args.v3_predictions),
        "v5_predictions": resolve_path(args.v5_predictions),
    }
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    v1, decisions = validate_v1(
        load_csv(paths["v1_predictions"], "V1 predictions"),
        load_csv(paths["v1_decisions"], "V1 decisions"),
    )
    all_different = decisions[decisions["agreement_pattern"] == "all_three_different"].copy()
    v3 = validate_v3_verifier(
        load_csv(paths["v3_predictions"], "V3 predictions"), all_different
    )
    v5 = validate_v5(
        load_csv(paths["v5_predictions"], "V5 predictions"),
        v3,
        all_different,
    )
    ensemble_v3, v3_changes = reconstruct(v1, decisions, v3, "V3")
    ensemble_v5, v5_changes = reconstruct(v1, decisions, v5, "V5")
    gold = build_gold(v1)
    results = {
        "ensemble_v1": evaluate(v1, gold),
        "ensemble_v3": evaluate(ensemble_v3, gold),
        "ensemble_v5": evaluate(ensemble_v5, gold),
    }
    summaries = {name: metric_summary(result) for name, result in results.items()}
    assert_reference("V1", summaries["ensemble_v1"], EXPECTED_V1_METRICS)
    assert_reference("V3", summaries["ensemble_v3"], EXPECTED_V3_METRICS)
    headline, per_field = comparison_tables(summaries)

    ensemble_v5.to_csv(
        output_dir / "ensemble_v5_predictions.csv", index=False, encoding="utf-8"
    )
    headline.to_csv(
        output_dir / "ensemble_v5_metric_comparison.csv", index=False, encoding="utf-8"
    )
    per_field.to_csv(
        output_dir / "ensemble_v5_per_field_metrics.csv", index=False, encoding="utf-8"
    )
    summary = {
        "experiment": "Ensemble V5 field-aware reconstruction on SFT DEV",
        "locked_schema_gate_passed": True,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "official_validation_used": False,
        "gold_used_for_verifier_selection": False,
        "v2_confidence_used": False,
        "v1_unchanged_outside_65_case_scope": True,
        "v3_and_v5_candidate_mappings_identical": True,
        "verifier_case_count": len(v5),
        "v3_actual_prediction_value_change_count": v3_changes,
        "v5_actual_prediction_value_change_count": v5_changes,
        "metrics": summaries,
        "v5_minus_v1": {
            metric: summaries["ensemble_v5"][metric] - summaries["ensemble_v1"][metric]
            for metric in EXPECTED_V1_METRICS
        },
        "v5_minus_v3": {
            metric: summaries["ensemble_v5"][metric] - summaries["ensemble_v3"][metric]
            for metric in EXPECTED_V1_METRICS
        },
        "v4_full_317_score": None,
        "v4_full_317_score_reason": (
            "Not reconstructed because V4 maxnew512 did not satisfy the locked 65/65 schema gate."
        ),
        "input_paths": {name: str(path) for name, path in paths.items()},
        "input_sha256": {name: file_sha256(path) for name, path in paths.items()},
        "output_files": [
            "ensemble_v5_predictions.csv",
            "ensemble_v5_metric_comparison.csv",
            "ensemble_v5_per_field_metrics.csv",
            "ensemble_v5_summary.json",
        ],
    }
    (output_dir / "ensemble_v5_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("LOCKED V5 RECONSTRUCTION GATE PASSED: 65/65 schema-valid outputs")
    print(f"Saved Ensemble V5 reconstruction/evaluation to: {output_dir}")
    for row in headline.itertuples(index=False):
        print(
            f"{row.metric}: V1={row.ensemble_v1:.12f} "
            f"V3={row.ensemble_v3:.12f} V5={row.ensemble_v5:.12f} "
            f"V5-V1={row.v5_minus_v1:+.12f} V5-V3={row.v5_minus_v3:+.12f}"
        )


if __name__ == "__main__":
    main()
