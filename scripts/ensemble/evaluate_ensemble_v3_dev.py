"""Reconstruct and evaluate Ensemble V3 from audited verifier decisions."""

from __future__ import annotations

import argparse
import hashlib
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
    INVALID_PREDICTION,
    metric_summary,
)
from src.evaluate import EVAL_FIELDS, evaluate_predictions, value_to_string  # noqa: E402


TASK2_FIELDS = EVAL_FIELDS[1:]
EXPECTED_ROWS = 317
EXPECTED_DECISIONS = EXPECTED_ROWS * len(EVAL_FIELDS)
EXPECTED_VERIFIER_CASES = 65
EXPECTED_V1_METRICS = {
    "task1_food_safety_event_exact_f1": 0.946372239748,
    "task2_six_field_average_exact_f1": 0.724494758351,
    "seven_field_average_exact_f1": 0.756191541408,
}

DEFAULT_V1_PREDICTIONS = (
    "outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/ensemble_predictions.csv"
)
DEFAULT_V1_DECISIONS = (
    "outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/field_vote_decisions.csv"
)
DEFAULT_VERIFIER = (
    "outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev/"
    "verifier_predictions.csv"
)
DEFAULT_OUTPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-predictions", default=DEFAULT_V1_PREDICTIONS)
    parser.add_argument("--v1-decisions", default=DEFAULT_V1_DECISIONS)
    parser.add_argument("--verifier-predictions", default=DEFAULT_VERIFIER)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns {missing}; found {list(frame.columns)}")


def parse_bool(value: Any, label: str) -> bool:
    normalized = value_to_string(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Cannot parse {label} as boolean: {value!r}")


def load_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def validate_v1(
    ensemble: pd.DataFrame, decisions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(
        ensemble,
        ["sample_index", "docid", "ensemble_valid", *EVAL_FIELDS,
         *(f"gold_{field}" for field in EVAL_FIELDS)],
        "Ensemble V1 predictions",
    )
    require_columns(
        decisions,
        [
            "sample_index",
            "docid",
            "field",
            "ensemble_valid",
            "llama_candidate",
            "qwen_candidate",
            "gemma_candidate",
            "agreement_pattern",
            "selected_source",
            "selected_candidate",
            "gold",
        ],
        "Ensemble V1 field decisions",
    )
    if len(ensemble) != EXPECTED_ROWS or ensemble["docid"].nunique() != EXPECTED_ROWS:
        raise ValueError(
            f"V1 rows={len(ensemble)}, unique_docids={ensemble['docid'].nunique()}; "
            f"expected {EXPECTED_ROWS}"
        )
    if ensemble["docid"].duplicated().any():
        raise ValueError("V1 ensemble contains duplicate docids")
    if len(decisions) != EXPECTED_DECISIONS:
        raise ValueError(f"V1 decisions={len(decisions)}; expected {EXPECTED_DECISIONS}")
    if decisions[["docid", "field"]].duplicated().any():
        raise ValueError("V1 decisions contain duplicate docid/field pairs")
    if set(decisions["field"]) != set(EVAL_FIELDS):
        raise ValueError("V1 decisions do not contain exactly the seven FORCE fields")

    all_different = decisions[decisions["agreement_pattern"] == "all_three_different"]
    if len(all_different) != EXPECTED_VERIFIER_CASES:
        raise ValueError(
            f"V1 all-three-different cases={len(all_different)}; "
            f"expected {EXPECTED_VERIFIER_CASES}"
        )
    if set(all_different["field"]) - set(TASK2_FIELDS):
        raise ValueError("V1 all-three-different scope contains a non-Task-2 field")
    if INVALID_DOCID in set(all_different["docid"]):
        raise ValueError(f"Invalid docid {INVALID_DOCID} entered the V3 verifier scope")

    invalid_row = ensemble[ensemble["docid"] == INVALID_DOCID]
    if len(invalid_row) != 1:
        raise ValueError(f"Expected one preserved invalid row for docid {INVALID_DOCID}")
    if parse_bool(invalid_row.iloc[0]["ensemble_valid"], "ensemble_valid"):
        raise ValueError(f"docid {INVALID_DOCID} unexpectedly became valid")
    if any(invalid_row.iloc[0][field] != INVALID_PREDICTION for field in EVAL_FIELDS):
        raise ValueError(f"docid {INVALID_DOCID} no longer uses the V1 invalid sentinel")
    return ensemble, decisions


def validate_verifier(
    verifier: pd.DataFrame, all_different: pd.DataFrame
) -> pd.DataFrame:
    require_columns(
        verifier,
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
            "selected_candidate",
            "selected_source",
            "selected_value",
            "parse_success",
            "schema_success",
            "gold_used_for_verification",
            "extraction_adapter_loaded",
        ],
        "V3 verifier predictions",
    )
    if len(verifier) != EXPECTED_VERIFIER_CASES:
        raise ValueError(
            f"V3 verifier rows={len(verifier)}; expected {EXPECTED_VERIFIER_CASES}"
        )
    if verifier[["docid", "field"]].duplicated().any():
        raise ValueError("V3 verifier contains duplicate docid/field pairs")
    if any(not parse_bool(value, "parse_success") for value in verifier["parse_success"]):
        raise ValueError("At least one V3 verifier output failed JSON parsing")
    if any(not parse_bool(value, "schema_success") for value in verifier["schema_success"]):
        raise ValueError("At least one V3 verifier output failed the strict schema")
    if any(parse_bool(value, "gold_used_for_verification") for value in verifier["gold_used_for_verification"]):
        raise ValueError("A verifier row claims that gold was used during selection")
    if any(parse_bool(value, "extraction_adapter_loaded") for value in verifier["extraction_adapter_loaded"]):
        raise ValueError("A verifier row claims that an extraction adapter was loaded")

    expected_keys = set(zip(all_different["docid"], all_different["field"]))
    actual_keys = set(zip(verifier["docid"], verifier["field"]))
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)[:10]
        extra = sorted(actual_keys - expected_keys)[:10]
        raise ValueError(f"V3 case scope differs from V1; missing={missing}, extra={extra}")

    decision_index = all_different.set_index(["docid", "field"], drop=False)
    for row in verifier.itertuples(index=False):
        key = (value_to_string(row.docid), value_to_string(row.field))
        decision = decision_index.loc[key]
        if value_to_string(row.gold) != value_to_string(decision["gold"]):
            raise ValueError(f"Gold mismatch for verifier case {key}")
        selected_position = value_to_string(row.selected_candidate)
        if selected_position not in {"A", "B", "C"}:
            raise ValueError(f"Invalid selected position for verifier case {key}")
        positions_to_sources = {
            position: value_to_string(getattr(row, f"source_{position}"))
            for position in ("A", "B", "C")
        }
        if set(positions_to_sources.values()) != {"llama", "qwen", "gemma"}:
            raise ValueError(f"Incomplete source permutation for verifier case {key}")
        for position, source in positions_to_sources.items():
            verifier_candidate = value_to_string(getattr(row, f"candidate_{position}"))
            v1_candidate = value_to_string(decision[f"{source}_candidate"])
            if verifier_candidate != v1_candidate:
                raise ValueError(
                    f"Candidate changed for verifier case {key}, position={position}"
                )
        expected_source = positions_to_sources[selected_position]
        expected_value = value_to_string(getattr(row, f"candidate_{selected_position}"))
        if value_to_string(row.selected_source) != expected_source:
            raise ValueError(f"Selected source/mapping mismatch for verifier case {key}")
        if value_to_string(row.selected_value) != expected_value:
            raise ValueError(f"Selected value/position mismatch for verifier case {key}")
    return verifier


def build_gold(ensemble: pd.DataFrame) -> pd.DataFrame:
    gold = ensemble[["docid"]].copy()
    for field in EVAL_FIELDS:
        gold[field] = ensemble[f"gold_{field}"]
    return gold


def reconstruct_v3(
    v1: pd.DataFrame, decisions: pd.DataFrame, verifier: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    v3 = v1.copy()
    row_by_docid = {docid: index for index, docid in v3["docid"].items()}
    actual_value_changes = 0
    for row in verifier.itertuples(index=False):
        docid = value_to_string(row.docid)
        field = value_to_string(row.field)
        row_index = row_by_docid[docid]
        old_value = value_to_string(v3.at[row_index, field])
        new_value = value_to_string(row.selected_value)
        actual_value_changes += int(old_value != new_value)
        v3.at[row_index, field] = new_value

    verifier_keys = set(zip(verifier["docid"], verifier["field"]))
    verifier_index = verifier.set_index(["docid", "field"])
    decision_index = decisions.set_index(["docid", "field"], drop=False)
    for docid, field in decision_index.index:
        row_index = row_by_docid[docid]
        actual = value_to_string(v3.at[row_index, field])
        if (docid, field) in verifier_keys:
            expected = value_to_string(
                verifier_index.loc[(docid, field), "selected_value"]
            )
        else:
            expected = value_to_string(v1.at[row_index, field])
        if actual != expected:
            raise RuntimeError(f"Reconstruction mismatch for docid={docid} field={field}")

    invalid_v1 = v1[v1["docid"] == INVALID_DOCID].iloc[0]
    invalid_v3 = v3[v3["docid"] == INVALID_DOCID].iloc[0]
    if not invalid_v1.equals(invalid_v3):
        raise RuntimeError(f"Invalid docid {INVALID_DOCID} changed during V3 reconstruction")
    return v3, actual_value_changes


def compare_metrics(v1_result: dict[str, Any], v3_result: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    v1_summary = metric_summary(v1_result)
    v3_summary = metric_summary(v3_result)
    metric_rows = []
    for metric in EXPECTED_V1_METRICS:
        metric_rows.append(
            {
                "metric": metric,
                "ensemble_v1": v1_summary[metric],
                "ensemble_v3": v3_summary[metric],
                "absolute_difference_v3_minus_v1": v3_summary[metric] - v1_summary[metric],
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
            old = v1_summary["per_field"][field][metric]
            new = v3_summary["per_field"][field][metric]
            row[f"v1_{metric}"] = old
            row[f"v3_{metric}"] = new
            row[f"difference_{metric}"] = new - old
        field_rows.append(row)
    return pd.DataFrame(metric_rows), pd.DataFrame(field_rows)


def main() -> None:
    args = parse_args()
    paths = {
        "v1_predictions": resolve_path(args.v1_predictions),
        "v1_decisions": resolve_path(args.v1_decisions),
        "verifier_predictions": resolve_path(args.verifier_predictions),
    }
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    v1, decisions = validate_v1(
        load_csv(paths["v1_predictions"], "Ensemble V1 predictions"),
        load_csv(paths["v1_decisions"], "Ensemble V1 field decisions"),
    )
    all_different = decisions[decisions["agreement_pattern"] == "all_three_different"].copy()
    verifier = validate_verifier(
        load_csv(paths["verifier_predictions"], "V3 verifier predictions"),
        all_different,
    )
    v3, actual_value_changes = reconstruct_v3(v1, decisions, verifier)
    gold = build_gold(v1)
    v1_result = evaluate_predictions(
        v1[["docid", *EVAL_FIELDS]], gold, fields=EVAL_FIELDS, id_col="docid"
    )
    v3_result = evaluate_predictions(
        v3[["docid", *EVAL_FIELDS]], gold, fields=EVAL_FIELDS, id_col="docid"
    )
    v1_summary = metric_summary(v1_result)
    v3_summary = metric_summary(v3_result)
    for metric, expected in EXPECTED_V1_METRICS.items():
        actual = v1_summary[metric]
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError(
                f"V1 reference metric changed: {metric}={actual}, expected {expected}"
            )

    comparison, per_field = compare_metrics(v1_result, v3_result)
    v3.to_csv(output_dir / "ensemble_v3_predictions.csv", index=False, encoding="utf-8")
    comparison.to_csv(output_dir / "ensemble_v3_metric_comparison.csv", index=False, encoding="utf-8")
    per_field.to_csv(output_dir / "ensemble_v3_per_field_metrics.csv", index=False, encoding="utf-8")
    summary = {
        "experiment": "Ensemble V3: V1 with Qwen evidence verification on 65 all-different cases",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "official_validation_used": False,
        "gold_used_for_verifier_selection": False,
        "confidence_v2_used": False,
        "v1_unchanged_outside_verifier_scope": True,
        "verifier_case_count": len(verifier),
        "actual_prediction_value_change_count": actual_value_changes,
        "invalid_docid": INVALID_DOCID,
        "invalid_docid_preserved": True,
        "ensemble_v1_metrics": v1_summary,
        "ensemble_v3_metrics": v3_summary,
        "v3_minus_v1": {
            metric: v3_summary[metric] - v1_summary[metric]
            for metric in EXPECTED_V1_METRICS
        },
        "input_paths": {name: str(path) for name, path in paths.items()},
        "input_sha256": {name: file_sha256(path) for name, path in paths.items()},
        "output_files": [
            "ensemble_v3_predictions.csv",
            "ensemble_v3_metric_comparison.csv",
            "ensemble_v3_per_field_metrics.csv",
            "ensemble_v3_summary.json",
        ],
    }
    (output_dir / "ensemble_v3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved Ensemble V3 reconstruction/evaluation to: {output_dir}")
    for row in comparison.itertuples(index=False):
        print(
            f"{row.metric}: V1={row.ensemble_v1:.12f} "
            f"V3={row.ensemble_v3:.12f} "
            f"delta={row.absolute_difference_v3_minus_v1:+.12f}"
        )


if __name__ == "__main__":
    main()
