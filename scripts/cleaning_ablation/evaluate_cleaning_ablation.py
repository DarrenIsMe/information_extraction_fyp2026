"""Re-evaluate C0-C3 and create fixed-metric ablation comparison artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = PROJECT_ROOT / "scripts/cleaning_ablation/frozen"
for import_path in [FROZEN_DIR, PROJECT_ROOT]:
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from evaluate_ablation_base import EVAL_FIELDS, evaluate_predictions, exact_match


CONDITIONS_PATH = PROJECT_ROOT / "outputs/cleaning_ablation_v1/config/conditions.json"
METRICS_DIR = PROJECT_ROOT / "outputs/cleaning_ablation_v1/metrics"
ANALYSIS_DIR = PROJECT_ROOT / "outputs/cleaning_ablation_v1/analysis"
CONDITION_ORDER = ["C0", "C1", "C2", "C3"]
OVERALL_METRICS = [
    "average_exact_f1",
    "average_exact_precision",
    "average_exact_recall",
    "average_exact_match",
    "average_token_f1",
    "average_jaccard_similarity",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true", help="Evaluate available conditions without requiring C0-C3.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_prediction(condition_name: str, config: dict[str, Any]) -> tuple[Path | None, str | None]:
    primary = PROJECT_ROOT / config["prediction_path"]
    if primary.exists():
        return primary, "ablation_output"
    return None, None


def transition_name(old_correct: bool, new_correct: bool) -> str:
    if not old_correct and new_correct:
        return "fix"
    if old_correct and not new_correct:
        return "break"
    if old_correct and new_correct:
        return "both_correct"
    return "both_wrong"


def main() -> None:
    args = parse_args()
    manifest = json.loads(CONDITIONS_PATH.read_text(encoding="utf-8"))
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    predictions: dict[str, pd.DataFrame] = {}
    gold_by_condition: dict[str, pd.DataFrame] = {}
    comparison_rows = []
    per_field_rows = []
    provenance = {}

    for condition_name in CONDITION_ORDER:
        condition = manifest["conditions"][condition_name]
        prediction_path, source = resolve_prediction(condition_name, condition)
        if prediction_path is None:
            continue
        gold_path = PROJECT_ROOT / condition["gold_path"]
        prediction_df = pd.read_csv(prediction_path, dtype=str, keep_default_na=False)
        gold_df = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
        result = evaluate_predictions(prediction_df, gold_df, fields=EVAL_FIELDS, id_col="docid", require_all_gold=True)

        predictions[condition_name] = prediction_df
        gold_by_condition[condition_name] = gold_df
        overall = result["overall"]
        comparison_rows.append(
            {
                "condition": condition_name,
                "train_data": condition["train_data"],
                "validation_text": condition["validation_text"],
                **{metric: overall[metric] for metric in OVERALL_METRICS},
            }
        )
        field_frame = result["per_field"].copy()
        field_frame.insert(0, "condition", condition_name)
        per_field_rows.append(field_frame)
        pd.DataFrame([overall]).to_csv(METRICS_DIR / f"{condition_name}_overall.csv", index=False, encoding="utf-8")
        field_frame.to_csv(METRICS_DIR / f"{condition_name}_per_field.csv", index=False, encoding="utf-8")
        provenance[condition_name] = {
            "prediction_path": prediction_path.relative_to(PROJECT_ROOT).as_posix(),
            "prediction_source": source,
            "prediction_sha256": sha256(prediction_path),
            "gold_path": condition["gold_path"],
            "gold_sha256": sha256(gold_path),
            "rows": len(gold_df),
        }

    missing = [condition for condition in CONDITION_ORDER if condition not in predictions]
    overall_columns = [
        "n_gold_examples",
        "n_evaluated_examples",
        "n_extra_prediction_docids",
        *OVERALL_METRICS,
    ]
    per_field_columns = [
        "condition",
        "field",
        "exact_match",
        "exact_precision",
        "exact_recall",
        "exact_f1",
        "token_f1",
        "jaccard_similarity",
        "n_examples",
        "tp",
        "fp",
        "fn",
    ]
    for condition_name in missing:
        pd.DataFrame(columns=overall_columns).to_csv(
            METRICS_DIR / f"{condition_name}_overall.csv", index=False, encoding="utf-8"
        )
        pd.DataFrame(columns=per_field_columns).to_csv(
            METRICS_DIR / f"{condition_name}_per_field.csv", index=False, encoding="utf-8"
        )
    if missing and not args.allow_partial:
        raise FileNotFoundError(f"Missing prediction files for: {missing}. Run their TC1 jobs or use --allow-partial.")

    comparison_columns = ["condition", "train_data", "validation_text", *OVERALL_METRICS]
    comparison = pd.DataFrame(comparison_rows, columns=comparison_columns)
    if not comparison.empty:
        comparison["condition"] = pd.Categorical(comparison["condition"], CONDITION_ORDER, ordered=True)
        comparison = comparison.sort_values("condition").reset_index(drop=True)
        comparison["condition"] = comparison["condition"].astype(str)
    comparison.to_csv(METRICS_DIR / "condition_comparison.csv", index=False, encoding="utf-8")

    per_field = pd.concat(per_field_rows, ignore_index=True) if per_field_rows else pd.DataFrame(columns=per_field_columns)
    per_field.to_csv(METRICS_DIR / "all_conditions_per_field.csv", index=False, encoding="utf-8")
    if not per_field.empty:
        pivot = per_field.pivot(index="field", columns="condition", values="exact_f1").reindex(columns=CONDITION_ORDER)
        per_field_comparison = pivot.reset_index()
    else:
        per_field_comparison = pd.DataFrame(columns=["field", *CONDITION_ORDER])
    per_field_comparison.to_csv(METRICS_DIR / "per_field_exact_f1_comparison.csv", index=False, encoding="utf-8")

    effects = []
    if not missing:
        indexed = comparison.set_index("condition")
        formulas = {
            "training_cleaning_effect_C1_minus_C0": (1, -1, 0, 0),
            "input_cleaning_effect_C2_minus_C0": (0, -1, 1, 0),
            "full_cleaning_effect_C3_minus_C0": (0, -1, 0, 1),
            "interaction_C3_minus_C1_minus_C2_plus_C0": (-1, 1, -1, 1),
        }
        for effect_name, (c1, c0, c2, c3) in formulas.items():
            row = {"effect": effect_name}
            for metric in OVERALL_METRICS:
                row[metric] = (
                    c0 * indexed.loc["C0", metric]
                    + c1 * indexed.loc["C1", metric]
                    + c2 * indexed.loc["C2", metric]
                    + c3 * indexed.loc["C3", metric]
                )
            effects.append(row)
    pd.DataFrame(effects, columns=["effect"] + OVERALL_METRICS).to_csv(
        METRICS_DIR / "effect_decomposition.csv", index=False, encoding="utf-8"
    )

    transition_rows = []
    for new_condition in ["C1", "C2", "C3"]:
        if "C0" not in predictions or new_condition not in predictions:
            continue
        baseline = predictions["C0"].set_index("docid")
        new = predictions[new_condition].set_index("docid")
        gold = gold_by_condition[new_condition].set_index("docid")
        if list(baseline.index) != list(new.index) or list(baseline.index) != list(gold.index):
            baseline = baseline.reindex(gold.index)
            new = new.reindex(gold.index)
            if baseline[EVAL_FIELDS].isna().any().any() or new[EVAL_FIELDS].isna().any().any():
                raise ValueError(f"Docid mismatch in C0 to {new_condition} comparison")
        for docid in gold.index:
            for field in EVAL_FIELDS:
                old_correct = exact_match(gold.at[docid, field], baseline.at[docid, field]) == 1.0
                new_correct = exact_match(gold.at[docid, field], new.at[docid, field]) == 1.0
                transition_rows.append(
                    {
                        "comparison": f"C0_to_{new_condition}",
                        "docid": str(docid),
                        "field": field,
                        "transition": transition_name(old_correct, new_correct),
                        "gold": gold.at[docid, field],
                        "c0_prediction": baseline.at[docid, field],
                        "new_prediction": new.at[docid, field],
                    }
                )
    transitions = pd.DataFrame(transition_rows)
    if transitions.empty:
        summary_columns = ["comparison", "field", "fixes", "breaks", "both_correct", "both_wrong", "net_fixes_minus_breaks"]
        transition_summary = pd.DataFrame(columns=summary_columns)
        affected = pd.DataFrame(columns=["comparison", "docid", "field", "transition", "gold", "c0_prediction", "new_prediction"])
    else:
        counts = transitions.groupby(["comparison", "field", "transition"]).size().unstack(fill_value=0)
        for column in ["fix", "break", "both_correct", "both_wrong"]:
            if column not in counts:
                counts[column] = 0
        transition_summary = counts.reset_index().rename(columns={"fix": "fixes", "break": "breaks"})
        transition_summary["net_fixes_minus_breaks"] = transition_summary["fixes"] - transition_summary["breaks"]
        transition_summary = transition_summary[
            ["comparison", "field", "fixes", "breaks", "both_correct", "both_wrong", "net_fixes_minus_breaks"]
        ]
        affected = transitions[transitions["transition"].isin(["fix", "break"])].copy()
    transition_summary.to_csv(ANALYSIS_DIR / "sample_transition_summary.csv", index=False, encoding="utf-8")
    affected.to_csv(ANALYSIS_DIR / "sample_transition_docids.csv", index=False, encoding="utf-8")

    historical = manifest["historical_c0"]
    historical_overall_path = PROJECT_ROOT / historical["overall_metrics_path"]
    historical_per_field_path = PROJECT_ROOT / historical["per_field_metrics_path"]
    historical_prediction_path = PROJECT_ROOT / historical["prediction_path"]
    historical_overall = pd.read_csv(historical_overall_path, dtype=str, keep_default_na=False)
    historical_per_field = pd.read_csv(historical_per_field_path, dtype=str, keep_default_na=False)
    historical_overall.insert(0, "reference", "HISTORICAL_C0")
    historical_per_field.insert(0, "reference", "HISTORICAL_C0")
    historical_overall.to_csv(METRICS_DIR / "historical_c0_reference_overall.csv", index=False, encoding="utf-8")
    historical_per_field.to_csv(METRICS_DIR / "historical_c0_reference_per_field.csv", index=False, encoding="utf-8")

    historical_overall_differences = []
    historical_field_differences = []
    if "C0" in predictions:
        new_overall = comparison.set_index("condition").loc["C0"]
        old_overall = historical_overall.iloc[0]
        for metric in OVERALL_METRICS:
            new_value = float(new_overall[metric])
            old_value = float(old_overall[metric])
            historical_overall_differences.append(
                {
                    "metric": metric,
                    "new_c0": new_value,
                    "historical_c0": old_value,
                    "signed_difference": new_value - old_value,
                    "absolute_difference": abs(new_value - old_value),
                }
            )
        new_per_field = per_field[per_field["condition"] == "C0"].set_index("field")
        old_per_field = historical_per_field.set_index("field")
        for field in EVAL_FIELDS:
            for metric in ["exact_match", "exact_precision", "exact_recall", "exact_f1", "token_f1", "jaccard_similarity"]:
                new_value = float(new_per_field.at[field, metric])
                old_value = float(old_per_field.at[field, metric])
                historical_field_differences.append(
                    {
                        "field": field,
                        "metric": metric,
                        "new_c0": new_value,
                        "historical_c0": old_value,
                        "signed_difference": new_value - old_value,
                        "absolute_difference": abs(new_value - old_value),
                    }
                )
    pd.DataFrame(
        historical_overall_differences,
        columns=["metric", "new_c0", "historical_c0", "signed_difference", "absolute_difference"],
    ).to_csv(METRICS_DIR / "historical_reproduction_overall.csv", index=False, encoding="utf-8")
    pd.DataFrame(
        historical_field_differences,
        columns=["field", "metric", "new_c0", "historical_c0", "signed_difference", "absolute_difference"],
    ).to_csv(METRICS_DIR / "historical_reproduction_per_field.csv", index=False, encoding="utf-8")
    historical_status = {
        "historical_c0_is_reference_only": True,
        "new_c0_available": "C0" in predictions,
        "historical_average_exact_f1": historical["average_exact_f1"],
        "new_c0_average_exact_f1": (
            float(comparison.set_index("condition").loc["C0", "average_exact_f1"]) if "C0" in predictions else None
        ),
        "absolute_average_exact_f1_difference": (
            historical_overall_differences[0]["absolute_difference"] if historical_overall_differences else None
        ),
        "interpretation_gate": "Review the historical comparison before interpreting C0-C3; no automatic tolerance was invented.",
    }
    (ANALYSIS_DIR / "historical_reproduction_status.json").write_text(
        json.dumps(historical_status, indent=2) + "\n", encoding="utf-8"
    )

    runtime_paths = {
        "model_o_new": PROJECT_ROOT / "outputs/cleaning_ablation_v1/models/model_o_new/runtime_environment.json",
        "model_c": PROJECT_ROOT / "outputs/cleaning_ablation_v1/models/model_c/runtime_environment.json",
    }
    runtime_reports = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in runtime_paths.items()
        if path.exists()
    }
    runtime_comparison = {
        "available": sorted(runtime_reports),
        "missing": sorted(set(runtime_paths) - set(runtime_reports)),
        "python_identical": None,
        "package_versions_identical": None,
        "cache_settings_identical": None,
    }
    if set(runtime_reports) == set(runtime_paths):
        model_o_runtime = runtime_reports["model_o_new"]
        model_c_runtime = runtime_reports["model_c"]
        runtime_comparison.update(
            {
                "python_identical": model_o_runtime["python"] == model_c_runtime["python"],
                "package_versions_identical": model_o_runtime["packages"] == model_c_runtime["packages"],
                "cache_settings_identical": model_o_runtime["environment"] == model_c_runtime["environment"],
                "model_o_new": model_o_runtime,
                "model_c": model_c_runtime,
            }
        )
    (ANALYSIS_DIR / "runtime_environment_comparison.json").write_text(
        json.dumps(runtime_comparison, indent=2) + "\n", encoding="utf-8"
    )
    (ANALYSIS_DIR / "prediction_hashes.json").write_text(
        json.dumps(
            {
                "available_primary_conditions": list(predictions),
                "missing_primary_conditions": missing,
                "primary_provenance": provenance,
                "historical_c0_reference": {
                    "prediction_path": historical["prediction_path"],
                    "prediction_sha256": sha256(historical_prediction_path),
                    "reference_only": True,
                },
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"available_primary_conditions": list(predictions), "missing_primary_conditions": missing, "metrics_dir": str(METRICS_DIR), "analysis_dir": str(ANALYSIS_DIR)}, indent=2))


if __name__ == "__main__":
    main()
