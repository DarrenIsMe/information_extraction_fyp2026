"""Evaluate the complete FORCE 2x2 cleaning component design."""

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


COMPONENT_DIR = PROJECT_ROOT / "outputs/cleaning_ablation_v1/component_ablation"
METRICS_DIR = COMPONENT_DIR / "metrics"
ANALYSIS_DIR = COMPONENT_DIR / "analysis"
MANIFEST_PATH = COMPONENT_DIR / "conditions.json"
PRIMARY_ORDER = ["C0", "T0", "M0", "C1"]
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
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def directory_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    files = []
    combined = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        file_hash = sha256(file_path)
        relative_path = file_path.relative_to(path).as_posix()
        files.append({"path": relative_path, "sha256": file_hash, "bytes": file_path.stat().st_size})
        combined.update(relative_path.encode("utf-8"))
        combined.update(file_hash.encode("ascii"))
    return {"path": path.relative_to(PROJECT_ROOT).as_posix(), "combined_sha256": combined.hexdigest(), "files": files}


def transition(old_correct: bool, new_correct: bool) -> str:
    if not old_correct and new_correct:
        return "fix"
    if old_correct and not new_correct:
        return "break"
    if old_correct:
        return "both_correct"
    return "both_wrong"


def main() -> None:
    args = parse_args()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    predictions: dict[str, pd.DataFrame] = {}
    gold_frames: dict[str, pd.DataFrame] = {}
    overall_by_condition: dict[str, dict[str, Any]] = {}
    metric_values_by_condition: dict[str, dict[str, float]] = {}
    per_field_frames = []
    comparison_rows = []
    provenance = {}

    for condition_name in PRIMARY_ORDER:
        config = manifest["conditions"][condition_name]
        prediction_path = PROJECT_ROOT / config["prediction_path"]
        gold_path = PROJECT_ROOT / config["gold_path"]
        row = {
            "condition": condition_name,
            "variant": config["variant"],
            "train_text": config["train_text"],
            "membership": config["membership"],
            "annotations": config["annotations"],
            "validation_text": config["validation_text"],
        }
        if prediction_path.exists():
            prediction = pd.read_csv(prediction_path, dtype=str, keep_default_na=False)
            gold = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
            result = evaluate_predictions(prediction, gold, fields=EVAL_FIELDS, id_col="docid", require_all_gold=True)
            predictions[condition_name] = prediction
            gold_frames[condition_name] = gold
            overall_by_condition[condition_name] = result["overall"]
            row.update({metric: result["overall"][metric] for metric in OVERALL_METRICS})
            row["metric_source"] = "recomputed_from_prediction"
            field_frame = result["per_field"].copy()
            field_frame.insert(0, "condition", condition_name)
            per_field_frames.append(field_frame)
            provenance[condition_name] = {
                "prediction_path": config["prediction_path"],
                "prediction_sha256": sha256(prediction_path),
                "gold_path": config["gold_path"],
                "gold_sha256": sha256(gold_path),
            }
        else:
            row.update({metric: None for metric in OVERALL_METRICS})
            if "reported_average_exact_f1" in config:
                row["average_exact_f1"] = config["reported_average_exact_f1"]
                row["metric_source"] = "reported_existing_result_not_recomputed"
            else:
                row["metric_source"] = "prediction_not_available"
        metric_values_by_condition[condition_name] = {
            metric: row[metric] for metric in OVERALL_METRICS if row[metric] is not None
        }
        comparison_rows.append(row)

    missing_predictions = [name for name in PRIMARY_ORDER if name not in predictions]
    if missing_predictions and not args.allow_partial:
        raise FileNotFoundError(f"Missing primary component prediction files: {missing_predictions}")

    comparison_columns = [
        "condition",
        "variant",
        "train_text",
        "membership",
        "annotations",
        "validation_text",
        *OVERALL_METRICS,
        "metric_source",
    ]
    comparison = pd.DataFrame(comparison_rows, columns=comparison_columns)
    comparison.to_csv(METRICS_DIR / "overall_comparison.csv", index=False, encoding="utf-8")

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
    per_field = pd.concat(per_field_frames, ignore_index=True) if per_field_frames else pd.DataFrame(columns=per_field_columns)
    per_field.to_csv(METRICS_DIR / "per_field_all_metrics.csv", index=False, encoding="utf-8")
    if per_field.empty:
        per_field_comparison = pd.DataFrame(columns=["field", *PRIMARY_ORDER])
    else:
        per_field_comparison = (
            per_field.pivot(index="field", columns="condition", values="exact_f1")
            .reindex(index=EVAL_FIELDS, columns=PRIMARY_ORDER)
            .reset_index()
        )
    per_field_comparison.to_csv(METRICS_DIR / "per_field_exact_f1.csv", index=False, encoding="utf-8")

    effect_definitions = [
        ("text_effect_with_original_membership_T0_minus_C0", {"T0": 1, "C0": -1}),
        ("membership_effect_with_original_text_M0_minus_C0", {"M0": 1, "C0": -1}),
        ("text_effect_with_cleaned_membership_C1_minus_M0", {"C1": 1, "M0": -1}),
        ("membership_effect_with_cleaned_text_C1_minus_T0", {"C1": 1, "T0": -1}),
        ("interaction_C1_minus_T0_minus_M0_plus_C0", {"C1": 1, "T0": -1, "M0": -1, "C0": 1}),
    ]
    effect_rows = []
    for effect_name, coefficients in effect_definitions:
        row: dict[str, Any] = {"effect": effect_name}
        for metric in OVERALL_METRICS:
            if all(metric in metric_values_by_condition[name] for name in coefficients):
                row[metric] = sum(
                    coefficient * metric_values_by_condition[name][metric]
                    for name, coefficient in coefficients.items()
                )
            else:
                row[metric] = None
        effect_rows.append(row)
    pd.DataFrame(effect_rows, columns=["effect", *OVERALL_METRICS]).to_csv(
        METRICS_DIR / "component_effects.csv", index=False, encoding="utf-8"
    )

    transition_rows = []
    for old_name, new_name, label in [
        ("C0", "T0", "text_effect_original_membership_C0_to_T0"),
        ("C0", "M0", "membership_effect_C0_to_M0"),
        ("M0", "C1", "text_effect_clean_membership_M0_to_C1"),
        ("T0", "C1", "membership_effect_clean_text_T0_to_C1"),
    ]:
        if old_name not in predictions or new_name not in predictions:
            continue
        gold = gold_frames[new_name].set_index("docid")
        old = predictions[old_name].set_index("docid").reindex(gold.index)
        new = predictions[new_name].set_index("docid").reindex(gold.index)
        if old[EVAL_FIELDS].isna().any().any() or new[EVAL_FIELDS].isna().any().any():
            raise ValueError(f"Docid mismatch for {label}")
        for docid in gold.index:
            for field in EVAL_FIELDS:
                old_correct = exact_match(gold.at[docid, field], old.at[docid, field]) == 1.0
                new_correct = exact_match(gold.at[docid, field], new.at[docid, field]) == 1.0
                transition_rows.append(
                    {
                        "comparison": label,
                        "docid": str(docid),
                        "field": field,
                        "transition": transition(old_correct, new_correct),
                        "gold": gold.at[docid, field],
                        "old_prediction": old.at[docid, field],
                        "new_prediction": new.at[docid, field],
                    }
                )
    transitions = pd.DataFrame(transition_rows)
    affected_columns = ["comparison", "docid", "field", "transition", "gold", "old_prediction", "new_prediction"]
    if transitions.empty:
        summary = pd.DataFrame(columns=["comparison", "field", "fixes", "breaks", "both_correct", "both_wrong", "net_fixes_minus_breaks"])
        affected = pd.DataFrame(columns=affected_columns)
    else:
        counts = transitions.groupby(["comparison", "field", "transition"]).size().unstack(fill_value=0)
        for column in ["fix", "break", "both_correct", "both_wrong"]:
            if column not in counts:
                counts[column] = 0
        summary = counts.reset_index().rename(columns={"fix": "fixes", "break": "breaks"})
        summary["net_fixes_minus_breaks"] = summary["fixes"] - summary["breaks"]
        summary = summary[["comparison", "field", "fixes", "breaks", "both_correct", "both_wrong", "net_fixes_minus_breaks"]]
        affected = transitions[transitions["transition"].isin(["fix", "break"])][affected_columns]
    summary.to_csv(ANALYSIS_DIR / "fix_break_summary.csv", index=False, encoding="utf-8")
    affected.to_csv(ANALYSIS_DIR / "affected_docids.csv", index=False, encoding="utf-8")

    for optional_name in ["M2", "T2"]:
        optional_config = manifest["conditions"][optional_name]
        optional_prediction_path = PROJECT_ROOT / optional_config["prediction_path"]
        optional_output = METRICS_DIR / f"optional_{optional_name}_overall.csv"
        if optional_prediction_path.exists():
            optional_prediction = pd.read_csv(optional_prediction_path, dtype=str, keep_default_na=False)
            optional_gold = pd.read_csv(
                PROJECT_ROOT / optional_config["gold_path"], dtype=str, keep_default_na=False
            )
            optional_result = evaluate_predictions(
                optional_prediction, optional_gold, fields=EVAL_FIELDS,
                id_col="docid", require_all_gold=True,
            )
            pd.DataFrame([optional_result["overall"]]).to_csv(
                optional_output, index=False, encoding="utf-8"
            )
        else:
            pd.DataFrame(columns=OVERALL_METRICS).to_csv(
                optional_output, index=False, encoding="utf-8"
            )

    model_directories = {
        "model_o_new": PROJECT_ROOT / "outputs/cleaning_ablation_v1/models/model_o_new",
        "model_c": PROJECT_ROOT / "outputs/cleaning_ablation_v1/models/model_c",
        "model_m": PROJECT_ROOT / "outputs/cleaning_ablation_v1/models/model_m",
        "model_t": PROJECT_ROOT / "outputs/cleaning_ablation_v1/models/model_t",
    }
    artifact_manifest = {
        "available_recomputed_conditions": sorted(predictions),
        "missing_primary_prediction_files": missing_predictions,
        "prediction_provenance": provenance,
        "datasets": {
            "model_m": directory_manifest(PROJECT_ROOT / "data/sft/direct_json_membership_clean_v1"),
            "model_t": directory_manifest(PROJECT_ROOT / "data/sft/direct_json_text_clean_v1"),
        },
        "original_processed_train": {
            "path": "data/processed/force_2025/train.csv",
            "sha256": sha256(PROJECT_ROOT / "data/processed/force_2025/train.csv"),
        },
        "models": {
            name: {
                "adapter": directory_manifest(path / "final_adapter"),
                "runtime_environment": (
                    {"path": (path / "runtime_environment.json").relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256(path / "runtime_environment.json")}
                    if (path / "runtime_environment.json").exists()
                    else None
                ),
            }
            for name, path in model_directories.items()
        },
        "frozen_training_wrapper_sha256": sha256(PROJECT_ROOT / "scripts/cleaning_ablation/frozen/train_lora_sft_ablation.py"),
        "model_m_config_sha256": sha256(PROJECT_ROOT / "configs/cleaning_ablation_v1/llama3_1_8b_lora_sft_direct_json_membership_clean_v1.yaml"),
        "model_t_config_sha256": sha256(PROJECT_ROOT / "configs/cleaning_ablation_v1/llama3_1_8b_lora_sft_direct_json_text_clean_v1.yaml"),
    }
    (ANALYSIS_DIR / "artifact_hashes.json").write_text(json.dumps(artifact_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"available_recomputed_conditions": sorted(predictions), "missing": missing_predictions, "component_dir": str(COMPONENT_DIR)}, indent=2))


if __name__ == "__main__":
    main()
