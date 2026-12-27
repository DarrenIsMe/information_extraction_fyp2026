"""Compare locked Llama baseline and R2 predictions on official validation.

This script is analysis-only. It reads existing prediction/evaluation artifacts
and writes new changed-case tables under data/revised_force/analysis/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import EVAL_FIELDS, exact_match, normalize_text, token_f1


ID_COL = "docid"
EXPECTED_ROWS = 357
FOCUS_FIELDS = ["cause", "disease", "number_of_people_affected", "location"]

GOLD_PATH = PROJECT_ROOT / "data/processed/force_2025/validation.csv"
BASELINE_DIR = PROJECT_ROOT / "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256"
BASELINE_PREDICTIONS_PATH = BASELINE_DIR / "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
BASELINE_RUN_SUMMARY_PATH = BASELINE_DIR / "run_summary.json"
BASELINE_EVALUATION_SUMMARY_PATH = BASELINE_DIR / "lora_sft_direct_json_v2_response_only_full_1epoch_validation_evaluation_summary.csv"
BASELINE_PER_SAMPLE_PATH = BASELINE_DIR / "lora_sft_direct_json_v2_response_only_full_1epoch_validation_per_sample_evaluation.csv"

R2_DIR = PROJECT_ROOT / "outputs/revised_force/llama3_1_8b/r2_weak_field_aux/validation_maxnew256"
R2_PREDICTIONS_PATH = R2_DIR / "llama3_1_8b_r2_weak_field_aux_validation_full_predictions.csv"
R2_RUN_SUMMARY_PATH = R2_DIR / "run_summary.json"
R2_EVALUATION_SUMMARY_PATH = R2_DIR / "llama3_1_8b_r2_weak_field_aux_validation_full_evaluation_summary.csv"
R2_PER_SAMPLE_PATH = R2_DIR / "llama3_1_8b_r2_weak_field_aux_validation_full_per_sample_evaluation.csv"

OUTPUT_DIR = PROJECT_ROOT / "data/revised_force/analysis/r2_changed_case_analysis"

EXPECTED_BASELINE_F1 = 0.7678148308124447
EXPECTED_R2_F1 = 0.7662034157095674
EXPECTED_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required files are missing: {missing}")


def verify_run_summary(summary: dict[str, Any], label: str, expected_f1: float) -> None:
    model = summary.get("base_model", summary.get("model_name"))
    if model != EXPECTED_MODEL:
        raise ValueError(f"{label} model is {model!r}; expected {EXPECTED_MODEL!r}.")
    if summary.get("split") != "validation":
        raise ValueError(f"{label} split is {summary.get('split')!r}; expected 'validation'.")
    if int(summary.get("n_evaluated_examples", -1)) != EXPECTED_ROWS:
        raise ValueError(f"{label} did not evaluate exactly {EXPECTED_ROWS} records.")
    actual_f1 = float(summary.get("average_exact_f1", -1.0))
    if abs(actual_f1 - expected_f1) > 1e-12:
        raise ValueError(f"{label} average exact F1 is {actual_f1}; expected {expected_f1}.")


def verify_evaluation_summary(path: Path, label: str, expected_f1: float) -> None:
    summary = pd.read_csv(path)
    if len(summary) != 1:
        raise ValueError(f"{label} evaluation summary must contain exactly one row.")
    row = summary.iloc[0]
    if int(row["n_gold_examples"]) != EXPECTED_ROWS or int(row["n_evaluated_examples"]) != EXPECTED_ROWS:
        raise ValueError(f"{label} evaluation summary is not based on 357 gold/evaluated records.")
    if int(row["n_extra_prediction_docids"]) != 0:
        raise ValueError(f"{label} evaluation summary reports extra prediction docids.")
    actual_f1 = float(row["average_exact_f1"])
    if abs(actual_f1 - expected_f1) > 1e-12:
        raise ValueError(f"{label} evaluation-summary F1 is {actual_f1}; expected {expected_f1}.")


def verify_predictions(df: pd.DataFrame, label: str) -> pd.DataFrame:
    required_columns = [ID_COL, "text", *EVAL_FIELDS, *[f"gold_{field}" for field in EVAL_FIELDS]]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} predictions are missing columns: {missing}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"{label} has {len(df)} rows; expected {EXPECTED_ROWS}.")
    prepared = df.copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    duplicates = prepared.loc[prepared[ID_COL].duplicated(), ID_COL].tolist()
    if duplicates:
        raise ValueError(f"{label} contains duplicate docids: {duplicates[:10]}")
    return prepared


def verify_per_sample_metrics(
    predictions: pd.DataFrame,
    per_sample: pd.DataFrame,
    label: str,
) -> None:
    prepared = per_sample.copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    if len(prepared) != EXPECTED_ROWS or prepared[ID_COL].duplicated().any():
        raise ValueError(f"{label} per-sample evaluation does not contain 357 unique docids.")
    by_docid = prepared.set_index(ID_COL)
    for _, row in predictions.iterrows():
        docid = row[ID_COL]
        for field in EVAL_FIELDS:
            gold = row[f"gold_{field}"]
            expected_exact = float(by_docid.loc[docid, f"{field}_exact_match"])
            expected_token_f1 = float(by_docid.loc[docid, f"{field}_token_f1"])
            if exact_match(row[field], gold) != expected_exact:
                raise ValueError(f"{label} exact-match mismatch for docid={docid}, field={field}.")
            if abs(token_f1(row[field], gold) - expected_token_f1) > 1e-12:
                raise ValueError(f"{label} token-F1 mismatch for docid={docid}, field={field}.")


def verify_common_gold(gold: pd.DataFrame, baseline: pd.DataFrame, r2: pd.DataFrame) -> None:
    gold = gold.copy()
    gold[ID_COL] = gold[ID_COL].astype(str)
    if len(gold) != EXPECTED_ROWS or gold[ID_COL].duplicated().any():
        raise ValueError("Official validation gold does not contain 357 unique docids.")
    gold_docids = set(gold[ID_COL])
    baseline_docids = set(baseline[ID_COL])
    r2_docids = set(r2[ID_COL])
    if baseline_docids != gold_docids or r2_docids != gold_docids:
        raise ValueError("Baseline, R2, and official validation docid sets are not identical.")

    gold_by_docid = gold.set_index(ID_COL)
    for label, frame in [("baseline", baseline), ("R2", r2)]:
        by_docid = frame.set_index(ID_COL)
        for docid in gold_by_docid.index:
            if by_docid.loc[docid, "text"] != gold_by_docid.loc[docid, "text"]:
                raise ValueError(f"{label} article text differs from official validation for docid={docid}.")
            for field in EVAL_FIELDS:
                if by_docid.loc[docid, f"gold_{field}"] != gold_by_docid.loc[docid, field]:
                    raise ValueError(f"{label} embedded gold differs for docid={docid}, field={field}.")


def classify_changed_case(baseline_correct: bool, r2_correct: bool) -> str:
    if baseline_correct and r2_correct:
        return "BOTH_CORRECT_DIFFERENT"
    if not baseline_correct and r2_correct:
        return "FIX"
    if baseline_correct and not r2_correct:
        return "BREAK"
    return "BOTH_WRONG_CHANGED"


def build_analysis_rows(
    gold: pd.DataFrame,
    baseline: pd.DataFrame,
    r2: pd.DataFrame,
) -> pd.DataFrame:
    baseline_by_docid = baseline.set_index(ID_COL)
    r2_by_docid = r2.set_index(ID_COL)
    rows: list[dict[str, Any]] = []

    for _, gold_row in gold.iterrows():
        docid = str(gold_row[ID_COL])
        for field in EVAL_FIELDS:
            gold_value = gold_row[field]
            baseline_value = baseline_by_docid.loc[docid, field]
            r2_value = r2_by_docid.loc[docid, field]
            baseline_correct = bool(exact_match(baseline_value, gold_value))
            r2_correct = bool(exact_match(r2_value, gold_value))
            raw_equal = baseline_value == r2_value
            normalized_equal = normalize_text(baseline_value) == normalize_text(r2_value)
            category = "UNCHANGED"
            if not raw_equal:
                category = classify_changed_case(baseline_correct, r2_correct)

            rows.append(
                {
                    ID_COL: docid,
                    "field": field,
                    "article_text": gold_row["text"],
                    "gold": gold_value,
                    "baseline_prediction": baseline_value,
                    "r2_prediction": r2_value,
                    "predictions_raw_equal": raw_equal,
                    "predictions_normalized_equal": normalized_equal,
                    "baseline_exact_correct": baseline_correct,
                    "r2_exact_correct": r2_correct,
                    "baseline_token_f1": token_f1(baseline_value, gold_value),
                    "r2_token_f1": token_f1(r2_value, gold_value),
                    "token_f1_change": token_f1(r2_value, gold_value) - token_f1(baseline_value, gold_value),
                    "category": category,
                }
            )

    return pd.DataFrame(rows)


def build_field_summary(all_cases: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for field in EVAL_FIELDS:
        field_rows = all_cases.loc[all_cases["field"] == field].copy()
        changed = field_rows.loc[~field_rows["predictions_raw_equal"]]
        both_correct = int((field_rows["baseline_exact_correct"] & field_rows["r2_exact_correct"]).sum())
        fixes = int((~field_rows["baseline_exact_correct"] & field_rows["r2_exact_correct"]).sum())
        breaks = int((field_rows["baseline_exact_correct"] & ~field_rows["r2_exact_correct"]).sum())
        both_wrong = int((~field_rows["baseline_exact_correct"] & ~field_rows["r2_exact_correct"]).sum())
        changed_count = len(changed)
        rows.append(
            {
                "field": field,
                "baseline_correct_r2_correct": both_correct,
                "baseline_wrong_r2_correct_fixes": fixes,
                "baseline_correct_r2_wrong_breaks": breaks,
                "baseline_wrong_r2_wrong": both_wrong,
                "predictions_raw_equal": int(field_rows["predictions_raw_equal"].sum()),
                "predictions_normalized_equal": int(field_rows["predictions_normalized_equal"].sum()),
                "predictions_changed_raw": changed_count,
                "fixes": fixes,
                "breaks": breaks,
                "net_fixes": fixes - breaks,
                "fix_rate_among_changed": fixes / changed_count if changed_count else 0.0,
                "break_rate_among_changed": breaks / changed_count if changed_count else 0.0,
                "both_wrong_changed": int((changed["category"] == "BOTH_WRONG_CHANGED").sum()),
                "both_correct_different": int((changed["category"] == "BOTH_CORRECT_DIFFERENT").sum()),
            }
        )
    return pd.DataFrame(rows)


def build_category_counts(focus_changed: pd.DataFrame) -> pd.DataFrame:
    counts = (
        focus_changed.groupby(["field", "category"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    totals = focus_changed.groupby("field").size().rename("field_changed_total")
    counts = counts.join(totals, on="field")
    counts["percentage_of_field_changes"] = counts["count"] / counts["field_changed_total"]
    return counts


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    required_paths = [
        GOLD_PATH,
        BASELINE_PREDICTIONS_PATH,
        BASELINE_RUN_SUMMARY_PATH,
        BASELINE_EVALUATION_SUMMARY_PATH,
        BASELINE_PER_SAMPLE_PATH,
        R2_PREDICTIONS_PATH,
        R2_RUN_SUMMARY_PATH,
        R2_EVALUATION_SUMMARY_PATH,
        R2_PER_SAMPLE_PATH,
    ]
    require_files(required_paths)

    baseline_summary = read_json(BASELINE_RUN_SUMMARY_PATH)
    r2_summary = read_json(R2_RUN_SUMMARY_PATH)
    verify_run_summary(baseline_summary, "baseline", EXPECTED_BASELINE_F1)
    verify_run_summary(r2_summary, "R2", EXPECTED_R2_F1)
    verify_evaluation_summary(BASELINE_EVALUATION_SUMMARY_PATH, "baseline", EXPECTED_BASELINE_F1)
    verify_evaluation_summary(R2_EVALUATION_SUMMARY_PATH, "R2", EXPECTED_R2_F1)
    for label, summary in [("baseline", baseline_summary), ("R2", r2_summary)]:
        if summary.get("parse_success_count") != EXPECTED_ROWS or summary.get("schema_success_count") != EXPECTED_ROWS:
            raise ValueError(f"{label} does not have 357/357 parse and schema success.")

    gold = read_csv(GOLD_PATH)
    gold[ID_COL] = gold[ID_COL].astype(str)
    baseline = verify_predictions(read_csv(BASELINE_PREDICTIONS_PATH), "baseline")
    r2 = verify_predictions(read_csv(R2_PREDICTIONS_PATH), "R2")
    verify_common_gold(gold, baseline, r2)
    verify_per_sample_metrics(baseline, read_csv(BASELINE_PER_SAMPLE_PATH), "baseline")
    verify_per_sample_metrics(r2, read_csv(R2_PER_SAMPLE_PATH), "R2")

    all_cases = build_analysis_rows(gold, baseline, r2)
    field_summary = build_field_summary(all_cases)
    focus_changed = all_cases.loc[
        all_cases["field"].isin(FOCUS_FIELDS) & ~all_cases["predictions_raw_equal"]
    ].copy()
    category_counts = build_category_counts(focus_changed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_cases.to_csv(OUTPUT_DIR / "all_field_cases.csv", index=False, encoding="utf-8")
    field_summary.to_csv(OUTPUT_DIR / "all_field_changed_case_summary.csv", index=False, encoding="utf-8")
    focus_changed.to_csv(OUTPUT_DIR / "focus_field_changed_cases.csv", index=False, encoding="utf-8")
    category_counts.to_csv(OUTPUT_DIR / "category_counts.csv", index=False, encoding="utf-8")
    for field in FOCUS_FIELDS:
        focus_changed.loc[focus_changed["field"] == field].to_csv(
            OUTPUT_DIR / f"{field}_changed_cases.csv",
            index=False,
            encoding="utf-8",
        )

    verification = {
        "baseline_prediction_artifact": str(BASELINE_PREDICTIONS_PATH.relative_to(PROJECT_ROOT)),
        "r2_prediction_artifact": str(R2_PREDICTIONS_PATH.relative_to(PROJECT_ROOT)),
        "official_validation_artifact": str(GOLD_PATH.relative_to(PROJECT_ROOT)),
        "model": EXPECTED_MODEL,
        "split": "validation",
        "rows_each": EXPECTED_ROWS,
        "unique_docids_each": EXPECTED_ROWS,
        "duplicate_docids_each": 0,
        "identical_docid_sets": True,
        "identical_docid_order": baseline[ID_COL].tolist() == r2[ID_COL].tolist() == gold[ID_COL].tolist(),
        "embedded_gold_and_article_text_match_official_validation": True,
        "baseline_average_exact_f1": float(baseline_summary["average_exact_f1"]),
        "r2_average_exact_f1": float(r2_summary["average_exact_f1"]),
        "r2_parse_success_count": int(r2_summary["parse_success_count"]),
        "r2_schema_success_count": int(r2_summary["schema_success_count"]),
        "per_sample_metrics_recomputed_and_matched": True,
        "prediction_change_definition": "raw string inequality",
        "exact_correctness_definition": "src.evaluate.exact_match after normalize_text",
    }
    write_json(OUTPUT_DIR / "run_verification.json", verification)

    print("R2 changed-case analysis completed.")
    print(field_summary.to_string(index=False))
    print(f"Focus-field changed rows: {len(focus_changed)}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
