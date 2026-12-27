#!/usr/bin/env python
"""
Compare Stage-1 and Stage-2 LLaMA LoRA-SFT predictions on the 317-example SFT DEV set.

This is a DEV-only comparison. It does not use official validation/test data and
does not modify any existing prediction or evaluation files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text, parse_json_safely


EXPECTED_DEV_DOCIDS = 317
ID_COL = "docid"

DEV_CHAT_JSONL = PROJECT_ROOT / "data/sft/direct_json_v2/dev_chat.jsonl"
STAGE1_PREDICTIONS = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
)
STAGE2_PREDICTIONS = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_stage2_eval/"
    "targeted_v1_1epoch_lr5e5_dev/"
    "llama3_1_8b_lora_sft_stage2_targeted_v1_1epoch_lr5e5_sft_dev_full_predictions.csv"
)
OUTPUT_DIR = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_stage2_eval/stage1_vs_stage2_dev_comparison"
)


def require_existing(paths: list[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        message = "Missing required input file(s):\n" + "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(message)


def validate_prediction_frame(df: pd.DataFrame, label: str) -> pd.DataFrame:
    missing_columns = [column for column in [ID_COL, *EVAL_FIELDS] if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{label} is missing columns: {missing_columns}")
    prepared = df[[ID_COL, *EVAL_FIELDS]].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    duplicate_docids = prepared.loc[prepared[ID_COL].duplicated(), ID_COL].tolist()
    if duplicate_docids:
        raise ValueError(f"{label} has duplicate docids. Examples: {duplicate_docids[:10]}")
    if prepared[ID_COL].nunique() != EXPECTED_DEV_DOCIDS:
        raise ValueError(f"{label} has {prepared[ID_COL].nunique()} unique docids; expected {EXPECTED_DEV_DOCIDS}.")
    return prepared


def load_dev_gold() -> pd.DataFrame:
    rows = []
    with DEV_CHAT_JSONL.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{DEV_CHAT_JSONL}:{line_number} has no assistant message.")
            labels = parse_json_safely(assistant_messages[-1].get("content", ""))
            if labels is None:
                raise ValueError(f"{DEV_CHAT_JSONL}:{line_number} assistant JSON could not be parsed.")
            row = {ID_COL: str(record.get(ID_COL, ""))}
            if not row[ID_COL]:
                raise ValueError(f"{DEV_CHAT_JSONL}:{line_number} has an empty docid.")
            for field in EVAL_FIELDS:
                row[field] = str(labels.get(field, ""))
            rows.append(row)
    return validate_prediction_frame(pd.DataFrame(rows), "DEV gold")


def load_prediction(path: Path, label: str) -> pd.DataFrame:
    return validate_prediction_frame(pd.read_csv(path, dtype=str, keep_default_na=False), label)


def check_same_docids(gold: pd.DataFrame, stage1: pd.DataFrame, stage2: pd.DataFrame) -> list[str]:
    gold_docids = set(gold[ID_COL])
    messages = []
    for label, frame in [("Stage-1", stage1), ("Stage-2", stage2)]:
        docids = set(frame[ID_COL])
        missing = sorted(gold_docids - docids)
        extra = sorted(docids - gold_docids)
        if missing:
            messages.append(f"{label} missing DEV docids: {missing[:10]} count={len(missing)}")
        if extra:
            messages.append(f"{label} has extra DEV docids: {extra[:10]} count={len(extra)}")
    if messages:
        raise ValueError("\n".join(messages))
    return sorted(gold_docids)


def build_overall_comparison(stage1_eval: dict[str, Any], stage2_eval: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for method, result in [("Stage-1 Llama", stage1_eval), ("Stage-2 Targeted V1", stage2_eval)]:
        overall = result["overall"]
        rows.append(
            {
                "method": method,
                "average_exact_f1": overall["average_exact_f1"],
                "average_exact_match": overall["average_exact_match"],
                "average_exact_precision": overall["average_exact_precision"],
                "average_exact_recall": overall["average_exact_recall"],
                "average_token_f1": overall["average_token_f1"],
                "average_jaccard_similarity": overall["average_jaccard_similarity"],
            }
        )
    return pd.DataFrame(rows)


def build_per_field_comparison(stage1_eval: dict[str, Any], stage2_eval: dict[str, Any]) -> pd.DataFrame:
    stage1 = stage1_eval["per_field"].set_index("field")
    stage2 = stage2_eval["per_field"].set_index("field")
    rows = []
    for field in EVAL_FIELDS:
        stage1_exact_f1 = float(stage1.loc[field, "exact_f1"])
        stage2_exact_f1 = float(stage2.loc[field, "exact_f1"])
        rows.append(
            {
                "field": field,
                "stage1_exact_f1": stage1_exact_f1,
                "stage2_exact_f1": stage2_exact_f1,
                "exact_f1_difference": stage2_exact_f1 - stage1_exact_f1,
                "stage1_exact_match": float(stage1.loc[field, "exact_match"]),
                "stage2_exact_match": float(stage2.loc[field, "exact_match"]),
            }
        )
    return pd.DataFrame(rows)


def build_changed_predictions(gold: pd.DataFrame, stage1: pd.DataFrame, stage2: pd.DataFrame) -> pd.DataFrame:
    docids = check_same_docids(gold, stage1, stage2)
    gold_by_docid = gold.set_index(ID_COL)
    stage1_by_docid = stage1.set_index(ID_COL)
    stage2_by_docid = stage2.set_index(ID_COL)
    rows = []
    for docid in docids:
        for field in EVAL_FIELDS:
            gold_value = gold_by_docid.loc[docid, field]
            stage1_value = stage1_by_docid.loc[docid, field]
            stage2_value = stage2_by_docid.loc[docid, field]
            if normalize_text(stage1_value) == normalize_text(stage2_value):
                continue
            stage1_correct = normalize_text(stage1_value) == normalize_text(gold_value)
            stage2_correct = normalize_text(stage2_value) == normalize_text(gold_value)
            rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "gold": gold_value,
                    "stage1_prediction": stage1_value,
                    "stage2_prediction": stage2_value,
                    "stage1_correct": stage1_correct,
                    "stage2_correct": stage2_correct,
                    "stage2_fixed_stage1_error": stage2_correct and not stage1_correct,
                    "stage2_broke_stage1_correct": stage1_correct and not stage2_correct,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "docid",
            "field",
            "gold",
            "stage1_prediction",
            "stage2_prediction",
            "stage1_correct",
            "stage2_correct",
            "stage2_fixed_stage1_error",
            "stage2_broke_stage1_correct",
        ],
    )


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    require_existing([DEV_CHAT_JSONL, STAGE1_PREDICTIONS, STAGE2_PREDICTIONS])
    gold = load_dev_gold()
    stage1 = load_prediction(STAGE1_PREDICTIONS, "Stage-1 DEV predictions")
    stage2 = load_prediction(STAGE2_PREDICTIONS, "Stage-2 DEV predictions")
    check_same_docids(gold, stage1, stage2)

    stage1_eval = evaluate_predictions(predictions=stage1, gold=gold, fields=EVAL_FIELDS)
    stage2_eval = evaluate_predictions(predictions=stage2, gold=gold, fields=EVAL_FIELDS)
    overall_comparison = build_overall_comparison(stage1_eval, stage2_eval)
    per_field_comparison = build_per_field_comparison(stage1_eval, stage2_eval)
    changed_predictions = build_changed_predictions(gold, stage1, stage2)

    total_fixes = int(changed_predictions["stage2_fixed_stage1_error"].sum()) if not changed_predictions.empty else 0
    total_breaks = int(changed_predictions["stage2_broke_stage1_correct"].sum()) if not changed_predictions.empty else 0
    stage1_f1 = float(stage1_eval["overall"]["average_exact_f1"])
    stage2_f1 = float(stage2_eval["overall"]["average_exact_f1"])
    run_summary = {
        "stage1_average_exact_f1": stage1_f1,
        "stage2_average_exact_f1": stage2_f1,
        "improvement": stage2_f1 - stage1_f1,
        "total_changed_field_predictions": int(len(changed_predictions)),
        "total_fixes": total_fixes,
        "total_breaks": total_breaks,
        "net_fixes_minus_breaks": total_fixes - total_breaks,
        "per_field_exact_f1_differences": per_field_comparison[
            ["field", "exact_f1_difference"]
        ].to_dict("records"),
        "stage1_predictions": str(STAGE1_PREDICTIONS),
        "stage2_predictions": str(STAGE2_PREDICTIONS),
        "dev_gold": str(DEV_CHAT_JSONL),
        "official_validation_used": False,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overall_comparison.to_csv(OUTPUT_DIR / "overall_comparison.csv", index=False, encoding="utf-8")
    per_field_comparison.to_csv(OUTPUT_DIR / "per_field_comparison.csv", index=False, encoding="utf-8")
    changed_predictions.to_csv(OUTPUT_DIR / "changed_predictions.csv", index=False, encoding="utf-8")
    write_json(OUTPUT_DIR / "run_summary.json", run_summary)

    print("Stage-1 vs Stage-2 DEV comparison completed.")
    print(f"Stage-1 average exact F1: {stage1_f1}")
    print(f"Stage-2 average exact F1: {stage2_f1}")
    print(f"Improvement: {stage2_f1 - stage1_f1}")
    print(f"Changed field predictions: {len(changed_predictions)}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
