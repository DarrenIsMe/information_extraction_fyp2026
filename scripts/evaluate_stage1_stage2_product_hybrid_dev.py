#!/usr/bin/env python
"""
Evaluate a DEV-only Stage-1 + Stage-2-product hybrid.

Hybrid rule:
- product comes from Stage-2 Targeted V1
- all other FORCE fields come from Stage-1 LLaMA

This script uses DEV only. It does not train, run inference, use official
validation/test data, or modify existing prediction files.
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


ID_COL = "docid"
EXPECTED_DEV_DOCIDS = 317

DEV_GOLD_PATH = PROJECT_ROOT / "data/sft/direct_json_v2/dev_chat.jsonl"
STAGE1_PREDICTIONS_PATH = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
)
STAGE2_PREDICTIONS_PATH = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_stage2_eval/"
    "targeted_v1_1epoch_lr5e5_dev/"
    "llama3_1_8b_lora_sft_stage2_targeted_v1_1epoch_lr5e5_sft_dev_full_predictions.csv"
)
OUTPUT_DIR = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_stage2_eval/"
    "stage1_stage2_product_hybrid_dev"
)

METHOD_ORDER = [
    "Stage-1 Llama",
    "Stage-2 Targeted V1",
    "Stage-1 + Stage-2 Product Hybrid",
]


def require_existing_inputs() -> None:
    missing = [
        path
        for path in [DEV_GOLD_PATH, STAGE1_PREDICTIONS_PATH, STAGE2_PREDICTIONS_PATH]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required input file(s):\n" + "\n".join(f"- {path}" for path in missing)
        )


def validate_frame(df: pd.DataFrame, label: str) -> pd.DataFrame:
    required_columns = [ID_COL, *EVAL_FIELDS]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{label} is missing required columns: {missing_columns}")

    prepared = df[required_columns].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)

    duplicate_docids = prepared.loc[prepared[ID_COL].duplicated(), ID_COL].tolist()
    if duplicate_docids:
        raise ValueError(f"{label} has duplicate docids. Examples: {duplicate_docids[:10]}")

    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != EXPECTED_DEV_DOCIDS:
        raise ValueError(f"{label} has {unique_docids} unique docids; expected {EXPECTED_DEV_DOCIDS}.")

    return prepared


def load_dev_gold() -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with DEV_GOLD_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{DEV_GOLD_PATH}:{line_number} has no assistant message.")
            parsed = parse_json_safely(assistant_messages[-1].get("content", ""))
            if parsed is None:
                raise ValueError(f"{DEV_GOLD_PATH}:{line_number} assistant JSON could not be parsed.")

            row = {ID_COL: str(record.get(ID_COL, ""))}
            if not row[ID_COL]:
                raise ValueError(f"{DEV_GOLD_PATH}:{line_number} has an empty docid.")
            for field in EVAL_FIELDS:
                row[field] = str(parsed.get(field, ""))
            rows.append(row)

    return validate_frame(pd.DataFrame(rows), "DEV gold")


def load_predictions(path: Path, label: str) -> pd.DataFrame:
    return validate_frame(pd.read_csv(path, dtype=str, keep_default_na=False), label)


def assert_identical_docids(gold: pd.DataFrame, stage1: pd.DataFrame, stage2: pd.DataFrame) -> list[str]:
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


def build_hybrid_predictions(stage1: pd.DataFrame, stage2: pd.DataFrame, docids: list[str]) -> pd.DataFrame:
    stage1_by_docid = stage1.set_index(ID_COL, drop=False)
    stage2_by_docid = stage2.set_index(ID_COL, drop=False)

    rows = []
    for docid in docids:
        row = {ID_COL: docid}
        for field in EVAL_FIELDS:
            if field == "product":
                row[field] = stage2_by_docid.loc[docid, field]
            else:
                row[field] = stage1_by_docid.loc[docid, field]
        rows.append(row)

    hybrid = pd.DataFrame(rows, columns=[ID_COL, *EVAL_FIELDS])
    assert_hybrid_only_replaces_product(stage1, stage2, hybrid)
    return hybrid


def assert_hybrid_only_replaces_product(stage1: pd.DataFrame, stage2: pd.DataFrame, hybrid: pd.DataFrame) -> None:
    stage1_by_docid = stage1.set_index(ID_COL)
    stage2_by_docid = stage2.set_index(ID_COL)
    hybrid_by_docid = hybrid.set_index(ID_COL)

    for docid in hybrid_by_docid.index:
        for field in EVAL_FIELDS:
            hybrid_value = normalize_text(hybrid_by_docid.loc[docid, field])
            if field == "product":
                expected_value = normalize_text(stage2_by_docid.loc[docid, field])
                source_name = "Stage-2 product"
            else:
                expected_value = normalize_text(stage1_by_docid.loc[docid, field])
                source_name = "Stage-1 non-product"
            if hybrid_value != expected_value:
                raise AssertionError(
                    f"Hybrid source assertion failed for docid={docid}, field={field}; "
                    f"expected {source_name} value."
                )


def build_overall_comparison(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for method in METHOD_ORDER:
        overall = results[method]["overall"]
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


def build_per_field_comparison(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    stage1 = results["Stage-1 Llama"]["per_field"].set_index("field")
    stage2 = results["Stage-2 Targeted V1"]["per_field"].set_index("field")
    hybrid = results["Stage-1 + Stage-2 Product Hybrid"]["per_field"].set_index("field")

    rows = []
    for field in EVAL_FIELDS:
        stage1_exact_f1 = float(stage1.loc[field, "exact_f1"])
        stage2_exact_f1 = float(stage2.loc[field, "exact_f1"])
        hybrid_exact_f1 = float(hybrid.loc[field, "exact_f1"])
        rows.append(
            {
                "field": field,
                "stage1_exact_f1": stage1_exact_f1,
                "stage2_exact_f1": stage2_exact_f1,
                "hybrid_exact_f1": hybrid_exact_f1,
                "hybrid_minus_stage1": hybrid_exact_f1 - stage1_exact_f1,
                "hybrid_minus_stage2": hybrid_exact_f1 - stage2_exact_f1,
            }
        )
    return pd.DataFrame(rows)


def build_changed_product_predictions(gold: pd.DataFrame, stage1: pd.DataFrame, stage2: pd.DataFrame) -> pd.DataFrame:
    gold_by_docid = gold.set_index(ID_COL)
    stage1_by_docid = stage1.set_index(ID_COL)
    stage2_by_docid = stage2.set_index(ID_COL)

    rows = []
    for docid in sorted(set(gold[ID_COL])):
        stage1_product = stage1_by_docid.loc[docid, "product"]
        stage2_product = stage2_by_docid.loc[docid, "product"]
        if normalize_text(stage1_product) == normalize_text(stage2_product):
            continue

        gold_product = gold_by_docid.loc[docid, "product"]
        stage1_correct = normalize_text(stage1_product) == normalize_text(gold_product)
        stage2_correct = normalize_text(stage2_product) == normalize_text(gold_product)
        rows.append(
            {
                "docid": docid,
                "gold_product": gold_product,
                "stage1_product": stage1_product,
                "stage2_product": stage2_product,
                "stage1_correct": stage1_correct,
                "stage2_correct": stage2_correct,
                "hybrid_fixed_stage1_error": stage2_correct and not stage1_correct,
                "hybrid_broke_stage1_correct": stage1_correct and not stage2_correct,
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "docid",
            "gold_product",
            "stage1_product",
            "stage2_product",
            "stage1_correct",
            "stage2_correct",
            "hybrid_fixed_stage1_error",
            "hybrid_broke_stage1_correct",
        ],
    )


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    require_existing_inputs()
    gold = load_dev_gold()
    stage1 = load_predictions(STAGE1_PREDICTIONS_PATH, "Stage-1 predictions")
    stage2 = load_predictions(STAGE2_PREDICTIONS_PATH, "Stage-2 predictions")
    docids = assert_identical_docids(gold, stage1, stage2)

    hybrid = build_hybrid_predictions(stage1, stage2, docids)
    results = {
        "Stage-1 Llama": evaluate_predictions(stage1, gold, fields=EVAL_FIELDS),
        "Stage-2 Targeted V1": evaluate_predictions(stage2, gold, fields=EVAL_FIELDS),
        "Stage-1 + Stage-2 Product Hybrid": evaluate_predictions(hybrid, gold, fields=EVAL_FIELDS),
    }
    overall_comparison = build_overall_comparison(results)
    per_field_comparison = build_per_field_comparison(results)
    changed_product_predictions = build_changed_product_predictions(gold, stage1, stage2)

    product_fixes = int(changed_product_predictions["hybrid_fixed_stage1_error"].sum()) if not changed_product_predictions.empty else 0
    product_breaks = int(changed_product_predictions["hybrid_broke_stage1_correct"].sum()) if not changed_product_predictions.empty else 0
    stage1_f1 = float(results["Stage-1 Llama"]["overall"]["average_exact_f1"])
    stage2_f1 = float(results["Stage-2 Targeted V1"]["overall"]["average_exact_f1"])
    hybrid_f1 = float(results["Stage-1 + Stage-2 Product Hybrid"]["overall"]["average_exact_f1"])

    run_summary = {
        "stage1_average_exact_f1": stage1_f1,
        "stage2_average_exact_f1": stage2_f1,
        "hybrid_average_exact_f1": hybrid_f1,
        "hybrid_improvement_over_stage1": hybrid_f1 - stage1_f1,
        "hybrid_improvement_over_stage2": hybrid_f1 - stage2_f1,
        "number_of_changed_product_predictions": int(len(changed_product_predictions)),
        "product_fixes": product_fixes,
        "product_breaks": product_breaks,
        "product_net_fixes_minus_breaks": product_fixes - product_breaks,
        "confirmation_only_product_was_replaced": True,
        "official_validation_used": False,
        "stage1_predictions": str(STAGE1_PREDICTIONS_PATH),
        "stage2_predictions": str(STAGE2_PREDICTIONS_PATH),
        "dev_gold": str(DEV_GOLD_PATH),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hybrid.to_csv(OUTPUT_DIR / "hybrid_predictions.csv", index=False, encoding="utf-8")
    overall_comparison.to_csv(OUTPUT_DIR / "overall_comparison.csv", index=False, encoding="utf-8")
    per_field_comparison.to_csv(OUTPUT_DIR / "per_field_comparison.csv", index=False, encoding="utf-8")
    changed_product_predictions.to_csv(
        OUTPUT_DIR / "changed_product_predictions.csv",
        index=False,
        encoding="utf-8",
    )
    write_json(OUTPUT_DIR / "run_summary.json", run_summary)

    print("Stage-1 + Stage-2 product hybrid DEV evaluation completed.")
    print(f"Stage-1 average exact F1: {stage1_f1}")
    print(f"Stage-2 average exact F1: {stage2_f1}")
    print(f"Hybrid average exact F1: {hybrid_f1}")
    print(f"Hybrid improvement over Stage-1: {hybrid_f1 - stage1_f1}")
    print(f"Product fixes: {product_fixes}")
    print(f"Product breaks: {product_breaks}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
