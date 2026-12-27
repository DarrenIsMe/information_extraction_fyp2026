"""
Compare two LoRA-SFT prediction files and build a simple baseline combiner.

The combined prediction is deliberately simple:
- if the two models agree after normalization, use that value
- if they disagree, default to the first/LLama prediction

Gold labels are used only for offline analysis and evaluation, never to choose
which model value goes into the combined prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data
from src.evaluate import EVAL_FIELDS, evaluate_predictions, exact_match, normalize_text, value_to_string


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare and combine Llama/Qwen LoRA-SFT predictions.")
    parser.add_argument("--llama_predictions", required=True)
    parser.add_argument("--qwen_predictions", required=True)
    parser.add_argument("--gold_csv", default=None)
    parser.add_argument("--processed_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--llama_label", default="llama3_1_8b_lora_sft")
    parser.add_argument("--qwen_label", default="qwen2_5_7b_lora_sft")
    parser.add_argument("--id_col", default="docid")
    return parser.parse_args()


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_gold(gold_csv: str | None, processed_dir: str | None) -> pd.DataFrame:
    if gold_csv:
        return read_csv(gold_csv)
    _, validation_df, _ = load_processed_data(processed_dir)
    return validation_df


def require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}. Actual columns: {list(df.columns)}")


def prepare_frame(df: pd.DataFrame, id_col: str, fields: list[str], name: str) -> pd.DataFrame:
    require_columns(df, [id_col] + fields, name)
    prepared = df[[id_col] + fields].copy()
    prepared[id_col] = prepared[id_col].astype(str)
    duplicates = prepared[prepared[id_col].duplicated()][id_col].tolist()
    if duplicates:
        raise ValueError(f"{name} has duplicate {id_col} values. Examples: {duplicates[:10]}")
    return prepared


def rename_field_columns(df: pd.DataFrame, fields: list[str], suffix: str) -> pd.DataFrame:
    renamed = df.copy()
    renamed = renamed.rename(columns={field: f"{field}_{suffix}" for field in fields})
    return renamed


def prepare_gold_frame(df: pd.DataFrame, id_col: str, fields: list[str]) -> pd.DataFrame:
    require_columns(df, [id_col] + fields, "gold")
    keep_columns = [id_col] + fields
    for optional_col in ["title", "text"]:
        if optional_col in df.columns and optional_col not in keep_columns:
            keep_columns.append(optional_col)
    prepared = df[keep_columns].copy()
    prepared[id_col] = prepared[id_col].astype(str)
    duplicates = prepared[prepared[id_col].duplicated()][id_col].tolist()
    if duplicates:
        raise ValueError(f"gold has duplicate {id_col} values. Examples: {duplicates[:10]}")
    return prepared


def check_docid_coverage(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    id_col: str,
) -> None:
    expected_docids = set(gold_df[id_col])
    llama_docids = set(llama_df[id_col])
    qwen_docids = set(qwen_df[id_col])

    missing_llama = sorted(expected_docids - llama_docids)
    missing_qwen = sorted(expected_docids - qwen_docids)
    extra_llama = sorted(llama_docids - expected_docids)
    extra_qwen = sorted(qwen_docids - expected_docids)

    if missing_llama or missing_qwen:
        raise ValueError(
            "Some gold docids are missing predictions.\n"
            f"Missing from Llama: {missing_llama[:10]} count={len(missing_llama)}\n"
            f"Missing from Qwen: {missing_qwen[:10]} count={len(missing_qwen)}"
        )

    if len(expected_docids) != len(gold_df):
        raise ValueError("Gold dataframe has duplicate docids after preparation.")

    print(
        f"Docid coverage check passed: {len(expected_docids)} gold docids, "
        f"{len(extra_llama)} extra Llama docids, {len(extra_qwen)} extra Qwen docids."
    )


def values_agree(left: Any, right: Any) -> bool:
    return normalize_text(left) == normalize_text(right)


def bool_to_int(value: bool) -> int:
    return 1 if value else 0


def build_comparison_frames(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    id_col: str,
    llama_label: str,
    qwen_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    check_docid_coverage(gold_df, llama_df, qwen_df, id_col)

    gold_named = rename_field_columns(gold_df, EVAL_FIELDS, "gold")
    llama_named = rename_field_columns(llama_df, EVAL_FIELDS, llama_label)
    qwen_named = rename_field_columns(qwen_df, EVAL_FIELDS, qwen_label)

    merged = gold_named.merge(llama_named, on=id_col, how="inner")
    merged = merged.merge(qwen_named, on=id_col, how="inner")
    if len(merged) != len(gold_df):
        raise ValueError(f"Merged comparison has {len(merged)} rows, expected {len(gold_df)}.")

    sample_rows = []
    disagreement_rows = []
    qwen_correct_llama_wrong_rows = []
    combined_rows = []

    article_columns = [col for col in ["title", "text"] if col in gold_df.columns]

    for _, row in merged.iterrows():
        docid = value_to_string(row[id_col])
        sample_row = {id_col: docid}
        combined_row = {id_col: docid}
        llama_correct_count = 0
        qwen_correct_count = 0
        both_correct_count = 0
        disagreement_count = 0

        for col in article_columns:
            sample_row[col] = row[col]

        for field in EVAL_FIELDS:
            gold_value = row[f"{field}_gold"]
            llama_value = row[f"{field}_{llama_label}"]
            qwen_value = row[f"{field}_{qwen_label}"]

            llama_correct = exact_match(llama_value, gold_value) == 1.0
            qwen_correct = exact_match(qwen_value, gold_value) == 1.0
            agree = values_agree(llama_value, qwen_value)
            combined_value = llama_value

            sample_row[f"{field}_gold"] = gold_value
            sample_row[f"{field}_{llama_label}"] = llama_value
            sample_row[f"{field}_{qwen_label}"] = qwen_value
            sample_row[f"{field}_models_agree"] = bool_to_int(agree)
            sample_row[f"{field}_{llama_label}_correct"] = bool_to_int(llama_correct)
            sample_row[f"{field}_{qwen_label}_correct"] = bool_to_int(qwen_correct)
            combined_row[field] = combined_value

            llama_correct_count += bool_to_int(llama_correct)
            qwen_correct_count += bool_to_int(qwen_correct)
            both_correct_count += bool_to_int(llama_correct and qwen_correct)
            disagreement_count += bool_to_int(not agree)

            if not agree:
                disagreement_row = {
                    id_col: docid,
                    "field": field,
                    f"{llama_label}_value": llama_value,
                    f"{qwen_label}_value": qwen_value,
                    "gold_value": gold_value,
                    f"{llama_label}_correct": bool_to_int(llama_correct),
                    f"{qwen_label}_correct": bool_to_int(qwen_correct),
                }
                for col in article_columns:
                    disagreement_row[col] = row[col]
                disagreement_rows.append(disagreement_row)

                if qwen_correct and not llama_correct:
                    qwen_correct_llama_wrong_rows.append(disagreement_row.copy())

        sample_row[f"{llama_label}_sample_exact_correct_fields"] = llama_correct_count
        sample_row[f"{qwen_label}_sample_exact_correct_fields"] = qwen_correct_count
        sample_row["both_models_sample_exact_correct_fields"] = both_correct_count
        sample_row["field_disagreement_count"] = disagreement_count
        sample_rows.append(sample_row)
        combined_rows.append(combined_row)

    sample_level = pd.DataFrame(sample_rows)
    disagreements = pd.DataFrame(disagreement_rows)
    qwen_correct_llama_wrong = pd.DataFrame(qwen_correct_llama_wrong_rows)
    combined = pd.DataFrame(combined_rows)
    expected_combined_columns = [id_col] + EVAL_FIELDS
    combined = combined[expected_combined_columns].copy()
    if list(combined.columns) != expected_combined_columns:
        raise RuntimeError(f"Combined predictions columns are wrong: {list(combined.columns)}")
    if len(combined) != len(gold_df):
        raise RuntimeError(f"Combined predictions has {len(combined)} rows, expected {len(gold_df)}.")

    summary_rows = []
    for field in EVAL_FIELDS:
        both_correct = 0
        llama_correct_qwen_wrong = 0
        qwen_correct_llama_wrong_count = 0
        both_wrong = 0
        disagreements_for_field = 0

        for _, row in sample_level.iterrows():
            llama_correct = bool(row[f"{field}_{llama_label}_correct"])
            qwen_correct = bool(row[f"{field}_{qwen_label}_correct"])
            models_agree = bool(row[f"{field}_models_agree"])

            both_correct += bool_to_int(llama_correct and qwen_correct)
            llama_correct_qwen_wrong += bool_to_int(llama_correct and not qwen_correct)
            qwen_correct_llama_wrong_count += bool_to_int(qwen_correct and not llama_correct)
            both_wrong += bool_to_int(not llama_correct and not qwen_correct)
            disagreements_for_field += bool_to_int(not models_agree)

        summary_rows.append(
            {
                "field": field,
                "n_examples": len(sample_level),
                "both_correct": both_correct,
                f"{llama_label}_correct_{qwen_label}_wrong": llama_correct_qwen_wrong,
                f"{qwen_label}_correct_{llama_label}_wrong": qwen_correct_llama_wrong_count,
                "both_wrong": both_wrong,
                "model_disagreements": disagreements_for_field,
            }
        )

    field_summary = pd.DataFrame(summary_rows)
    return field_summary, sample_level, disagreements, qwen_correct_llama_wrong, combined


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_outputs(
    output_dir: Path,
    field_summary: pd.DataFrame,
    sample_level: pd.DataFrame,
    disagreements: pd.DataFrame,
    qwen_correct_llama_wrong: pd.DataFrame,
    combined: pd.DataFrame,
    gold_df: pd.DataFrame,
    id_col: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    field_summary.to_csv(output_dir / "field_overlap_summary.csv", index=False, encoding="utf-8")
    sample_level.to_csv(output_dir / "sample_level_comparison.csv", index=False, encoding="utf-8")
    disagreements.to_csv(output_dir / "disagreements_long.csv", index=False, encoding="utf-8")
    qwen_correct_llama_wrong.to_csv(
        output_dir / "qwen_correct_llama_wrong.csv",
        index=False,
        encoding="utf-8",
    )
    combined.to_csv(output_dir / "combined_predictions_llama_default.csv", index=False, encoding="utf-8")

    verifier_input = disagreements.copy()
    verifier_input.to_csv(output_dir / "verifier_input_disagreements.csv", index=False, encoding="utf-8")
    write_jsonl(
        output_dir / "verifier_input_disagreements.jsonl",
        verifier_input.to_dict(orient="records"),
    )

    result = evaluate_predictions(
        predictions=combined,
        gold=gold_df[[id_col] + EVAL_FIELDS],
        fields=EVAL_FIELDS,
        id_col=id_col,
        require_all_gold=True,
    )
    result["per_field"].to_csv(
        output_dir / "combined_evaluation.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame([result["overall"]]).to_csv(
        output_dir / "combined_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )

    run_summary = {
        "n_examples": int(result["overall"]["n_evaluated_examples"]),
        "n_disagreement_fields": int(len(disagreements)),
        "combined_strategy": "use agreed value; otherwise default to llama prediction",
        "combined_average_exact_f1": result["overall"]["average_exact_f1"],
        "combined_average_jaccard_similarity": result["overall"]["average_jaccard_similarity"],
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()

    llama_raw = read_csv(args.llama_predictions)
    qwen_raw = read_csv(args.qwen_predictions)
    gold_raw = load_gold(args.gold_csv, args.processed_dir)

    llama_df = prepare_frame(llama_raw, args.id_col, EVAL_FIELDS, args.llama_label)
    qwen_df = prepare_frame(qwen_raw, args.id_col, EVAL_FIELDS, args.qwen_label)
    gold_df = prepare_gold_frame(gold_raw, args.id_col, EVAL_FIELDS)

    field_summary, sample_level, disagreements, qwen_correct_llama_wrong, combined = build_comparison_frames(
        llama_df=llama_df,
        qwen_df=qwen_df,
        gold_df=gold_df,
        id_col=args.id_col,
        llama_label=args.llama_label,
        qwen_label=args.qwen_label,
    )

    output_dir = Path(args.output_dir)
    save_outputs(
        output_dir=output_dir,
        field_summary=field_summary,
        sample_level=sample_level,
        disagreements=disagreements,
        qwen_correct_llama_wrong=qwen_correct_llama_wrong,
        combined=combined,
        gold_df=gold_df,
        id_col=args.id_col,
    )

    print(f"Saved comparison outputs to: {output_dir}")
    print(f"Disagreement fields: {len(disagreements)}")


if __name__ == "__main__":
    main()
