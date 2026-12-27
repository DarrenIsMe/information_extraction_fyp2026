"""
Analyze cases where Qwen verifier V2 changed LLaMA to Qwen.

This is CPU-only post-processing. It reads existing predictions, V2 verifier
decisions, V2 applied predictions, and validation gold data. It does not train
models or run inference.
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

from src.data_loader import load_processed_data  # noqa: E402
from src.evaluate import EVAL_FIELDS, normalize_text  # noqa: E402


LLAMA_PREDICTION_CANDIDATES = [
    (
        "outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
        "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
    ),
    (
        "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
        "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
    ),
]
QWEN_PREDICTIONS = (
    "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
)
V2_VERIFIER_DECISIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_field_rubric/qwen_verifier_v2_decisions.csv"
)
V2_APPLIED_PREDICTIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_field_rubric_applied/combined_predictions.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_change_analysis"
)

ID_COL = "docid"
EXPECTED_DISAGREEMENT_ROWS = 401
CASE_TYPES = [
    "qwen_fixed_llama",
    "qwen_broke_llama",
    "both_wrong",
    "both_correct_different",
]


def resolve_existing_path(relative_path: str) -> Path:
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing expected file: {path}")
    return path


def resolve_llama_predictions_path() -> Path:
    checked_paths = []
    for relative_path in LLAMA_PREDICTION_CANDIDATES:
        path = PROJECT_ROOT / relative_path
        checked_paths.append(path)
        if path.exists():
            return path

    message_lines = ["Missing LLaMA predictions file. Tried:"]
    message_lines.extend(f"  {path}" for path in checked_paths)
    raise FileNotFoundError("\n".join(message_lines))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}. Actual columns: {list(df.columns)}")


def prepare_prediction_df(df: pd.DataFrame, name: str) -> pd.DataFrame:
    require_columns(df, [ID_COL] + EVAL_FIELDS, name)
    prepared = df[[ID_COL] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)

    duplicated_docids = prepared[prepared[ID_COL].duplicated()][ID_COL].tolist()
    if duplicated_docids:
        raise ValueError(f"{name} has duplicate {ID_COL} values. Examples: {duplicated_docids[:10]}")

    return prepared


def prepare_gold_df(validation_df: pd.DataFrame) -> pd.DataFrame:
    require_columns(validation_df, [ID_COL, "text"] + EVAL_FIELDS, "validation gold")
    prepared = validation_df[[ID_COL, "text"] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)

    duplicated_docids = prepared[prepared[ID_COL].duplicated()][ID_COL].tolist()
    if duplicated_docids:
        raise ValueError(f"validation gold has duplicate {ID_COL} values. Examples: {duplicated_docids[:10]}")

    return prepared


def prepare_v2_decisions(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        ID_COL,
        "field",
        "a_label_logprob",
        "b_label_logprob",
        "b_minus_a_margin",
        "chosen_label",
        "chosen_source",
    ]
    require_columns(df, required, "V2 verifier decisions")
    prepared = df.copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    prepared["field"] = prepared["field"].astype(str)
    prepared["chosen_label"] = prepared["chosen_label"].astype(str).str.strip()
    prepared["chosen_source"] = prepared["chosen_source"].astype(str).str.strip().str.lower()

    unexpected_fields = sorted(set(prepared["field"]) - set(EVAL_FIELDS))
    if unexpected_fields:
        raise ValueError(f"V2 decisions contain unexpected fields: {unexpected_fields}")

    invalid_sources = sorted(set(prepared["chosen_source"]) - {"llama", "qwen"})
    if invalid_sources:
        raise ValueError(f"V2 decisions contain invalid chosen_source values: {invalid_sources}")

    duplicated = prepared[prepared.duplicated([ID_COL, "field"])][[ID_COL, "field"]]
    if not duplicated.empty:
        examples = duplicated.head(10).to_dict(orient="records")
        raise ValueError(f"V2 decisions have duplicate docid+field rows. Examples: {examples}")

    for column in ["a_label_logprob", "b_label_logprob", "b_minus_a_margin"]:
        prepared[column] = pd.to_numeric(prepared[column], errors="raise")

    if len(prepared) != EXPECTED_DISAGREEMENT_ROWS:
        print(
            f"WARNING: V2 decisions contain {len(prepared)} rows, expected {EXPECTED_DISAGREEMENT_ROWS}.",
            file=sys.stderr,
        )

    return prepared


def check_docid_coverage(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    final_df: pd.DataFrame,
) -> None:
    gold_docids = set(gold_df[ID_COL])
    messages = []
    for name, df in [
        ("LLaMA predictions", llama_df),
        ("Qwen predictions", qwen_df),
        ("V2 applied predictions", final_df),
    ]:
        missing = sorted(gold_docids - set(df[ID_COL]))
        if missing:
            messages.append(f"{name} missing gold docids: {missing[:10]} count={len(missing)}")
    if messages:
        raise ValueError("\n".join(messages))


def classify_case(llama_correct: bool, qwen_correct: bool) -> str:
    if not llama_correct and qwen_correct:
        return "qwen_fixed_llama"
    if llama_correct and not qwen_correct:
        return "qwen_broke_llama"
    if llama_correct and qwen_correct:
        return "both_correct_different"
    return "both_wrong"


def build_changed_cases(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    final_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    gold_df: pd.DataFrame,
) -> pd.DataFrame:
    llama_by_docid = llama_df.set_index(ID_COL, drop=False)
    qwen_by_docid = qwen_df.set_index(ID_COL, drop=False)
    final_by_docid = final_df.set_index(ID_COL, drop=False)
    gold_by_docid = gold_df.set_index(ID_COL, drop=False)

    rows = []
    for _, decision in decisions_df.iterrows():
        if decision["chosen_source"] != "qwen":
            continue

        docid = decision[ID_COL]
        field = decision["field"]
        if docid not in gold_by_docid.index:
            raise ValueError(f"V2 decision references docid not found in gold validation data: {docid}")

        llama_value = llama_by_docid.loc[docid, field]
        qwen_value = qwen_by_docid.loc[docid, field]
        final_value = final_by_docid.loc[docid, field]
        gold_value = gold_by_docid.loc[docid, field]

        llama_correct = normalize_text(llama_value) == normalize_text(gold_value)
        qwen_correct = normalize_text(qwen_value) == normalize_text(gold_value)
        selector_correct = normalize_text(final_value) == normalize_text(gold_value)

        rows.append(
            {
                "docid": docid,
                "field": field,
                "gold_value": gold_value,
                "llama_value": llama_value,
                "qwen_value": qwen_value,
                "final_value": final_value,
                "llama_correct": llama_correct,
                "qwen_correct": qwen_correct,
                "selector_correct": selector_correct,
                "case_type": classify_case(llama_correct, qwen_correct),
                "a_label_logprob": float(decision["a_label_logprob"]),
                "b_label_logprob": float(decision["b_label_logprob"]),
                "b_minus_a_margin": float(decision["b_minus_a_margin"]),
                "chosen_label": decision["chosen_label"],
                "chosen_source": decision["chosen_source"],
                "text": gold_by_docid.loc[docid, "text"],
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "docid",
            "field",
            "gold_value",
            "llama_value",
            "qwen_value",
            "final_value",
            "llama_correct",
            "qwen_correct",
            "selector_correct",
            "case_type",
            "a_label_logprob",
            "b_label_logprob",
            "b_minus_a_margin",
            "chosen_label",
            "chosen_source",
            "text",
        ],
    )


def count_case_type(changed_cases: pd.DataFrame, case_type: str) -> int:
    if changed_cases.empty:
        return 0
    return int((changed_cases["case_type"] == case_type).sum())


def build_summary_overall(changed_cases: pd.DataFrame) -> pd.DataFrame:
    total_changed = int(len(changed_cases))
    qwen_fixed = count_case_type(changed_cases, "qwen_fixed_llama")
    qwen_broke = count_case_type(changed_cases, "qwen_broke_llama")
    both_wrong = count_case_type(changed_cases, "both_wrong")
    both_correct = count_case_type(changed_cases, "both_correct_different")
    selector_correct = int(changed_cases["selector_correct"].sum()) if total_changed else 0
    selector_wrong = total_changed - selector_correct
    return pd.DataFrame(
        [
            {
                "total_changed_to_qwen": total_changed,
                "qwen_fixed_llama_count": qwen_fixed,
                "qwen_broke_llama_count": qwen_broke,
                "both_wrong_count": both_wrong,
                "both_correct_different_count": both_correct,
                "selector_correct_count": selector_correct,
                "selector_wrong_count": selector_wrong,
                "selector_accuracy_on_changed_cases": selector_correct / total_changed if total_changed else 0.0,
                "net_gain": qwen_fixed - qwen_broke,
            }
        ]
    )


def build_summary_by_field(changed_cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in EVAL_FIELDS:
        field_cases = changed_cases[changed_cases["field"] == field] if not changed_cases.empty else changed_cases
        total_changed = int(len(field_cases))
        qwen_fixed = count_case_type(field_cases, "qwen_fixed_llama")
        qwen_broke = count_case_type(field_cases, "qwen_broke_llama")
        both_wrong = count_case_type(field_cases, "both_wrong")
        both_correct = count_case_type(field_cases, "both_correct_different")
        selector_correct = int(field_cases["selector_correct"].sum()) if total_changed else 0
        selector_wrong = total_changed - selector_correct
        rows.append(
            {
                "field": field,
                "total_changed_to_qwen": total_changed,
                "qwen_fixed_llama_count": qwen_fixed,
                "qwen_broke_llama_count": qwen_broke,
                "both_wrong_count": both_wrong,
                "both_correct_different_count": both_correct,
                "selector_correct_count": selector_correct,
                "selector_wrong_count": selector_wrong,
                "selector_accuracy_on_changed_cases": selector_correct / total_changed if total_changed else 0.0,
                "net_gain": qwen_fixed - qwen_broke,
            }
        )
    return pd.DataFrame(rows)


def build_field_damage_summary(summary_by_field: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in summary_by_field.iterrows():
        total_qwen_choices = int(row["total_changed_to_qwen"])
        harmful_or_neutral = int(row["qwen_broke_llama_count"] + row["both_wrong_count"])
        rows.append(
            {
                "field": row["field"],
                "total_qwen_choices": total_qwen_choices,
                "qwen_fixed_llama_count": int(row["qwen_fixed_llama_count"]),
                "qwen_broke_llama_count": int(row["qwen_broke_llama_count"]),
                "both_wrong_count": int(row["both_wrong_count"]),
                "net_gain": int(row["net_gain"]),
                "harmful_or_neutral_choices": harmful_or_neutral,
                "harmful_or_neutral_rate": harmful_or_neutral / total_qwen_choices if total_qwen_choices else 0.0,
            }
        )
    return pd.DataFrame(rows)


def make_json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: make_json_safe(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def build_key_findings(summary_overall: pd.DataFrame, field_damage_summary: pd.DataFrame) -> list[str]:
    findings = []
    overall = summary_overall.iloc[0]
    net_gain = int(overall["net_gain"])
    if net_gain > 0:
        findings.append(f"V2 Qwen choices are net positive overall with net_gain={net_gain}.")
    elif net_gain < 0:
        findings.append(f"V2 Qwen choices are net negative overall with net_gain={net_gain}.")
    else:
        findings.append("V2 Qwen choices are neutral overall with net_gain=0.")

    positive_fields = field_damage_summary[field_damage_summary["net_gain"] > 0]["field"].tolist()
    negative_fields = field_damage_summary[field_damage_summary["net_gain"] < 0]["field"].tolist()
    high_harm_fields = field_damage_summary[
        (field_damage_summary["total_qwen_choices"] > 0)
        & (field_damage_summary["harmful_or_neutral_rate"] >= 0.5)
    ]["field"].tolist()
    damaging_focus_fields = [
        field
        for field in ["product", "cause", "location"]
        if field in negative_fields or field in high_harm_fields
    ]

    findings.append(f"Fields with positive net gain: {positive_fields}")
    findings.append(f"Fields with negative net gain: {negative_fields}")
    findings.append(f"Fields with harmful_or_neutral_rate >= 0.5: {high_harm_fields}")
    if damaging_focus_fields:
        findings.append(f"Product/cause/location show damaging or high-risk Qwen choices: {damaging_focus_fields}")
    else:
        findings.append("Product/cause/location did not show negative net gain or high harmful/neutral rate by this rule.")

    return findings


def save_outputs(
    changed_cases: pd.DataFrame,
    summary_overall: pd.DataFrame,
    summary_by_field: pd.DataFrame,
    field_damage_summary: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    changed_cases.to_csv(OUTPUT_DIR / "v2_changed_cases.csv", index=False, encoding="utf-8")
    summary_overall.to_csv(OUTPUT_DIR / "v2_changed_cases_summary_overall.csv", index=False, encoding="utf-8")
    summary_by_field.to_csv(OUTPUT_DIR / "v2_changed_cases_summary_by_field.csv", index=False, encoding="utf-8")

    qwen_fixed = changed_cases[changed_cases["case_type"] == "qwen_fixed_llama"].copy()
    qwen_broke = changed_cases[changed_cases["case_type"] == "qwen_broke_llama"].copy()
    both_wrong = changed_cases[changed_cases["case_type"] == "both_wrong"].copy()
    for df in [qwen_fixed, qwen_broke, both_wrong]:
        if not df.empty:
            df.sort_values(["field", "b_minus_a_margin"], ascending=[True, False], inplace=True)

    qwen_fixed.to_csv(OUTPUT_DIR / "v2_qwen_fixed_llama_examples.csv", index=False, encoding="utf-8")
    qwen_broke.to_csv(OUTPUT_DIR / "v2_qwen_broke_llama_examples.csv", index=False, encoding="utf-8")
    both_wrong.to_csv(OUTPUT_DIR / "v2_both_wrong_examples.csv", index=False, encoding="utf-8")
    field_damage_summary.to_csv(OUTPUT_DIR / "v2_field_damage_summary.csv", index=False, encoding="utf-8")

    run_summary = {
        "overall_summary": {
            key: make_json_safe(value)
            for key, value in summary_overall.iloc[0].to_dict().items()
        },
        "by_field_summary": dataframe_to_records(summary_by_field),
        "field_damage_summary": dataframe_to_records(field_damage_summary),
        "key_findings_auto_generated": build_key_findings(summary_overall, field_damage_summary),
    }
    with (OUTPUT_DIR / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def print_summary(summary_overall: pd.DataFrame, field_damage_summary: pd.DataFrame) -> None:
    overall = summary_overall.iloc[0]
    print(f"Total changed to Qwen: {overall['total_changed_to_qwen']}")
    print(f"Qwen fixed LLaMA count: {overall['qwen_fixed_llama_count']}")
    print(f"Qwen broke LLaMA count: {overall['qwen_broke_llama_count']}")
    print(f"Both wrong count: {overall['both_wrong_count']}")
    print(f"Net gain: {overall['net_gain']}")
    print("")
    print("Field damage summary:")
    print(field_damage_summary.to_string(index=False))


def main() -> None:
    try:
        llama_path = resolve_llama_predictions_path()
        qwen_path = resolve_existing_path(QWEN_PREDICTIONS)
        decisions_path = resolve_existing_path(V2_VERIFIER_DECISIONS)
        final_path = resolve_existing_path(V2_APPLIED_PREDICTIONS)

        print(f"Using LLaMA predictions: {llama_path}")

        llama_df = prepare_prediction_df(read_csv(llama_path), "LLaMA predictions")
        qwen_df = prepare_prediction_df(read_csv(qwen_path), "Qwen predictions")
        decisions_df = prepare_v2_decisions(read_csv(decisions_path))
        final_df = prepare_prediction_df(read_csv(final_path), "V2 applied predictions")

        _, validation_df, _ = load_processed_data()
        gold_df = prepare_gold_df(validation_df)
        check_docid_coverage(gold_df, llama_df, qwen_df, final_df)

        changed_cases = build_changed_cases(
            llama_df=llama_df,
            qwen_df=qwen_df,
            final_df=final_df,
            decisions_df=decisions_df,
            gold_df=gold_df,
        )
        summary_overall = build_summary_overall(changed_cases)
        summary_by_field = build_summary_by_field(changed_cases)
        field_damage_summary = build_field_damage_summary(summary_by_field)

        save_outputs(changed_cases, summary_overall, summary_by_field, field_damage_summary)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Saved Qwen verifier V2 change analysis outputs to: {OUTPUT_DIR}")
    print_summary(summary_overall, field_damage_summary)


if __name__ == "__main__":
    main()
