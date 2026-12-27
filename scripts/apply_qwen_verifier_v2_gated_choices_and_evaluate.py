"""
Apply Qwen verifier V2 choices only for selected allowed fields.

LLaMA remains the default. For each LLaMA-Qwen disagreement, Qwen replaces
LLaMA only when V2 chose Qwen and the field is allowed by the gate. This is
CPU-only post-processing and does not run model inference.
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

from src.data_loader import load_processed_data  # noqa: E402
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text, value_to_string  # noqa: E402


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
DEFAULT_QWEN_PREDICTIONS = (
    "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
)
DEFAULT_VERIFIER_DECISIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_field_rubric/qwen_verifier_v2_decisions.csv"
)
DEFAULT_OUTPUT_DIR = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_gated"
)

BASELINE_LLAMA_EXACT_F1 = 0.7678148308124447
QWEN_LORA_EXACT_F1 = 0.7501478414179351
QWEN_VERIFIER_V1_EXACT_F1 = 0.7564269790810553
QWEN_VERIFIER_V2_UNGATED_EXACT_F1 = 0.7592560071398159
GLOBAL_MARGIN_EXACT_F1 = 0.7640482701707877
PER_FIELD_MARGIN_EXACT_F1 = 0.7726818723946947
ORACLE_EXACT_F1 = 0.8306554808795361

PRESET_GATES = {
    "disease_only": ["disease"],
    "organization_only": ["organization"],
    "number_only": ["number_of_people_affected"],
    "organization_disease_number": ["organization", "disease", "number_of_people_affected"],
    "disease_number": ["disease", "number_of_people_affected"],
    "previous_margin_allowed_fields": ["organization", "disease", "number_of_people_affected"],
    "no_product_cause_location": [
        "food_safety_event",
        "organization",
        "disease",
        "number_of_people_affected",
    ],
    "all_fields": EVAL_FIELDS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply gated Qwen verifier V2 choices and evaluate.")
    parser.add_argument("--llama-predictions", default=None)
    parser.add_argument("--qwen-predictions", default=DEFAULT_QWEN_PREDICTIONS)
    parser.add_argument("--verifier-decisions", default=DEFAULT_VERIFIER_DECISIONS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gold-csv", default=None)
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--id-col", default="docid")
    parser.add_argument("--allowed-fields", nargs="*", default=None)
    parser.add_argument("--gate-name", default=None)
    parser.add_argument("--sweep-presets", action="store_true")
    return parser.parse_args()


def resolve_llama_predictions_path(path_arg: str | None) -> Path:
    if path_arg:
        path = Path(path_arg)
        if not path.exists():
            raise FileNotFoundError(f"Missing LLaMA predictions file: {path}")
        return path

    checked = []
    for relative_path in LLAMA_PREDICTION_CANDIDATES:
        path = PROJECT_ROOT / relative_path
        checked.append(path)
        if path.exists():
            return path

    message = "Missing LLaMA predictions file. Tried:\n" + "\n".join(f"  {path}" for path in checked)
    raise FileNotFoundError(message)


def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing expected file: {path}")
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


def prepare_predictions(df: pd.DataFrame, id_col: str, name: str) -> pd.DataFrame:
    require_columns(df, [id_col] + EVAL_FIELDS, name)
    prepared = df[[id_col] + EVAL_FIELDS].copy()
    prepared[id_col] = prepared[id_col].astype(str)
    duplicates = prepared[prepared[id_col].duplicated()][id_col].tolist()
    if duplicates:
        raise ValueError(f"{name} has duplicate {id_col} values. Examples: {duplicates[:10]}")
    return prepared


def prepare_gold(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    require_columns(df, [id_col] + EVAL_FIELDS, "gold")
    prepared = df[[id_col] + EVAL_FIELDS].copy()
    prepared[id_col] = prepared[id_col].astype(str)
    duplicates = prepared[prepared[id_col].duplicated()][id_col].tolist()
    if duplicates:
        raise ValueError(f"gold has duplicate {id_col} values. Examples: {duplicates[:10]}")
    return prepared


def prepare_verifier_decisions(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    require_columns(df, [id_col, "field", "chosen_source"], "V2 verifier decisions")
    prepared = df.copy()
    prepared[id_col] = prepared[id_col].astype(str)
    prepared["field"] = prepared["field"].astype(str)
    prepared["chosen_source"] = prepared["chosen_source"].astype(str).str.strip().str.lower()

    invalid_fields = sorted(set(prepared["field"]) - set(EVAL_FIELDS))
    if invalid_fields:
        raise ValueError(f"V2 verifier decisions contain unexpected fields: {invalid_fields}")

    invalid_choices = sorted(set(prepared["chosen_source"]) - {"llama", "qwen"})
    if invalid_choices:
        raise ValueError(f"V2 verifier decisions contain invalid chosen_source values: {invalid_choices}")

    duplicates = prepared[prepared.duplicated([id_col, "field"])][[id_col, "field"]]
    if not duplicates.empty:
        examples = duplicates.head(10).to_dict(orient="records")
        raise ValueError(f"V2 verifier decisions have duplicate docid+field rows. Examples: {examples}")

    return prepared.set_index([id_col, "field"], drop=False)


def validate_allowed_fields(allowed_fields: list[str]) -> list[str]:
    normalized = []
    for field in allowed_fields:
        field = field.strip()
        if field:
            normalized.append(field)

    invalid = sorted(set(normalized) - set(EVAL_FIELDS))
    if invalid:
        raise ValueError(f"Allowed fields contain invalid values: {invalid}. Valid fields: {EVAL_FIELDS}")

    deduped = []
    for field in normalized:
        if field not in deduped:
            deduped.append(field)
    return deduped


def make_custom_gate_name(allowed_fields: list[str]) -> str:
    if not allowed_fields:
        return "custom_no_fields"
    return "custom_" + "_".join(allowed_fields)


def values_agree(left: Any, right: Any) -> bool:
    return normalize_text(left) == normalize_text(right)


def check_docid_coverage(gold_df: pd.DataFrame, llama_df: pd.DataFrame, qwen_df: pd.DataFrame, id_col: str) -> None:
    gold_docids = set(gold_df[id_col])
    missing_llama = sorted(gold_docids - set(llama_df[id_col]))
    missing_qwen = sorted(gold_docids - set(qwen_df[id_col]))
    if missing_llama or missing_qwen:
        raise ValueError(
            "Some gold docids are missing predictions.\n"
            f"Missing from LLaMA: {missing_llama[:10]} count={len(missing_llama)}\n"
            f"Missing from Qwen: {missing_qwen[:10]} count={len(missing_qwen)}"
        )


def build_combined_predictions(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    allowed_fields: list[str],
    id_col: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    check_docid_coverage(gold_df, llama_df, qwen_df, id_col)
    allowed_field_set = set(allowed_fields)
    llama_by_docid = llama_df.set_index(id_col, drop=False)
    qwen_by_docid = qwen_df.set_index(id_col, drop=False)

    choices_by_field = {
        field: {
            "qwen_applied": 0,
            "qwen_blocked_by_gate": 0,
            "llama_default": 0,
            "agreed_or_missing": 0,
        }
        for field in EVAL_FIELDS
    }
    counts = {
        "num_qwen_choices_applied": 0,
        "num_llama_default_or_blocked": 0,
        "num_qwen_choices_blocked_by_gate": 0,
        "num_agreed_fields": 0,
        "num_disagreement_fields": 0,
        "num_missing_verifier_decisions": 0,
    }
    rows = []

    for _, gold_row in gold_df.iterrows():
        docid = value_to_string(gold_row[id_col])
        combined_row = {id_col: docid}

        for field in EVAL_FIELDS:
            llama_value = llama_by_docid.loc[docid, field]
            qwen_value = qwen_by_docid.loc[docid, field]

            if values_agree(llama_value, qwen_value):
                counts["num_agreed_fields"] += 1
                choices_by_field[field]["agreed_or_missing"] += 1
                combined_row[field] = llama_value
                continue

            counts["num_disagreement_fields"] += 1
            key = (docid, field)
            if key not in verifier_df.index:
                counts["num_missing_verifier_decisions"] += 1
                counts["num_llama_default_or_blocked"] += 1
                choices_by_field[field]["agreed_or_missing"] += 1
                combined_row[field] = llama_value
                continue

            chosen_source = verifier_df.loc[key, "chosen_source"]
            if chosen_source == "qwen" and field in allowed_field_set:
                counts["num_qwen_choices_applied"] += 1
                choices_by_field[field]["qwen_applied"] += 1
                combined_row[field] = qwen_value
            else:
                counts["num_llama_default_or_blocked"] += 1
                choices_by_field[field]["llama_default"] += 1
                combined_row[field] = llama_value
                if chosen_source == "qwen" and field not in allowed_field_set:
                    counts["num_qwen_choices_blocked_by_gate"] += 1
                    choices_by_field[field]["qwen_blocked_by_gate"] += 1

        rows.append(combined_row)

    combined = pd.DataFrame(rows)[[id_col] + EVAL_FIELDS].copy()
    counts["choices_by_field"] = choices_by_field
    return combined, counts


def save_run_outputs(
    output_dir: Path,
    gate_name: str,
    allowed_fields: list[str],
    combined: pd.DataFrame,
    gold_df: pd.DataFrame,
    counts: dict[str, Any],
    id_col: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "combined_predictions.csv", index=False, encoding="utf-8")

    result = evaluate_predictions(
        predictions=combined,
        gold=gold_df[[id_col] + EVAL_FIELDS],
        fields=EVAL_FIELDS,
        id_col=id_col,
        require_all_gold=True,
    )
    result["per_field"].to_csv(output_dir / "combined_evaluation.csv", index=False, encoding="utf-8")
    pd.DataFrame([result["overall"]]).to_csv(
        output_dir / "combined_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )

    overall = result["overall"]
    run_summary = {
        "gate_name": gate_name,
        "allowed_fields": allowed_fields,
        "average_exact_f1": float(overall["average_exact_f1"]),
        "average_token_f1": float(overall["average_token_f1"]),
        "average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
        "baseline_llama_exact_f1": BASELINE_LLAMA_EXACT_F1,
        "qwen_lora_exact_f1": QWEN_LORA_EXACT_F1,
        "qwen_verifier_v1_exact_f1": QWEN_VERIFIER_V1_EXACT_F1,
        "qwen_verifier_v2_ungated_exact_f1": QWEN_VERIFIER_V2_UNGATED_EXACT_F1,
        "global_margin_exact_f1": GLOBAL_MARGIN_EXACT_F1,
        "per_field_margin_exact_f1": PER_FIELD_MARGIN_EXACT_F1,
        "oracle_exact_f1": ORACLE_EXACT_F1,
        "improvement_over_llama": float(overall["average_exact_f1"] - BASELINE_LLAMA_EXACT_F1),
        "improvement_over_v2_ungated": float(overall["average_exact_f1"] - QWEN_VERIFIER_V2_UNGATED_EXACT_F1),
        "improvement_over_per_field_margin": float(overall["average_exact_f1"] - PER_FIELD_MARGIN_EXACT_F1),
        "num_qwen_choices_applied": int(counts["num_qwen_choices_applied"]),
        "num_llama_default_or_blocked": int(counts["num_llama_default_or_blocked"]),
        "num_qwen_choices_blocked_by_gate": int(counts["num_qwen_choices_blocked_by_gate"]),
        "num_agreed_fields": int(counts["num_agreed_fields"]),
        "num_disagreement_fields": int(counts["num_disagreement_fields"]),
        "num_missing_verifier_decisions": int(counts["num_missing_verifier_decisions"]),
        "choices_by_field": counts["choices_by_field"],
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)
    return run_summary


def run_gate(
    base_output_dir: Path,
    gate_name: str,
    allowed_fields: list[str],
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    id_col: str,
) -> dict[str, Any]:
    allowed_fields = validate_allowed_fields(allowed_fields)
    combined, counts = build_combined_predictions(
        gold_df=gold_df,
        llama_df=llama_df,
        qwen_df=qwen_df,
        verifier_df=verifier_df,
        allowed_fields=allowed_fields,
        id_col=id_col,
    )
    return save_run_outputs(
        output_dir=base_output_dir / gate_name,
        gate_name=gate_name,
        allowed_fields=allowed_fields,
        combined=combined,
        gold_df=gold_df,
        counts=counts,
        id_col=id_col,
    )


def sweep_summary_row(run_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "gate_name": run_summary["gate_name"],
        "allowed_fields": ";".join(run_summary["allowed_fields"]),
        "average_exact_f1": run_summary["average_exact_f1"],
        "average_token_f1": run_summary["average_token_f1"],
        "average_jaccard_similarity": run_summary["average_jaccard_similarity"],
        "improvement_over_llama": run_summary["improvement_over_llama"],
        "improvement_over_v2_ungated": run_summary["improvement_over_v2_ungated"],
        "improvement_over_per_field_margin": run_summary["improvement_over_per_field_margin"],
        "num_qwen_choices_applied": run_summary["num_qwen_choices_applied"],
        "num_qwen_choices_blocked_by_gate": run_summary["num_qwen_choices_blocked_by_gate"],
    }


def save_sweep_summary(base_output_dir: Path, summaries: list[dict[str, Any]]) -> None:
    rows = [sweep_summary_row(summary) for summary in summaries]
    sweep_df = pd.DataFrame(rows)
    sweep_df.to_csv(base_output_dir / "gated_sweep_summary.csv", index=False, encoding="utf-8")
    with (base_output_dir / "gated_sweep_summary.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    llama_path = resolve_llama_predictions_path(args.llama_predictions)
    print(f"Using LLaMA predictions: {llama_path}")
    llama_df = prepare_predictions(read_csv(llama_path), args.id_col, "LLaMA predictions")
    qwen_df = prepare_predictions(read_csv(args.qwen_predictions), args.id_col, "Qwen predictions")
    verifier_df = prepare_verifier_decisions(read_csv(args.verifier_decisions), args.id_col)
    gold_df = prepare_gold(load_gold(args.gold_csv, args.processed_dir), args.id_col)
    return gold_df, llama_df, qwen_df, verifier_df


def main() -> None:
    args = parse_args()
    try:
        base_output_dir = Path(args.output_dir)
        gold_df, llama_df, qwen_df, verifier_df = load_inputs(args)

        if args.sweep_presets:
            summaries = []
            for gate_name, allowed_fields in PRESET_GATES.items():
                print(f"Running preset gate: {gate_name} allowed_fields={allowed_fields}")
                summaries.append(
                    run_gate(
                        base_output_dir=base_output_dir,
                        gate_name=gate_name,
                        allowed_fields=list(allowed_fields),
                        gold_df=gold_df,
                        llama_df=llama_df,
                        qwen_df=qwen_df,
                        verifier_df=verifier_df,
                        id_col=args.id_col,
                    )
                )
            save_sweep_summary(base_output_dir, summaries)
            best = max(summaries, key=lambda row: row["average_exact_f1"])
            print(
                "Best preset by average exact F1: "
                f"{best['gate_name']} ({best['average_exact_f1']})"
            )
            print(f"Saved gated preset sweep outputs to: {base_output_dir}")
            return

        allowed_fields = validate_allowed_fields(args.allowed_fields or [])
        gate_name = args.gate_name or make_custom_gate_name(allowed_fields)
        summary = run_gate(
            base_output_dir=base_output_dir,
            gate_name=gate_name,
            allowed_fields=allowed_fields,
            gold_df=gold_df,
            llama_df=llama_df,
            qwen_df=qwen_df,
            verifier_df=verifier_df,
            id_col=args.id_col,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Saved gated V2 outputs to: {Path(args.output_dir) / gate_name}")
    print(f"average_exact_f1: {summary['average_exact_f1']}")
    print(f"num_qwen_choices_applied: {summary['num_qwen_choices_applied']}")
    print(f"num_qwen_choices_blocked_by_gate: {summary['num_qwen_choices_blocked_by_gate']}")


if __name__ == "__main__":
    main()
