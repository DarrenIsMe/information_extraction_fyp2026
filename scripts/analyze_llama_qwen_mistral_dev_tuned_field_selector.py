#!/usr/bin/env python
"""
Dev-tuned field-aware selector for LLaMA + Qwen + Mistral LoRA-SFT predictions.

Methodology:
- Tune field enablement on the 317-row SFT dev split only.
- Freeze the enabled-field list.
- Apply the frozen rule once to the 357-row official validation split.

Selector rule:
- Default prediction is always LLaMA.
- If Qwen and Mistral agree after normalize_text() and LLaMA disagrees,
  override LLaMA only for DEV-enabled fields.
- If LLaMA agrees with either model, keep LLaMA.
- If all three differ, keep LLaMA.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text, parse_json_safely


EXPECTED_DEV_DOCIDS = 317
EXPECTED_VALIDATION_DOCIDS = 357

STANDALONE_LLAMA_EXACT_F1 = 0.7678148308124447
PLAIN_MAJORITY_VOTE_EXACT_F1 = 0.7788226719900896
THREE_MODEL_ORACLE_EXACT_F1 = 0.8521403907758864

SFT_DEV_CHAT_PATH = Path("data/sft/direct_json_v2/dev_chat.jsonl")

DEV_PREDICTION_PATHS = {
    "llama": Path(
        "outputs/llama3_1_8b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
        "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
    ),
    "qwen": Path(
        "outputs/qwen2_5_7b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_sft_dev/"
        "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
    ),
    "mistral": Path(
        "outputs/mistral_7b_instruct_v0_3_lora_sft_eval/"
        "direct_json_v2_response_only_truncation_fixed_full_1epoch_sft_dev/"
        "mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch_sft_dev_full_predictions.csv"
    ),
}

VALIDATION_PREDICTION_PATHS = {
    "llama": Path(
        "outputs/llama3_1_8b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_maxnew256/"
        "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
    ),
    "qwen": Path(
        "outputs/qwen2_5_7b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch/"
        "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
    ),
    "mistral": Path(
        "outputs/mistral_7b_instruct_v0_3_lora_sft_eval/"
        "direct_json_v2_response_only_truncation_fixed_full_1epoch/"
        "mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch_validation_full_predictions.csv"
    ),
}

OUTPUT_DIR = Path("outputs/lora_model_comparison/llama_qwen_mistral_dev_tuned_field_selector")

DECISION_RULE = (
    "Default to LLaMA. If Qwen and Mistral agree after normalize_text() and LLaMA disagrees, "
    "override LLaMA only when the field is enabled by DEV net_gain > 0. If LLaMA agrees with "
    "either model, or if all three differ, keep LLaMA."
)


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def require_existing_files(paths: dict[str, Path] | list[Path]) -> None:
    if isinstance(paths, dict):
        labelled_paths = list(paths.items())
    else:
        labelled_paths = [(str(path), path) for path in paths]

    missing = [(label, path) for label, path in labelled_paths if not project_path(path).exists()]
    if missing:
        lines = ["Missing required input file(s):"]
        for label, path in missing:
            lines.append(f"- {label}: {path}")
        raise FileNotFoundError("\n".join(lines))


def normalize_docids(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["docid"] = result["docid"].astype(str)
    return result


def read_prediction_csv(path: Path, model_name: str, expected_docids: int) -> pd.DataFrame:
    df = pd.read_csv(project_path(path), dtype=str, keep_default_na=False)
    return validate_frame(df, f"{model_name} predictions", expected_docids)


def validate_frame(df: pd.DataFrame, label: str, expected_docids: int) -> pd.DataFrame:
    required_columns = ["docid", *EVAL_FIELDS]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{label} is missing required columns: {missing_columns}")

    df = normalize_docids(df[required_columns])
    duplicate_docids = df.loc[df["docid"].duplicated(), "docid"].tolist()
    if duplicate_docids:
        preview = duplicate_docids[:10]
        raise ValueError(f"{label} contains duplicate docids, first duplicates: {preview}")

    unique_docids = df["docid"].nunique()
    if unique_docids != expected_docids:
        raise ValueError(f"{label} has {unique_docids} unique docids; expected {expected_docids}.")

    return df


def load_sft_dev_gold(path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with project_path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{path}:{line_number} has no assistant message.")

            assistant_content = assistant_messages[-1].get("content", "")
            parsed = parse_json_safely(assistant_content)
            if parsed is None:
                raise ValueError(f"{path}:{line_number} assistant content is not valid extraction JSON.")

            row = {"docid": str(record.get("docid", ""))}
            if not row["docid"]:
                raise ValueError(f"{path}:{line_number} has an empty docid.")

            for field in EVAL_FIELDS:
                row[field] = str(parsed.get(field, ""))
            rows.append(row)

    return validate_frame(pd.DataFrame(rows), "SFT dev gold", EXPECTED_DEV_DOCIDS)


def load_validation_gold() -> pd.DataFrame:
    _, validation_df, _ = load_processed_data()
    return validate_frame(validation_df, "official validation gold", EXPECTED_VALIDATION_DOCIDS)


def assert_same_docids(frames: dict[str, pd.DataFrame], label: str) -> list[str]:
    docid_sets = {name: set(frame["docid"]) for name, frame in frames.items()}
    reference_name = next(iter(docid_sets))
    reference_docids = docid_sets[reference_name]

    mismatches = []
    for name, docids in docid_sets.items():
        if docids != reference_docids:
            missing = sorted(reference_docids - docids)[:10]
            extra = sorted(docids - reference_docids)[:10]
            mismatches.append(f"{name}: missing={missing}, extra={extra}")

    if mismatches:
        raise ValueError(f"{label} docid coverage mismatch:\n" + "\n".join(mismatches))

    return sorted(reference_docids)


def by_docid(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return df.set_index("docid", drop=False).to_dict(orient="index")


def tune_enabled_fields(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    mistral_df: pd.DataFrame,
    gold_df: pd.DataFrame,
) -> pd.DataFrame:
    docids = assert_same_docids(
        {"llama": llama_df, "qwen": qwen_df, "mistral": mistral_df, "gold": gold_df},
        "DEV",
    )
    llama_rows = by_docid(llama_df)
    qwen_rows = by_docid(qwen_df)
    mistral_rows = by_docid(mistral_df)
    gold_rows = by_docid(gold_df)

    analysis_rows = []
    for field in EVAL_FIELDS:
        qualifying_cases = 0
        fixes_llama = 0
        breaks_llama = 0

        for docid in docids:
            llama_norm = normalize_text(llama_rows[docid][field])
            qwen_norm = normalize_text(qwen_rows[docid][field])
            mistral_norm = normalize_text(mistral_rows[docid][field])
            gold_norm = normalize_text(gold_rows[docid][field])

            if qwen_norm == mistral_norm and llama_norm != qwen_norm:
                qualifying_cases += 1
                llama_correct = llama_norm == gold_norm
                qwen_mistral_correct = qwen_norm == gold_norm
                if qwen_mistral_correct and not llama_correct:
                    fixes_llama += 1
                elif llama_correct and not qwen_mistral_correct:
                    breaks_llama += 1

        net_gain = fixes_llama - breaks_llama
        analysis_rows.append(
            {
                "field": field,
                "qwen_mistral_disagreement_cases": qualifying_cases,
                "fixes_llama": fixes_llama,
                "breaks_llama": breaks_llama,
                "net_gain": net_gain,
                "enabled_for_validation": net_gain > 0,
            }
        )

    return pd.DataFrame(analysis_rows)


def agreement_pattern(llama_norm: str, qwen_norm: str, mistral_norm: str) -> str:
    if llama_norm == qwen_norm == mistral_norm:
        return "all_three_agree"
    if qwen_norm == mistral_norm and llama_norm != qwen_norm:
        return "qwen_mistral_agree_llama_disagrees"
    if llama_norm == qwen_norm:
        return "llama_qwen_agree"
    if llama_norm == mistral_norm:
        return "llama_mistral_agree"
    return "all_three_different"


def apply_selector(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    mistral_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    enabled_fields: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    docids = assert_same_docids(
        {"llama": llama_df, "qwen": qwen_df, "mistral": mistral_df, "gold": gold_df},
        "VALIDATION",
    )
    llama_rows = by_docid(llama_df)
    qwen_rows = by_docid(qwen_df)
    mistral_rows = by_docid(mistral_df)
    gold_rows = by_docid(gold_df)

    selected_rows = []
    decision_rows = []
    for docid in docids:
        selected_row = {"docid": docid}
        for field in EVAL_FIELDS:
            llama_value = llama_rows[docid][field]
            qwen_value = qwen_rows[docid][field]
            mistral_value = mistral_rows[docid][field]
            gold_value = gold_rows[docid][field]

            llama_norm = normalize_text(llama_value)
            qwen_norm = normalize_text(qwen_value)
            mistral_norm = normalize_text(mistral_value)
            gold_norm = normalize_text(gold_value)

            pattern = agreement_pattern(llama_norm, qwen_norm, mistral_norm)
            field_enabled = field in enabled_fields

            if pattern == "qwen_mistral_agree_llama_disagrees" and field_enabled:
                selected_value = qwen_value
                selected_source = "qwen_mistral_override"
            else:
                selected_value = llama_value
                selected_source = "llama_default"

            selected_row[field] = selected_value
            decision_rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "llama_value": llama_value,
                    "qwen_value": qwen_value,
                    "mistral_value": mistral_value,
                    "agreement_pattern": pattern,
                    "field_override_enabled": field_enabled,
                    "selected_source": selected_source,
                    "selected_value": selected_value,
                    "gold_value": gold_value,
                    "llama_correct": llama_norm == gold_norm,
                    "qwen_correct": qwen_norm == gold_norm,
                    "mistral_correct": mistral_norm == gold_norm,
                    "selected_correct": normalize_text(selected_value) == gold_norm,
                }
            )
        selected_rows.append(selected_row)

    return pd.DataFrame(selected_rows), pd.DataFrame(decision_rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if math.isnan(number):
        return None
    return number


def main() -> None:
    require_existing_files([SFT_DEV_CHAT_PATH])
    require_existing_files(DEV_PREDICTION_PATHS)
    require_existing_files(VALIDATION_PREDICTION_PATHS)

    dev_predictions = {
        name: read_prediction_csv(path, f"DEV {name}", EXPECTED_DEV_DOCIDS)
        for name, path in DEV_PREDICTION_PATHS.items()
    }
    validation_predictions = {
        name: read_prediction_csv(path, f"VALIDATION {name}", EXPECTED_VALIDATION_DOCIDS)
        for name, path in VALIDATION_PREDICTION_PATHS.items()
    }
    dev_gold = load_sft_dev_gold(SFT_DEV_CHAT_PATH)
    validation_gold = load_validation_gold()

    dev_analysis = tune_enabled_fields(
        dev_predictions["llama"],
        dev_predictions["qwen"],
        dev_predictions["mistral"],
        dev_gold,
    )
    enabled_fields = set(dev_analysis.loc[dev_analysis["enabled_for_validation"], "field"].tolist())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_analysis.to_csv(OUTPUT_DIR / "dev_field_override_analysis.csv", index=False)

    frozen_config = {
        "enabled_fields": sorted(enabled_fields),
        "decision_rule": DECISION_RULE,
        "dev_gold_used_for_tuning": True,
        "validation_gold_used_for_tuning": False,
        "tuning_split": "data/sft/direct_json_v2/dev_chat.jsonl",
        "validation_split": "official validation",
        "normalization_function": "src.evaluate.normalize_text",
    }
    write_json(OUTPUT_DIR / "frozen_selector_config.json", frozen_config)

    selected_predictions, validation_decisions = apply_selector(
        validation_predictions["llama"],
        validation_predictions["qwen"],
        validation_predictions["mistral"],
        validation_gold,
        enabled_fields,
    )

    selected_predictions.to_csv(OUTPUT_DIR / "validation_selected_predictions.csv", index=False)
    validation_decisions.to_csv(OUTPUT_DIR / "validation_selector_decisions.csv", index=False)

    evaluation = evaluate_predictions(selected_predictions, validation_gold)
    per_field = evaluation["per_field"]
    overall = evaluation["overall"]
    per_field.to_csv(OUTPUT_DIR / "validation_evaluation.csv", index=False)
    pd.DataFrame([overall]).to_csv(OUTPUT_DIR / "validation_evaluation_summary.csv", index=False)

    validation_average_exact_f1 = safe_float(overall["average_exact_f1"])
    run_summary = {
        "dev_enabled_fields": sorted(enabled_fields),
        "validation_average_exact_f1": validation_average_exact_f1,
        "validation_average_exact_match": safe_float(overall["average_exact_match"]),
        "validation_average_token_f1": safe_float(overall["average_token_f1"]),
        "validation_average_jaccard_similarity": safe_float(overall["average_jaccard_similarity"]),
        "standalone_llama_exact_f1": STANDALONE_LLAMA_EXACT_F1,
        "plain_majority_vote_exact_f1": PLAIN_MAJORITY_VOTE_EXACT_F1,
        "three_model_oracle_exact_f1": THREE_MODEL_ORACLE_EXACT_F1,
        "improvement_over_llama": validation_average_exact_f1 - STANDALONE_LLAMA_EXACT_F1,
        "improvement_over_plain_majority": validation_average_exact_f1 - PLAIN_MAJORITY_VOTE_EXACT_F1,
        "gap_to_oracle": THREE_MODEL_ORACLE_EXACT_F1 - validation_average_exact_f1,
        "dev_prediction_paths": {name: str(path) for name, path in DEV_PREDICTION_PATHS.items()},
        "validation_prediction_paths": {name: str(path) for name, path in VALIDATION_PREDICTION_PATHS.items()},
        "decision_rule": DECISION_RULE,
    }
    write_json(OUTPUT_DIR / "run_summary.json", run_summary)

    print("Dev-tuned field selector analysis completed.")
    print(f"Enabled fields: {sorted(enabled_fields)}")
    print(f"Validation average exact F1: {validation_average_exact_f1}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
