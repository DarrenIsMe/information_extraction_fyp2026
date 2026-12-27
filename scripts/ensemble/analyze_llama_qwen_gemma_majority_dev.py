"""Evaluate Llama + Qwen + Gemma field-level majority voting on SFT DEV.

Voting is deterministic and never consults gold labels. Gold is used only after
selection for evaluation and error analysis.
"""

from __future__ import annotations

import os
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (  # noqa: E402
    EVAL_FIELDS,
    evaluate_predictions,
    exact_match,
)


ID_COL = "docid"
EXPECTED_ROWS = 317
INVALID_DOCID = os.environ["FORCE_CASE_025"]
INVALID_SAMPLE_INDEX = os.environ["FORCE_CASE_026"]
INVALID_PREDICTION = f"__INVALID_ENSEMBLE_OUTPUT_DOCID_{INVALID_DOCID}__"
TASK2_FIELDS = EVAL_FIELDS[1:]

DEFAULT_LLAMA = (
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_"
    "sft_dev_full_predictions.csv"
)
DEFAULT_QWEN = (
    "outputs/qwen2_5_7b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_sft_dev/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_"
    "sft_dev_full_predictions.csv"
)
DEFAULT_GEMMA = (
    "outputs/gemma2_9b_it_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_sft_dev/"
    "gemma2_9b_it_lora_sft_direct_json_v2_response_only_full_1epoch_"
    "sft_dev_full_predictions.csv"
)
DEFAULT_OUTPUT_DIR = "outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev"

AGREEMENT_PATTERNS = [
    "all_three_agree",
    "llama_qwen_agree",
    "llama_gemma_agree",
    "qwen_gemma_agree",
    "all_three_different",
    "invalid_all_models",
]
AGREEMENT_GROUPS = {
    "all_three_agree": "all_3_agree",
    "llama_qwen_agree": "exactly_2_agree",
    "llama_gemma_agree": "exactly_2_agree",
    "qwen_gemma_agree": "exactly_2_agree",
    "all_three_different": "all_3_differ",
    "invalid_all_models": "invalid",
}
SELECTED_SOURCES = [
    "unanimous",
    "llama_qwen",
    "llama_gemma",
    "qwen_gemma",
    "llama_fallback",
    "invalid",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama", default=DEFAULT_LLAMA)
    parser.add_argument("--qwen", default=DEFAULT_QWEN)
    parser.add_argument("--gemma", default=DEFAULT_GEMMA)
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


def parse_bool(value: Any, label: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Cannot parse boolean {label}: {value!r}")


def conservative_vote_normalize(value: Any) -> str:
    """Normalize only case and whitespace for vote comparison."""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing columns {missing}; found {list(df.columns)}")


def load_prediction_file(path: Path, model_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {model_name} prediction file: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = [
        "sample_index",
        ID_COL,
        "parse_success",
        "schema_success",
        *EVAL_FIELDS,
        *(f"gold_{field}" for field in EVAL_FIELDS),
    ]
    require_columns(df, required, f"{model_name} predictions")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"{model_name} has {len(df)} rows; expected {EXPECTED_ROWS}")
    if df[ID_COL].duplicated().any():
        duplicates = df.loc[df[ID_COL].duplicated(), ID_COL].tolist()
        raise ValueError(f"{model_name} has duplicate docids: {duplicates[:10]}")

    invalid_mask = df.apply(
        lambda row: not (
            parse_bool(row["parse_success"], f"{model_name} parse_success")
            and parse_bool(row["schema_success"], f"{model_name} schema_success")
        ),
        axis=1,
    )
    invalid_docids = df.loc[invalid_mask, ID_COL].tolist()
    if invalid_docids != [INVALID_DOCID]:
        raise ValueError(
            f"{model_name} invalid docids are {invalid_docids}; expected only {INVALID_DOCID}"
        )
    invalid_sample_index = df.loc[df[ID_COL] == INVALID_DOCID, "sample_index"].iloc[0]
    if str(invalid_sample_index) != INVALID_SAMPLE_INDEX:
        raise ValueError(
            f"{model_name} docid {INVALID_DOCID} has sample_index={invalid_sample_index}; "
            f"expected {INVALID_SAMPLE_INDEX}"
        )
    return df


def verify_alignment(predictions: dict[str, pd.DataFrame]) -> dict[str, Any]:
    anchor = predictions["llama"]
    anchor_docids = anchor[ID_COL].tolist()
    anchor_indexes = anchor["sample_index"].tolist()
    for model_name, df in predictions.items():
        if df[ID_COL].tolist() != anchor_docids:
            raise ValueError(f"{model_name} docids/order differ from Llama")
        if df["sample_index"].tolist() != anchor_indexes:
            raise ValueError(f"{model_name} sample_index/order differ from Llama")
        for field in EVAL_FIELDS:
            gold_column = f"gold_{field}"
            if df[gold_column].tolist() != anchor[gold_column].tolist():
                raise ValueError(f"{model_name} gold values differ for {field}")
    return {
        "same_row_count": True,
        "same_docids": True,
        "same_docid_order": True,
        "same_sample_index_order": True,
        "same_gold_labels": True,
        "unique_docids": int(anchor[ID_COL].nunique()),
    }


def choose_vote(llama: Any, qwen: Any, gemma: Any) -> dict[str, Any]:
    llama_norm = conservative_vote_normalize(llama)
    qwen_norm = conservative_vote_normalize(qwen)
    gemma_norm = conservative_vote_normalize(gemma)
    if llama_norm == qwen_norm == gemma_norm:
        return {
            "agreement_pattern": "all_three_agree",
            "selected_source": "unanimous",
            "selected_value": llama,
        }
    if llama_norm == qwen_norm:
        return {
            "agreement_pattern": "llama_qwen_agree",
            "selected_source": "llama_qwen",
            "selected_value": llama,
        }
    if llama_norm == gemma_norm:
        return {
            "agreement_pattern": "llama_gemma_agree",
            "selected_source": "llama_gemma",
            "selected_value": llama,
        }
    if qwen_norm == gemma_norm:
        return {
            "agreement_pattern": "qwen_gemma_agree",
            "selected_source": "qwen_gemma",
            "selected_value": qwen,
        }
    return {
        "agreement_pattern": "all_three_different",
        "selected_source": "llama_fallback",
        "selected_value": llama,
    }


def build_gold(anchor: pd.DataFrame) -> pd.DataFrame:
    gold = anchor[[ID_COL]].copy()
    for field in EVAL_FIELDS:
        gold[field] = anchor[f"gold_{field}"]
    return gold


def build_ensemble(
    predictions: dict[str, pd.DataFrame],
    gold: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    indexes = {name: df.set_index(ID_COL, drop=False) for name, df in predictions.items()}
    gold_index = gold.set_index(ID_COL, drop=False)
    ensemble_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []

    for _, anchor_row in predictions["llama"].iterrows():
        docid = anchor_row[ID_COL]
        ensemble_valid = docid != INVALID_DOCID
        output_row: dict[str, Any] = {
            "sample_index": anchor_row["sample_index"],
            ID_COL: docid,
            "ensemble_valid": ensemble_valid,
        }
        for field in EVAL_FIELDS:
            llama_value = indexes["llama"].loc[docid, field]
            qwen_value = indexes["qwen"].loc[docid, field]
            gemma_value = indexes["gemma"].loc[docid, field]
            gold_value = gold_index.loc[docid, field]
            if ensemble_valid:
                choice = choose_vote(llama_value, qwen_value, gemma_value)
            else:
                choice = {
                    "agreement_pattern": "invalid_all_models",
                    "selected_source": "invalid",
                    "selected_value": INVALID_PREDICTION,
                }
            selected_value = choice["selected_value"]
            output_row[field] = selected_value
            output_row[f"gold_{field}"] = gold_value
            decision_rows.append(
                {
                    "sample_index": anchor_row["sample_index"],
                    ID_COL: docid,
                    "field": field,
                    "ensemble_valid": ensemble_valid,
                    "llama_candidate": llama_value,
                    "qwen_candidate": qwen_value,
                    "gemma_candidate": gemma_value,
                    "normalized_llama_candidate": conservative_vote_normalize(llama_value),
                    "normalized_qwen_candidate": conservative_vote_normalize(qwen_value),
                    "normalized_gemma_candidate": conservative_vote_normalize(gemma_value),
                    "agreement_pattern": choice["agreement_pattern"],
                    "agreement_group": AGREEMENT_GROUPS[choice["agreement_pattern"]],
                    "selected_source": choice["selected_source"],
                    "selected_candidate": selected_value,
                    "gold": gold_value,
                    "llama_correct": bool(exact_match(llama_value, gold_value)),
                    "qwen_correct": bool(exact_match(qwen_value, gold_value)),
                    "gemma_correct": bool(exact_match(gemma_value, gold_value)),
                    "selected_correct": bool(exact_match(selected_value, gold_value)),
                }
            )
        ensemble_rows.append(output_row)

    ensemble = pd.DataFrame(ensemble_rows)
    decisions = pd.DataFrame(decision_rows)
    expected_decisions = EXPECTED_ROWS * len(EVAL_FIELDS)
    if len(ensemble) != EXPECTED_ROWS or len(decisions) != expected_decisions:
        raise RuntimeError(
            f"Built rows={len(ensemble)}, decisions={len(decisions)}; "
            f"expected {EXPECTED_ROWS}, {expected_decisions}"
        )
    invalid = ensemble[ensemble[ID_COL] == INVALID_DOCID]
    if len(invalid) != 1 or parse_bool(invalid.iloc[0]["ensemble_valid"], "ensemble_valid"):
        raise RuntimeError(f"docid {INVALID_DOCID} was not retained as one invalid ensemble row")
    if any(invalid.iloc[0][field] != INVALID_PREDICTION for field in EVAL_FIELDS):
        raise RuntimeError(f"docid {INVALID_DOCID} did not retain the explicit invalid sentinel")
    invalid_decisions = decisions[decisions[ID_COL] == INVALID_DOCID]
    if (
        set(invalid_decisions["agreement_pattern"]) != {"invalid_all_models"}
        or invalid_decisions["selected_correct"].any()
    ):
        raise RuntimeError(f"docid {INVALID_DOCID} was not invalid/wrong for every field")
    return ensemble, decisions


def evaluate_all(
    predictions: dict[str, pd.DataFrame],
    ensemble: pd.DataFrame,
    gold: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    evaluated: dict[str, dict[str, Any]] = {}
    for model_name, df in {**predictions, "ensemble_v1": ensemble}.items():
        evaluated[model_name] = evaluate_predictions(
            predictions=df[[ID_COL, *EVAL_FIELDS]],
            gold=gold,
            fields=EVAL_FIELDS,
            id_col=ID_COL,
            require_all_gold=True,
        )
    return evaluated


def metric_summary(result: dict[str, Any]) -> dict[str, Any]:
    per_field = result["per_field"].set_index("field")
    return {
        "task1_food_safety_event_exact_f1": float(
            per_field.loc["food_safety_event", "exact_f1"]
        ),
        "task2_six_field_average_exact_f1": float(
            per_field.loc[TASK2_FIELDS, "exact_f1"].mean()
        ),
        "seven_field_average_exact_f1": float(result["overall"]["average_exact_f1"]),
        "task2_six_field_average_token_f1": float(
            per_field.loc[TASK2_FIELDS, "token_f1"].mean()
        ),
        "task2_six_field_average_jaccard": float(
            per_field.loc[TASK2_FIELDS, "jaccard_similarity"].mean()
        ),
        "per_field": {
            field: {
                "exact_precision": float(per_field.loc[field, "exact_precision"]),
                "exact_recall": float(per_field.loc[field, "exact_recall"]),
                "exact_f1": float(per_field.loc[field, "exact_f1"]),
                "token_f1": float(per_field.loc[field, "token_f1"]),
                "jaccard_similarity": float(
                    per_field.loc[field, "jaccard_similarity"]
                ),
            }
            for field in EVAL_FIELDS
        },
    }


def build_task_metrics(evaluated: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summaries = {name: metric_summary(result) for name, result in evaluated.items()}
    ensemble = summaries["ensemble_v1"]
    deltas = {}
    for model_name in ("llama", "qwen", "gemma"):
        standalone = summaries[model_name]
        deltas[model_name] = {
            "task1_exact_f1": (
                ensemble["task1_food_safety_event_exact_f1"]
                - standalone["task1_food_safety_event_exact_f1"]
            ),
            "task2_average_exact_f1": (
                ensemble["task2_six_field_average_exact_f1"]
                - standalone["task2_six_field_average_exact_f1"]
            ),
            "seven_field_average_exact_f1": (
                ensemble["seven_field_average_exact_f1"]
                - standalone["seven_field_average_exact_f1"]
            ),
            "per_field_exact_f1": {
                field: (
                    ensemble["per_field"][field]["exact_f1"]
                    - standalone["per_field"][field]["exact_f1"]
                )
                for field in EVAL_FIELDS
            },
        }
    return {"models": summaries, "ensemble_v1_minus_standalone": deltas}


def summarize_agreement(
    decisions: pd.DataFrame,
    by_field: bool,
) -> pd.DataFrame:
    scopes: list[tuple[str, pd.DataFrame]]
    if by_field:
        scopes = [(field, decisions[decisions["field"] == field]) for field in EVAL_FIELDS]
    else:
        scopes = [("overall", decisions)]
    rows = []
    for scope, scope_df in scopes:
        total = len(scope_df)
        valid_total = int(scope_df["ensemble_valid"].astype(bool).sum())
        for category in AGREEMENT_PATTERNS:
            count = int((scope_df["agreement_pattern"] == category).sum())
            rows.append(
                {
                    "scope": scope,
                    "summary_level": "pattern",
                    "category": category,
                    "count": count,
                    "percentage_of_all_field_predictions": count / total,
                    "percentage_of_valid_field_predictions": (
                        count / valid_total if category != "invalid_all_models" else None
                    ),
                }
            )
        for category in ("all_3_agree", "exactly_2_agree", "all_3_differ", "invalid"):
            count = int((scope_df["agreement_group"] == category).sum())
            rows.append(
                {
                    "scope": scope,
                    "summary_level": "group",
                    "category": category,
                    "count": count,
                    "percentage_of_all_field_predictions": count / total,
                    "percentage_of_valid_field_predictions": (
                        count / valid_total if category != "invalid" else None
                    ),
                }
            )
        for category in SELECTED_SOURCES:
            count = int((scope_df["selected_source"] == category).sum())
            rows.append(
                {
                    "scope": scope,
                    "summary_level": "selected_source",
                    "category": category,
                    "count": count,
                    "percentage_of_all_field_predictions": count / total,
                    "percentage_of_valid_field_predictions": (
                        count / valid_total if category != "invalid" else None
                    ),
                }
            )
    return pd.DataFrame(rows)


def majority_outcome(row: pd.Series) -> str:
    llama_correct = bool(row["llama_correct"])
    majority_correct = bool(row["selected_correct"])
    if majority_correct and not llama_correct:
        return "majority_corrected_llama"
    if not majority_correct and llama_correct:
        return "majority_broke_correct_llama"
    if majority_correct and llama_correct:
        return "majority_and_llama_both_correct"
    return "majority_and_llama_both_wrong"


def build_analysis_tables(decisions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_different = decisions[
        decisions["agreement_pattern"] == "all_three_different"
    ].copy()
    all_different = all_different.rename(
        columns={"selected_correct": "llama_fallback_correct"}
    )[
        [
            "sample_index",
            ID_COL,
            "field",
            "gold",
            "llama_candidate",
            "qwen_candidate",
            "gemma_candidate",
            "selected_candidate",
            "llama_fallback_correct",
        ]
    ]

    majority_patterns = {
        "llama_qwen_agree",
        "llama_gemma_agree",
        "qwen_gemma_agree",
    }
    majority = decisions[decisions["agreement_pattern"].isin(majority_patterns)].copy()
    majority["majority_vs_llama_outcome"] = majority.apply(majority_outcome, axis=1)
    majority["majority_changed_llama"] = majority["selected_source"].eq("qwen_gemma")
    majority = majority[
        [
            "sample_index",
            ID_COL,
            "field",
            "gold",
            "llama_candidate",
            "qwen_candidate",
            "gemma_candidate",
            "agreement_pattern",
            "selected_source",
            "selected_candidate",
            "majority_changed_llama",
            "llama_correct",
            "selected_correct",
            "majority_vs_llama_outcome",
        ]
    ]
    return all_different, majority


def build_comparison_table(task_metrics: dict[str, Any]) -> pd.DataFrame:
    models = task_metrics["models"]
    rows = []
    metric_values: list[tuple[str, dict[str, float]]] = []
    for field in EVAL_FIELDS:
        metric_values.append(
            (
                f"{field}_exact_f1",
                {name: summary["per_field"][field]["exact_f1"] for name, summary in models.items()},
            )
        )
    metric_values.extend(
        [
            (
                "task2_six_field_average_exact_f1",
                {name: summary["task2_six_field_average_exact_f1"] for name, summary in models.items()},
            ),
            (
                "seven_field_average_exact_f1",
                {name: summary["seven_field_average_exact_f1"] for name, summary in models.items()},
            ),
        ]
    )
    for metric, values in metric_values:
        rows.append(
            {
                "metric": metric,
                "llama": values["llama"],
                "qwen": values["qwen"],
                "gemma": values["gemma"],
                "ensemble_v1": values["ensemble_v1"],
                "ensemble_minus_llama": values["ensemble_v1"] - values["llama"],
                "ensemble_minus_qwen": values["ensemble_v1"] - values["qwen"],
                "ensemble_minus_gemma": values["ensemble_v1"] - values["gemma"],
            }
        )
    return pd.DataFrame(rows)


def json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def main() -> None:
    args = parse_args()
    input_paths = {
        "llama": resolve_path(args.llama),
        "qwen": resolve_path(args.qwen),
        "gemma": resolve_path(args.gemma),
    }
    output_dir = resolve_path(args.output_dir)

    predictions = {
        name: load_prediction_file(path, name)
        for name, path in input_paths.items()
    }
    alignment = verify_alignment(predictions)
    gold = build_gold(predictions["llama"])
    ensemble, decisions = build_ensemble(predictions, gold)
    evaluated = evaluate_all(predictions, ensemble, gold)
    task_metrics = build_task_metrics(evaluated)
    agreement_summary = summarize_agreement(decisions, by_field=False)
    agreement_by_field = summarize_agreement(decisions, by_field=True)
    all_different, majority_analysis = build_analysis_tables(decisions)
    comparison = build_comparison_table(task_metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    ensemble.to_csv(output_dir / "ensemble_predictions.csv", index=False, encoding="utf-8")
    per_field_metrics = pd.concat(
        [result["per_field"].assign(model=name) for name, result in evaluated.items()],
        ignore_index=True,
    )
    per_field_metrics = per_field_metrics[["model", *[c for c in per_field_metrics if c != "model"]]]
    per_field_metrics.to_csv(output_dir / "per_field_metrics.csv", index=False, encoding="utf-8")
    agreement_summary.to_csv(output_dir / "agreement_summary.csv", index=False, encoding="utf-8")
    agreement_by_field.to_csv(output_dir / "agreement_by_field.csv", index=False, encoding="utf-8")
    decisions.to_csv(output_dir / "field_vote_decisions.csv", index=False, encoding="utf-8")
    all_different.to_csv(output_dir / "all_three_different_cases.csv", index=False, encoding="utf-8")
    majority_analysis.to_csv(output_dir / "majority_vs_llama_analysis.csv", index=False, encoding="utf-8")
    comparison.to_csv(output_dir / "standalone_comparison.csv", index=False, encoding="utf-8")
    (output_dir / "task_metrics.json").write_text(
        json.dumps(task_metrics, indent=2, ensure_ascii=False, default=json_safe),
        encoding="utf-8",
    )

    group_counts = {
        category: int((decisions["agreement_group"] == category).sum())
        for category in ("all_3_agree", "exactly_2_agree", "all_3_differ", "invalid")
    }
    pattern_counts = {
        pattern: int((decisions["agreement_pattern"] == pattern).sum())
        for pattern in AGREEMENT_PATTERNS
    }
    selected_source_counts = {
        source: int((decisions["selected_source"] == source).sum())
        for source in SELECTED_SOURCES
    }
    majority_outcome_counts = {
        outcome: int((majority_analysis["majority_vs_llama_outcome"] == outcome).sum())
        for outcome in (
            "majority_corrected_llama",
            "majority_broke_correct_llama",
            "majority_and_llama_both_correct",
            "majority_and_llama_both_wrong",
        )
    }
    run_summary = {
        "experiment": "Llama + Qwen + Gemma field-level majority voting with Llama fallback",
        "input_paths": {name: str(path) for name, path in input_paths.items()},
        "input_sha256": {name: file_sha256(path) for name, path in input_paths.items()},
        "input_row_counts": {name: len(df) for name, df in predictions.items()},
        "docid_alignment_verification": alignment,
        "fields": list(EVAL_FIELDS),
        "normalization_rule": (
            "For voting only: convert to string, strip leading/trailing whitespace, "
            "lowercase, and collapse repeated internal whitespace. No punctuation removal, "
            "stemming, lemmatization, fuzzy matching, or embeddings."
        ),
        "fallback_rule": (
            "Use the original string from the agreeing pair (Llama for Llama+Qwen or "
            "Llama+Gemma; Qwen for Qwen+Gemma). If all three differ, use the original "
            "Llama string."
        ),
        "invalid_output_rule": (
            f"docid {INVALID_DOCID} is ensemble_valid=false for all seven fields and uses "
            f"the explicit non-N/A sentinel {INVALID_PREDICTION!r}, ensuring it remains wrong."
        ),
        "invalid_docid": INVALID_DOCID,
        "invalid_sample_index": int(INVALID_SAMPLE_INDEX),
        "invalid_prediction_sentinel": INVALID_PREDICTION,
        "gold_used_for_voting": False,
        "official_validation_used": False,
        "n_ensemble_rows": len(ensemble),
        "n_docid_field_decisions": len(decisions),
        "agreement_pattern_counts": pattern_counts,
        "agreement_group_counts": group_counts,
        "selected_source_counts": selected_source_counts,
        "all_three_different_field_case_count": len(all_different),
        "majority_vs_llama_outcome_counts": majority_outcome_counts,
        "task_metrics": task_metrics,
        "output_dir": str(output_dir),
        "output_files": [
            "ensemble_predictions.csv",
            "per_field_metrics.csv",
            "task_metrics.json",
            "agreement_summary.csv",
            "agreement_by_field.csv",
            "field_vote_decisions.csv",
            "all_three_different_cases.csv",
            "majority_vs_llama_analysis.csv",
            "standalone_comparison.csv",
            "run_summary.json",
        ],
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False, default=json_safe),
        encoding="utf-8",
    )

    print(f"Saved Ensemble V1 outputs to: {output_dir}")
    print(f"Rows: {len(ensemble)}; docid-field decisions: {len(decisions)}")
    print(f"Agreement groups: {group_counts}")
    print(f"All-three-different field cases: {len(all_different)}")
    for model_name, summary in task_metrics["models"].items():
        print(
            f"{model_name}: Task1={summary['task1_food_safety_event_exact_f1']:.12f} "
            f"Task2={summary['task2_six_field_average_exact_f1']:.12f} "
            f"SevenField={summary['seven_field_average_exact_f1']:.12f}"
        )


if __name__ == "__main__":
    main()
