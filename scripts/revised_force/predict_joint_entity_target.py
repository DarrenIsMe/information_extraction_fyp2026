"""Run joint entity-target validation and score only ``final_answer``.

This prepared TC1 script reuses the locked baseline model loading, deterministic
decoding, official FORCE split loading, and evaluator. It is not run locally by
the dataset builder.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args
from scripts import predict_lora_sft as baseline
from scripts.revised_force.build_joint_entity_target_sft import (
    ENTITY_FIELDS,
    FINAL_FIELDS,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)
from src.evaluate import evaluate_predictions, parse_json_safely, value_to_string


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument(
        "--adapter_path",
        default=(
            "outputs/revised_force/llama3_1_8b/joint_entity_target_v1/"
            "training/final_adapter"
        ),
    )
    parser.add_argument(
        "--output_dir",
        default=(
            "outputs/revised_force/llama3_1_8b/joint_entity_target_v1/"
            "validation_maxnew1024"
        ),
    )
    parser.add_argument("--run_name", default="llama3_1_8b_joint_entity_target_v1_validation_full")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--max_input_tokens", type=int, default=3072)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    add_model_loading_args(parser)
    return parser.parse_args()


def build_messages(article_text: Any) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                article_text=value_to_string(article_text)
            ),
        },
    ]


def parse_joint_output(raw_output: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = parse_json_safely(raw_output)
    if parsed is None or set(parsed) != {"entity_candidates", "final_answer"}:
        return parsed, False
    candidates = parsed.get("entity_candidates")
    final_answer = parsed.get("final_answer")
    if not isinstance(candidates, dict) or not isinstance(final_answer, dict):
        return parsed, False
    if set(candidates) != set(ENTITY_FIELDS) or set(final_answer) != set(FINAL_FIELDS):
        return parsed, False
    if any(
        not isinstance(candidates[field], list)
        or any(not isinstance(value, str) for value in candidates[field])
        for field in ENTITY_FIELDS
    ):
        return parsed, False
    if any(not isinstance(final_answer[field], str) for field in FINAL_FIELDS):
        return parsed, False
    return parsed, True


def build_prediction_record(
    sample_index: int,
    row: pd.Series,
    raw_output: str,
) -> dict[str, Any]:
    parsed, schema_success = parse_joint_output(raw_output)
    final_answer = parsed.get("final_answer", {}) if parsed else {}
    candidates = parsed.get("entity_candidates", {}) if parsed else {}
    if not isinstance(final_answer, dict):
        final_answer = {}
    if not isinstance(candidates, dict):
        candidates = {}
    record: dict[str, Any] = {
        "sample_index": sample_index,
        "docid": value_to_string(row.get("docid", sample_index)),
        "raw_model_output": raw_output,
        "parse_success": parsed is not None,
        "schema_success": schema_success,
    }
    for article_column in ["title", "text"]:
        if article_column in row.index:
            record[article_column] = row[article_column]
    for field in FINAL_FIELDS:
        record[field] = value_to_string(final_answer.get(field, ""))
        record[f"gold_{field}"] = row[field]
    for field in ENTITY_FIELDS:
        values = candidates.get(field, [])
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            values = []
        record[f"predicted_{field}_candidates"] = json.dumps(
            values, ensure_ascii=False, separators=(",", ":")
        )
        record[f"predicted_{field}_candidate_count"] = len(values)
    return record


def main() -> None:
    args = parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive")
    if args.max_new_tokens != 1024 or args.max_input_tokens != 3072:
        raise ValueError(
            "Joint-v1 schema completeness requires max_new_tokens=1024; "
            "the matched input limit remains max_input_tokens=3072"
        )

    adapter_path = Path(args.adapter_path)
    output_dir = Path(args.output_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

    data = baseline.load_split("validation", None)
    if len(data) != 357:
        raise ValueError(f"Official validation rows={len(data)}; expected 357")
    if args.max_samples is not None:
        data = data.head(args.max_samples).copy()

    prediction_path = output_dir / f"{args.run_name}_predictions.csv"
    evaluation_path = output_dir / f"{args.run_name}_evaluation.csv"
    per_sample_path = output_dir / f"{args.run_name}_per_sample_evaluation.csv"
    summary_path = output_dir / f"{args.run_name}_evaluation_summary.csv"
    run_summary_path = output_dir / "run_summary.json"
    experiment_log_path = output_dir / "experiment_log.csv"

    existing = pd.DataFrame()
    if args.resume:
        existing = baseline.load_existing_predictions(
            prediction_path,
            required_fields=[*FINAL_FIELDS, "parse_success", "schema_success"],
            selected_docids=data["docid"],
        )
    completed = set(existing["docid"].astype(str)) if "docid" in existing.columns else set()
    records = existing.to_dict("records") if not existing.empty else []

    tokenizer = baseline.load_tokenizer(args.base_model, adapter_path, args.trust_remote_code, args.model_revision)
    model = baseline.load_model(args.base_model, adapter_path, args.trust_remote_code, args.model_revision)
    baseline.print_model_device_report(model)

    for sample_index, row in data.reset_index(drop=True).iterrows():
        docid = value_to_string(row.get("docid", sample_index))
        if docid in completed:
            continue
        raw_output = baseline.generate_response(
            model=model,
            tokenizer=tokenizer,
            messages=build_messages(row["text"]),
            max_new_tokens=args.max_new_tokens,
            max_input_tokens=args.max_input_tokens,
            sample_index=sample_index,
            total_samples=len(data),
            docid=docid,
            debug=args.debug,
        )
        records.append(build_prediction_record(sample_index, row, raw_output))
        completed.add(docid)
        baseline.save_predictions(records, prediction_path)

    predictions = pd.DataFrame(records)
    selected_docids = data["docid"].astype(str).tolist()
    predictions = predictions.set_index("docid").reindex(selected_docids).reset_index()
    if predictions[FINAL_FIELDS].isna().any().any():
        missing = predictions[predictions[FINAL_FIELDS].isna().any(axis=1)]["docid"].tolist()
        raise RuntimeError(f"Missing predictions for selected docids: {missing[:10]}")
    baseline.save_predictions(predictions.to_dict("records"), prediction_path)

    result = evaluate_predictions(
        predictions=predictions,
        gold=data,
        fields=FINAL_FIELDS,
        id_col="docid",
        require_all_gold=True,
    )
    per_field = result["per_field"]
    overall = result["overall"]
    per_sample = baseline.build_per_sample_evaluation(predictions, data)
    output_dir.mkdir(parents=True, exist_ok=True)
    per_field.to_csv(evaluation_path, index=False, encoding="utf-8")
    per_sample.to_csv(per_sample_path, index=False, encoding="utf-8")
    pd.DataFrame([overall]).to_csv(summary_path, index=False, encoding="utf-8")

    run_summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": args.run_name,
        "base_model": args.base_model,
        "adapter_path": str(adapter_path),
        "output_dir": str(output_dir),
        "split": "validation",
        "max_samples": args.max_samples,
        "n_selected_rows": len(data),
        "prediction_file": prediction_path.name,
        "evaluation_file": evaluation_path.name,
        "per_sample_evaluation_file": per_sample_path.name,
        "evaluation_summary_file": summary_path.name,
        "primary_evaluation_object": "final_answer",
        "entity_candidates_ignored_for_primary_force_score": True,
        "do_sample": False,
        "torch_dtype": "float16",
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
        "parse_success_count": int(predictions["parse_success"].astype(str).str.lower().eq("true").sum()),
        "schema_success_count": int(predictions["schema_success"].astype(str).str.lower().eq("true").sum()),
        **overall,
    }
    baseline.save_json(run_summary_path, run_summary)
    baseline.append_experiment_log(
        experiment_log_path,
        {
            "timestamp": run_summary["timestamp"],
            "run_name": args.run_name,
            "model": args.base_model,
            "method": "joint_entity_target_lora_sft",
            "adapter_path": str(adapter_path),
            "dataset_split": "validation",
            "run_mode": "sample" if args.max_samples is not None else "full",
            "run_size_label": f"sample_{args.max_samples}" if args.max_samples is not None else "full",
            "n_selected_rows": len(data),
            "prediction_file": prediction_path.name,
            "evaluation_file": evaluation_path.name,
            "per_sample_evaluation_file": per_sample_path.name,
            "evaluation_summary_file": summary_path.name,
            "max_new_tokens": args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
            "do_sample": False,
            "torch_dtype": "float16",
        },
        overall,
        per_field,
    )
    print(f"Saved primary final_answer evaluation to: {summary_path}")
    print(f"average_exact_f1: {overall['average_exact_f1']}")


if __name__ == "__main__":
    main()
