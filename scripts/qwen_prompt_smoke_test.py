"""
Run prompt-only Ollama extraction on the FORCE validation split.

This script follows the earlier Ollama prompt-baseline flow from
notebooks/02_baseline_prompting.ipynb:
- load a prompt template from prompts/force_2025/
- replace [ARTICLE_TEXT_PLACEHOLDER] with validation article text
- call local Ollama
- parse seven-field JSON predictions
- evaluate with src/evaluate.py when gold labels are available

Default Qwen smoke run:
    python scripts/qwen_prompt_smoke_test.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_ids import completed_rows, order_by_docid, read_checkpoint, read_prediction_split
from src.evaluate import (
    EVAL_FIELDS,
    evaluate_predictions,
    exact_match,
    jaccard_similarity,
    json_to_prediction_row,
    parse_json_safely,
    token_f1,
    value_to_string,
)


DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "force_2025" / "prompt_v5.txt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "qwen2_5_7b_prompt_baseline" / "smoke5"
DEFAULT_RUN_NAME = "qwen2_5_7b_instruct_prompt_v5_validation_smoke5"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prompt-only Ollama extraction and evaluation for food safety IE."
    )
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--ollama_url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--prompt_path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--processed_dir", default=None)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--max_samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--timeout_seconds", type=int, default=300)
    parser.add_argument("--missing_value", default="N/A")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_prompt_template(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def build_prompt(prompt_template: str, article_text: Any) -> str:
    placeholder = "[ARTICLE_TEXT_PLACEHOLDER]"
    if placeholder not in prompt_template:
        raise ValueError(
            f"Prompt template must contain {placeholder!r} so article text can be inserted."
        )
    return prompt_template.replace(placeholder, value_to_string(article_text))


def load_validation_data(processed_dir: str | None, max_samples: int) -> pd.DataFrame:
    validation_df = read_prediction_split("validation", processed_dir)
    return validation_df.head(max_samples).copy()


def call_ollama(
    prompt: str,
    model: str,
    ollama_url: str,
    temperature: float,
    max_new_tokens: int,
    timeout_seconds: int,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": temperature,
            "num_predict": max_new_tokens,
        },
    }
    import requests

    response = requests.post(ollama_url, json=payload, timeout=timeout_seconds)
    if response.status_code != 200:
        raise RuntimeError(
            f"Ollama request failed with status {response.status_code}:\n"
            f"{response.text}\n"
            "Check that Ollama is running and that the model name is correct."
        )
    data = response.json()
    return value_to_string(data.get("response", "")).strip()


def schema_success(parsed: dict[str, Any] | None) -> bool:
    if parsed is None:
        return False
    if set(parsed.keys()) != set(EVAL_FIELDS):
        return False
    return all(isinstance(parsed.get(field), str) for field in EVAL_FIELDS)


def prediction_row_with_missing_value(
    docid: str,
    raw_output: str,
    missing_value: str,
) -> dict[str, str]:
    row = json_to_prediction_row(docid, raw_output)
    for field in EVAL_FIELDS:
        if value_to_string(row[field]).strip() == "":
            row[field] = missing_value
    return row


def build_per_sample_evaluation(predictions: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    rows = []
    merged = gold[["docid"] + EVAL_FIELDS].merge(
        predictions[["docid"] + EVAL_FIELDS],
        on="docid",
        how="inner",
        suffixes=("_gold", "_pred"),
    )

    for _, row in merged.iterrows():
        sample_row = {"docid": row["docid"]}
        exact_scores = []
        token_scores = []
        jaccard_scores = []

        for field in EVAL_FIELDS:
            pred_value = row[f"{field}_pred"]
            gold_value = row[f"{field}_gold"]
            field_exact = exact_match(pred_value, gold_value)
            field_token_f1 = token_f1(pred_value, gold_value)
            field_jaccard = jaccard_similarity(pred_value, gold_value)

            sample_row[f"{field}_exact_match"] = field_exact
            sample_row[f"{field}_token_f1"] = field_token_f1
            sample_row[f"{field}_jaccard_similarity"] = field_jaccard
            exact_scores.append(field_exact)
            token_scores.append(field_token_f1)
            jaccard_scores.append(field_jaccard)

        sample_row["sample_average_exact_match"] = sum(exact_scores) / len(exact_scores)
        sample_row["sample_average_token_f1"] = sum(token_scores) / len(token_scores)
        sample_row["sample_average_jaccard_similarity"] = sum(jaccard_scores) / len(jaccard_scores)
        rows.append(sample_row)

    return pd.DataFrame(rows)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def check_output_paths(paths: list[Path], overwrite: bool, resume: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and resume and not overwrite:
        print(f"Resume enabled: found {len(existing)} existing output files for this run.")


def completed_docids_from_checkpoints(
    raw_outputs: pd.DataFrame,
    predictions: pd.DataFrame,
    selected_docids: list[str],
) -> set[str]:
    if raw_outputs.empty or predictions.empty:
        return set()
    if "docid" not in raw_outputs.columns or "docid" not in predictions.columns:
        return set()
    if "raw_response" not in raw_outputs.columns:
        return set()
    missing_prediction_columns = [field for field in EVAL_FIELDS if field not in predictions.columns]
    if missing_prediction_columns:
        return set()

    selected = set(selected_docids)
    raw_completed = set(
        raw_outputs[
            raw_outputs["docid"].astype(str).isin(selected)
            & raw_outputs["raw_response"].astype(str).str.strip().ne("")
        ]["docid"].astype(str)
    )
    prediction_completed = set(
        predictions[
            predictions["docid"].astype(str).isin(selected)
            & predictions[EVAL_FIELDS].notna().all(axis=1)
        ]["docid"].astype(str)
    )
    return raw_completed.intersection(prediction_completed)


def order_and_validate_outputs(
    raw_outputs: pd.DataFrame,
    predictions: pd.DataFrame,
    selected_docids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_outputs = order_by_docid(raw_outputs, selected_docids, ["raw_response"])
    predictions = order_by_docid(predictions, selected_docids, EVAL_FIELDS)

    if raw_outputs["raw_response"].isna().any():
        missing = raw_outputs[raw_outputs["raw_response"].isna()]["docid"].tolist()
        raise RuntimeError(f"Some selected docids are missing raw outputs. Examples: {missing[:10]}")
    if predictions[EVAL_FIELDS].isna().any().any():
        missing = predictions[predictions[EVAL_FIELDS].isna().any(axis=1)]["docid"].tolist()
        raise RuntimeError(f"Some selected docids are missing parsed prediction fields. Examples: {missing[:10]}")

    return raw_outputs, predictions


def main() -> None:
    args = parse_args()

    if args.max_samples <= 0:
        raise ValueError("--max_samples must be positive.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout_seconds must be positive.")

    prompt_path = Path(args.prompt_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_output_path = output_dir / f"{args.run_name}_raw_outputs.csv"
    prediction_path = output_dir / f"{args.run_name}_predictions.csv"
    evaluation_path = output_dir / f"{args.run_name}_evaluation.csv"
    per_sample_evaluation_path = output_dir / f"{args.run_name}_per_sample_evaluation.csv"
    evaluation_summary_path = output_dir / f"{args.run_name}_evaluation_summary.csv"
    run_summary_path = output_dir / "run_summary.json"
    experiment_log_path = output_dir / "experiment_log.csv"

    check_output_paths(
        [
            raw_output_path,
            prediction_path,
            evaluation_path,
            per_sample_evaluation_path,
            evaluation_summary_path,
            run_summary_path,
        ],
        overwrite=args.overwrite,
        resume=args.resume,
    )

    prompt_template = load_prompt_template(prompt_path)
    validation_df = load_validation_data(args.processed_dir, args.max_samples)
    selected_docids = validation_df["docid"].astype(str).tolist()

    print(f"Model: {args.model}")
    print(f"Backend: Ollama generate API at {args.ollama_url}")
    print(f"Prompt template: {prompt_path}")
    print(f"Validation rows selected: {len(validation_df)}")
    print(f"Output directory: {output_dir}")
    print(f"Resume: {args.resume}")

    if args.overwrite or not args.resume:
        raw_outputs_df = pd.DataFrame()
        predictions_df = pd.DataFrame()
        completed_docids = set()
    else:
        raw_outputs_df = read_checkpoint(
            raw_output_path, ["raw_response", "parse_success", "schema_success"], selected_docids
        )
        predictions_df = read_checkpoint(prediction_path, EVAL_FIELDS, selected_docids)
        completed_docids = completed_docids_from_checkpoints(
            raw_outputs=raw_outputs_df,
            predictions=predictions_df,
            selected_docids=selected_docids,
        )

    if completed_docids:
        print(f"Loaded {len(completed_docids)} completed docids from existing checkpoints.")

    raw_rows = completed_rows(raw_outputs_df, completed_docids)
    prediction_rows = completed_rows(predictions_df, completed_docids)

    for sample_index, row in validation_df.reset_index(drop=True).iterrows():
        docid = value_to_string(row["docid"])
        if docid in completed_docids:
            print(f"[{sample_index + 1}/{len(validation_df)}] Skipping completed docid={docid}")
            continue

        prompt = build_prompt(prompt_template, row["text"])

        print(f"[{sample_index + 1}/{len(validation_df)}] Calling Ollama model for docid={docid}")
        started_at = time.perf_counter()
        raw_response = call_ollama(
            prompt=prompt,
            model=args.model,
            ollama_url=args.ollama_url,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            timeout_seconds=args.timeout_seconds,
        )
        elapsed_seconds = time.perf_counter() - started_at

        parsed = parse_json_safely(raw_response)
        parse_ok = parsed is not None
        schema_ok = schema_success(parsed)
        prediction_row = prediction_row_with_missing_value(
            docid=docid,
            raw_output=raw_response,
            missing_value=args.missing_value,
        )

        raw_rows.append(
            {
                "sample_index": sample_index,
                "docid": docid,
                "model": args.model,
                "prompt_path": str(prompt_path),
                "raw_response": raw_response,
                "parse_success": parse_ok,
                "schema_success": schema_ok,
                "elapsed_seconds": round(elapsed_seconds, 3),
            }
        )
        prediction_rows.append(prediction_row)
        completed_docids.add(docid)

        pd.DataFrame(raw_rows).to_csv(raw_output_path, index=False, encoding="utf-8")
        pd.DataFrame(prediction_rows).to_csv(prediction_path, index=False, encoding="utf-8")
        print(
            f"[{sample_index + 1}/{len(validation_df)}] docid={docid} "
            f"parse_success={parse_ok} schema_success={schema_ok} "
            f"elapsed_seconds={elapsed_seconds:.2f}"
        )

    raw_outputs_df = pd.DataFrame(raw_rows)
    predictions_df = pd.DataFrame(prediction_rows)

    raw_outputs_df, predictions_df = order_and_validate_outputs(
        raw_outputs=raw_outputs_df,
        predictions=predictions_df,
        selected_docids=selected_docids,
    )

    raw_outputs_df.to_csv(raw_output_path, index=False, encoding="utf-8")
    predictions_df.to_csv(prediction_path, index=False, encoding="utf-8")

    result = evaluate_predictions(
        predictions=predictions_df,
        gold=validation_df,
        fields=EVAL_FIELDS,
        id_col="docid",
        require_all_gold=True,
    )
    per_field = result["per_field"]
    overall = result["overall"]
    per_sample = build_per_sample_evaluation(predictions_df, validation_df)
    summary_df = pd.DataFrame([overall])

    per_field.to_csv(evaluation_path, index=False, encoding="utf-8")
    per_sample.to_csv(per_sample_evaluation_path, index=False, encoding="utf-8")
    summary_df.to_csv(evaluation_summary_path, index=False, encoding="utf-8")

    parse_success_count = int(raw_outputs_df["parse_success"].astype(str).str.lower().eq("true").sum())
    schema_success_count = int(raw_outputs_df["schema_success"].astype(str).str.lower().eq("true").sum())

    run_summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": args.run_name,
        "model": args.model,
        "backend": "ollama",
        "ollama_url": args.ollama_url,
        "prompt_path": str(prompt_path),
        "processed_dir": args.processed_dir,
        "output_dir": str(output_dir),
        "dataset_split": "validation",
        "max_samples": args.max_samples,
        "n_selected_rows": len(validation_df),
        "missing_value": args.missing_value,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "resume": args.resume,
        "overwrite": args.overwrite,
        "parse_success_count": parse_success_count,
        "schema_success_count": schema_success_count,
        "raw_output_file": raw_output_path.name,
        "prediction_file": prediction_path.name,
        "evaluation_file": evaluation_path.name,
        "per_sample_evaluation_file": per_sample_evaluation_path.name,
        "evaluation_summary_file": evaluation_summary_path.name,
        **overall,
    }
    save_json(run_summary_path, run_summary)

    log_row = {
        "timestamp": run_summary["timestamp"],
        "run_name": args.run_name,
        "model": args.model,
        "method": "prompt_only",
        "backend": "ollama",
        "prompt_path": str(prompt_path),
        "dataset_split": "validation",
        "run_mode": "sample",
        "run_size_label": f"sample_{args.max_samples}",
        "n_selected_rows": len(validation_df),
        "parse_success_count": parse_success_count,
        "schema_success_count": schema_success_count,
        "raw_output_file": raw_output_path.name,
        "prediction_file": prediction_path.name,
        "evaluation_file": evaluation_path.name,
        "evaluation_summary_file": evaluation_summary_path.name,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "resume": args.resume,
        "overwrite": args.overwrite,
        **overall,
    }
    log_df = pd.DataFrame([log_row])
    if experiment_log_path.exists():
        old_log = pd.read_csv(experiment_log_path, dtype=str, keep_default_na=False)
        if "run_name" in old_log.columns:
            old_log = old_log[old_log["run_name"] != args.run_name]
        log_df = pd.concat([old_log, log_df], ignore_index=True, sort=False)
    log_df.to_csv(experiment_log_path, index=False, encoding="utf-8")

    print(f"Saved raw outputs to: {raw_output_path}")
    print(f"Saved predictions to: {prediction_path}")
    print(f"Saved per-field evaluation to: {evaluation_path}")
    print(f"Saved per-sample evaluation to: {per_sample_evaluation_path}")
    print(f"Saved evaluation summary to: {evaluation_summary_path}")
    print(f"Saved run summary to: {run_summary_path}")
    print(f"Updated experiment log: {experiment_log_path}")
    print(f"parse_success_count: {parse_success_count}")
    print(f"schema_success_count: {schema_success_count}")
    print(f"n_evaluated_examples: {overall['n_evaluated_examples']}")
    print(f"average_exact_f1: {overall['average_exact_f1']}")


if __name__ == "__main__":
    main()
