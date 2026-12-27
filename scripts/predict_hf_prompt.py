"""
Run Hugging Face prompt-only extraction and evaluate on FORCE validation data.

This is the official TC1 prompt-only path for Qwen/Qwen2.5-7B-Instruct.
It does not use Ollama and does not load any LoRA adapter.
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

from scripts.model_loading import add_model_loading_args, pretrained_options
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


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "force_2025" / "prompt_v5.txt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "qwen2_5_7b_prompt_baseline" / "smoke5_hf"
DEFAULT_RUN_NAME = "qwen2_5_7b_instruct_hf_prompt_v5_validation_smoke5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HF prompt-only inference and evaluation.")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--prompt_path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--processed_dir", default=None)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--max_samples", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_input_tokens", type=int, default=3072)
    parser.add_argument("--missing_value", default="N/A")
    parser.add_argument("--torch_dtype", choices=["auto", "float16", "bfloat16"], default="float16")
    add_model_loading_args(parser)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def load_prompt_template(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def build_prompt(prompt_template: str, article_text: Any) -> str:
    placeholder = "[ARTICLE_TEXT_PLACEHOLDER]"
    if placeholder not in prompt_template:
        raise ValueError(f"Prompt template must contain {placeholder!r}.")
    return prompt_template.replace(placeholder, value_to_string(article_text))


def load_validation_data(processed_dir: str | None, max_samples: int) -> pd.DataFrame:
    validation_df = read_prediction_split("validation", processed_dir)
    return validation_df.head(max_samples).copy()


def load_tokenizer(
    model_name: str,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, **pretrained_options(trust_remote_code, model_revision))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def dtype_from_name(dtype_name: str) -> Any:
    import torch

    if dtype_name == "auto":
        return "auto"
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float16


def load_model(
    model_name: str, torch_dtype: str,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype_from_name(torch_dtype),
        device_map="auto",
        **pretrained_options(trust_remote_code, model_revision),
    )
    model.eval()
    return model


def get_input_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise RuntimeError("Model has no parameters; cannot choose input device.") from exc


def print_model_device_report(model: Any) -> None:
    input_device = get_input_device(model)
    device_map = getattr(model, "hf_device_map", None)
    print(f"Model input device: {input_device}")
    if device_map is None:
        print("model.hf_device_map: not available")
        return
    print(f"model.hf_device_map: {device_map}")
    mapped_devices = {str(device).lower() for device in device_map.values()}
    if any("cpu" in device or "disk" in device for device in mapped_devices):
        print("WARNING: Some model modules are mapped to CPU or disk; generation may be slow.")


def get_eos_token_ids(tokenizer: Any) -> int | list[int] | None:
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_ids.extend(tokenizer.eos_token_id)
        else:
            eos_ids.append(tokenizer.eos_token_id)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    unk_id = tokenizer.unk_token_id
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
        eos_ids.append(im_end_id)

    unique_ids = []
    for token_id in eos_ids:
        if token_id not in unique_ids:
            unique_ids.append(token_id)

    if not unique_ids:
        return None
    if len(unique_ids) == 1:
        return unique_ids[0]
    return unique_ids


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    max_input_tokens: int,
    sample_index: int,
    total_samples: int,
    docid: str,
    debug: bool,
) -> tuple[str, float, int, int]:
    import torch
    from transformers import GenerationConfig

    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    original_input_length = int(input_ids.shape[-1])
    if original_input_length > max_input_tokens:
        print(
            f"WARNING: sample {sample_index + 1}/{total_samples} docid={docid} "
            f"input length {original_input_length} exceeds max_input_tokens={max_input_tokens}. "
            "Keeping the most recent tokens."
        )
        input_ids = input_ids[:, -max_input_tokens:]

    input_length = int(input_ids.shape[-1])
    input_ids = input_ids.to(get_input_device(model))
    attention_mask = torch.ones_like(input_ids)
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=get_eos_token_ids(tokenizer),
    )

    print(
        f"Before generation [{sample_index + 1}/{total_samples}] docid={docid} "
        f"input_tokens={input_length} original_input_tokens={original_input_length} "
        f"max_new_tokens={max_new_tokens}"
    )
    if debug:
        print(f"Debug prompt preview [{sample_index + 1}/{total_samples}]: {prompt[:500]}")

    started_at = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )
    elapsed_seconds = time.perf_counter() - started_at

    generated_ids = output_ids[0, input_ids.shape[-1] :]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    generated_tokens = int(output_ids.shape[-1] - input_length)
    print(
        f"After generation [{sample_index + 1}/{total_samples}] docid={docid} "
        f"elapsed_seconds={elapsed_seconds:.2f} generated_tokens={generated_tokens}"
    )
    print(f"Raw output preview [{sample_index + 1}/{total_samples}] docid={docid}: {raw_output[:300]}")
    return raw_output, elapsed_seconds, input_length, generated_tokens


def schema_success(parsed: dict[str, Any] | None) -> bool:
    if parsed is None:
        return False
    if set(parsed.keys()) != set(EVAL_FIELDS):
        return False
    return all(isinstance(parsed.get(field), str) for field in EVAL_FIELDS)


def prediction_row_with_missing_value(docid: str, raw_output: str, missing_value: str) -> dict[str, str]:
    row = json_to_prediction_row(docid, raw_output)
    for field in EVAL_FIELDS:
        if value_to_string(row[field]).strip() == "":
            row[field] = missing_value
    return row


def completed_docids_from_checkpoints(
    raw_outputs: pd.DataFrame,
    predictions: pd.DataFrame,
    selected_docids: list[str],
) -> set[str]:
    if raw_outputs.empty or predictions.empty:
        return set()
    if "docid" not in raw_outputs.columns or "docid" not in predictions.columns:
        return set()
    if "raw_model_output" not in raw_outputs.columns:
        return set()
    missing_prediction_columns = [field for field in EVAL_FIELDS if field not in predictions.columns]
    if missing_prediction_columns:
        return set()

    selected = set(selected_docids)
    raw_completed = set(
        raw_outputs[
            raw_outputs["docid"].astype(str).isin(selected)
            & raw_outputs["raw_model_output"].astype(str).str.strip().ne("")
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
    raw_outputs = order_by_docid(raw_outputs, selected_docids, ["raw_model_output"])
    predictions = order_by_docid(predictions, selected_docids, EVAL_FIELDS)

    if raw_outputs["raw_model_output"].isna().any():
        missing = raw_outputs[raw_outputs["raw_model_output"].isna()]["docid"].tolist()
        raise RuntimeError(f"Some selected docids are missing raw outputs. Examples: {missing[:10]}")
    if predictions[EVAL_FIELDS].isna().any().any():
        missing = predictions[predictions[EVAL_FIELDS].isna().any(axis=1)]["docid"].tolist()
        raise RuntimeError(f"Some selected docids are missing parsed prediction fields. Examples: {missing[:10]}")

    return raw_outputs, predictions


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


def append_experiment_log(log_path: Path, log_row: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_log = pd.DataFrame([log_row])
    if log_path.exists():
        old_log = pd.read_csv(log_path, dtype=str, keep_default_na=False)
        if "run_name" in old_log.columns:
            old_log = old_log[old_log["run_name"] != value_to_string(log_row["run_name"])]
        new_log = pd.concat([old_log, new_log], ignore_index=True, sort=False)
    new_log.to_csv(log_path, index=False, encoding="utf-8")


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()

    if args.max_samples <= 0:
        raise ValueError("--max_samples must be positive.")
    if args.max_input_tokens <= 0:
        raise ValueError("--max_input_tokens must be positive.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")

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

    prompt_template = load_prompt_template(prompt_path)
    validation_df = load_validation_data(args.processed_dir, args.max_samples)
    selected_docids = validation_df["docid"].astype(str).tolist()

    if args.overwrite or not args.resume:
        raw_outputs_df = pd.DataFrame()
        predictions_df = pd.DataFrame()
        completed_docids = set()
    else:
        raw_outputs_df = read_checkpoint(
            raw_output_path, ["raw_model_output", "parse_success", "schema_success"], selected_docids
        )
        predictions_df = read_checkpoint(prediction_path, EVAL_FIELDS, selected_docids)
        completed_docids = completed_docids_from_checkpoints(raw_outputs_df, predictions_df, selected_docids)

    print(f"Run name: {args.run_name}")
    print(f"Model: {args.model_name}")
    print("Backend: Hugging Face Transformers")
    print(f"Prompt template: {prompt_path}")
    print(f"Rows selected: {len(validation_df)}")
    print(f"Output directory: {output_dir}")
    print(f"Resume: {args.resume}")
    if completed_docids:
        print(f"Loaded {len(completed_docids)} completed docids from existing checkpoints.")

    raw_rows = completed_rows(raw_outputs_df, completed_docids)
    prediction_rows = completed_rows(predictions_df, completed_docids)

    if len(completed_docids) == len(selected_docids):
        print("All selected docids are already complete. Rebuilding final evaluation files only.")
    else:
        tokenizer = load_tokenizer(args.model_name, args.trust_remote_code, args.model_revision)
        model = load_model(args.model_name, args.torch_dtype, args.trust_remote_code, args.model_revision)
        print_model_device_report(model)

        for sample_index, row in validation_df.reset_index(drop=True).iterrows():
            docid = value_to_string(row["docid"])
            if docid in completed_docids:
                print(f"[{sample_index + 1}/{len(validation_df)}] Skipping completed docid={docid}")
                continue

            prompt = build_prompt(prompt_template, row["text"])
            raw_output, elapsed_seconds, input_tokens, generated_tokens = generate_response(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                max_input_tokens=args.max_input_tokens,
                sample_index=sample_index,
                total_samples=len(validation_df),
                docid=docid,
                debug=args.debug,
            )

            parsed = parse_json_safely(raw_output)
            parse_ok = parsed is not None
            schema_ok = schema_success(parsed)
            prediction_row = prediction_row_with_missing_value(docid, raw_output, args.missing_value)

            raw_rows.append(
                {
                    "sample_index": sample_index,
                    "docid": docid,
                    "model": args.model_name,
                    "prompt_path": str(prompt_path),
                    "raw_model_output": raw_output,
                    "parse_success": parse_ok,
                    "schema_success": schema_ok,
                    "elapsed_seconds": round(elapsed_seconds, 3),
                    "input_tokens": input_tokens,
                    "generated_tokens": generated_tokens,
                }
            )
            prediction_rows.append(prediction_row)
            completed_docids.add(docid)

            pd.DataFrame(raw_rows).to_csv(raw_output_path, index=False, encoding="utf-8")
            pd.DataFrame(prediction_rows).to_csv(prediction_path, index=False, encoding="utf-8")
            print(
                f"[{sample_index + 1}/{len(validation_df)}] docid={docid} "
                f"parse_success={parse_ok} schema_success={schema_ok}"
            )

    raw_outputs_df = pd.DataFrame(raw_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    raw_outputs_df, predictions_df = order_and_validate_outputs(raw_outputs_df, predictions_df, selected_docids)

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
    summary = pd.DataFrame([overall])

    per_field.to_csv(evaluation_path, index=False, encoding="utf-8")
    per_sample.to_csv(per_sample_evaluation_path, index=False, encoding="utf-8")
    summary.to_csv(evaluation_summary_path, index=False, encoding="utf-8")

    parse_success_count = int(raw_outputs_df["parse_success"].astype(str).str.lower().eq("true").sum())
    schema_success_count = int(raw_outputs_df["schema_success"].astype(str).str.lower().eq("true").sum())

    run_summary = {
        "model_revision": args.model_revision,
        "trust_remote_code": args.trust_remote_code,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": args.run_name,
        "model": args.model_name,
        "backend": "huggingface_transformers",
        "prompt_path": str(prompt_path),
        "processed_dir": args.processed_dir,
        "output_dir": str(output_dir),
        "dataset_split": "validation",
        "max_samples": args.max_samples,
        "n_selected_rows": len(validation_df),
        "missing_value": args.missing_value,
        "do_sample": False,
        "torch_dtype": args.torch_dtype,
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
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
        "model": args.model_name,
        "method": "prompt_only",
        "backend": "huggingface_transformers",
        "prompt_path": str(prompt_path),
        "dataset_split": "validation",
        "run_mode": "sample" if args.max_samples is not None else "full",
        "run_size_label": f"sample_{args.max_samples}",
        "n_selected_rows": len(validation_df),
        "parse_success_count": parse_success_count,
        "schema_success_count": schema_success_count,
        "raw_output_file": raw_output_path.name,
        "prediction_file": prediction_path.name,
        "evaluation_file": evaluation_path.name,
        "per_sample_evaluation_file": per_sample_evaluation_path.name,
        "evaluation_summary_file": evaluation_summary_path.name,
        "do_sample": False,
        "torch_dtype": args.torch_dtype,
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
        "resume": args.resume,
        "overwrite": args.overwrite,
        **overall,
    }
    append_experiment_log(experiment_log_path, log_row)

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
