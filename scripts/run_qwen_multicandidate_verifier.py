"""
Run Qwen2.5-7B-Instruct as a neutral verifier for LLaMA, Qwen, and Mistral candidates.

Model identities are never exposed in the verifier prompt. Candidate values are
deduplicated by normalized text and presented as Candidate A/B/C in a
deterministically shuffled order. Gold labels are used only after scoring for
offline evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options
from src.data_loader import load_processed_data  # noqa: E402
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text, value_to_string  # noqa: E402


ID_COL = "docid"
EXPECTED_VALIDATION_DOCIDS = 357
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "qwen_multicandidate_verifier_v1.txt"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama_qwen_mistral_full_validation/qwen_multicandidate_verifier_v1"
)

MODEL_PREDICTION_PATHS = {
    "llama": (
        "outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
        "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
    ),
    "qwen": (
        "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
        "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
    ),
    "mistral": (
        "outputs/mistral_7b_instruct_v0_3_lora_sft_eval/"
        "direct_json_v2_response_only_truncation_fixed_full_1epoch/"
        "mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch_"
        "validation_full_predictions.csv"
    ),
}

LABELS = ["A", "B", "C"]
DECISION_COLUMNS = [
    "docid",
    "field",
    "candidate_count",
    "candidate_A_value",
    "candidate_B_value",
    "candidate_C_value",
    "candidate_A_source_models",
    "candidate_B_source_models",
    "candidate_C_source_models",
    "A_label_logprob",
    "B_label_logprob",
    "C_label_logprob",
    "selected_label",
    "selected_value",
    "verifier_was_needed",
    "elapsed_seconds",
    "gold_value",
    "llama_value",
    "qwen_value",
    "mistral_value",
    "llama_correct",
    "qwen_correct",
    "mistral_correct",
    "selected_correct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run neutral Qwen multi-candidate verifier.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--prompt-path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max_input_tokens", type=int, default=4096)
    parser.add_argument("--max_article_tokens", type=int, default=2500)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    add_model_loading_args(parser)
    return parser.parse_args()


def resolve_existing_path(relative_path: str) -> Path:
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing expected prediction file: {path}")
    return path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}. Actual columns: {list(df.columns)}")


def require_no_duplicate_docids(df: pd.DataFrame, name: str) -> None:
    duplicated = df[df[ID_COL].duplicated()][ID_COL].tolist()
    if duplicated:
        raise ValueError(f"{name} has duplicate {ID_COL} values. Examples: {duplicated[:10]}")


def prepare_prediction_df(df: pd.DataFrame, name: str) -> pd.DataFrame:
    require_columns(df, [ID_COL] + EVAL_FIELDS, name)
    prepared = df[[ID_COL] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    require_no_duplicate_docids(prepared, name)
    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(f"{name} has {unique_docids} unique docids, expected {EXPECTED_VALIDATION_DOCIDS}.")
    return prepared


def prepare_gold_df(validation_df: pd.DataFrame) -> pd.DataFrame:
    require_columns(validation_df, [ID_COL, "text"] + EVAL_FIELDS, "validation gold")
    prepared = validation_df[[ID_COL, "text"] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    require_no_duplicate_docids(prepared, "validation gold")
    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(f"validation gold has {unique_docids} unique docids, expected {EXPECTED_VALIDATION_DOCIDS}.")
    return prepared


def check_docid_coverage(gold_df: pd.DataFrame, predictions_by_model: dict[str, pd.DataFrame]) -> None:
    gold_docids = set(gold_df[ID_COL])
    messages = []
    for model_name, df in predictions_by_model.items():
        model_docids = set(df[ID_COL])
        missing = sorted(gold_docids - model_docids)
        extra = sorted(model_docids - gold_docids)
        if missing:
            messages.append(f"{model_name} predictions missing validation docids: {missing[:10]} count={len(missing)}")
        if extra:
            messages.append(f"{model_name} predictions contain extra docids: {extra[:10]} count={len(extra)}")
    if messages:
        raise ValueError("\n".join(messages))


def load_inputs() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    paths = {
        model_name: resolve_existing_path(relative_path)
        for model_name, relative_path in MODEL_PREDICTION_PATHS.items()
    }
    for model_name, path in paths.items():
        print(f"Using {model_name} predictions: {path}")
    predictions_by_model = {
        model_name: prepare_prediction_df(read_csv(path), f"{model_name} predictions")
        for model_name, path in paths.items()
    }
    _, validation_df, _ = load_processed_data()
    gold_df = prepare_gold_df(validation_df)
    check_docid_coverage(gold_df, predictions_by_model)
    return gold_df, predictions_by_model


def load_prompt_template(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def load_tokenizer(
    model_name_or_path: str,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **pretrained_options(trust_remote_code, model_revision))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(
    model_name_or_path: str,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.float16,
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


def truncate_text_by_tokens(tokenizer: Any, text: Any, max_article_tokens: int) -> str:
    text = value_to_string(text)
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(token_ids) <= max_article_tokens:
        return text
    return tokenizer.decode(token_ids[:max_article_tokens], skip_special_tokens=True).strip()


def render_prompt(
    template: str,
    article: str,
    field: str,
    candidates: list[dict[str, Any]],
) -> str:
    values = {label: "" for label in LABELS}
    for candidate in candidates:
        values[candidate["label"]] = candidate["value"]
    candidate_c_block = ""
    if len(candidates) == 3:
        candidate_c_block = f"\nCandidate C:\n{values['C']}\n"
    valid_labels = " or ".join(candidate["label"] for candidate in candidates)
    return template.format(
        article=article,
        field_name=field,
        candidate_a_value=values["A"],
        candidate_b_value=values["B"],
        candidate_c_block=candidate_c_block,
        valid_labels=valid_labels,
    )


def tokenized_prompt_length(tokenizer: Any, prompt: str) -> int:
    input_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    return int(input_ids.shape[-1])


def build_prompt_input_ids(
    tokenizer: Any,
    template: str,
    full_article: Any,
    field: str,
    candidates: list[dict[str, Any]],
    max_article_tokens: int,
    max_input_tokens: int,
) -> Any:
    if max_article_tokens <= 0 or max_input_tokens <= 0:
        raise ValueError("max_article_tokens and max_input_tokens must be positive.")

    token_ids = tokenizer(value_to_string(full_article), add_special_tokens=False)["input_ids"]
    high = min(max_article_tokens, len(token_ids))
    low = 0
    best_prompt = None

    while low <= high:
        mid = (low + high) // 2
        article = tokenizer.decode(token_ids[:mid], skip_special_tokens=True).strip()
        prompt = render_prompt(template, article, field, candidates)
        if tokenized_prompt_length(tokenizer, prompt) <= max_input_tokens:
            best_prompt = prompt
            low = mid + 1
        else:
            high = mid - 1

    if best_prompt is None:
        empty_prompt = render_prompt(template, "", field, candidates)
        empty_length = tokenized_prompt_length(tokenizer, empty_prompt)
        raise RuntimeError(
            "Verifier prompt exceeds max_input_tokens even with an empty article. "
            f"length={empty_length}, max_input_tokens={max_input_tokens}. "
            "Refusing to truncate verifier instructions or candidate values."
        )

    return tokenizer.apply_chat_template(
        [{"role": "user", "content": best_prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )


def score_label(model: Any, tokenizer: Any, prompt_input_ids: Any, label: str) -> float:
    import torch

    label_ids = tokenizer(label, add_special_tokens=False, return_tensors="pt")["input_ids"]
    if int(label_ids.shape[-1]) == 0:
        raise RuntimeError(f"Label tokenization produced no tokens for label={label!r}")

    input_device = get_input_device(model)
    prompt_input_ids = prompt_input_ids.to(input_device)
    label_ids = label_ids.to(input_device)
    full_input_ids = torch.cat([prompt_input_ids, label_ids], dim=1)
    attention_mask = torch.ones_like(full_input_ids)

    with torch.no_grad():
        outputs = model(input_ids=full_input_ids, attention_mask=attention_mask)

    logits = outputs.logits
    prompt_length = int(prompt_input_ids.shape[-1])
    logprob = 0.0
    for offset in range(int(label_ids.shape[-1])):
        prediction_position = prompt_length + offset - 1
        target_token_id = int(label_ids[0, offset].item())
        token_logprobs = torch.log_softmax(logits[0, prediction_position, :], dim=-1)
        logprob += float(token_logprobs[target_token_id].item())
    return logprob


def deterministic_shuffle(items: list[dict[str, Any]], docid: str, field: str) -> list[dict[str, Any]]:
    seed_bytes = hashlib.sha256(f"{docid}::{field}".encode("utf-8")).digest()
    seed = int.from_bytes(seed_bytes[:8], byteorder="big", signed=False)
    shuffled = [dict(item) for item in items]
    random.Random(seed).shuffle(shuffled)
    for label, item in zip(LABELS, shuffled):
        item["label"] = label
    return shuffled


def build_candidates(values_by_model: dict[str, str], docid: str, field: str) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for model_name, value in values_by_model.items():
        normalized = normalize_text(value)
        if normalized not in groups:
            groups[normalized] = {
                "normalized_value": normalized,
                "values": [],
                "source_models": [],
            }
        groups[normalized]["values"].append(value)
        groups[normalized]["source_models"].append(model_name)

    candidates = []
    for group in groups.values():
        unique_values = sorted(set(group["values"]))
        candidates.append(
            {
                "value": unique_values[0],
                "source_models": sorted(group["source_models"]),
                "normalized_value": group["normalized_value"],
            }
        )
    return deterministic_shuffle(candidates, docid, field)


def correctness(value: Any, gold_value: Any) -> bool:
    return normalize_text(value) == normalize_text(gold_value)


def record_key(docid: Any, field: Any) -> str:
    return f"{value_to_string(docid)}::{value_to_string(field)}"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_decisions(records: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda row: (value_to_string(row["docid"]), value_to_string(row["field"])))
    pd.DataFrame(ordered, columns=DECISION_COLUMNS).to_csv(
        output_dir / "verifier_decisions.csv",
        index=False,
        encoding="utf-8",
    )
    write_jsonl(output_dir / "verifier_decisions.jsonl", ordered)


def load_existing_records(output_dir: Path) -> list[dict[str, Any]]:
    path = output_dir / "verifier_decisions.csv"
    if not path.exists():
        return []
    return pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")


def build_combined_predictions(gold_df: pd.DataFrame, records: list[dict[str, Any]]) -> pd.DataFrame:
    by_key = {record_key(row["docid"], row["field"]): row for row in records}
    rows = []
    for _, gold_row in gold_df.iterrows():
        output_row = {ID_COL: gold_row[ID_COL]}
        for field in EVAL_FIELDS:
            key = record_key(gold_row[ID_COL], field)
            if key not in by_key:
                raise ValueError(f"Missing verifier decision for docid={gold_row[ID_COL]} field={field}")
            output_row[field] = by_key[key]["selected_value"]
        rows.append(output_row)
    return pd.DataFrame(rows, columns=[ID_COL] + EVAL_FIELDS)


def save_evaluation_outputs(
    gold_df: pd.DataFrame,
    records: list[dict[str, Any]],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    combined_predictions = build_combined_predictions(gold_df, records)
    result = evaluate_predictions(
        predictions=combined_predictions,
        gold=gold_df[[ID_COL] + EVAL_FIELDS],
        fields=EVAL_FIELDS,
        id_col=ID_COL,
        require_all_gold=True,
    )

    combined_predictions.to_csv(output_dir / "combined_predictions.csv", index=False, encoding="utf-8")
    result["per_field"].to_csv(output_dir / "combined_evaluation.csv", index=False, encoding="utf-8")
    pd.DataFrame([result["overall"]]).to_csv(
        output_dir / "combined_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )

    total = len(records)
    verifier_needed = sum(1 for row in records if str(row["verifier_was_needed"]).lower() == "true")
    summary = {
        "model_name_or_path": args.model_name_or_path,
        "prompt_path": args.prompt_path,
        "output_dir": args.output_dir,
        "limit": args.limit,
        "resume": args.resume,
        "n_validation_docids": int(gold_df[ID_COL].nunique()),
        "n_decisions": total,
        "n_verifier_calls_needed": verifier_needed,
        "n_auto_agree_decisions": total - verifier_needed,
        "max_input_tokens": args.max_input_tokens,
        "max_article_tokens": args.max_article_tokens,
        "do_sample": False,
        "torch_dtype": "float16",
        "device_map": "auto",
        "average_exact_f1": float(result["overall"]["average_exact_f1"]),
        "average_exact_match": float(result["overall"]["average_exact_match"]),
        "average_token_f1": float(result["overall"]["average_token_f1"]),
        "average_jaccard_similarity": float(result["overall"]["average_jaccard_similarity"]),
    }
    with (output_dir / "verifier_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def make_decision_record(
    docid: str,
    field: str,
    candidates: list[dict[str, Any]],
    selected_label: str,
    logprobs: dict[str, float | None],
    verifier_was_needed: bool,
    elapsed_seconds: float,
    gold_value: Any,
    values_by_model: dict[str, str],
) -> dict[str, Any]:
    by_label = {candidate["label"]: candidate for candidate in candidates}
    selected_value = by_label[selected_label]["value"]
    row = {
        "docid": docid,
        "field": field,
        "candidate_count": len(candidates),
        "selected_label": selected_label,
        "selected_value": selected_value,
        "verifier_was_needed": verifier_was_needed,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "gold_value": value_to_string(gold_value),
        "llama_value": values_by_model["llama"],
        "qwen_value": values_by_model["qwen"],
        "mistral_value": values_by_model["mistral"],
        "llama_correct": correctness(values_by_model["llama"], gold_value),
        "qwen_correct": correctness(values_by_model["qwen"], gold_value),
        "mistral_correct": correctness(values_by_model["mistral"], gold_value),
        "selected_correct": correctness(selected_value, gold_value),
    }
    for label in LABELS:
        candidate = by_label.get(label)
        row[f"candidate_{label}_value"] = candidate["value"] if candidate else ""
        row[f"candidate_{label}_source_models"] = "|".join(candidate["source_models"]) if candidate else ""
        row[f"{label}_label_logprob"] = logprobs.get(label)
    return row


def score_candidates(
    model: Any,
    tokenizer: Any,
    template: str,
    article: Any,
    field: str,
    candidates: list[dict[str, Any]],
    max_article_tokens: int,
    max_input_tokens: int,
) -> dict[str, float]:
    prompt_input_ids = build_prompt_input_ids(
        tokenizer=tokenizer,
        template=template,
        full_article=article,
        field=field,
        candidates=candidates,
        max_article_tokens=max_article_tokens,
        max_input_tokens=max_input_tokens,
    )
    return {
        candidate["label"]: score_label(model, tokenizer, prompt_input_ids, candidate["label"])
        for candidate in candidates
    }


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided.")

    output_dir = Path(args.output_dir)
    prompt_template = load_prompt_template(Path(args.prompt_path))
    gold_df, predictions_by_model = load_inputs()
    if args.limit is not None:
        gold_df = gold_df.head(args.limit).copy()

    prediction_indexes = {
        model_name: df.set_index(ID_COL, drop=False)
        for model_name, df in predictions_by_model.items()
    }
    records = load_existing_records(output_dir) if args.resume else []
    completed = {record_key(row["docid"], row["field"]) for row in records}
    total_pairs = len(gold_df) * len(EVAL_FIELDS)

    pending_needs_verifier = False
    for _, gold_row in gold_df.iterrows():
        for field in EVAL_FIELDS:
            key = record_key(gold_row[ID_COL], field)
            if key in completed:
                continue
            values_by_model = {
                model_name: value_to_string(prediction_indexes[model_name].loc[gold_row[ID_COL], field])
                for model_name in ["llama", "qwen", "mistral"]
            }
            if len(build_candidates(values_by_model, gold_row[ID_COL], field)) > 1:
                pending_needs_verifier = True
                break
        if pending_needs_verifier:
            break

    tokenizer = None
    model = None
    if pending_needs_verifier:
        tokenizer = load_tokenizer(args.model_name_or_path, args.trust_remote_code, args.model_revision)
        model = load_model(args.model_name_or_path, args.trust_remote_code, args.model_revision)
        print(f"Model input device: {get_input_device(model)}")
    else:
        print("No pending verifier calls require model loading.")

    print(f"Validation docids selected: {gold_df[ID_COL].nunique()}")
    print(f"Total docid-field pairs: {total_pairs}")
    print(f"Resume: {args.resume}")
    print(f"Already completed decisions: {len(completed)}")
    print(f"Output directory: {output_dir}")

    processed = len(completed)
    for _, gold_row in gold_df.iterrows():
        docid = value_to_string(gold_row[ID_COL])
        for field in EVAL_FIELDS:
            key = record_key(docid, field)
            if key in completed:
                continue

            values_by_model = {
                model_name: value_to_string(prediction_indexes[model_name].loc[docid, field])
                for model_name in ["llama", "qwen", "mistral"]
            }
            candidates = build_candidates(values_by_model, docid, field)
            started_at = time.perf_counter()
            if len(candidates) == 1:
                selected_label = "A"
                logprobs = {"A": None, "B": None, "C": None}
                verifier_was_needed = False
            else:
                if model is None or tokenizer is None:
                    raise RuntimeError("Verifier model was not loaded but a disagreement requires scoring.")
                scored = score_candidates(
                    model=model,
                    tokenizer=tokenizer,
                    template=prompt_template,
                    article=gold_row["text"],
                    field=field,
                    candidates=candidates,
                    max_article_tokens=args.max_article_tokens,
                    max_input_tokens=args.max_input_tokens,
                )
                selected_label = max(scored, key=scored.get)
                logprobs = {label: scored.get(label) for label in LABELS}
                verifier_was_needed = True
            elapsed = time.perf_counter() - started_at

            records.append(
                make_decision_record(
                    docid=docid,
                    field=field,
                    candidates=candidates,
                    selected_label=selected_label,
                    logprobs=logprobs,
                    verifier_was_needed=verifier_was_needed,
                    elapsed_seconds=elapsed,
                    gold_value=gold_row[field],
                    values_by_model=values_by_model,
                )
            )
            completed.add(key)
            processed += 1
            save_decisions(records, output_dir)
            print(
                f"[{processed}/{total_pairs}] docid={docid} field={field} "
                f"candidates={len(candidates)} selected={selected_label} "
                f"verifier_was_needed={verifier_was_needed} elapsed_seconds={elapsed:.2f}"
            )

    save_decisions(records, output_dir)
    save_evaluation_outputs(gold_df, records, output_dir, args)
    print(f"Saved verifier outputs to: {output_dir}")


if __name__ == "__main__":
    main()
