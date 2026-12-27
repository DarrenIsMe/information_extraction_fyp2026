"""
Run Qwen2.5-7B-Instruct as a prompt-only pairwise verifier.

The verifier sees only the article, field name, and two candidate values.
Gold labels and correctness flags are copied to outputs for offline analysis,
but they are never included in the verifier prompt.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options
from src.evaluate import exact_match, value_to_string


DEFAULT_INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "lora_model_comparison"
    / "llama3_1_8b_vs_qwen2_5_7b_full_validation"
    / "verifier_input_disagreements.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "lora_model_comparison"
    / "llama3_1_8b_vs_qwen2_5_7b_full_validation"
    / "qwen_verifier_v1"
)
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "qwen_pairwise_verifier_v1.txt"

LLAMA_VALUE_KEY = "llama3_1_8b_lora_sft_value"
QWEN_VALUE_KEY = "qwen2_5_7b_lora_sft_value"
LLAMA_CORRECT_KEY = "llama3_1_8b_lora_sft_correct"
QWEN_CORRECT_KEY = "qwen2_5_7b_lora_sft_correct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen prompt-only verifier on model disagreements.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--prompt-path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--decision_mode", choices=["score_labels", "generate"], default="score_labels")
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--max_input_tokens", type=int, default=4096)
    parser.add_argument("--max_article_tokens", type=int, default=3000)
    add_model_loading_args(parser)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Verifier input file not found: {path}")

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path} line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path} line {line_no}.")
            rows.append(row)
    return rows


def load_prompt_template(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def require_input_keys(rows: list[dict[str, Any]]) -> None:
    required = [
        "docid",
        "field",
        LLAMA_VALUE_KEY,
        QWEN_VALUE_KEY,
        "gold_value",
        LLAMA_CORRECT_KEY,
        QWEN_CORRECT_KEY,
        "text",
    ]
    for idx, row in enumerate(rows):
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"Input row {idx} is missing required keys: {missing}")


def truncate_text_by_tokens(tokenizer: Any, text: Any, max_article_tokens: int) -> str:
    text = value_to_string(text)
    if max_article_tokens <= 0:
        raise ValueError("--max_article_tokens must be positive.")

    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(token_ids) <= max_article_tokens:
        return text

    truncated_ids = token_ids[:max_article_tokens]
    return tokenizer.decode(truncated_ids, skip_special_tokens=True).strip()


def build_prompt(template: str, row: dict[str, Any], tokenizer: Any, max_article_tokens: int) -> str:
    article = truncate_text_by_tokens(
        tokenizer=tokenizer,
        text=row.get("text", ""),
        max_article_tokens=max_article_tokens,
    )
    return template.format(
        article=article,
        field_name=value_to_string(row.get("field", "")),
        llama_value=value_to_string(row.get(LLAMA_VALUE_KEY, "")),
        qwen_value=value_to_string(row.get(QWEN_VALUE_KEY, "")),
    )


def parse_choice(raw_output: Any) -> str:
    raw = value_to_string(raw_output).strip().lower()
    if raw == "llama":
        return "llama"
    if raw == "qwen":
        return "qwen"
    has_llama = "llama" in raw
    has_qwen = "qwen" in raw
    if has_llama and not has_qwen:
        return "llama"
    if has_qwen and not has_llama:
        return "qwen"
    return "parse_failed"


def selected_value_for_choice(choice: str, llama_value: Any, qwen_value: Any) -> str:
    if choice == "qwen":
        return value_to_string(qwen_value)
    return value_to_string(llama_value)


def boolish_to_int(value: Any) -> int:
    normalized = value_to_string(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return 1
    return 0


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_progress(records: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = output_dir / "qwen_verifier_decisions.csv"
    decisions_jsonl_path = output_dir / "qwen_verifier_decisions.jsonl"
    failures_path = output_dir / "qwen_verifier_parse_failures.csv"

    decisions = pd.DataFrame(records)
    decisions.to_csv(decisions_path, index=False, encoding="utf-8")
    write_jsonl(decisions_jsonl_path, records)

    if records:
        failures = decisions[decisions["parsed_choice"] == "parse_failed"].copy()
    else:
        failures = pd.DataFrame()
    failures.to_csv(failures_path, index=False, encoding="utf-8")


def save_summary(records: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(records)
    parse_failed = sum(1 for row in records if row["parsed_choice"] == "parse_failed")
    llama_choices = sum(1 for row in records if row["parsed_choice"] == "llama")
    qwen_choices = sum(1 for row in records if row["parsed_choice"] == "qwen")
    verifier_correct_count = sum(int(row["verifier_correct"]) for row in records)

    summary = {
        "model_name_or_path": args.model_name_or_path,
        "input": args.input,
        "output_dir": args.output_dir,
        "prompt_path": args.prompt_path,
        "limit": args.limit,
        "n_rows_completed": total,
        "llama_choices": llama_choices,
        "qwen_choices": qwen_choices,
        "parse_failed": parse_failed,
        "verifier_correct_count": verifier_correct_count,
        "verifier_exact_accuracy": verifier_correct_count / total if total else None,
        "decision_mode": args.decision_mode,
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
        "max_article_tokens": args.max_article_tokens,
        "torch_dtype": "float16",
        "device_map": "auto",
    }
    with (output_dir / "verifier_decision_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def load_existing_records(output_dir: Path) -> list[dict[str, Any]]:
    path = output_dir / "qwen_verifier_decisions.csv"
    if not path.exists():
        return []
    return pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")


def completed_row_indices(records: list[dict[str, Any]]) -> set[int]:
    completed = set()
    for row in records:
        try:
            completed.add(int(row["row_index"]))
        except (KeyError, TypeError, ValueError):
            pass
    return completed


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


def build_prompt_input_ids(tokenizer: Any, prompt: str, max_input_tokens: int) -> Any:
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_length = int(input_ids.shape[-1])
    if input_length > max_input_tokens:
        raise RuntimeError(
            f"Tokenized verifier prompt is {input_length} tokens, exceeding "
            f"max_input_tokens={max_input_tokens}. Increase --max_input_tokens or lower "
            "--max_article_tokens. Refusing to truncate verifier instructions/candidates."
        )
    return input_ids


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
    label_length = int(label_ids.shape[-1])
    logprob = 0.0

    for offset in range(label_length):
        prediction_position = prompt_length + offset - 1
        target_token_id = int(label_ids[0, offset].item())
        token_logprobs = torch.log_softmax(logits[0, prediction_position, :], dim=-1)
        logprob += float(token_logprobs[target_token_id].item())

    return logprob


def score_label_choice(model: Any, tokenizer: Any, prompt: str, max_input_tokens: int) -> tuple[str, float, float]:
    prompt_input_ids = build_prompt_input_ids(
        tokenizer=tokenizer,
        prompt=prompt,
        max_input_tokens=max_input_tokens,
    )
    llama_logprob = score_label(model, tokenizer, prompt_input_ids, "llama")
    qwen_logprob = score_label(model, tokenizer, prompt_input_ids, "qwen")
    choice = "llama" if llama_logprob >= qwen_logprob else "qwen"
    return choice, llama_logprob, qwen_logprob


def generate_choice(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    max_input_tokens: int,
) -> str:
    import torch
    from transformers import GenerationConfig

    input_ids = build_prompt_input_ids(
        tokenizer=tokenizer,
        prompt=prompt,
        max_input_tokens=max_input_tokens,
    )
    input_ids = input_ids.to(get_input_device(model))
    attention_mask = torch.ones_like(input_ids)
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=get_eos_token_ids(tokenizer),
    )

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )

    generated_ids = output_ids[0, input_ids.shape[-1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def build_output_record(
    row_index: int,
    row: dict[str, Any],
    raw_output: str,
    parsed_choice: str,
    decision_mode: str,
    llama_label_logprob: float | None,
    qwen_label_logprob: float | None,
) -> dict[str, Any]:
    llama_value = value_to_string(row.get(LLAMA_VALUE_KEY, ""))
    qwen_value = value_to_string(row.get(QWEN_VALUE_KEY, ""))
    gold_value = value_to_string(row.get("gold_value", ""))
    selected_value = selected_value_for_choice(parsed_choice, llama_value, qwen_value)
    verifier_correct = int(exact_match(selected_value, gold_value) == 1.0)

    return {
        "row_index": row_index,
        "docid": value_to_string(row.get("docid", "")),
        "field": value_to_string(row.get("field", "")),
        "llama_value": llama_value,
        "qwen_value": qwen_value,
        "raw_verifier_output": raw_output,
        "parsed_choice": parsed_choice,
        "decision_mode": decision_mode,
        "llama_label_logprob": llama_label_logprob,
        "qwen_label_logprob": qwen_label_logprob,
        "selected_value": selected_value,
        "gold_value": gold_value,
        "llama_correct": boolish_to_int(row.get(LLAMA_CORRECT_KEY, "")),
        "qwen_correct": boolish_to_int(row.get(QWEN_CORRECT_KEY, "")),
        "verifier_correct": verifier_correct,
    }


def main() -> None:
    args = parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")
    if args.max_input_tokens <= 0:
        raise ValueError("--max_input_tokens must be positive.")
    if args.max_article_tokens <= 0:
        raise ValueError("--max_article_tokens must be positive.")

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    prompt_template = load_prompt_template(Path(args.prompt_path))
    rows = read_jsonl(input_path)
    require_input_keys(rows)
    if args.limit is not None:
        rows = rows[: args.limit]

    records = load_existing_records(output_dir) if args.resume else []
    completed = completed_row_indices(records)

    print(f"Input rows selected: {len(rows)}")
    print(f"Resume: {args.resume}")
    print(f"Already completed rows: {len(completed)}")
    print(f"Output directory: {output_dir}")

    if len(completed) < len(rows):
        tokenizer = load_tokenizer(args.model_name_or_path, args.trust_remote_code, args.model_revision)
        model = load_model(args.model_name_or_path, args.trust_remote_code, args.model_revision)
        print(f"Model input device: {get_input_device(model)}")
    else:
        tokenizer = None
        model = None
        print("All selected rows already complete. Rebuilding summary only.")

    for row_index, row in enumerate(rows):
        if row_index in completed:
            continue

        prompt = build_prompt(
            template=prompt_template,
            row=row,
            tokenizer=tokenizer,
            max_article_tokens=args.max_article_tokens,
        )
        started_at = time.perf_counter()
        if args.decision_mode == "score_labels":
            parsed_choice, llama_logprob, qwen_logprob = score_label_choice(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_input_tokens=args.max_input_tokens,
            )
            raw_output = "score_labels"
        else:
            raw_output = generate_choice(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                max_input_tokens=args.max_input_tokens,
            )
            parsed_choice = parse_choice(raw_output)
            llama_logprob = None
            qwen_logprob = None
        elapsed = time.perf_counter() - started_at
        record = build_output_record(
            row_index=row_index,
            row=row,
            raw_output=raw_output,
            parsed_choice=parsed_choice,
            decision_mode=args.decision_mode,
            llama_label_logprob=llama_logprob,
            qwen_label_logprob=qwen_logprob,
        )
        record["elapsed_seconds"] = round(elapsed, 3)
        records.append(record)
        completed.add(row_index)
        save_progress(records, output_dir)
        print(
            f"[{row_index + 1}/{len(rows)}] docid={record['docid']} field={record['field']} "
            f"choice={record['parsed_choice']} verifier_correct={record['verifier_correct']} "
            f"elapsed_seconds={elapsed:.2f}"
        )

    records = sorted(records, key=lambda item: int(item["row_index"]))
    save_progress(records, output_dir)
    save_summary(records, output_dir, args)
    print(f"Saved verifier outputs to: {output_dir}")


if __name__ == "__main__":
    main()
