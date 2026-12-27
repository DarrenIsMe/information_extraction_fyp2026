"""
Run Qwen2.5-7B-Instruct as a forced-choice A/B verifier for disagreements.

The verifier sees only the article, field name, field-specific rubric, and two
fixed candidate values. It does not use gold labels and cannot invent a new
answer. Candidate A is LLaMA and Candidate B is Qwen for this version.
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
from src.evaluate import EVAL_FIELDS, value_to_string  # noqa: E402


DEFAULT_INPUT_PATH = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "verifier_input_disagreements.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_field_rubric"
)
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "qwen_pairwise_verifier_v2_field_rubric.txt"

LLAMA_VALUE_KEY = "llama3_1_8b_lora_sft_value"
QWEN_VALUE_KEY = "qwen2_5_7b_lora_sft_value"
PROMPT_VERSION = "qwen_pairwise_verifier_v2_field_rubric"

FIELD_RULES = {
    "food_safety_event": (
        "Choose the candidate that best describes the overall article event. "
        "Valid event types are Food Recall, Foodborne Disease Outbreak, or Neither. "
        "Do not confuse a general food safety discussion, lawsuit, inspection update, "
        "or unrelated report with a recall/outbreak unless the article clearly reports one."
    ),
    "organization": (
        "Choose the target organization responsible for the recall, outbreak, restaurant, "
        "manufacturer, distributor, or company tied to the incident. Do not choose a regulator "
        "such as FDA, CDC, FSIS, USDA, or a health department unless the article's target "
        "organization is genuinely the regulator. If multiple organizations appear, choose the "
        "one whose product or venue is directly involved in the incident. Choose N/A if no "
        "target organization is clearly stated."
    ),
    "product": (
        "Choose the food product involved in the recall or outbreak. Do not choose unrelated "
        "products, product weights, package sizes, brands alone if the food product name is "
        "elsewhere, or broad categories when a specific product is given. Choose N/A if no "
        "product is clearly involved."
    ),
    "cause": (
        "Choose the primary reason or hazard causing the incident. Examples: Salmonella "
        "contamination, Listeria monocytogenes, undeclared milk, foreign matter, lack of "
        "inspection, misbranding. Do not choose symptoms, disease outcomes, number affected, "
        "locations, or generic phrases if a specific cause is available. Choose N/A if the "
        "cause is not stated or cannot be inferred from the article."
    ),
    "disease": (
        "Choose the disease, infection, pathogen, or illness caused by the incident only if the "
        "article supports it. Do not over-extract a disease for simple recall articles where no "
        "illness/disease is reported. Be careful not to confuse a pathogen strain with the "
        "expected disease label if the candidate is too specific or the article uses a broader "
        "disease term. Choose N/A if no disease or illness is clearly reported."
    ),
    "number_of_people_affected": (
        "Choose the number of people affected, sickened, infected, hospitalized, or dead. Do not "
        "choose product weights, package counts, dates, establishment numbers, store counts, "
        "case codes, recall quantities, money amounts, or unrelated numbers. Prefer a clean "
        "number if the article clearly states the affected count. Choose N/A if no people "
        "affected count is reported."
    ),
    "location": (
        "Choose the location of the incident, outbreak, recall distribution, affected area, or "
        "restaurant/venue when clearly stated. Do not choose irrelevant locations such as "
        "headquarters, unrelated regulatory office locations, or locations from unrelated events "
        "in the same article. Choose N/A if no relevant location is clearly stated."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen V2 field-rubric verifier on disagreements.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--prompt-path", default=str(DEFAULT_PROMPT_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_input_tokens", type=int, default=4096)
    parser.add_argument("--max_article_tokens", type=int, default=2500)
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
    required = ["docid", "field", LLAMA_VALUE_KEY, QWEN_VALUE_KEY, "text"]
    for idx, row in enumerate(rows):
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"Input row {idx} is missing required keys: {missing}")
        field = value_to_string(row["field"])
        if field not in EVAL_FIELDS:
            raise ValueError(f"Input row {idx} has unexpected field: {field}")


def truncate_text_by_tokens(tokenizer: Any, text: Any, max_article_tokens: int) -> str:
    text = value_to_string(text)
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(token_ids) <= max_article_tokens:
        return text
    return tokenizer.decode(token_ids[:max_article_tokens], skip_special_tokens=True).strip()


def build_prompt(template: str, row: dict[str, Any], tokenizer: Any, max_article_tokens: int) -> str:
    field = value_to_string(row.get("field", ""))
    article = truncate_text_by_tokens(tokenizer, row.get("text", ""), max_article_tokens)
    return template.format(
        article=article,
        field_name=field,
        field_rule=FIELD_RULES[field],
        candidate_a_value=value_to_string(row.get(LLAMA_VALUE_KEY, "")),
        candidate_b_value=value_to_string(row.get(QWEN_VALUE_KEY, "")),
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_progress(records: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_dir / "qwen_verifier_v2_decisions.csv", index=False, encoding="utf-8")
    write_jsonl(output_dir / "qwen_verifier_v2_decisions.jsonl", records)


def save_summary(records: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace) -> None:
    total = len(records)
    num_a = sum(1 for row in records if row["chosen_label"] == "A")
    num_b = sum(1 for row in records if row["chosen_label"] == "B")
    summary = {
        "verifier_version": PROMPT_VERSION,
        "model_name_or_path": args.model_name_or_path,
        "input": args.input,
        "output_dir": args.output_dir,
        "prompt_path": args.prompt_path,
        "limit": args.limit,
        "n_rows_completed": total,
        "candidate_a_source": "llama",
        "candidate_b_source": "qwen",
        "a_choices": num_a,
        "b_choices": num_b,
        "llama_choices": num_a,
        "qwen_choices": num_b,
        "parse_failures": 0,
        "decision_mode": "score_labels",
        "prompt_version": PROMPT_VERSION,
        "max_input_tokens": args.max_input_tokens,
        "max_article_tokens": args.max_article_tokens,
        "torch_dtype": "float16",
        "device_map": "auto",
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def load_existing_records(output_dir: Path) -> list[dict[str, Any]]:
    path = output_dir / "qwen_verifier_v2_decisions.csv"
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
    return next(model.parameters()).device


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
            f"Tokenized verifier prompt is {input_length} tokens, exceeding max_input_tokens={max_input_tokens}. "
            "Increase --max_input_tokens or lower --max_article_tokens."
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
    logprob = 0.0
    for offset in range(int(label_ids.shape[-1])):
        prediction_position = prompt_length + offset - 1
        target_token_id = int(label_ids[0, offset].item())
        token_logprobs = torch.log_softmax(logits[0, prediction_position, :], dim=-1)
        logprob += float(token_logprobs[target_token_id].item())
    return logprob


def score_ab_choice(model: Any, tokenizer: Any, prompt: str, max_input_tokens: int) -> tuple[str, float, float]:
    prompt_input_ids = build_prompt_input_ids(tokenizer, prompt, max_input_tokens)
    a_logprob = score_label(model, tokenizer, prompt_input_ids, "A")
    b_logprob = score_label(model, tokenizer, prompt_input_ids, "B")
    chosen_label = "A" if a_logprob >= b_logprob else "B"
    return chosen_label, a_logprob, b_logprob


def build_output_record(
    row_index: int,
    row: dict[str, Any],
    chosen_label: str,
    a_label_logprob: float,
    b_label_logprob: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    llama_value = value_to_string(row.get(LLAMA_VALUE_KEY, ""))
    qwen_value = value_to_string(row.get(QWEN_VALUE_KEY, ""))
    chosen_source = "llama" if chosen_label == "A" else "qwen"
    chosen_value = llama_value if chosen_label == "A" else qwen_value
    return {
        "row_index": row_index,
        "docid": value_to_string(row.get("docid", "")),
        "field": value_to_string(row.get("field", "")),
        "llama_value": llama_value,
        "qwen_value": qwen_value,
        "candidate_a_source": "llama",
        "candidate_a_value": llama_value,
        "candidate_b_source": "qwen",
        "candidate_b_value": qwen_value,
        "a_label_logprob": a_label_logprob,
        "b_label_logprob": b_label_logprob,
        "b_minus_a_margin": b_label_logprob - a_label_logprob,
        "chosen_label": chosen_label,
        "chosen_source": chosen_source,
        "chosen_value": chosen_value,
        "decision_mode": "score_labels",
        "prompt_version": PROMPT_VERSION,
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive when provided.")
    if args.max_input_tokens <= 0 or args.max_article_tokens <= 0:
        raise ValueError("--max_input_tokens and --max_article_tokens must be positive.")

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

    for row_index, row in enumerate(rows):
        if row_index in completed:
            continue
        prompt = build_prompt(prompt_template, row, tokenizer, args.max_article_tokens)
        started_at = time.perf_counter()
        chosen_label, a_logprob, b_logprob = score_ab_choice(model, tokenizer, prompt, args.max_input_tokens)
        elapsed = time.perf_counter() - started_at
        record = build_output_record(row_index, row, chosen_label, a_logprob, b_logprob, elapsed)
        records.append(record)
        completed.add(row_index)
        save_progress(records, output_dir)
        print(
            f"[{row_index + 1}/{len(rows)}] docid={record['docid']} field={record['field']} "
            f"chosen={record['chosen_label']} source={record['chosen_source']} elapsed={elapsed:.2f}s"
        )

    records = sorted(records, key=lambda item: int(item["row_index"]))
    save_progress(records, output_dir)
    save_summary(records, output_dir, args)
    print(f"Saved Qwen verifier V2 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
