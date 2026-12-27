"""Run the frozen Qwen evidence verifier on 65 three-way SFT DEV disagreements."""

from __future__ import annotations

import os
import argparse
import hashlib
import json
import string
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options
from scripts.ensemble.analyze_llama_qwen_gemma_majority_dev import (  # noqa: E402
    conservative_vote_normalize,
)
from src.evaluate import EVAL_FIELDS, exact_match, value_to_string  # noqa: E402


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MODEL_ORDER = ["llama", "qwen", "gemma"]
POSITION_LABELS = ["A", "B", "C"]
TASK2_FIELDS = EVAL_FIELDS[1:]
EXPECTED_CASES = 65
EXPECTED_DEV_ROWS = 317
INVALID_DOCID = os.environ["FORCE_CASE_025"]
EXPECTED_LLAMA_CORRECT = 14
EXPECTED_ORACLE_AVAILABLE = 42
EXPECTED_CANDIDATE_UNAVAILABLE = 23
OUTPUT_KEYS = ["selected_candidate", "evidence_span", "brief_reason"]

DEFAULT_CASES = (
    "outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/"
    "all_three_different_cases.csv"
)
DEFAULT_PROMPT = "prompts/qwen_evidence_verifier_v3.txt"
DEFAULT_OUTPUT_DIR = "outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev"
PREDICTION_PATHS = {
    "llama": (
        "outputs/llama3_1_8b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
        "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_"
        "sft_dev_full_predictions.csv"
    ),
    "qwen": (
        "outputs/qwen2_5_7b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_sft_dev/"
        "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_"
        "sft_dev_full_predictions.csv"
    ),
    "gemma": (
        "outputs/gemma2_9b_it_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_sft_dev/"
        "gemma2_9b_it_lora_sft_direct_json_v2_response_only_full_1epoch_"
        "sft_dev_full_predictions.csv"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-input-tokens", type=int, default=32000)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-smoke-checks", action="store_true")
    add_model_loading_args(parser)
    for model_name in MODEL_ORDER:
        parser.add_argument(
            f"--{model_name}-predictions", default=PREDICTION_PATHS[model_name]
        )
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


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns {missing}; found {list(frame.columns)}")


def parse_bool(value: Any, label: str) -> bool:
    normalized = value_to_string(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Cannot parse {label} as boolean: {value!r}")


def load_predictions(path: Path, model_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {model_name} SFT DEV predictions: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    require_columns(
        frame,
        [
            "sample_index",
            "docid",
            "text",
            "parse_success",
            "schema_success",
            *EVAL_FIELDS,
            *(f"gold_{field}" for field in EVAL_FIELDS),
        ],
        f"{model_name} predictions",
    )
    if len(frame) != EXPECTED_DEV_ROWS or frame["docid"].nunique() != EXPECTED_DEV_ROWS:
        raise ValueError(
            f"{model_name} has rows={len(frame)}, unique_docids={frame['docid'].nunique()}; "
            f"expected {EXPECTED_DEV_ROWS}"
        )
    if frame["docid"].duplicated().any():
        raise ValueError(f"{model_name} contains duplicate docids")
    return frame


def load_and_validate_cases(
    cases_path: Path, prediction_paths: dict[str, Path]
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    if not cases_path.is_file():
        raise FileNotFoundError(f"Missing V1 all-three-different cases: {cases_path}")
    cases = pd.read_csv(cases_path, dtype=str, keep_default_na=False)
    require_columns(
        cases,
        [
            "sample_index",
            "docid",
            "field",
            "gold",
            "llama_candidate",
            "qwen_candidate",
            "gemma_candidate",
        ],
        "V1 disagreement cases",
    )
    if len(cases) != EXPECTED_CASES:
        raise ValueError(f"Found {len(cases)} cases; expected exactly {EXPECTED_CASES}")
    if cases[["docid", "field"]].duplicated().any():
        raise ValueError("V1 disagreement cases contain duplicate docid/field pairs")
    if INVALID_DOCID in set(cases["docid"]):
        raise ValueError(f"Invalid docid {INVALID_DOCID} must not enter V3")
    unexpected_fields = sorted(set(cases["field"]) - set(TASK2_FIELDS))
    if unexpected_fields:
        raise ValueError(f"V3 cases contain non-Task-2 fields: {unexpected_fields}")

    predictions = {
        name: load_predictions(path, name) for name, path in prediction_paths.items()
    }
    anchor = predictions["llama"]
    for model_name in MODEL_ORDER[1:]:
        other = predictions[model_name]
        for column in ["docid", "sample_index", "text"]:
            if other[column].tolist() != anchor[column].tolist():
                raise ValueError(f"{model_name} {column}/order differs from Llama")
        for field in EVAL_FIELDS:
            gold_column = f"gold_{field}"
            if other[gold_column].tolist() != anchor[gold_column].tolist():
                raise ValueError(f"{model_name} gold differs from Llama for {field}")

    indexes = {name: frame.set_index("docid", drop=False) for name, frame in predictions.items()}
    articles = []
    for row in cases.itertuples(index=False):
        docid = value_to_string(row.docid)
        field = value_to_string(row.field)
        if docid not in indexes["llama"].index:
            raise ValueError(f"Disagreement docid={docid} is absent from predictions")
        case_articles = {
            value_to_string(indexes[name].loc[docid, "text"]) for name in MODEL_ORDER
        }
        if len(case_articles) != 1 or not next(iter(case_articles)).strip():
            raise ValueError(f"Missing or inconsistent article for docid={docid}")
        article = next(iter(case_articles))
        articles.append(article)
        candidate_values = {}
        for name in MODEL_ORDER:
            if not (
                parse_bool(indexes[name].loc[docid, "parse_success"], "parse_success")
                and parse_bool(indexes[name].loc[docid, "schema_success"], "schema_success")
            ):
                raise ValueError(f"Invalid extractor output entered V3: docid={docid} model={name}")
            expected = value_to_string(getattr(row, f"{name}_candidate"))
            actual = value_to_string(indexes[name].loc[docid, field])
            if expected != actual:
                raise ValueError(
                    f"Candidate mismatch docid={docid} field={field} model={name}"
                )
            candidate_values[name] = actual
        normalized = {conservative_vote_normalize(value) for value in candidate_values.values()}
        if len(normalized) != 3:
            raise ValueError(f"Candidates are not three-way different: docid={docid} field={field}")

    cases = cases.copy()
    cases["article"] = articles
    return cases, predictions


def validate_gold_after_generation(
    cases: pd.DataFrame, predictions: dict[str, pd.DataFrame]
) -> None:
    """Use gold only after verifier outputs exist, never during prompt construction."""
    indexes = {
        name: frame.set_index("docid", drop=False) for name, frame in predictions.items()
    }
    llama_correct_count = 0
    oracle_available_count = 0
    for row in cases.itertuples(index=False):
        docid = value_to_string(row.docid)
        field = value_to_string(row.field)
        gold_values = {
            value_to_string(indexes[name].loc[docid, f"gold_{field}"])
            for name in MODEL_ORDER
        }
        gold = value_to_string(row.gold)
        if gold_values != {gold}:
            raise ValueError(f"Gold differs across artifacts: docid={docid} field={field}")
        candidate_values = {
            name: value_to_string(indexes[name].loc[docid, field])
            for name in MODEL_ORDER
        }
        llama_correct_count += int(bool(exact_match(candidate_values["llama"], gold)))
        oracle_available_count += int(
            any(bool(exact_match(value, gold)) for value in candidate_values.values())
        )
    if len(cases) == EXPECTED_CASES:
        if llama_correct_count != EXPECTED_LLAMA_CORRECT:
            raise ValueError(
                f"Llama fallback correct count={llama_correct_count}; "
                f"expected {EXPECTED_LLAMA_CORRECT}"
            )
        if oracle_available_count != EXPECTED_ORACLE_AVAILABLE:
            raise ValueError(
                f"Oracle candidate-available count={oracle_available_count}; "
                f"expected {EXPECTED_ORACLE_AVAILABLE}"
            )


def load_prompt(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing V3 prompt: {path}")
    template = path.read_text(encoding="utf-8")
    fields = {
        field_name
        for _, field_name, _, _ in string.Formatter().parse(template)
        if field_name is not None
    }
    allowed = {"article", "field_name", "candidate_A", "candidate_B", "candidate_C"}
    if fields != allowed:
        raise ValueError(f"Prompt placeholders are {sorted(fields)}; expected {sorted(allowed)}")
    lowered = template.lower()
    forbidden = ["llama candidate", "qwen candidate", "gemma candidate", "gold label"]
    present = [text for text in forbidden if text in lowered]
    if present:
        raise ValueError(f"Prompt leaks source/gold identity phrases: {present}")
    return template


def deterministic_mapping(seed: int, docid: str, field: str) -> dict[str, str]:
    def key(source: str) -> str:
        payload = f"{seed}\0{docid}\0{field}\0{source}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    ordered_sources = sorted(MODEL_ORDER, key=key)
    return dict(zip(POSITION_LABELS, ordered_sources))


def render_prompt(
    template: str,
    article: str,
    field: str,
    candidates_by_position: dict[str, str],
) -> str:
    """Gold and source identities cannot enter through this function signature."""
    return template.format(
        article=article,
        field_name=field,
        candidate_A=candidates_by_position["A"],
        candidate_B=candidates_by_position["B"],
        candidate_C=candidates_by_position["C"],
    )


def load_tokenizer(
    model_name: str,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, **pretrained_options(trust_remote_code, model_revision)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_base_model(
    model_name: str,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        **pretrained_options(trust_remote_code, model_revision),
    )
    if hasattr(model, "peft_config"):
        raise RuntimeError("Verifier unexpectedly contains a PEFT/LoRA adapter")
    model.eval()
    return model


def get_input_device(model: Any) -> Any:
    import torch

    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, StopIteration):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def prompt_input_ids(tokenizer: Any, prompt: str) -> Any:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )


def generate(model: Any, tokenizer: Any, input_ids: Any, max_new_tokens: int) -> str:
    import torch
    from transformers import GenerationConfig

    input_ids = input_ids.to(get_input_device(model))
    attention_mask = torch.ones_like(input_ids)
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=config,
        )
    generated = output_ids[0, input_ids.shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def parse_strict_json(raw_output: str) -> tuple[dict[str, Any] | None, bool, bool]:
    try:
        parsed = json.loads(raw_output.strip())
    except (json.JSONDecodeError, TypeError):
        return None, False, False
    parse_success = isinstance(parsed, dict)
    if not parse_success:
        return None, False, False
    schema_success = (
        set(parsed.keys()) == set(OUTPUT_KEYS)
        and all(isinstance(parsed.get(key), str) for key in OUTPUT_KEYS)
        and parsed.get("selected_candidate") in POSITION_LABELS
        and bool(parsed.get("brief_reason", "").strip())
    )
    return parsed, True, schema_success


def record_key(docid: Any, field: Any) -> tuple[str, str]:
    return value_to_string(docid), value_to_string(field)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL {path}:{line_number}: {exc}") from exc
    keys = [record_key(row["docid"], row["field"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate verifier raw records in {path}")
    return rows


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def prediction_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    excluded = {"verifier_prompt", "prompt_metadata"}
    return [{key: value for key, value in row.items() if key not in excluded} for row in records]


def save_progress(records: list[dict[str, Any]], output_dir: Path) -> None:
    pd.DataFrame(prediction_rows(records)).to_csv(
        output_dir / "verifier_predictions.csv", index=False, encoding="utf-8"
    )


def outcome_category(verifier_correct: bool, llama_correct: bool) -> str:
    if verifier_correct and not llama_correct:
        return "verifier_corrected_llama"
    if not verifier_correct and llama_correct:
        return "verifier_broke_correct_llama"
    if verifier_correct and llama_correct:
        return "both_correct"
    return "both_wrong"


def build_summary_outputs(
    records: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace
) -> dict[str, Any]:
    frame = pd.DataFrame(prediction_rows(records))
    total = len(frame)
    parse_count = int(frame["parse_success"].sum())
    schema_count = int(frame["schema_success"].sum())
    correct_count = int(frame["verifier_correct"].sum())
    llama_correct = int(frame["llama_fallback_correct"].sum())
    available = frame[frame["oracle_candidate_available"]]
    unavailable = frame[~frame["oracle_candidate_available"]]

    selected_source_counts = {
        source: int((frame["selected_source"] == source).sum()) for source in MODEL_ORDER
    }
    selected_position_counts = {
        position: int((frame["selected_candidate"] == position).sum())
        for position in POSITION_LABELS
    }
    valid_selected = sum(selected_position_counts.values())
    position_shares = {
        position: (count / valid_selected if valid_selected else 0.0)
        for position, count in selected_position_counts.items()
    }
    possible_position_bias = bool(
        valid_selected
        and (max(position_shares.values()) > 0.50 or min(position_shares.values()) < 0.15)
    )

    by_field_rows = []
    for field in TASK2_FIELDS:
        subset = frame[frame["field"] == field]
        verifier_field_correct = int(subset["verifier_correct"].sum())
        by_field_rows.append(
            {
                "field": field,
                "case_count": len(subset),
                "verifier_correct": verifier_field_correct,
                "verifier_accuracy": verifier_field_correct / len(subset) if len(subset) else None,
                "llama_fallback_correct": int(subset["llama_fallback_correct"].sum()),
                "oracle_candidate_available_count": int(
                    subset["oracle_candidate_available"].sum()
                ),
            }
        )
    pd.DataFrame(by_field_rows).to_csv(
        output_dir / "verifier_by_field.csv", index=False, encoding="utf-8"
    )

    case_columns = [
        "sample_index",
        "docid",
        "field",
        "gold",
        "selected_candidate",
        "selected_source",
        "selected_value",
        "verifier_correct",
        "llama_fallback_correct",
        "verifier_vs_llama_category",
    ]
    frame[case_columns].to_csv(
        output_dir / "verifier_vs_llama_cases.csv", index=False, encoding="utf-8"
    )
    category_counts = frame["verifier_vs_llama_category"].value_counts().to_dict()
    fixes = int(category_counts.get("verifier_corrected_llama", 0))
    breaks = int(category_counts.get("verifier_broke_correct_llama", 0))
    nonempty_evidence = frame[frame["evidence_span"].astype(str).str.len() > 0]
    summary = {
        "experiment": "Ensemble V3 evidence verifier on SFT DEV three-way disagreements",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_name": args.model_name,
        "frozen_prompt_only_base_model": True,
        "extraction_adapter_loaded": False,
        "input_case_count": total,
        "full_65_case_scope": total == EXPECTED_CASES,
        "parse_success_count": parse_count,
        "schema_success_count": schema_count,
        "exact_correct_count": correct_count,
        "exact_accuracy": correct_count / total if total else 0.0,
        "llama_fallback_correct_count": llama_correct,
        "llama_fallback_accuracy": llama_correct / total if total else 0.0,
        "delta_correct_vs_llama_fallback": correct_count - llama_correct,
        "delta_accuracy_vs_llama_fallback": (
            (correct_count - llama_correct) / total if total else 0.0
        ),
        "oracle_candidate_available_count": len(available),
        "candidate_unavailable_count": len(unavailable),
        "verifier_correct_among_candidate_available": int(available["verifier_correct"].sum()),
        "verifier_accuracy_among_candidate_available": (
            float(available["verifier_correct"].mean()) if len(available) else None
        ),
        "verifier_correct_among_candidate_unavailable": int(
            unavailable["verifier_correct"].sum()
        ),
        "selected_source_distribution": selected_source_counts,
        "selected_position_distribution": selected_position_counts,
        "selected_position_shares": position_shares,
        "position_bias_flag_rule": "flag if any valid position share is <0.15 or >0.50",
        "possible_position_bias": possible_position_bias,
        "evidence_exact_in_article_count": int(frame["evidence_exact_in_article"].sum()),
        "evidence_exact_in_article_rate": float(frame["evidence_exact_in_article"].mean()),
        "evidence_case_insensitive_in_article_count": int(
            frame["evidence_case_insensitive_in_article"].sum()
        ),
        "evidence_case_insensitive_in_article_rate": float(
            frame["evidence_case_insensitive_in_article"].mean()
        ),
        "nonempty_evidence_count": len(nonempty_evidence),
        "evidence_exact_rate_among_nonempty": (
            float(nonempty_evidence["evidence_exact_in_article"].mean())
            if len(nonempty_evidence)
            else None
        ),
        "verifier_vs_llama_category_counts": {
            category: int(category_counts.get(category, 0))
            for category in [
                "verifier_corrected_llama",
                "verifier_broke_correct_llama",
                "both_correct",
                "both_wrong",
            ]
        },
        "net_fixes_minus_breaks": fixes - breaks,
        "random_seed": args.random_seed,
        "randomization_method": (
            "For each docid/field, sort llama/qwen/gemma by SHA-256 of "
            "seed\\0docid\\0field\\0source and assign A/B/C in that order."
        ),
        "do_sample": False,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "full_article_used": True,
        "prompt_truncation_used": False,
        "gold_used_for_verification": False,
        "gold_used_only_after_generation_for_evaluation": True,
        "official_validation_used": False,
        "confidence_v2_used": False,
        "new_candidate_generation_allowed": False,
        "chain_of_thought_requested": False,
        "thresholds_tuned": False,
        "by_field": by_field_rows,
        "output_files": [
            "verifier_predictions.csv",
            "verifier_raw_outputs.jsonl",
            "verifier_summary.json",
            "verifier_by_field.csv",
            "verifier_vs_llama_cases.csv",
        ],
    }
    if total == EXPECTED_CASES:
        if llama_correct != EXPECTED_LLAMA_CORRECT:
            raise RuntimeError("Full-scope Llama fallback count changed")
        if len(available) != EXPECTED_ORACLE_AVAILABLE:
            raise RuntimeError("Full-scope oracle candidate-available count changed")
        if len(unavailable) != EXPECTED_CANDIDATE_UNAVAILABLE:
            raise RuntimeError("Full-scope candidate-unavailable count changed")
    (output_dir / "verifier_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def validate_smoke(records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    failures = []
    if len(records) != 3:
        failures.append(f"expected 3 records, found {len(records)}")
    if summary["parse_success_count"] != len(records):
        failures.append("not every raw output parsed as strict JSON")
    if summary["schema_success_count"] != len(records):
        failures.append("not every output passed the A/B/C evidence schema")
    if any(record["output_contains_markdown"] for record in records):
        failures.append("at least one output contains a markdown fence")
    if any(record["gold_used_for_verification"] for record in records):
        failures.append("a record claims gold was used for verification")
    if any(record["extraction_adapter_loaded"] for record in records):
        failures.append("a record claims an extraction adapter was loaded")
    if any(set(record["position_to_source"].keys()) != set(POSITION_LABELS) for record in records):
        failures.append("a record lacks a complete A/B/C source mapping")
    if any(set(record["position_to_source"].values()) != set(MODEL_ORDER) for record in records):
        failures.append("a record does not map A/B/C to exactly the three frozen extractors")
    if any(not isinstance(record["evidence_span"], str) for record in records):
        failures.append("an evidence_span was not recorded as a JSON string")
    if failures:
        raise RuntimeError("STRICT V3 SMOKE CHECK FAILED:\n- " + "\n- ".join(failures))
    print("STRICT V3 SMOKE CHECK PASSED")
    print("- direct Qwen base model loaded without PEFT")
    print("- all candidates anonymized and mappings saved")
    print("- all three outputs are strict schema-valid JSON without markdown")
    print("- gold was not passed to verification")


def main() -> None:
    args = parse_args()
    if args.model_name != MODEL_NAME:
        raise ValueError(f"Controlled V3 requires model_name={MODEL_NAME}")
    if args.max_input_tokens <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Token limits must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.strict_smoke_checks and args.limit != 3:
        raise ValueError("--strict-smoke-checks requires --limit 3")

    cases_path = resolve_path(args.cases)
    prompt_path = resolve_path(args.prompt)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = {
        name: resolve_path(getattr(args, f"{name}_predictions")) for name in MODEL_ORDER
    }
    cases, predictions = load_and_validate_cases(cases_path, prediction_paths)
    if args.limit is not None:
        cases = cases.head(args.limit).copy()
    template = load_prompt(prompt_path)

    manifest_controls = {
        "model_revision": args.model_revision,
        "model_name": args.model_name,
        "cases_path": str(cases_path),
        "cases_sha256": file_sha256(cases_path),
        "prediction_paths": {name: str(path) for name, path in prediction_paths.items()},
        "prediction_sha256": {
            name: file_sha256(path) for name, path in prediction_paths.items()
        },
        "prompt_path": str(prompt_path),
        "prompt_sha256": file_sha256(prompt_path),
        "random_seed": args.random_seed,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "selected_case_count": len(cases),
        "gold_used_for_verification": False,
        "official_validation_used": False,
        "extraction_adapter_loaded": False,
    }
    manifest_path = output_dir / "run_manifest.json"
    raw_path = output_dir / "verifier_raw_outputs.jsonl"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, expected in manifest_controls.items():
            if existing.get(key) != expected:
                raise ValueError(
                    f"Refusing incompatible resume: {key}={existing.get(key)!r}, "
                    f"expected {expected!r}"
                )
    elif raw_path.exists() and args.resume:
        raise ValueError("Cannot resume raw outputs without a matching run manifest")
    if not args.resume:
        for name in [
            "verifier_raw_outputs.jsonl",
            "verifier_predictions.csv",
            "verifier_summary.json",
            "verifier_by_field.csv",
            "verifier_vs_llama_cases.csv",
            "run_manifest.json",
        ]:
            (output_dir / name).unlink(missing_ok=True)
    manifest_path.write_text(
        json.dumps(
            {**manifest_controls, "started_at": datetime.now().isoformat(timespec="seconds")},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    tokenizer = load_tokenizer(args.model_name, args.trust_remote_code, args.model_revision)
    prepared = []
    for case in cases.itertuples(index=False):
        docid = value_to_string(case.docid)
        field = value_to_string(case.field)
        source_to_value = {
            source: value_to_string(getattr(case, f"{source}_candidate"))
            for source in MODEL_ORDER
        }
        position_to_source = deterministic_mapping(args.random_seed, docid, field)
        candidates_by_position = {
            position: source_to_value[source]
            for position, source in position_to_source.items()
        }
        prompt = render_prompt(
            template,
            value_to_string(case.article),
            field,
            candidates_by_position,
        )
        ids = prompt_input_ids(tokenizer, prompt)
        token_count = int(ids.shape[-1])
        if token_count > args.max_input_tokens:
            raise RuntimeError(
                f"Full verifier prompt exceeds max_input_tokens for docid={docid} "
                f"field={field}: {token_count} > {args.max_input_tokens}. "
                "No truncation was performed."
            )
        prepared.append(
            {
                "case": case,
                "source_to_value": source_to_value,
                "position_to_source": position_to_source,
                "candidates_by_position": candidates_by_position,
                "prompt": prompt,
                "input_ids": ids,
                "prompt_token_count": token_count,
            }
        )
    print(
        f"Prompt preflight passed for {len(prepared)} cases: full articles retained, "
        f"max_tokens={max(item['prompt_token_count'] for item in prepared)}"
    )

    records = read_jsonl(raw_path) if args.resume else []
    completed = {record_key(row["docid"], row["field"]) for row in records}
    if len(completed) < len(prepared):
        model = load_base_model(args.model_name, args.trust_remote_code, args.model_revision)
        print(f"Loaded direct base verifier: {args.model_name}")
        print("Extraction adapter loaded: false")
    else:
        model = None
        print("All selected cases already complete; rebuilding summaries only")

    for index, item in enumerate(prepared, start=1):
        case = item["case"]
        docid = value_to_string(case.docid)
        field = value_to_string(case.field)
        if record_key(docid, field) in completed:
            continue
        started = time.perf_counter()
        raw_output = generate(
            model, tokenizer, item["input_ids"], args.max_new_tokens
        )
        elapsed = time.perf_counter() - started
        parsed, parse_success, schema_success = parse_strict_json(raw_output)
        selected_position = parsed["selected_candidate"] if schema_success else ""
        selected_source = (
            item["position_to_source"][selected_position] if selected_position else ""
        )
        selected_value = (
            item["candidates_by_position"][selected_position] if selected_position else ""
        )
        evidence = parsed["evidence_span"] if schema_success else ""
        reason = parsed["brief_reason"] if schema_success else ""
        article = value_to_string(case.article)
        evidence_nonempty = bool(evidence)
        evidence_exact = evidence_nonempty and evidence in article
        evidence_ci = evidence_nonempty and evidence.lower() in article.lower()
        gold = value_to_string(case.gold)
        verifier_correct = bool(schema_success and exact_match(selected_value, gold))
        llama_correct = bool(exact_match(item["source_to_value"]["llama"], gold))
        oracle_available = any(
            bool(exact_match(value, gold)) for value in item["source_to_value"].values()
        )
        record = {
            "sample_index": value_to_string(case.sample_index),
            "docid": docid,
            "field": field,
            "article": article,
            "gold": gold,
            "candidate_A": item["candidates_by_position"]["A"],
            "candidate_B": item["candidates_by_position"]["B"],
            "candidate_C": item["candidates_by_position"]["C"],
            "source_A": item["position_to_source"]["A"],
            "source_B": item["position_to_source"]["B"],
            "source_C": item["position_to_source"]["C"],
            "position_to_source": item["position_to_source"],
            "selected_candidate": selected_position,
            "selected_source": selected_source,
            "selected_value": selected_value,
            "evidence_span": evidence,
            "brief_reason": reason,
            "evidence_exact_in_article": evidence_exact,
            "evidence_case_insensitive_in_article": evidence_ci,
            "raw_model_output": raw_output,
            "parse_success": parse_success,
            "schema_success": schema_success,
            "output_contains_markdown": "```" in raw_output,
            "verifier_correct": verifier_correct,
            "llama_fallback_correct": llama_correct,
            "oracle_candidate_available": oracle_available,
            "verifier_vs_llama_category": outcome_category(verifier_correct, llama_correct),
            "gold_used_for_verification": False,
            "extraction_adapter_loaded": False,
            "model_name": args.model_name,
            "random_seed": args.random_seed,
            "prompt_token_count": item["prompt_token_count"],
            "prompt_truncated": False,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "generation_seconds": elapsed,
            "verifier_prompt": item["prompt"],
            "prompt_metadata": {
                "input_fields": ["article", "field", "candidate_A", "candidate_B", "candidate_C"],
                "gold_field_present": False,
                "source_identity_fields_present": False,
                "prompt_sha256": hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest(),
            },
        }
        append_jsonl(raw_path, record)
        records.append(record)
        completed.add(record_key(docid, field))
        save_progress(records, output_dir)
        print(
            f"[{index}/{len(prepared)}] docid={docid} field={field} "
            f"selected={selected_position or 'INVALID'} source={selected_source or 'INVALID'} "
            f"schema={schema_success} evidence_exact={evidence_exact} seconds={elapsed:.2f}"
        )

    if len(records) != len(prepared):
        raise RuntimeError(f"Completed {len(records)} records; expected {len(prepared)}")
    validate_gold_after_generation(cases, predictions)
    records = sorted(records, key=lambda row: (int(row["sample_index"]), TASK2_FIELDS.index(row["field"])))
    save_progress(records, output_dir)
    summary = build_summary_outputs(records, output_dir, args)
    if args.strict_smoke_checks:
        validate_smoke(records, summary)
    completed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed_manifest.update(
        {
            "status": "complete",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "parse_success_count": summary["parse_success_count"],
            "schema_success_count": summary["schema_success_count"],
        }
    )
    manifest_path.write_text(
        json.dumps(completed_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
