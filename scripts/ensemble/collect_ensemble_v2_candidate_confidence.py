"""Collect raw extractor-model confidence for Ensemble V2 DEV disagreements.

This script does not select a candidate and does not tune a threshold.  For one
frozen LoRA extractor, it scores the existing Llama, Qwen, and Gemma candidate
strings for each of the 65 all-three-different SFT DEV field cases.

The primary score is the conditional log-probability of tokenizer tokens that
overlap the escaped content inside the candidate's JSON string literal.  Tokens
that overlap only JSON quotes or other syntax are excluded.  A token spanning a
quote/content boundary remains part of the content score and is flagged.  The
conditioning context is otherwise unchanged: the original zero-shot extraction
prompt (left-truncated exactly as in predict_lora_sft.py) followed by the
canonical seven-field JSON prefix up to the disputed value.  Earlier fields use
the scoring model's own saved predictions.  Gold is copied to the output only;
it is never used to construct model inputs.
"""

from __future__ import annotations

import os
import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args
from scripts.predict_lora_sft import (  # noqa: E402
    build_messages,
    get_input_device,
    load_model,
    load_tokenizer,
)
from scripts.ensemble.analyze_llama_qwen_gemma_majority_dev import (  # noqa: E402
    conservative_vote_normalize,
)
from src.evaluate import EVAL_FIELDS, value_to_string  # noqa: E402


EXPECTED_CASES = 65
EXPECTED_DEV_ROWS = 317
INVALID_DOCID = os.environ["FORCE_CASE_025"]
MODEL_ORDER = ["llama", "qwen", "gemma"]

DEFAULT_CASES = (
    "outputs/ensemble_llama_qwen_gemma/majority_v1_sft_dev/"
    "all_three_different_cases.csv"
)
DEFAULT_OUTPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/confidence_v2_sft_dev/"
    "raw_candidate_scores"
)

MODEL_SPECS = {
    "llama": {
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "adapter_path": (
            "outputs/llama3_1_8b_lora_sft/"
            "direct_json_v2_response_only_full_1epoch/final_adapter"
        ),
        "predictions": (
            "outputs/llama3_1_8b_lora_sft_eval/"
            "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
            "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_"
            "sft_dev_full_predictions.csv"
        ),
    },
    "qwen": {
        "base_model": "Qwen/Qwen2.5-7B-Instruct",
        "adapter_path": (
            "outputs/qwen2_5_7b_lora_sft/"
            "direct_json_v2_response_only_full_1epoch/final_adapter"
        ),
        "predictions": (
            "outputs/qwen2_5_7b_lora_sft_eval/"
            "direct_json_v2_response_only_full_1epoch_sft_dev/"
            "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_"
            "sft_dev_full_predictions.csv"
        ),
    },
    "gemma": {
        "base_model": "google/gemma-2-9b-it",
        "adapter_path": (
            "outputs/gemma2_9b_it_lora_sft/"
            "direct_json_v2_response_only_full_1epoch/final_adapter"
        ),
        "predictions": (
            "outputs/gemma2_9b_it_lora_sft_eval/"
            "direct_json_v2_response_only_full_1epoch_sft_dev/"
            "gemma2_9b_it_lora_sft_direct_json_v2_response_only_full_1epoch_"
            "sft_dev_full_predictions.csv"
        ),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", choices=MODEL_ORDER, required=True)
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-input-tokens", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    add_model_loading_args(parser)
    for model_name in MODEL_ORDER:
        parser.add_argument(
            f"--{model_name}-predictions",
            default=MODEL_SPECS[model_name]["predictions"],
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


def load_predictions(path: Path, model_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {model_name} DEV predictions: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    require_columns(
        frame,
        ["sample_index", "docid", "text", *EVAL_FIELDS, *(f"gold_{f}" for f in EVAL_FIELDS)],
        f"{model_name} predictions",
    )
    if len(frame) != EXPECTED_DEV_ROWS or frame["docid"].nunique() != EXPECTED_DEV_ROWS:
        raise ValueError(
            f"{model_name} predictions have rows={len(frame)}, unique_docids="
            f"{frame['docid'].nunique()}; expected {EXPECTED_DEV_ROWS} of each"
        )
    if frame["docid"].duplicated().any():
        raise ValueError(f"{model_name} predictions contain duplicate docids")
    return frame


def load_and_validate_inputs(
    cases_path: Path,
    prediction_paths: dict[str, Path],
    limit: int | None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    if not cases_path.is_file():
        raise FileNotFoundError(f"Missing all-three-different DEV cases: {cases_path}")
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
        "all-three-different cases",
    )
    if len(cases) != EXPECTED_CASES:
        raise ValueError(f"Found {len(cases)} cases; expected exactly {EXPECTED_CASES}")
    if cases[["docid", "field"]].duplicated().any():
        raise ValueError("The disagreement artifact contains duplicate docid/field cases")
    if not set(cases["field"]).issubset(set(EVAL_FIELDS)):
        unexpected = sorted(set(cases["field"]) - set(EVAL_FIELDS))
        raise ValueError(f"Unexpected fields in disagreement artifact: {unexpected}")
    if INVALID_DOCID in set(cases["docid"]):
        raise ValueError(f"Invalid docid {INVALID_DOCID} must not enter confidence scoring")

    predictions = {
        name: load_predictions(path, name) for name, path in prediction_paths.items()
    }
    anchor = predictions["llama"]
    for model_name in MODEL_ORDER[1:]:
        other = predictions[model_name]
        if other["docid"].tolist() != anchor["docid"].tolist():
            raise ValueError(f"{model_name} DEV docids/order differ from Llama")
        if other["sample_index"].tolist() != anchor["sample_index"].tolist():
            raise ValueError(f"{model_name} DEV sample_index/order differ from Llama")
        if other["text"].tolist() != anchor["text"].tolist():
            raise ValueError(f"{model_name} DEV article text/order differ from Llama")
        for field in EVAL_FIELDS:
            gold_column = f"gold_{field}"
            if other[gold_column].tolist() != anchor[gold_column].tolist():
                raise ValueError(f"{model_name} DEV gold differs from Llama for {field}")

    indexes = {name: frame.set_index("docid", drop=False) for name, frame in predictions.items()}
    for row in cases.itertuples(index=False):
        docid = value_to_string(row.docid)
        field = value_to_string(row.field)
        for model_name in MODEL_ORDER:
            if docid not in indexes[model_name].index:
                raise ValueError(f"{model_name} predictions do not contain docid={docid}")
            expected = value_to_string(getattr(row, f"{model_name}_candidate"))
            actual = value_to_string(indexes[model_name].loc[docid, field])
            if actual != expected:
                raise ValueError(
                    f"Candidate mismatch for docid={docid} field={field} model={model_name}: "
                    f"cases={expected!r}, predictions={actual!r}"
                )
        normalized_candidates = {
            conservative_vote_normalize(getattr(row, f"{name}_candidate"))
            for name in MODEL_ORDER
        }
        if len(normalized_candidates) != 3:
            raise ValueError(
                f"Case is not all-three-different under the V1 normalization: "
                f"docid={docid} field={field}"
            )
        articles = {value_to_string(indexes[name].loc[docid, "text"]) for name in MODEL_ORDER}
        if len(articles) != 1:
            raise ValueError(f"Article text differs across models for docid={docid}")
        gold_values = {
            value_to_string(indexes[name].loc[docid, f"gold_{field}"])
            for name in MODEL_ORDER
        }
        if gold_values != {value_to_string(row.gold)}:
            raise ValueError(f"Gold differs across artifacts for docid={docid} field={field}")

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        cases = cases.head(limit).copy()
    return cases, predictions


def build_scoring_fragment(
    values: dict[str, str], focus_field: str, candidate: str
) -> tuple[str, int, int]:
    """Build JSON through the focused value and return its exact literal span."""
    lines = ["{"]
    for field in EVAL_FIELDS:
        key = json.dumps(field, ensure_ascii=False)
        if field == focus_field:
            literal = json.dumps(value_to_string(candidate), ensure_ascii=False)
            line_prefix = f"  {key}: "
            before = "\n".join([*lines, line_prefix])
            literal_start = len(before)
            fragment = before + literal
            return fragment, literal_start, literal_start + len(literal)
        value = json.dumps(value_to_string(values[field]), ensure_ascii=False)
        lines.append(f"  {key}: {value},")
    raise ValueError(f"Unsupported focus field: {focus_field}")


def build_prompt_ids(tokenizer: Any, article: str, max_input_tokens: int) -> tuple[list[int], int]:
    messages = build_messages(article)
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors=None,
    )
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    original_length = len(ids)
    if original_length > max_input_tokens:
        ids = ids[-max_input_tokens:]
    return [int(token_id) for token_id in ids], original_length


def score_candidate(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    own_values: dict[str, str],
    focus_field: str,
    candidate: str,
) -> dict[str, Any]:
    import torch

    fragment, literal_start, literal_end = build_scoring_fragment(
        own_values, focus_field, candidate
    )
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(
            "Exact candidate offsets require the fast tokenizer used by the prediction pipeline"
        )
    encoded = tokenizer(
        fragment,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    fragment_ids = [int(token_id) for token_id in encoded["input_ids"]]
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    if len(fragment_ids) != len(offsets):
        raise RuntimeError("Tokenizer IDs and offsets differ in length")
    decoded_fragment = tokenizer.decode(
        fragment_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if decoded_fragment != fragment:
        raise RuntimeError(
            "Tokenizer fragment round-trip changed the canonical JSON response. "
            f"Expected {fragment!r}, decoded {decoded_fragment!r}"
        )
    literal_fragment_indices = [
        index
        for index, (start, end) in enumerate(offsets)
        if end > start and end > literal_start and start < literal_end
    ]
    content_start = literal_start + 1
    content_end = literal_end - 1
    if content_end <= content_start:
        raise RuntimeError(
            f"Candidate has no JSON string content to score: {candidate!r}"
        )
    content_fragment_indices = [
        index
        for index, (start, end) in enumerate(offsets)
        if end > start and end > content_start and start < content_end
    ]
    if not literal_fragment_indices or not content_fragment_indices:
        raise RuntimeError(f"Candidate produced zero scoreable content tokens: {candidate!r}")

    full_ids = prompt_ids + fragment_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=get_input_device(model))
    attention_mask = torch.ones_like(input_ids)
    started_at = time.perf_counter()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    elapsed_seconds = time.perf_counter() - started_at

    token_rows: list[dict[str, Any]] = []
    content_index_lookup = {
        fragment_index: content_index
        for content_index, fragment_index in enumerate(content_fragment_indices)
    }
    for literal_token_index, fragment_index in enumerate(literal_fragment_indices):
        target_id = fragment_ids[fragment_index]
        sequence_index = len(prompt_ids) + fragment_index
        prediction_position = sequence_index - 1
        logits = outputs.logits[0, prediction_position, :].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        top_values, top_ids = torch.topk(log_probs, k=2)
        target_logprob = float(log_probs[target_id].item())
        top1_logprob = float(top_values[0].item())
        top2_logprob = float(top_values[1].item())
        top1_id = int(top_ids[0].item())
        top2_id = int(top_ids[1].item())
        token_entropy = float((-(log_probs.exp() * log_probs)).sum().item())
        target_rank = int((log_probs > target_logprob).sum().item()) + 1
        char_start, char_end = offsets[fragment_index]
        overlaps_content = fragment_index in content_index_lookup
        overlaps_opening_quote = char_end > literal_start and char_start < content_start
        overlaps_closing_quote = char_end > content_end and char_start < literal_end
        token_rows.append(
            {
                "candidate_literal_token_index": literal_token_index,
                "candidate_content_token_index": (
                    content_index_lookup[fragment_index] if overlaps_content else None
                ),
                "response_fragment_token_index": fragment_index,
                "sequence_token_index": sequence_index,
                "token_id": target_id,
                "token_string": tokenizer.convert_ids_to_tokens(target_id),
                "decoded_token": tokenizer.decode([target_id], skip_special_tokens=False),
                "response_fragment_char_start": char_start,
                "response_fragment_char_end": char_end,
                "token_text_from_fragment": fragment[char_start:char_end],
                "candidate_literal_char_start": literal_start,
                "candidate_literal_char_end": literal_end,
                "candidate_content_char_start": content_start,
                "candidate_content_char_end": content_end,
                "overlaps_candidate_content": overlaps_content,
                "overlaps_opening_quote": overlaps_opening_quote,
                "overlaps_closing_quote": overlaps_closing_quote,
                "content_boundary_overlap": overlaps_content
                and (char_start < content_start or char_end > content_end),
                "structural_only": not overlaps_content,
                "log_probability": target_logprob,
                "probability": math.exp(target_logprob),
                "top1_token_id": top1_id,
                "top1_token_string": tokenizer.convert_ids_to_tokens(top1_id),
                "top1_log_probability": top1_logprob,
                "top2_token_id": top2_id,
                "top2_token_string": tokenizer.convert_ids_to_tokens(top2_id),
                "top2_log_probability": top2_logprob,
                "top1_minus_top2_margin": top1_logprob - top2_logprob,
                "target_minus_top1_logprob": target_logprob - top1_logprob,
                "target_is_top1": target_id == top1_id,
                "target_token_rank": target_rank,
                "token_entropy": token_entropy,
            }
        )

    del outputs
    literal_logprobs = [row["log_probability"] for row in token_rows]
    content_rows = [row for row in token_rows if row["overlaps_candidate_content"]]
    content_logprobs = [row["log_probability"] for row in content_rows]
    content_entropies = [row["token_entropy"] for row in content_rows]
    opening_quote_rows = [row for row in token_rows if row["overlaps_opening_quote"]]
    closing_quote_rows = [row for row in token_rows if row["overlaps_closing_quote"]]
    closing_quote_reliable = (
        len(closing_quote_rows) == 1
        and closing_quote_rows[0]["response_fragment_char_start"] == content_end
        and closing_quote_rows[0]["response_fragment_char_end"] == literal_end
        and not closing_quote_rows[0]["overlaps_candidate_content"]
    )
    closing_quote_row = closing_quote_rows[0] if closing_quote_reliable else None
    return {
        "candidate_json_literal": fragment[literal_start:literal_end],
        "candidate_literal_char_start": literal_start,
        "candidate_literal_char_end": literal_end,
        "candidate_content_char_start": content_start,
        "candidate_content_char_end": content_end,
        "scoring_response_fragment": fragment,
        "response_fragment_token_count": len(fragment_ids),
        "candidate_literal_token_count": len(literal_fragment_indices),
        "candidate_literal_sum_logprob": sum(literal_logprobs),
        "candidate_literal_mean_logprob": sum(literal_logprobs) / len(literal_logprobs),
        "candidate_content_token_count": len(content_rows),
        "candidate_content_sum_logprob": sum(content_logprobs),
        "candidate_content_mean_logprob": sum(content_logprobs) / len(content_logprobs),
        "candidate_content_geometric_mean_probability": math.exp(
            sum(content_logprobs) / len(content_logprobs)
        ),
        "candidate_content_min_logprob": min(content_logprobs),
        "candidate_content_max_logprob": max(content_logprobs),
        "mean_content_position_entropy": sum(content_entropies) / len(content_entropies),
        "content_target_top1_token_fraction": (
            sum(bool(row["target_is_top1"]) for row in content_rows) / len(content_rows)
        ),
        "content_boundary_overlap_count": sum(
            bool(row["content_boundary_overlap"]) for row in content_rows
        ),
        "opening_quote_boundary_token_count": len(opening_quote_rows),
        "opening_quote_boundary_tokens": opening_quote_rows,
        "closing_quote_boundary_token_count": len(closing_quote_rows),
        "closing_quote_identified_reliably": closing_quote_reliable,
        "closing_quote_logprob": (
            closing_quote_row["log_probability"] if closing_quote_row else None
        ),
        "closing_quote_rank": (
            closing_quote_row["target_token_rank"] if closing_quote_row else None
        ),
        "closing_quote_is_top1": (
            closing_quote_row["target_is_top1"] if closing_quote_row else None
        ),
        "closing_quote_boundary_tokens": closing_quote_rows,
        "sequence_token_count": len(full_ids),
        "forward_seconds": elapsed_seconds,
        "tokens": token_rows,
    }


def record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        value_to_string(record["docid"]),
        value_to_string(record["field"]),
        value_to_string(record["candidate_source"]),
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    keys = [record_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate confidence records in {path}")
    return rows


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def flatten_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    excluded = {
        "tokens",
        "scoring_response_fragment",
        "article",
        "opening_quote_boundary_tokens",
        "closing_quote_boundary_tokens",
    }
    rows = [{key: value for key, value in record.items() if key not in excluded} for record in records]
    return pd.DataFrame(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.max_input_tokens != 3072:
        raise ValueError("This controlled experiment requires --max-input-tokens 3072")
    if args.max_new_tokens != 256:
        raise ValueError("This controlled experiment requires --max-new-tokens 256")

    cases_path = resolve_path(args.cases)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = {
        name: resolve_path(getattr(args, f"{name}_predictions")) for name in MODEL_ORDER
    }
    cases, predictions = load_and_validate_inputs(cases_path, prediction_paths, args.limit)

    spec = MODEL_SPECS[args.scorer]
    adapter_path = resolve_path(spec["adapter_path"])
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing frozen {args.scorer} adapter: {adapter_path}")

    records_path = output_dir / f"{args.scorer}_candidate_token_scores.jsonl"
    summary_csv = output_dir / f"{args.scorer}_candidate_score_summary.csv"
    manifest_path = output_dir / f"{args.scorer}_collection_manifest.json"
    expected_manifest_controls = {
        "model_revision": args.model_revision,
        "scorer": args.scorer,
        "base_model": spec["base_model"],
        "adapter_path": str(adapter_path),
        "cases_path": str(cases_path),
        "cases_sha256": file_sha256(cases_path),
        "prediction_paths": {name: str(path) for name, path in prediction_paths.items()},
        "prediction_sha256": {
            name: file_sha256(path) for name, path in prediction_paths.items()
        },
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "selected_case_count": len(cases),
        "candidate_sources": MODEL_ORDER,
        "official_validation_used": False,
        "gold_used_for_scoring": False,
        "selection_or_threshold_tuning_performed": False,
        "score_definition": (
            "Primary confidence is the autoregressive conditional log-probability of "
            "tokenizer tokens overlapping the escaped content inside the candidate JSON "
            "string. Quote-only/structural-only tokens are excluded. A token crossing "
            "from a quote into candidate content remains included and is flagged. The "
            "original zero-shot prompt is left-truncated to 3072 tokens; preceding JSON "
            "fields use the scorer's own saved predictions. Literal-level and quote "
            "diagnostics remain separate from the primary content score."
        ),
    }
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, expected in expected_manifest_controls.items():
            if existing_manifest.get(key) != expected:
                raise ValueError(
                    f"Refusing incompatible resume: manifest {key}="
                    f"{existing_manifest.get(key)!r}, expected {expected!r}"
                )
    elif records_path.exists() and args.resume:
        raise ValueError(f"Cannot resume {records_path} without its manifest")

    if not args.resume:
        records_path.unlink(missing_ok=True)
        summary_csv.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
    write_json(
        manifest_path,
        {**expected_manifest_controls, "started_at": datetime.now().isoformat(timespec="seconds")},
    )

    records = read_jsonl(records_path) if args.resume else []
    completed = {record_key(record) for record in records}
    scorer_index = predictions[args.scorer].set_index("docid", drop=False)
    all_indexes = {
        name: predictions[name].set_index("docid", drop=False) for name in MODEL_ORDER
    }

    print(f"Scorer: {args.scorer}")
    print(f"Base model: {spec['base_model']}")
    print(f"Adapter: {adapter_path}")
    print(f"SFT DEV all-three-different cases: {len(cases)}")
    print(f"Expected candidate scores: {len(cases) * len(MODEL_ORDER)}")
    print(f"Already complete: {len(completed)}")
    print("Gold is retained for later evaluation but is not passed to the model.")

    tokenizer = load_tokenizer(spec["base_model"], adapter_path, args.trust_remote_code, args.model_revision)
    model = load_model(spec["base_model"], adapter_path, args.trust_remote_code, args.model_revision)

    for case_number, case in enumerate(cases.itertuples(index=False), start=1):
        docid = value_to_string(case.docid)
        field = value_to_string(case.field)
        article = value_to_string(scorer_index.loc[docid, "text"])
        own_values = {
            output_field: value_to_string(scorer_index.loc[docid, output_field])
            for output_field in EVAL_FIELDS
        }
        prompt_ids, original_prompt_tokens = build_prompt_ids(
            tokenizer, article, args.max_input_tokens
        )
        for candidate_source in MODEL_ORDER:
            key = (docid, field, candidate_source)
            if key in completed:
                continue
            candidate = value_to_string(all_indexes[candidate_source].loc[docid, field])
            scored = score_candidate(
                model=model,
                tokenizer=tokenizer,
                prompt_ids=prompt_ids,
                own_values=own_values,
                focus_field=field,
                candidate=candidate,
            )
            record = {
                "scoring_model": args.scorer,
                "base_model": spec["base_model"],
                "adapter_path": str(adapter_path),
                "sample_index": value_to_string(case.sample_index),
                "docid": docid,
                "field": field,
                "candidate_source": candidate_source,
                "candidate_value": candidate,
                "llama_candidate": value_to_string(case.llama_candidate),
                "qwen_candidate": value_to_string(case.qwen_candidate),
                "gemma_candidate": value_to_string(case.gemma_candidate),
                "gold": value_to_string(case.gold),
                "article": article,
                "gold_used_for_scoring": False,
                "prompt_mode": "zero_shot",
                "do_sample": False,
                "max_new_tokens": args.max_new_tokens,
                "max_input_tokens": args.max_input_tokens,
                "prompt_token_count_before_truncation": original_prompt_tokens,
                "prompt_token_count_after_truncation": len(prompt_ids),
                "prompt_left_truncated": original_prompt_tokens > len(prompt_ids),
                **scored,
            }
            append_jsonl(records_path, record)
            records.append(record)
            completed.add(key)
            flatten_records(records).to_csv(summary_csv, index=False, encoding="utf-8")
            print(
                f"[{case_number}/{len(cases)}] docid={docid} field={field} "
                f"candidate_source={candidate_source}\n"
                f"  candidate_value={candidate!r}\n"
                f"  literal_token_count={scored['candidate_literal_token_count']}\n"
                f"  content_token_count={scored['candidate_content_token_count']}\n"
                f"  content_tokens="
                f"{[row['token_string'] for row in scored['tokens'] if row['overlaps_candidate_content']]}\n"
                f"  content_mean_logprob={scored['candidate_content_mean_logprob']:.6f}\n"
                f"  closing_quote_logprob={scored['closing_quote_logprob']}\n"
                f"  closing_quote_rank={scored['closing_quote_rank']}\n"
                f"  closing_quote_is_top1={scored['closing_quote_is_top1']}\n"
                f"  closing_quote_identified_reliably="
                f"{scored['closing_quote_identified_reliably']}\n"
                f"  content_boundary_overlap_count="
                f"{scored['content_boundary_overlap_count']}"
            )

    expected_count = len(cases) * len(MODEL_ORDER)
    if len(records) != expected_count:
        raise RuntimeError(f"Collected {len(records)} records; expected {expected_count}")
    flatten_records(records).sort_values(
        ["sample_index", "field", "candidate_source"]
    ).to_csv(summary_csv, index=False, encoding="utf-8")
    completed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed_manifest.update(
        {
            "status": "complete",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "candidate_score_count": len(records),
            "token_score_count": sum(len(record["tokens"]) for record in records),
            "summary_csv": str(summary_csv),
            "token_jsonl": str(records_path),
        }
    )
    write_json(manifest_path, completed_manifest)
    print(f"Completed raw confidence collection for scorer={args.scorer}: {summary_csv}")


if __name__ == "__main__":
    main()
