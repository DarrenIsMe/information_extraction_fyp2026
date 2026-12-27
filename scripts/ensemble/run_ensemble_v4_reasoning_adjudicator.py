"""Run the frozen Qwen V4 structured adjudicator on 65 SFT DEV disagreements."""

from __future__ import annotations

import argparse
import hashlib
import json
import string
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
from scripts.ensemble.analyze_llama_qwen_gemma_majority_dev import (  # noqa: E402
    conservative_vote_normalize,
)
from scripts.ensemble.run_ensemble_v3_evidence_verifier import (  # noqa: E402
    DEFAULT_CASES,
    EXPECTED_CANDIDATE_UNAVAILABLE,
    EXPECTED_CASES,
    EXPECTED_DEV_ROWS,
    EXPECTED_LLAMA_CORRECT,
    EXPECTED_ORACLE_AVAILABLE,
    INVALID_DOCID,
    MODEL_NAME,
    MODEL_ORDER,
    POSITION_LABELS,
    PREDICTION_PATHS,
    TASK2_FIELDS,
    append_jsonl,
    file_sha256,
    generate,
    load_base_model,
    load_tokenizer,
    prompt_input_ids,
    read_jsonl,
    record_key,
    require_columns,
    resolve_path,
)
from src.evaluate import EVAL_FIELDS, exact_match, value_to_string  # noqa: E402


EXPECTED_V3_CORRECT = 15
VERDICTS = ["supported", "partially_supported", "unsupported"]
OUTPUT_KEYS = [
    "candidate_A_verdict",
    "candidate_A_evidence",
    "candidate_A_assessment",
    "candidate_B_verdict",
    "candidate_B_evidence",
    "candidate_B_assessment",
    "candidate_C_verdict",
    "candidate_C_evidence",
    "candidate_C_assessment",
    "selected_candidate",
    "final_evidence_span",
    "brief_reason",
]
DEFAULT_V3_PREDICTIONS = (
    "outputs/ensemble_llama_qwen_gemma/evidence_verifier_v3_sft_dev/"
    "verifier_predictions.csv"
)
DEFAULT_PROMPT = "prompts/qwen_reasoning_adjudicator_v4.txt"
DEFAULT_OUTPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/reasoning_adjudicator_v4_sft_dev"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--v3-predictions", default=DEFAULT_V3_PREDICTIONS)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--max-input-tokens", type=int, default=32000)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--reference-manifest", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-smoke-checks", action="store_true")
    add_model_loading_args(parser)
    for model_name in MODEL_ORDER:
        parser.add_argument(
            f"--{model_name}-predictions", default=PREDICTION_PATHS[model_name]
        )
    return parser.parse_args()


def read_columns(path: Path, columns: list[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    header = pd.read_csv(path, nrows=0)
    require_columns(header, columns, label)
    return pd.read_csv(
        path,
        usecols=columns,
        dtype=str,
        keep_default_na=False,
    )


def frame_sha256(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_bool(value: Any, label: str) -> bool:
    normalized = value_to_string(value).strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Cannot parse {label} as boolean: {value!r}")


def load_extractor_without_gold(path: Path, model_name: str) -> pd.DataFrame:
    columns = [
        "sample_index",
        "docid",
        "text",
        "parse_success",
        "schema_success",
        *EVAL_FIELDS,
    ]
    frame = read_columns(path, columns, f"{model_name} SFT DEV predictions")
    if len(frame) != EXPECTED_DEV_ROWS or frame["docid"].nunique() != EXPECTED_DEV_ROWS:
        raise ValueError(
            f"{model_name} has rows={len(frame)}, unique_docids={frame['docid'].nunique()}; "
            f"expected {EXPECTED_DEV_ROWS}"
        )
    if frame["docid"].duplicated().any():
        raise ValueError(f"{model_name} contains duplicate docids")
    return frame


def load_preflight_inputs(
    cases_path: Path,
    v3_path: Path,
    prediction_paths: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Load only non-gold columns before generation."""
    case_columns = [
        "sample_index",
        "docid",
        "field",
        "llama_candidate",
        "qwen_candidate",
        "gemma_candidate",
    ]
    cases = read_columns(cases_path, case_columns, "V1 disagreement cases")
    if len(cases) != EXPECTED_CASES:
        raise ValueError(f"Found {len(cases)} V1 cases; expected {EXPECTED_CASES}")
    if cases[["docid", "field"]].duplicated().any():
        raise ValueError("V1 cases contain duplicate docid/field pairs")
    if INVALID_DOCID in set(cases["docid"]):
        raise ValueError(f"Invalid docid {INVALID_DOCID} must not enter V4")
    unexpected_fields = sorted(set(cases["field"]) - set(TASK2_FIELDS))
    if unexpected_fields:
        raise ValueError(f"V4 contains non-Task-2 fields: {unexpected_fields}")

    v3_columns = [
        "sample_index",
        "docid",
        "field",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
        "parse_success",
        "schema_success",
        "gold_used_for_verification",
        "extraction_adapter_loaded",
        "model_name",
    ]
    v3 = read_columns(v3_path, v3_columns, "completed V3 predictions")
    if len(v3) != EXPECTED_CASES or v3[["docid", "field"]].duplicated().any():
        raise ValueError("V3 must contain exactly 65 unique docid/field mappings")
    if list(zip(v3["docid"], v3["field"])) != list(
        zip(cases["docid"], cases["field"])
    ):
        raise ValueError("V3 case membership/order differs from the V1 65-case artifact")
    if any(not parse_bool(value, "V3 parse_success") for value in v3["parse_success"]):
        raise ValueError("A completed V3 row did not parse")
    if any(not parse_bool(value, "V3 schema_success") for value in v3["schema_success"]):
        raise ValueError("A completed V3 row failed its schema")
    if any(
        parse_bool(value, "V3 gold_used_for_verification")
        for value in v3["gold_used_for_verification"]
    ):
        raise ValueError("A V3 row claims gold was used during verification")
    if any(
        parse_bool(value, "V3 extraction_adapter_loaded")
        for value in v3["extraction_adapter_loaded"]
    ):
        raise ValueError("A V3 row claims an extraction adapter was loaded")
    if set(v3["model_name"]) != {MODEL_NAME}:
        raise ValueError(f"V3 was not produced solely by {MODEL_NAME}")

    predictions = {
        name: load_extractor_without_gold(path, name)
        for name, path in prediction_paths.items()
    }
    anchor = predictions["llama"]
    for model_name in MODEL_ORDER[1:]:
        other = predictions[model_name]
        for column in ["docid", "sample_index", "text"]:
            if other[column].tolist() != anchor[column].tolist():
                raise ValueError(f"{model_name} {column}/order differs from Llama")

    indexes = {
        name: frame.set_index("docid", drop=False) for name, frame in predictions.items()
    }
    v3_index = v3.set_index(["docid", "field"], drop=False)
    articles: list[str] = []
    positional_values = {position: [] for position in POSITION_LABELS}
    positional_sources = {position: [] for position in POSITION_LABELS}
    for row in cases.itertuples(index=False):
        docid = value_to_string(row.docid)
        field = value_to_string(row.field)
        if docid not in indexes["llama"].index:
            raise ValueError(f"V4 docid={docid} is absent from extractor predictions")
        article_values = {
            value_to_string(indexes[name].loc[docid, "text"]) for name in MODEL_ORDER
        }
        if len(article_values) != 1 or not next(iter(article_values)).strip():
            raise ValueError(f"Missing or inconsistent full article for docid={docid}")
        articles.append(next(iter(article_values)))

        source_values: dict[str, str] = {}
        for name in MODEL_ORDER:
            if not (
                parse_bool(indexes[name].loc[docid, "parse_success"], "parse_success")
                and parse_bool(indexes[name].loc[docid, "schema_success"], "schema_success")
            ):
                raise ValueError(
                    f"Invalid frozen extractor output: docid={docid} model={name}"
                )
            artifact_value = value_to_string(indexes[name].loc[docid, field])
            case_value = value_to_string(getattr(row, f"{name}_candidate"))
            if artifact_value != case_value:
                raise ValueError(
                    f"Frozen candidate mismatch: docid={docid} field={field} model={name}"
                )
            source_values[name] = artifact_value
        if len({conservative_vote_normalize(value) for value in source_values.values()}) != 3:
            raise ValueError(
                f"Candidates are not three-way different: docid={docid} field={field}"
            )

        v3_row = v3_index.loc[(docid, field)]
        if value_to_string(v3_row["sample_index"]) != value_to_string(row.sample_index):
            raise ValueError(f"V3 sample_index mismatch: docid={docid} field={field}")
        mapping = {
            position: value_to_string(v3_row[f"source_{position}"])
            for position in POSITION_LABELS
        }
        if set(mapping.values()) != set(MODEL_ORDER):
            raise ValueError(f"Invalid V3 A/B/C source mapping: docid={docid} field={field}")
        for position in POSITION_LABELS:
            source = mapping[position]
            v3_candidate = value_to_string(v3_row[f"candidate_{position}"])
            if v3_candidate != source_values[source]:
                raise ValueError(
                    f"V3 mapping/candidate mismatch: docid={docid} field={field} "
                    f"position={position}"
                )
            positional_sources[position].append(source)
            positional_values[position].append(v3_candidate)

    cases = cases.copy()
    cases["article"] = articles
    for position in POSITION_LABELS:
        cases[f"candidate_{position}"] = positional_values[position]
        cases[f"source_{position}"] = positional_sources[position]
    return cases, v3, predictions


def load_prompt(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing V4 prompt: {path}")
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
    forbidden = [
        "llama candidate",
        "qwen candidate",
        "gemma candidate",
        "source_a",
        "source_b",
        "source_c",
        "gold answer",
        "gold label",
        "confidence score",
        "v1 result",
        "v2 result",
        "v3 result",
    ]
    present = [text for text in forbidden if text in lowered]
    if present:
        raise ValueError(f"Prompt leaks forbidden identity/evaluation phrases: {present}")
    return template


def render_prompt(
    template: str,
    article: str,
    field: str,
    candidates_by_position: dict[str, str],
) -> str:
    """The signature deliberately excludes gold, sources, and previous results."""
    return template.format(
        article=article,
        field_name=field,
        candidate_A=candidates_by_position["A"],
        candidate_B=candidates_by_position["B"],
        candidate_C=candidates_by_position["C"],
    )


def parse_strict_json(raw_output: str) -> tuple[dict[str, Any] | None, bool, bool]:
    try:
        parsed = json.loads(raw_output.strip())
    except (json.JSONDecodeError, TypeError):
        return None, False, False
    if not isinstance(parsed, dict):
        return None, False, False
    schema_success = (
        set(parsed.keys()) == set(OUTPUT_KEYS)
        and all(isinstance(parsed.get(key), str) for key in OUTPUT_KEYS)
        and all(
            parsed.get(f"candidate_{position}_verdict") in VERDICTS
            for position in POSITION_LABELS
        )
        and all(
            bool(parsed.get(f"candidate_{position}_assessment", "").strip())
            for position in POSITION_LABELS
        )
        and parsed.get("selected_candidate") in POSITION_LABELS
        and bool(parsed.get("brief_reason", "").strip())
    )
    return parsed, True, schema_success


def evidence_diagnostics(evidence: str, article: str) -> tuple[bool, bool]:
    nonempty = bool(evidence)
    return (
        bool(nonempty and evidence in article),
        bool(nonempty and evidence.lower() in article.lower()),
    )


def generation_record(
    item: dict[str, Any],
    raw_output: str,
    elapsed: float,
    model_name: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    case = item["case"]
    parsed, parse_success, schema_success = parse_strict_json(raw_output)
    values = {
        key: parsed[key] if schema_success else ""
        for key in OUTPUT_KEYS
    }
    article = value_to_string(case.article)
    diagnostics: dict[str, Any] = {}
    for position in POSITION_LABELS:
        evidence = values[f"candidate_{position}_evidence"]
        exact, case_insensitive = evidence_diagnostics(evidence, article)
        diagnostics[f"candidate_{position}_evidence_exact_in_article"] = exact
        diagnostics[f"candidate_{position}_evidence_case_insensitive_in_article"] = (
            case_insensitive
        )
    final_exact, final_ci = evidence_diagnostics(values["final_evidence_span"], article)
    diagnostics["final_evidence_exact_in_article"] = final_exact
    diagnostics["final_evidence_case_insensitive_in_article"] = final_ci
    mapping = {
        position: value_to_string(getattr(case, f"source_{position}"))
        for position in POSITION_LABELS
    }
    return {
        "sample_index": value_to_string(case.sample_index),
        "docid": value_to_string(case.docid),
        "field": value_to_string(case.field),
        "article": article,
        **{
            f"candidate_{position}": value_to_string(
                getattr(case, f"candidate_{position}")
            )
            for position in POSITION_LABELS
        },
        **{f"source_{position}": mapping[position] for position in POSITION_LABELS},
        "position_to_source": mapping,
        **values,
        **diagnostics,
        "raw_model_output": raw_output,
        "parse_success": parse_success,
        "schema_success": schema_success,
        "output_contains_markdown": "```" in raw_output,
        "candidate_mapping_matches_v3": True,
        "gold_used_for_verification": False,
        "extraction_adapter_loaded": False,
        "structured_reasoning_used": True,
        "unrestricted_chain_of_thought_requested": False,
        "model_name": model_name,
        "prompt_token_count": item["prompt_token_count"],
        "prompt_truncated": False,
        "full_article_retained": True,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "generation_seconds": elapsed,
        "verifier_prompt": item["prompt"],
        "prompt_metadata": {
            "input_fields": [
                "article",
                "field",
                "candidate_A",
                "candidate_B",
                "candidate_C",
            ],
            "gold_field_present": False,
            "source_identity_fields_present": False,
            "previous_result_fields_present": False,
            "mapping_loaded_from_v3": True,
            "prompt_sha256": hashlib.sha256(
                item["prompt"].encode("utf-8")
            ).hexdigest(),
        },
    }


def enrich_after_generation(
    records: list[dict[str, Any]],
    cases_path: Path,
    v3_path: Path,
    prediction_paths: dict[str, Path],
) -> list[dict[str, Any]]:
    """Load gold and previous selections only after every V4 generation exists."""
    gold_cases = read_columns(
        cases_path,
        ["docid", "field", "gold"],
        "post-generation V1 case gold",
    ).set_index(["docid", "field"], drop=False)
    extractor_gold = {
        name: read_columns(
            path,
            ["docid", *(f"gold_{field}" for field in EVAL_FIELDS)],
            f"post-generation {name} gold",
        ).set_index("docid", drop=False)
        for name, path in prediction_paths.items()
    }
    v3_columns = [
        "docid",
        "field",
        "gold",
        "selected_candidate",
        "selected_source",
        "selected_value",
        "verifier_correct",
    ]
    v3_eval = read_columns(
        v3_path, v3_columns, "post-generation V3 evaluation columns"
    ).set_index(["docid", "field"], drop=False)

    enriched: list[dict[str, Any]] = []
    for raw in records:
        key = record_key(raw["docid"], raw["field"])
        if key not in gold_cases.index or key not in v3_eval.index:
            raise ValueError(f"Post-generation evaluation key is missing: {key}")
        docid, field = key
        gold = value_to_string(gold_cases.loc[key, "gold"])
        artifact_golds = {
            value_to_string(extractor_gold[name].loc[docid, f"gold_{field}"])
            for name in MODEL_ORDER
        }
        if artifact_golds != {gold}:
            raise ValueError(f"Gold differs across frozen artifacts: {key}")
        v3_row = v3_eval.loc[key]
        if value_to_string(v3_row["gold"]) != gold:
            raise ValueError(f"V3 gold differs from V1/extractors: {key}")

        selected_position = value_to_string(raw["selected_candidate"])
        selected_source = (
            value_to_string(raw[f"source_{selected_position}"])
            if selected_position in POSITION_LABELS
            else ""
        )
        selected_value = (
            value_to_string(raw[f"candidate_{selected_position}"])
            if selected_position in POSITION_LABELS
            else ""
        )
        v4_correct = bool(raw["schema_success"] and exact_match(selected_value, gold))
        llama_value = next(
            value_to_string(raw[f"candidate_{position}"])
            for position in POSITION_LABELS
            if raw[f"source_{position}"] == "llama"
        )
        llama_correct = bool(exact_match(llama_value, gold))
        oracle_available = any(
            bool(exact_match(raw[f"candidate_{position}"], gold))
            for position in POSITION_LABELS
        )
        v3_selected_value = value_to_string(v3_row["selected_value"])
        v3_correct = bool(exact_match(v3_selected_value, gold))
        if parse_bool(v3_row["verifier_correct"], "V3 verifier_correct") != v3_correct:
            raise ValueError(f"Stored V3 correctness is inconsistent: {key}")
        enriched.append(
            {
                **raw,
                "gold": gold,
                "selected_source": selected_source,
                "selected_value": selected_value,
                "verifier_correct": v4_correct,
                "llama_fallback_correct": llama_correct,
                "oracle_candidate_available": oracle_available,
                "v3_selected_candidate": value_to_string(v3_row["selected_candidate"]),
                "v3_selected_source": value_to_string(v3_row["selected_source"]),
                "v3_selected_value": v3_selected_value,
                "v3_verifier_correct": v3_correct,
                "v4_vs_v3_category": comparison_category(v4_correct, v3_correct, "v3"),
                "v4_vs_llama_category": comparison_category(
                    v4_correct, llama_correct, "llama"
                ),
            }
        )

    if len(enriched) == EXPECTED_CASES:
        llama_count = sum(row["llama_fallback_correct"] for row in enriched)
        oracle_count = sum(row["oracle_candidate_available"] for row in enriched)
        v3_count = sum(row["v3_verifier_correct"] for row in enriched)
        if llama_count != EXPECTED_LLAMA_CORRECT:
            raise RuntimeError(
                f"Llama fallback correct={llama_count}; expected {EXPECTED_LLAMA_CORRECT}"
            )
        if oracle_count != EXPECTED_ORACLE_AVAILABLE:
            raise RuntimeError(
                f"Oracle candidate available={oracle_count}; expected {EXPECTED_ORACLE_AVAILABLE}"
            )
        if len(enriched) - oracle_count != EXPECTED_CANDIDATE_UNAVAILABLE:
            raise RuntimeError("Candidate-unavailable reference count changed")
        if v3_count != EXPECTED_V3_CORRECT:
            raise RuntimeError(f"V3 verifier correct={v3_count}; expected {EXPECTED_V3_CORRECT}")
    return enriched


def comparison_category(v4_correct: bool, baseline_correct: bool, baseline: str) -> str:
    if v4_correct and not baseline_correct:
        return f"v4_corrected_{baseline}"
    if not v4_correct and baseline_correct:
        return f"v4_broke_correct_{baseline}"
    if v4_correct and baseline_correct:
        return "both_correct"
    return "both_wrong"


def prediction_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    excluded = {"verifier_prompt", "prompt_metadata", "position_to_source"}
    return [{key: value for key, value in row.items() if key not in excluded} for row in records]


def evidence_summary(frame: pd.DataFrame, evidence_column: str, exact_column: str, ci_column: str) -> dict[str, Any]:
    nonempty = frame[frame[evidence_column].astype(str).str.len() > 0]
    return {
        "nonempty_count": len(nonempty),
        "exact_in_article_count": int(frame[exact_column].sum()),
        "exact_in_article_rate_all_cases": float(frame[exact_column].mean()),
        "exact_in_article_rate_nonempty": (
            float(nonempty[exact_column].mean()) if len(nonempty) else None
        ),
        "case_insensitive_in_article_count": int(frame[ci_column].sum()),
        "case_insensitive_in_article_rate_all_cases": float(frame[ci_column].mean()),
        "case_insensitive_in_article_rate_nonempty": (
            float(nonempty[ci_column].mean()) if len(nonempty) else None
        ),
    }


def save_outputs(
    records: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace
) -> dict[str, Any]:
    frame = pd.DataFrame(prediction_rows(records))
    frame.to_csv(output_dir / "verifier_predictions.csv", index=False, encoding="utf-8")
    total = len(frame)

    by_field_rows = []
    for field in TASK2_FIELDS:
        subset = frame[frame["field"] == field]
        v4_correct = int(subset["verifier_correct"].sum())
        by_field_rows.append(
            {
                "field": field,
                "case_count": len(subset),
                "v4_correct": v4_correct,
                "v4_accuracy": v4_correct / len(subset) if len(subset) else None,
                "v3_correct": int(subset["v3_verifier_correct"].sum()),
                "llama_fallback_correct": int(subset["llama_fallback_correct"].sum()),
                "oracle_candidate_available": int(
                    subset["oracle_candidate_available"].sum()
                ),
            }
        )
    pd.DataFrame(by_field_rows).to_csv(
        output_dir / "verifier_by_field.csv", index=False, encoding="utf-8"
    )

    comparison_specs = [
        (
            "v3",
            "v3_verifier_correct",
            "v4_vs_v3_category",
            "v4_vs_v3_cases.csv",
        ),
        (
            "llama",
            "llama_fallback_correct",
            "v4_vs_llama_category",
            "v4_vs_llama_cases.csv",
        ),
    ]
    comparison_counts: dict[str, dict[str, int]] = {}
    case_columns = [
        "sample_index",
        "docid",
        "field",
        "gold",
        "selected_candidate",
        "selected_source",
        "selected_value",
        "verifier_correct",
    ]
    for baseline, correctness_column, category_column, filename in comparison_specs:
        columns = [*case_columns, correctness_column, category_column]
        frame[columns].to_csv(output_dir / filename, index=False, encoding="utf-8")
        counts = frame[category_column].value_counts().to_dict()
        comparison_counts[baseline] = {
            f"v4_corrected_{baseline}": int(counts.get(f"v4_corrected_{baseline}", 0)),
            f"v4_broke_correct_{baseline}": int(
                counts.get(f"v4_broke_correct_{baseline}", 0)
            ),
            "both_correct": int(counts.get("both_correct", 0)),
            "both_wrong": int(counts.get("both_wrong", 0)),
            "net_corrections_minus_breaks": int(
                counts.get(f"v4_corrected_{baseline}", 0)
                - counts.get(f"v4_broke_correct_{baseline}", 0)
            ),
        }

    selected_source_counts = {
        source: int((frame["selected_source"] == source).sum()) for source in MODEL_ORDER
    }
    selected_position_counts = {
        position: int((frame["selected_candidate"] == position).sum())
        for position in POSITION_LABELS
    }
    valid_selected = sum(selected_position_counts.values())
    position_shares = {
        position: count / valid_selected if valid_selected else 0.0
        for position, count in selected_position_counts.items()
    }
    verdict_distributions = {
        position: {
            verdict: int((frame[f"candidate_{position}_verdict"] == verdict).sum())
            for verdict in VERDICTS
        }
        for position in POSITION_LABELS
    }
    evidence_summaries = {
        f"candidate_{position}": evidence_summary(
            frame,
            f"candidate_{position}_evidence",
            f"candidate_{position}_evidence_exact_in_article",
            f"candidate_{position}_evidence_case_insensitive_in_article",
        )
        for position in POSITION_LABELS
    }
    evidence_summaries["final"] = evidence_summary(
        frame,
        "final_evidence_span",
        "final_evidence_exact_in_article",
        "final_evidence_case_insensitive_in_article",
    )
    available = frame[frame["oracle_candidate_available"]]
    unavailable = frame[~frame["oracle_candidate_available"]]
    v4_correct_count = int(frame["verifier_correct"].sum())
    llama_correct_count = int(frame["llama_fallback_correct"].sum())
    v3_correct_count = int(frame["v3_verifier_correct"].sum())
    summary = {
        "experiment": "Ensemble V4 structured reasoning adjudicator on SFT DEV",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_name": args.model_name,
        "frozen_prompt_only_base_model": True,
        "extraction_adapter_loaded": False,
        "total_cases": total,
        "full_65_case_scope": total == EXPECTED_CASES,
        "parse_success_count": int(frame["parse_success"].sum()),
        "schema_success_count": int(frame["schema_success"].sum()),
        "exact_correct_count": v4_correct_count,
        "exact_accuracy": v4_correct_count / total if total else 0.0,
        "v1_llama_fallback_correct_count": llama_correct_count,
        "v1_llama_fallback_accuracy": llama_correct_count / total if total else 0.0,
        "v3_verifier_correct_count": v3_correct_count,
        "v3_verifier_accuracy": v3_correct_count / total if total else 0.0,
        "delta_correct_vs_v1_llama": v4_correct_count - llama_correct_count,
        "delta_accuracy_vs_v1_llama": (
            (v4_correct_count - llama_correct_count) / total if total else 0.0
        ),
        "delta_correct_vs_v3": v4_correct_count - v3_correct_count,
        "delta_accuracy_vs_v3": (
            (v4_correct_count - v3_correct_count) / total if total else 0.0
        ),
        "oracle_candidate_available_count": len(available),
        "candidate_unavailable_count": len(unavailable),
        "correct_among_candidate_available": int(available["verifier_correct"].sum()),
        "accuracy_among_candidate_available": (
            float(available["verifier_correct"].mean()) if len(available) else None
        ),
        "correct_among_candidate_unavailable": int(
            unavailable["verifier_correct"].sum()
        ),
        "selected_source_distribution": selected_source_counts,
        "selected_position_distribution": selected_position_counts,
        "selected_position_shares": position_shares,
        "position_bias_flag_rule": "flag if any valid position share is <0.15 or >0.50",
        "possible_position_bias": bool(
            valid_selected
            and (max(position_shares.values()) > 0.50 or min(position_shares.values()) < 0.15)
        ),
        "verdict_distributions": verdict_distributions,
        "evidence_validity": evidence_summaries,
        "comparisons": comparison_counts,
        "candidate_mapping_source": str(resolve_path(args.v3_predictions)),
        "candidate_mapping_matches_v3": bool(
            frame["candidate_mapping_matches_v3"].all()
        ),
        "do_sample": False,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "full_article_used": True,
        "prompt_truncation_used": False,
        "official_validation_used": False,
        "gold_used_for_verification": False,
        "v2_confidence_used": False,
        "new_candidate_generation_allowed": False,
        "structured_reasoning_used": True,
        "unrestricted_chain_of_thought_requested": False,
        "by_field": by_field_rows,
        "output_files": [
            "verifier_predictions.csv",
            "verifier_raw_outputs.jsonl",
            "verifier_summary.json",
            "verifier_by_field.csv",
            "v4_vs_v3_cases.csv",
            "v4_vs_llama_cases.csv",
            "run_manifest.json",
        ],
    }
    (output_dir / "verifier_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def validate_smoke(records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    failures = []
    if len(records) != 3:
        failures.append(f"expected 3 records, found {len(records)}")
    if summary["parse_success_count"] != len(records):
        failures.append("not every output parsed as strict JSON")
    if summary["schema_success_count"] != len(records):
        failures.append("not every output passed the V4 schema")
    if any(record["output_contains_markdown"] for record in records):
        failures.append("at least one output contains a markdown fence")
    if any(record["gold_used_for_verification"] for record in records):
        failures.append("a record claims gold was used for verification")
    if any(record["extraction_adapter_loaded"] for record in records):
        failures.append("a record claims an extraction adapter was loaded")
    if any(not record["candidate_mapping_matches_v3"] for record in records):
        failures.append("a candidate mapping differs from V3")
    if any(record["prompt_truncated"] for record in records):
        failures.append("a prompt was truncated")
    if any(not record["full_article_retained"] for record in records):
        failures.append("a full article was not retained")
    for record in records:
        for position in POSITION_LABELS:
            if record[f"candidate_{position}_verdict"] not in VERDICTS:
                failures.append(f"missing verdict for {record_key(record['docid'], record['field'])}")
            if not record[f"candidate_{position}_assessment"].strip():
                failures.append(
                    f"missing assessment for {record_key(record['docid'], record['field'])}"
                )
    if failures:
        raise RuntimeError("STRICT V4 SMOKE CHECK FAILED:\n- " + "\n- ".join(failures))
    print("STRICT V4 SMOKE CHECK PASSED")
    print("- direct Qwen base model loaded without PEFT")
    print("- first three case mappings exactly match completed V3")
    print("- all A/B/C verdicts and assessments are present")
    print("- strict JSON contains no markdown")
    print("- gold was loaded only after all three generations")
    print("- full articles were retained without prompt truncation")


def main() -> None:
    args = parse_args()
    if args.model_name != MODEL_NAME:
        raise ValueError(f"Controlled V4 requires model_name={MODEL_NAME}")
    if args.max_input_tokens != 32000:
        raise ValueError("Controlled V4 requires max_input_tokens=32000")
    if args.max_new_tokens not in {320, 512}:
        raise ValueError("Controlled V4 permits only max_new_tokens=320 or 512")
    if args.max_new_tokens == 512 and not args.reference_manifest:
        raise ValueError("The controlled 512-token rerun requires --reference-manifest")
    if args.max_new_tokens == 320 and args.reference_manifest:
        raise ValueError("--reference-manifest is reserved for the 512-token rerun")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.strict_smoke_checks and args.limit != 3:
        raise ValueError("--strict-smoke-checks requires --limit 3")

    cases_path = resolve_path(args.cases)
    v3_path = resolve_path(args.v3_predictions)
    prompt_path = resolve_path(args.prompt)
    output_dir = resolve_path(args.output_dir)
    if args.max_new_tokens == 512 and output_dir == resolve_path(DEFAULT_OUTPUT_DIR):
        raise ValueError("The 512-token rerun must use a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = {
        name: resolve_path(getattr(args, f"{name}_predictions")) for name in MODEL_ORDER
    }
    cases, v3_mapping, predictions = load_preflight_inputs(
        cases_path, v3_path, prediction_paths
    )
    full_v3_mapping_sha256 = frame_sha256(v3_mapping)
    extractor_non_gold_sha256 = {
        name: frame_sha256(frame) for name, frame in predictions.items()
    }
    del predictions
    if args.limit is not None:
        cases = cases.head(args.limit).copy()
        v3_mapping = v3_mapping.head(args.limit).copy()
    template = load_prompt(prompt_path)

    manifest_controls = {
        "model_revision": args.model_revision,
        "model_name": args.model_name,
        "cases_path": str(cases_path),
        "cases_non_gold_sha256": frame_sha256(
            cases[
                [
                    "sample_index",
                    "docid",
                    "field",
                    "llama_candidate",
                    "qwen_candidate",
                    "gemma_candidate",
                ]
            ]
        ),
        "v3_predictions_path": str(v3_path),
        "full_v3_mapping_sha256": full_v3_mapping_sha256,
        "selected_v3_mapping_sha256": frame_sha256(v3_mapping),
        "extractor_prediction_paths": {
            name: str(path) for name, path in prediction_paths.items()
        },
        "extractor_non_gold_sha256": extractor_non_gold_sha256,
        "prompt_path": str(prompt_path),
        "prompt_sha256": file_sha256(prompt_path),
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "selected_case_count": len(cases),
        "mapping_loaded_from_v3": True,
        "gold_loaded_before_generation": False,
        "gold_used_for_verification": False,
        "official_validation_used": False,
        "extraction_adapter_loaded": False,
        "structured_reasoning_used": True,
    }
    reference_check = None
    if args.reference_manifest:
        reference_manifest_path = resolve_path(args.reference_manifest)
        if not reference_manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing original V4 reference manifest: {reference_manifest_path}"
            )
        reference_manifest = json.loads(
            reference_manifest_path.read_text(encoding="utf-8")
        )
        controlled_keys = [
            "model_name",
            "model_revision",
            "cases_path",
            "cases_non_gold_sha256",
            "v3_predictions_path",
            "full_v3_mapping_sha256",
            "selected_v3_mapping_sha256",
            "extractor_prediction_paths",
            "extractor_non_gold_sha256",
            "prompt_path",
            "prompt_sha256",
            "max_input_tokens",
            "selected_case_count",
            "mapping_loaded_from_v3",
            "gold_loaded_before_generation",
            "gold_used_for_verification",
            "official_validation_used",
            "extraction_adapter_loaded",
            "structured_reasoning_used",
        ]
        mismatches = {
            key: {
                "reference": reference_manifest.get(key),
                "current": manifest_controls.get(key),
            }
            for key in controlled_keys
            if reference_manifest.get(key) != manifest_controls.get(key)
        }
        if mismatches:
            raise ValueError(
                "Controlled V4 reference mismatch outside max_new_tokens: "
                + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
            )
        if reference_manifest.get("max_new_tokens") != 320:
            raise ValueError(
                "Original V4 reference must have max_new_tokens=320; found "
                f"{reference_manifest.get('max_new_tokens')!r}"
            )
        if manifest_controls["max_new_tokens"] != 512:
            raise ValueError("Controlled rerun must have max_new_tokens=512")
        reference_check = {
            "reference_manifest_path": str(reference_manifest_path),
            "reference_manifest_sha256": file_sha256(reference_manifest_path),
            "controlled_keys_identical": True,
            "only_methodological_config_difference": {
                "field": "max_new_tokens",
                "reference": 320,
                "current": 512,
            },
        }
        print("CONTROLLED V4 RERUN PREFLIGHT PASSED")
        print("Only methodological/config difference: max_new_tokens 320 -> 512")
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
        for filename in [
            "verifier_raw_outputs.jsonl",
            "verifier_predictions.csv",
            "verifier_summary.json",
            "verifier_by_field.csv",
            "v4_vs_v3_cases.csv",
            "v4_vs_llama_cases.csv",
            "run_manifest.json",
        ]:
            (output_dir / filename).unlink(missing_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                **manifest_controls,
                "controlled_reference_check": reference_check,
                "started_at": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    tokenizer = load_tokenizer(args.model_name, args.trust_remote_code, args.model_revision)
    prepared: list[dict[str, Any]] = []
    for case in cases.itertuples(index=False):
        candidates = {
            position: value_to_string(getattr(case, f"candidate_{position}"))
            for position in POSITION_LABELS
        }
        prompt = render_prompt(
            template,
            value_to_string(case.article),
            value_to_string(case.field),
            candidates,
        )
        input_ids = prompt_input_ids(tokenizer, prompt)
        token_count = int(input_ids.shape[-1])
        if token_count > args.max_input_tokens:
            raise RuntimeError(
                f"Full V4 prompt exceeds max_input_tokens for docid={case.docid} "
                f"field={case.field}: {token_count} > {args.max_input_tokens}. "
                "No truncation was performed."
            )
        prepared.append(
            {
                "case": case,
                "prompt": prompt,
                "input_ids": input_ids,
                "prompt_token_count": token_count,
            }
        )
    print(
        f"Prompt preflight passed for {len(prepared)} cases: full articles retained, "
        f"max_tokens={max(item['prompt_token_count'] for item in prepared)}"
    )
    print("Candidate mappings loaded directly from completed V3 predictions")
    print("Gold columns loaded before generation: false")

    records = read_jsonl(raw_path) if args.resume else []
    completed = {record_key(row["docid"], row["field"]) for row in records}
    expected_keys = {
        record_key(item["case"].docid, item["case"].field) for item in prepared
    }
    if not completed.issubset(expected_keys):
        raise ValueError("Raw resume outputs contain cases outside this V4 run")
    if len(completed) < len(prepared):
        model = load_base_model(args.model_name, args.trust_remote_code, args.model_revision)
        print(f"Loaded direct base adjudicator: {args.model_name}")
        print("Extraction adapter loaded: false")
    else:
        model = None
        print("All selected cases already generated; evaluating saved raw outputs")

    for index, item in enumerate(prepared, start=1):
        case = item["case"]
        key = record_key(case.docid, case.field)
        if key in completed:
            continue
        started = time.perf_counter()
        raw_output = generate(model, tokenizer, item["input_ids"], args.max_new_tokens)
        elapsed = time.perf_counter() - started
        record = generation_record(
            item, raw_output, elapsed, args.model_name, args.max_new_tokens
        )
        append_jsonl(raw_path, record)
        records.append(record)
        completed.add(key)
        print(
            f"[{index}/{len(prepared)}] docid={case.docid} field={case.field} "
            f"selected={record['selected_candidate'] or 'INVALID'} "
            f"schema={record['schema_success']} "
            f"final_evidence_exact={record['final_evidence_exact_in_article']} "
            f"seconds={elapsed:.2f}"
        )

    if completed != expected_keys or len(records) != len(prepared):
        raise RuntimeError(
            f"Generated {len(records)} unique records; expected {len(prepared)}"
        )
    records = sorted(
        records,
        key=lambda row: (
            int(row["sample_index"]),
            TASK2_FIELDS.index(row["field"]),
        ),
    )
    print("All V4 generations exist. Loading gold and V3 decisions for evaluation now.")
    enriched = enrich_after_generation(
        records, cases_path, v3_path, prediction_paths
    )
    summary = save_outputs(enriched, output_dir, args)
    if args.strict_smoke_checks:
        validate_smoke(enriched, summary)

    completed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed_manifest.update(
        {
            "status": "complete",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "gold_loaded_only_after_all_generations": True,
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
