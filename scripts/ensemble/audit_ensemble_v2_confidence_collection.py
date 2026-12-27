"""Audit and combine raw Ensemble V2 DEV confidence records without selecting."""

from __future__ import annotations

import os
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ORDER = ["llama", "qwen", "gemma"]
EXPECTED_CASES = 65
EXPECTED_CANDIDATES_PER_SCORER = EXPECTED_CASES * len(MODEL_ORDER)
DEFAULT_INPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/confidence_v2_sft_dev/raw_candidate_scores"
)
DEFAULT_OUTPUT_DIR = "outputs/ensemble_llama_qwen_gemma/confidence_v2_sft_dev"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing confidence records: {path}")
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return records


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_dir = resolve_path(args.input_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    per_scorer: dict[str, Any] = {}
    reference_coverage: set[tuple[str, str, str]] | None = None
    for scorer in MODEL_ORDER:
        path = input_dir / f"{scorer}_candidate_token_scores.jsonl"
        records = read_jsonl(path)
        if len(records) != EXPECTED_CANDIDATES_PER_SCORER:
            raise ValueError(
                f"{scorer} has {len(records)} candidate records; "
                f"expected {EXPECTED_CANDIDATES_PER_SCORER}"
            )
        if any(record.get("scoring_model") != scorer for record in records):
            raise ValueError(f"{scorer} file contains a different scoring_model")
        if any(record.get("gold_used_for_scoring") is not False for record in records):
            raise ValueError(f"{scorer} records do not prove gold was excluded from scoring")
        if any(
            value_to_int(record.get("candidate_content_token_count")) <= 0
            for record in records
        ):
            raise ValueError(f"{scorer} contains a candidate with no scored tokens")
        if any(str(record.get("docid")) == os.environ["FORCE_CASE_025"] for record in records):
            raise ValueError("Invalid docid ref_025 entered confidence collection")
        coverage = {
            (str(record["docid"]), str(record["field"]), str(record["candidate_source"]))
            for record in records
        }
        if len(coverage) != EXPECTED_CANDIDATES_PER_SCORER:
            raise ValueError(f"{scorer} has duplicate docid/field/candidate coverage")
        if reference_coverage is None:
            reference_coverage = coverage
        elif coverage != reference_coverage:
            raise ValueError(f"{scorer} coverage differs from the other scoring models")
        case_count = len({(docid, field) for docid, field, _ in coverage})
        if case_count != EXPECTED_CASES:
            raise ValueError(f"{scorer} covers {case_count} cases; expected {EXPECTED_CASES}")
        for record in records:
            tokens = record.get("tokens")
            if not isinstance(tokens, list) or len(tokens) != value_to_int(
                record.get("candidate_literal_token_count")
            ):
                raise ValueError(
                    f"{scorer} literal token detail count differs for docid={record.get('docid')} "
                    f"field={record.get('field')} candidate={record.get('candidate_source')}"
                )
            content_start = value_to_int(record.get("candidate_content_char_start"))
            content_end = value_to_int(record.get("candidate_content_char_end"))
            content_tokens = []
            for token in tokens:
                token_start = value_to_int(token.get("response_fragment_char_start"))
                token_end = value_to_int(token.get("response_fragment_char_end"))
                expected_content_overlap = token_end > content_start and token_start < content_end
                if token.get("overlaps_candidate_content") is not expected_content_overlap:
                    raise ValueError(
                        f"{scorer} content-overlap flag disagrees with offsets for "
                        f"docid={record.get('docid')} field={record.get('field')}"
                    )
                expected_boundary_overlap = expected_content_overlap and (
                    token_start < content_start or token_end > content_end
                )
                if token.get("content_boundary_overlap") is not expected_boundary_overlap:
                    raise ValueError(
                        f"{scorer} content-boundary flag disagrees with offsets for "
                        f"docid={record.get('docid')} field={record.get('field')}"
                    )
                if token.get("structural_only") is not (not expected_content_overlap):
                    raise ValueError(f"{scorer} structural_only flag is inconsistent")
                if expected_content_overlap:
                    content_tokens.append(token)

            if len(content_tokens) != value_to_int(record["candidate_content_token_count"]):
                raise ValueError(f"{scorer} candidate content token count does not match offsets")
            literal_logprobs = [float(token["log_probability"]) for token in tokens]
            content_logprobs = [float(token["log_probability"]) for token in content_tokens]
            if not all(math.isfinite(value) for value in literal_logprobs):
                raise ValueError(f"{scorer} contains non-finite token log-probabilities")
            if not math.isclose(
                float(record["candidate_literal_sum_logprob"]),
                sum(literal_logprobs),
                abs_tol=1e-8,
            ):
                raise ValueError(f"{scorer} literal sum logprob does not match token details")
            if not math.isclose(
                float(record["candidate_literal_mean_logprob"]),
                sum(literal_logprobs) / len(literal_logprobs),
                abs_tol=1e-8,
            ):
                raise ValueError(f"{scorer} literal mean logprob does not match token details")
            content_mean = sum(content_logprobs) / len(content_logprobs)
            content_checks = {
                "candidate_content_sum_logprob": sum(content_logprobs),
                "candidate_content_mean_logprob": content_mean,
                "candidate_content_geometric_mean_probability": math.exp(content_mean),
                "candidate_content_min_logprob": min(content_logprobs),
                "candidate_content_max_logprob": max(content_logprobs),
                "mean_content_position_entropy": sum(
                    float(token["token_entropy"]) for token in content_tokens
                )
                / len(content_tokens),
                "content_target_top1_token_fraction": sum(
                    bool(token["target_is_top1"]) for token in content_tokens
                )
                / len(content_tokens),
            }
            for field, expected_value in content_checks.items():
                if not math.isclose(float(record[field]), expected_value, abs_tol=1e-8):
                    raise ValueError(f"{scorer} {field} does not match content token details")
            expected_boundary_count = sum(
                bool(token["content_boundary_overlap"]) for token in content_tokens
            )
            if value_to_int(record["content_boundary_overlap_count"]) != expected_boundary_count:
                raise ValueError(f"{scorer} content boundary-overlap count is inconsistent")

            closing_rows = [token for token in tokens if token.get("overlaps_closing_quote")]
            expected_closing_reliable = (
                len(closing_rows) == 1
                and value_to_int(closing_rows[0]["response_fragment_char_start"]) == content_end
                and value_to_int(closing_rows[0]["response_fragment_char_end"])
                == value_to_int(record["candidate_literal_char_end"])
                and not closing_rows[0]["overlaps_candidate_content"]
            )
            if record.get("closing_quote_identified_reliably") is not expected_closing_reliable:
                raise ValueError(f"{scorer} closing-quote reliability flag is inconsistent")
            if expected_closing_reliable:
                closing = closing_rows[0]
                if not math.isclose(
                    float(record["closing_quote_logprob"]),
                    float(closing["log_probability"]),
                    abs_tol=1e-8,
                ):
                    raise ValueError(f"{scorer} closing quote logprob is inconsistent")
                if value_to_int(record["closing_quote_rank"]) != value_to_int(
                    closing["target_token_rank"]
                ):
                    raise ValueError(f"{scorer} closing quote rank is inconsistent")
                if record["closing_quote_is_top1"] is not closing["target_is_top1"]:
                    raise ValueError(f"{scorer} closing quote top-1 flag is inconsistent")
            elif any(
                record.get(field) is not None
                for field in (
                    "closing_quote_logprob",
                    "closing_quote_rank",
                    "closing_quote_is_top1",
                )
            ):
                raise ValueError(
                    f"{scorer} reports isolated closing-quote statistics without a reliable token"
                )
        per_scorer[scorer] = {
            "candidate_score_count": len(records),
            "case_count": case_count,
            "token_score_count": sum(len(record.get("tokens", [])) for record in records),
            "prompt_left_truncated_count": sum(
                bool(record.get("prompt_left_truncated")) for record in records
            ),
        }
        all_records.extend(records)

    scalar_exclusions = {
        "tokens",
        "scoring_response_fragment",
        "opening_quote_boundary_tokens",
        "closing_quote_boundary_tokens",
    }
    combined = pd.DataFrame(
        [
            {key: value for key, value in record.items() if key not in scalar_exclusions}
            for record in all_records
        ]
    )
    combined_path = output_dir / "combined_raw_candidate_confidence.csv"
    combined.sort_values(
        ["sample_index", "field", "candidate_source", "scoring_model"]
    ).to_csv(combined_path, index=False, encoding="utf-8")

    audit = {
        "status": "PASS",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scope": "65 all-three-different field cases from the 317-example SFT DEV split",
        "official_validation_used": False,
        "gold_used_for_scoring": False,
        "selector_implemented": False,
        "thresholds_tuned": False,
        "scoring_models": MODEL_ORDER,
        "candidate_sources": MODEL_ORDER,
        "case_count": EXPECTED_CASES,
        "total_candidate_score_count": len(all_records),
        "expected_total_candidate_score_count": (
            EXPECTED_CASES * len(MODEL_ORDER) * len(MODEL_ORDER)
        ),
        "per_scorer": per_scorer,
        "combined_csv": str(combined_path),
        "warning": (
            "Raw log-probabilities are not calibrated across model families. This audit "
            "does not compare their absolute scales or select an Ensemble V2 winner."
        ),
    }
    if audit["total_candidate_score_count"] != audit["expected_total_candidate_score_count"]:
        raise RuntimeError("Combined confidence row count is incomplete")
    write_json(output_dir / "confidence_collection_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


def value_to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected integer-like value, got {value!r}") from exc


if __name__ == "__main__":
    main()
