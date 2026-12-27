"""Evaluate V6 strictly or run the 65-case robust-abstention analysis."""

from __future__ import annotations

import os
import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ensemble.analyze_llama_qwen_gemma_majority_dev import (  # noqa: E402
    metric_summary,
)
from scripts.ensemble.evaluate_ensemble_v3_dev import (  # noqa: E402
    DEFAULT_V1_DECISIONS,
    DEFAULT_V1_PREDICTIONS,
    build_gold,
    file_sha256,
    load_csv,
    parse_bool,
    require_columns,
    resolve_path,
    validate_v1,
    validate_verifier as validate_v3_verifier,
)
from scripts.ensemble.evaluate_ensemble_v4_dev import reconstruct  # noqa: E402
from scripts.ensemble.run_ensemble_v4_reasoning_adjudicator import (  # noqa: E402
    DEFAULT_V3_PREDICTIONS,
    EXPECTED_CASES,
    MODEL_ORDER,
    POSITION_LABELS,
    TASK2_FIELDS,
)
from scripts.ensemble.run_ensemble_v6_multiverifier_jury import (  # noqa: E402
    EXPECTED_JUDGE_OUTPUTS,
    JUDGE_MODELS,
    JUDGE_ORDER,
    parse_strict_json as parse_v6_strict_json,
)
from src.evaluate import (  # noqa: E402
    EVAL_FIELDS,
    evaluate_predictions,
    exact_match,
    value_to_string,
)


EXPECTED_ROWS = 317
EXPECTED_V1_METRICS = {
    "task1_food_safety_event_exact_f1": 0.946372239748,
    "task2_six_field_average_exact_f1": 0.724494758351,
    "seven_field_average_exact_f1": 0.756191541408,
}
EXPECTED_V3_METRICS = {
    "task1_food_safety_event_exact_f1": 0.946372239748,
    "task2_six_field_average_exact_f1": 0.725883321997,
    "seven_field_average_exact_f1": 0.757381738819,
}
DEFAULT_V6_MAXNEW320_OUTPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/"
    "multiverifier_jury_v6_sft_dev_maxnew320"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-predictions", default=DEFAULT_V1_PREDICTIONS)
    parser.add_argument("--v1-decisions", default=DEFAULT_V1_DECISIONS)
    parser.add_argument("--v3-predictions", default=DEFAULT_V3_PREDICTIONS)
    parser.add_argument(
        "--judge-predictions",
        default=f"{DEFAULT_V6_MAXNEW320_OUTPUT_DIR}/judge_predictions_long.csv",
    )
    parser.add_argument(
        "--judge-raw-outputs",
        default=f"{DEFAULT_V6_MAXNEW320_OUTPUT_DIR}/judge_raw_outputs.jsonl",
    )
    parser.add_argument(
        "--jury-predictions",
        default=f"{DEFAULT_V6_MAXNEW320_OUTPUT_DIR}/jury_predictions.csv",
    )
    parser.add_argument(
        "--run-manifest",
        default=f"{DEFAULT_V6_MAXNEW320_OUTPUT_DIR}/run_manifest.json",
    )
    parser.add_argument("--output-dir", default=DEFAULT_V6_MAXNEW320_OUTPUT_DIR)
    parser.add_argument("--expected-max-new-tokens", type=int, default=320)
    parser.add_argument(
        "--robust-abstention",
        action="store_true",
        help=(
            "Evaluate the 65 cases with invalid judge outputs treated as abstentions; "
            "do not reconstruct the 317-row DEV predictions."
        ),
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL {path}:{line_number}: {exc}") from exc
    return rows


def read_selected_columns(path: Path, columns: list[str], label: str) -> pd.DataFrame:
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


def load_v3_mapping_without_gold(path: Path) -> pd.DataFrame:
    columns = [
        "sample_index",
        "docid",
        "field",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
        "selected_candidate",
        "parse_success",
        "schema_success",
        "gold_used_for_verification",
        "extraction_adapter_loaded",
        "model_name",
    ]
    v3 = read_selected_columns(path, columns, "V3 non-gold mapping")
    if len(v3) != EXPECTED_CASES or v3[["docid", "field"]].duplicated().any():
        raise ValueError("V3 must contain exactly 65 unique non-gold mappings")
    for column, expected in [
        ("parse_success", True),
        ("schema_success", True),
        ("gold_used_for_verification", False),
        ("extraction_adapter_loaded", False),
    ]:
        if any(parse_bool(value, column) != expected for value in v3[column]):
            raise ValueError(f"V3 non-gold control {column} is not uniformly {expected}")
    if set(v3["model_name"].map(value_to_string)) != {JUDGE_MODELS["qwen"]}:
        raise ValueError("V3 non-gold mapping was not produced by the locked Qwen verifier")
    if not v3["selected_candidate"].isin(POSITION_LABELS).all():
        raise ValueError("V3 non-gold mapping contains an invalid selected candidate")
    return v3


def load_judges_without_gold(path: Path) -> pd.DataFrame:
    columns = [
        "sample_index",
        "docid",
        "field",
        "judge_model_family",
        "judge_model_name",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
        "selected_candidate",
        "selected_source",
        "selected_value",
        "evidence_span",
        "brief_reason",
        "raw_model_output",
        "output_contains_markdown",
        "outer_markdown_fence_stripped",
        "parse_success",
        "schema_success",
        "evidence_exact_in_article",
        "evidence_case_insensitive_in_article",
        "candidate_mapping_matches_v3",
        "gold_used_for_verification",
        "extraction_adapter_loaded",
        "prompt_truncated",
        "full_article_retained",
        "do_sample",
        "max_new_tokens",
    ]
    return read_selected_columns(path, columns, "V6 non-gold judge outputs")


def validate_manifest(
    path: Path,
    expected_max_new_tokens: int,
    robust_abstention: bool = False,
) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "judge_models": JUDGE_MODELS,
        "models_loaded_sequentially": True,
        "max_input_tokens": 32000,
        "max_new_tokens": expected_max_new_tokens,
        "do_sample": False,
        "selected_case_count": EXPECTED_CASES,
        "expected_judge_output_count": EXPECTED_JUDGE_OUTPUTS,
        "mapping_loaded_from_v3": True,
        "gold_loaded_before_generation": False,
        "gold_used_for_verification": False,
        "official_validation_used": False,
        "extraction_adapters_loaded": False,
    }
    if not robust_abstention:
        expected.update(
            {
                "status": "complete",
                "qwen_v3_exact_reproduction": True,
                "jury_aggregation_performed": True,
            }
        )
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"V6 run manifest gate failed: {key}={manifest.get(key)!r}, expected {value!r}"
            )
    if not robust_abstention:
        if manifest.get("parse_success_count") != EXPECTED_JUDGE_OUTPUTS:
            raise ValueError("V6 manifest does not report 195/195 parse success")
        if manifest.get("schema_success_count") != EXPECTED_JUDGE_OUTPUTS:
            raise ValueError("V6 manifest does not report 195/195 schema success")
    return manifest


def validate_raw_outputs(rows: list[dict[str, Any]]) -> None:
    if len(rows) != EXPECTED_JUDGE_OUTPUTS:
        raise ValueError(f"Expected 195 raw judge outputs; found {len(rows)}")
    keys = [
        (
            value_to_string(row.get("judge_model_family")),
            value_to_string(row.get("docid")),
            value_to_string(row.get("field")),
        )
        for row in rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Raw judge outputs contain duplicate judge/docid/field keys")
    forbidden = {
        "gold",
        "verifier_correct",
        "candidate_available",
        "self_family_selection",
        "selected_source",
        "selected_value",
    }
    for row in rows:
        present = forbidden.intersection(row)
        if present:
            raise ValueError(f"Raw judge output contains post-generation fields: {present}")
        metadata = row.get("prompt_metadata", {})
        if metadata.get("gold_field_present") is not False:
            raise ValueError("Raw prompt metadata does not prove gold was absent")
        if metadata.get("source_identity_fields_present") is not False:
            raise ValueError("Raw prompt metadata does not prove source identities were absent")
        if metadata.get("other_judge_outputs_present") is not False:
            raise ValueError("Raw prompt metadata does not prove other judge outputs were absent")
        (
            _,
            parse_success,
            schema_success,
            contains_markdown,
            fence_stripped,
        ) = parse_v6_strict_json(value_to_string(row.get("raw_model_output")))
        diagnostics = {
            "output_contains_markdown": contains_markdown,
            "outer_markdown_fence_stripped": fence_stripped,
            "parse_success": parse_success,
            "schema_success": schema_success,
        }
        for column, expected in diagnostics.items():
            if column not in row or parse_bool(row[column], column) != expected:
                raise ValueError(
                    f"Raw judge output has stale/incorrect {column} diagnostics"
                )


def validate_judges(
    judges: pd.DataFrame,
    v3: pd.DataFrame,
    expected_max_new_tokens: int,
    robust_abstention: bool = False,
) -> pd.DataFrame:
    judges = judges.copy()
    require_columns(
        judges,
        [
            "sample_index",
            "docid",
            "field",
            "judge_model_family",
            "judge_model_name",
            "candidate_A",
            "candidate_B",
            "candidate_C",
            "source_A",
            "source_B",
            "source_C",
            "selected_candidate",
            "selected_source",
            "selected_value",
            "raw_model_output",
            "output_contains_markdown",
            "outer_markdown_fence_stripped",
            "parse_success",
            "schema_success",
            "evidence_exact_in_article",
            "evidence_case_insensitive_in_article",
            "candidate_mapping_matches_v3",
            "gold_used_for_verification",
            "extraction_adapter_loaded",
            "prompt_truncated",
            "full_article_retained",
            "do_sample",
            "max_new_tokens",
        ],
        "V6 judge predictions",
    )
    if len(judges) != EXPECTED_JUDGE_OUTPUTS:
        raise ValueError(f"V6 must contain 195 judge rows; found {len(judges)}")
    if judges[["judge_model_family", "docid", "field"]].duplicated().any():
        raise ValueError("V6 judge rows are not unique by judge/docid/field")
    for family in JUDGE_ORDER:
        subset = judges[judges["judge_model_family"].eq(family)]
        if len(subset) != EXPECTED_CASES:
            raise ValueError(f"Judge {family} has {len(subset)} rows, expected 65")
        if set(subset["judge_model_name"].map(value_to_string)) != {JUDGE_MODELS[family]}:
            raise ValueError(f"Judge {family} model identifier differs from the locked model")
    grouped = judges.groupby(["docid", "field"], sort=False)
    if len(grouped) != EXPECTED_CASES or not grouped.size().eq(len(JUDGE_ORDER)).all():
        raise ValueError("Every V6 case must contain exactly three judge rows")
    if not grouped["judge_model_family"].agg(set).map(
        lambda families: families == set(JUDGE_ORDER)
    ).all():
        raise ValueError("Every V6 case must contain all three expected judge families")
    control_columns = [
        ("candidate_mapping_matches_v3", True),
        ("gold_used_for_verification", False),
        ("extraction_adapter_loaded", False),
        ("prompt_truncated", False),
        ("full_article_retained", True),
        ("do_sample", False),
    ]
    if not robust_abstention:
        control_columns = [
            ("parse_success", True),
            ("schema_success", True),
            *control_columns,
        ]
    for column, expected in control_columns:
        if any(parse_bool(value, column) != expected for value in judges[column]):
            raise ValueError(f"V6 judge control {column} is not uniformly {expected}")
    if set(pd.to_numeric(judges["max_new_tokens"])) != {expected_max_new_tokens}:
        raise ValueError(
            "V6 judge max_new_tokens is not uniformly "
            f"{expected_max_new_tokens}"
        )

    v3_index = v3.set_index(["docid", "field"], drop=False)
    valid_votes = []
    effective_votes = []
    for row in judges.itertuples(index=False):
        key = (value_to_string(row.docid), value_to_string(row.field))
        if key not in v3_index.index:
            raise ValueError(f"V6 judge case is outside V3 scope: {key}")
        v3_row = v3_index.loc[key]
        for position in POSITION_LABELS:
            if value_to_string(getattr(row, f"candidate_{position}")) != value_to_string(
                v3_row[f"candidate_{position}"]
            ):
                raise ValueError(f"V6 candidate {position} differs from V3 for {key}")
            if value_to_string(getattr(row, f"source_{position}")) != value_to_string(
                v3_row[f"source_{position}"]
            ):
                raise ValueError(f"V6 source {position} differs from V3 for {key}")
        (
            _,
            expected_parse,
            expected_schema,
            expected_markdown,
            expected_fence_stripped,
        ) = parse_v6_strict_json(value_to_string(row.raw_model_output))
        for column, expected in {
            "parse_success": expected_parse,
            "schema_success": expected_schema,
            "output_contains_markdown": expected_markdown,
            "outer_markdown_fence_stripped": expected_fence_stripped,
        }.items():
            if parse_bool(getattr(row, column), column) != expected:
                raise ValueError(f"V6 judge {column} diagnostic differs from parser for {key}")
        selected = value_to_string(row.selected_candidate)
        valid_vote = bool(expected_parse and expected_schema and selected in POSITION_LABELS)
        valid_votes.append(valid_vote)
        effective_votes.append(selected if valid_vote else "ABSTAIN")
        if valid_vote:
            if value_to_string(row.selected_source) != value_to_string(
                getattr(row, f"source_{selected}")
            ):
                raise ValueError(f"V6 judge selected source disagrees with mapping for {key}")
            if value_to_string(row.selected_value) != value_to_string(
                getattr(row, f"candidate_{selected}")
            ):
                raise ValueError(f"V6 judge selected value disagrees with mapping for {key}")
        elif not robust_abstention:
            raise ValueError(f"Invalid V6 judge selected candidate for {key}")

    judges["valid_vote"] = valid_votes
    judges["effective_vote"] = effective_votes

    qwen = judges[judges["judge_model_family"].eq("qwen")].set_index(
        ["docid", "field"], drop=False
    )
    mismatches = []
    for key, v3_row in v3_index.iterrows():
        if (
            key not in qwen.index
            or not bool(qwen.loc[key, "valid_vote"])
            or value_to_string(qwen.loc[key, "selected_candidate"])
            != value_to_string(v3_row["selected_candidate"])
        ):
            mismatches.append(key)
    if mismatches:
        raise ValueError(f"Qwen V6 does not exactly reproduce V3: {mismatches}")
    return judges


def expected_jury_vote(votes: dict[str, str]) -> tuple[str, str, bool, str]:
    counts = {candidate: list(votes.values()).count(candidate) for candidate in POSITION_LABELS}
    winner, winner_count = max(counts.items(), key=lambda item: item[1])
    if winner_count == 3:
        return "unanimous", winner, False, ""
    if winner_count == 2:
        return "majority_2_1", winner, False, ""
    if set(votes.values()) == set(POSITION_LABELS):
        return "all_three_different", votes["qwen"], True, "qwen_verifier"
    raise ValueError(f"Unexpected three-judge vote pattern: {votes}")


def validate_jury(jury: pd.DataFrame, judges: pd.DataFrame, v3: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        jury,
        [
            "sample_index",
            "docid",
            "field",
            "candidate_A",
            "candidate_B",
            "candidate_C",
            "source_A",
            "source_B",
            "source_C",
            "llama_vote",
            "qwen_vote",
            "gemma_vote",
            "agreement_type",
            "majority_candidate",
            "fallback_used",
            "fallback_source",
            "final_selected_candidate",
            "final_selected_source",
            "final_selected_value",
            "jury_correct",
            "candidate_available",
        ],
        "V6 jury predictions",
    )
    if len(jury) != EXPECTED_CASES or jury[["docid", "field"]].duplicated().any():
        raise ValueError("V6 jury must contain exactly 65 unique decisions")
    judge_index = judges.set_index(["judge_model_family", "docid", "field"], drop=False)
    v3_index = v3.set_index(["docid", "field"], drop=False)
    if set(zip(jury["docid"], jury["field"])) != set(v3_index.index):
        raise ValueError("V6 jury scope differs from the 65 V3 cases")
    for row in jury.itertuples(index=False):
        key = (value_to_string(row.docid), value_to_string(row.field))
        votes = {
            family: value_to_string(getattr(row, f"{family}_vote"))
            for family in JUDGE_ORDER
        }
        for family, vote in votes.items():
            if vote != value_to_string(judge_index.loc[(family, *key), "selected_candidate"]):
                raise ValueError(f"V6 jury vote differs from {family} judge for {key}")
        agreement, final_candidate, fallback, fallback_source = expected_jury_vote(votes)
        if value_to_string(row.agreement_type) != agreement:
            raise ValueError(f"V6 agreement type is incorrect for {key}")
        if value_to_string(row.final_selected_candidate) != final_candidate:
            raise ValueError(f"V6 jury final candidate is incorrect for {key}")
        if parse_bool(row.fallback_used, "fallback_used") != fallback:
            raise ValueError(f"V6 jury fallback flag is incorrect for {key}")
        if value_to_string(row.fallback_source) != fallback_source:
            raise ValueError(f"V6 jury fallback source is incorrect for {key}")
        expected_majority = "" if agreement == "all_three_different" else final_candidate
        if value_to_string(row.majority_candidate) != expected_majority:
            raise ValueError(f"V6 majority candidate is incorrect for {key}")
        for position in POSITION_LABELS:
            if value_to_string(getattr(row, f"candidate_{position}")) != value_to_string(
                v3_index.loc[key, f"candidate_{position}"]
            ):
                raise ValueError(f"V6 jury candidate mapping differs from V3 for {key}")
            if value_to_string(getattr(row, f"source_{position}")) != value_to_string(
                v3_index.loc[key, f"source_{position}"]
            ):
                raise ValueError(f"V6 jury source mapping differs from V3 for {key}")
        if value_to_string(row.final_selected_source) != value_to_string(
            getattr(row, f"source_{final_candidate}")
        ):
            raise ValueError(f"V6 final source disagrees with mapping for {key}")
        if value_to_string(row.final_selected_value) != value_to_string(
            getattr(row, f"candidate_{final_candidate}")
        ):
            raise ValueError(f"V6 final value disagrees with mapping for {key}")
    return jury


def extractor_position(row: Any, source_name: str) -> str:
    positions = [
        position
        for position in POSITION_LABELS
        if value_to_string(getattr(row, f"source_{position}")) == source_name
    ]
    if len(positions) != 1:
        raise ValueError(
            f"Expected exactly one {source_name} candidate for "
            f"docid={row.docid} field={row.field}; found {positions}"
        )
    return positions[0]


def aggregate_robust_jury(
    judges_without_gold: pd.DataFrame,
    v3_mapping_without_gold: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze abstention-aware decisions without accepting or consulting gold."""
    judge_index = judges_without_gold.set_index(
        ["judge_model_family", "docid", "field"], drop=False
    )
    rows = []
    for v3_row in v3_mapping_without_gold.itertuples(index=False):
        docid = value_to_string(v3_row.docid)
        field = value_to_string(v3_row.field)
        key = (docid, field)
        votes = {
            family: value_to_string(
                judge_index.loc[(family, *key), "effective_vote"]
            )
            for family in JUDGE_ORDER
        }
        valid_votes = {
            family: vote for family, vote in votes.items() if vote in POSITION_LABELS
        }
        valid_count = len(valid_votes)
        llama_extractor_candidate = extractor_position(v3_row, "llama")
        fallback_used = False
        fallback_source = ""

        if valid_count == 3:
            counts = Counter(valid_votes.values())
            winner, winner_count = counts.most_common(1)[0]
            if winner_count == 3:
                aggregation_type = "unanimous_3_0"
                final_candidate = winner
            elif winner_count == 2:
                aggregation_type = "majority_2_1"
                final_candidate = winner
            elif set(valid_votes.values()) == set(POSITION_LABELS):
                aggregation_type = "all_three_different_qwen_tiebreak"
                final_candidate = valid_votes["qwen"]
                fallback_used = True
                fallback_source = "qwen_verifier"
            else:
                raise RuntimeError(f"Unexpected three-valid-vote pattern for {key}: {votes}")
        elif valid_count == 2:
            distinct = set(valid_votes.values())
            if len(distinct) == 1:
                aggregation_type = "two_valid_agree"
                final_candidate = next(iter(distinct))
            elif "qwen" in valid_votes:
                aggregation_type = "two_valid_disagree_qwen_tiebreak"
                final_candidate = valid_votes["qwen"]
                fallback_used = True
                fallback_source = "qwen_verifier"
            else:
                aggregation_type = "two_valid_disagree_llama_extractor_fallback"
                final_candidate = llama_extractor_candidate
                fallback_used = True
                fallback_source = "llama_extractor"
        elif valid_count == 1:
            if "qwen" in valid_votes:
                aggregation_type = "one_valid_qwen"
                final_candidate = valid_votes["qwen"]
            else:
                aggregation_type = "one_valid_llama_extractor_fallback"
                final_candidate = llama_extractor_candidate
                fallback_used = True
                fallback_source = "llama_extractor"
        elif valid_count == 0:
            aggregation_type = "zero_valid_llama_extractor_fallback"
            final_candidate = llama_extractor_candidate
            fallback_used = True
            fallback_source = "llama_extractor"
        else:
            raise RuntimeError(f"Unexpected valid vote count for {key}: {valid_count}")

        final_source = value_to_string(getattr(v3_row, f"source_{final_candidate}"))
        final_value = value_to_string(getattr(v3_row, f"candidate_{final_candidate}"))
        rows.append(
            {
                "sample_index": value_to_string(v3_row.sample_index),
                "docid": docid,
                "field": field,
                **{
                    f"candidate_{position}": value_to_string(
                        getattr(v3_row, f"candidate_{position}")
                    )
                    for position in POSITION_LABELS
                },
                **{
                    f"source_{position}": value_to_string(
                        getattr(v3_row, f"source_{position}")
                    )
                    for position in POSITION_LABELS
                },
                "llama_vote": votes["llama"],
                "qwen_vote": votes["qwen"],
                "gemma_vote": votes["gemma"],
                "valid_judge_vote_count": valid_count,
                "abstained_judge_count": len(JUDGE_ORDER) - valid_count,
                "abstained_judges": "|".join(
                    family for family in JUDGE_ORDER if family not in valid_votes
                ),
                "aggregation_type": aggregation_type,
                "fallback_used": fallback_used,
                "fallback_source": fallback_source,
                "llama_extractor_candidate": llama_extractor_candidate,
                "v3_selected_candidate": value_to_string(v3_row.selected_candidate),
                "final_selected_candidate": final_candidate,
                "final_selected_source": final_source,
                "final_selected_value": final_value,
            }
        )

    jury = pd.DataFrame(rows)
    if len(jury) != EXPECTED_CASES or jury[["docid", "field"]].duplicated().any():
        raise RuntimeError("Robust jury did not produce exactly 65 unique decisions")
    pathological = jury[
        jury["docid"].eq(os.environ["FORCE_CASE_035"]) & jury["field"].eq("product")
    ]
    if len(pathological) != 1:
        raise RuntimeError("Expected abstention case missing")
    pathological_row = pathological.iloc[0]
    if not (
        pathological_row["llama_vote"] == "ABSTAIN"
        and pathological_row["qwen_vote"] == "A"
        and pathological_row["gemma_vote"] == "A"
        and pathological_row["aggregation_type"] == "two_valid_agree"
        and pathological_row["final_selected_candidate"] == "A"
    ):
        raise RuntimeError(
            "Controlled abstention did not resolve to A by two-valid agreement"
        )
    return jury


def attach_robust_evaluation(
    jury_without_gold: pd.DataFrame,
    judges: pd.DataFrame,
    v3: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach gold and correctness only after all robust choices are frozen."""
    jury = jury_without_gold.copy()
    judges_evaluated = judges.copy()
    v3_index = v3.set_index(["docid", "field"], drop=False)
    gold_by_key = {
        key: value_to_string(row["gold"]) for key, row in v3_index.iterrows()
    }
    jury["gold"] = [
        gold_by_key[(row.docid, row.field)] for row in jury.itertuples(index=False)
    ]
    jury["candidate_available"] = [
        any(
            bool(exact_match(getattr(row, f"candidate_{position}"), row.gold))
            for position in POSITION_LABELS
        )
        for row in jury.itertuples(index=False)
    ]
    jury["v6_correct"] = [
        bool(exact_match(row.final_selected_value, row.gold))
        for row in jury.itertuples(index=False)
    ]
    jury["v3_correct"] = [
        bool(
            exact_match(
                getattr(row, f"candidate_{row.v3_selected_candidate}"), row.gold
            )
        )
        for row in jury.itertuples(index=False)
    ]
    jury["v1_llama_fallback_correct"] = [
        bool(exact_match(getattr(row, f"candidate_{row.llama_extractor_candidate}"), row.gold))
        for row in jury.itertuples(index=False)
    ]

    comparison_categories = []
    for row in jury.itertuples(index=False):
        if row.v3_correct and row.v6_correct:
            category = "both_correct"
        elif not row.v3_correct and row.v6_correct:
            category = "V3_wrong_V6_correct"
        elif row.v3_correct and not row.v6_correct:
            category = "V3_correct_V6_wrong"
        else:
            category = "both_wrong"
        comparison_categories.append(category)
    jury["v3_vs_v6_category"] = comparison_categories

    judges_evaluated["gold"] = [
        gold_by_key[(row.docid, row.field)]
        for row in judges_evaluated.itertuples(index=False)
    ]
    judges_evaluated["robust_correct"] = [
        bool(row.valid_vote and exact_match(row.selected_value, row.gold))
        for row in judges_evaluated.itertuples(index=False)
    ]
    judges_evaluated["selected_own_family_candidate"] = [
        bool(row.valid_vote and row.selected_source == row.judge_model_family)
        for row in judges_evaluated.itertuples(index=False)
    ]
    return jury, judges_evaluated


def position_distribution_with_abstention(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    counts = {
        value: int(frame[column].eq(value).sum())
        for value in [*POSITION_LABELS, "ABSTAIN"]
    }
    valid_count = sum(counts[position] for position in POSITION_LABELS)
    shares = {
        position: counts[position] / valid_count if valid_count else 0.0
        for position in POSITION_LABELS
    }
    return {
        "counts": counts,
        "shares_among_valid_votes": shares,
        "abstention_rate": counts["ABSTAIN"] / len(frame) if len(frame) else 0.0,
        "possible_position_bias": bool(
            valid_count and (max(shares.values()) > 0.50 or min(shares.values()) < 0.15)
        ),
        "position_bias_flag_rule": "flag if any valid A/B/C share is <0.15 or >0.50",
    }


def robust_judge_diagnostics(judges: pd.DataFrame) -> dict[str, Any]:
    diagnostics = {}
    for family in JUDGE_ORDER:
        subset = judges[judges["judge_model_family"].eq(family)]
        valid = subset[subset["valid_vote"]]
        self_selected = valid[valid["selected_own_family_candidate"]]
        non_self = valid[~valid["selected_own_family_candidate"]]
        correct = int(subset["robust_correct"].sum())
        diagnostics[family] = {
            "total_cases": len(subset),
            "valid_vote_count": len(valid),
            "abstention_count": len(subset) - len(valid),
            "coverage": len(valid) / len(subset) if len(subset) else 0.0,
            "exact_correct_count_over_all_65": correct,
            "exact_accuracy_over_all_65": correct / len(subset) if len(subset) else 0.0,
            "correct_count_among_valid_outputs": correct,
            "accuracy_among_valid_outputs": (
                correct / len(valid) if len(valid) else None
            ),
            "position_distribution": position_distribution_with_abstention(
                subset, "effective_vote"
            ),
            "selected_extractor_source_distribution": {
                source: int(valid["selected_source"].eq(source).sum())
                for source in MODEL_ORDER
            },
            "self_family_selection_count": len(self_selected),
            "self_family_selection_rate_among_valid": (
                len(self_selected) / len(valid) if len(valid) else None
            ),
            "correct_on_self_family_selections": int(
                self_selected["robust_correct"].sum()
            ),
            "accuracy_on_self_family_selections": (
                float(self_selected["robust_correct"].mean())
                if len(self_selected)
                else None
            ),
            "correct_on_non_self_family_selections": int(
                non_self["robust_correct"].sum()
            ),
            "accuracy_on_non_self_family_selections": (
                float(non_self["robust_correct"].mean()) if len(non_self) else None
            ),
            "evidence_exact_in_article_count": int(
                subset["evidence_exact_in_article"].map(
                    lambda value: parse_bool(value, "evidence_exact_in_article")
                ).sum()
            ),
            "evidence_case_insensitive_in_article_count": int(
                subset["evidence_case_insensitive_in_article"].map(
                    lambda value: parse_bool(
                        value, "evidence_case_insensitive_in_article"
                    )
                ).sum()
            ),
            "evidence_exact_in_article_rate_over_all_65": float(
                subset["evidence_exact_in_article"].map(
                    lambda value: parse_bool(value, "evidence_exact_in_article")
                ).mean()
            ),
            "evidence_case_insensitive_in_article_rate_over_all_65": float(
                subset["evidence_case_insensitive_in_article"].map(
                    lambda value: parse_bool(
                        value, "evidence_case_insensitive_in_article"
                    )
                ).mean()
            ),
        }
    return diagnostics


def robust_pairwise_agreement(judges: pd.DataFrame) -> dict[str, Any]:
    pivot = judges.pivot(
        index=["docid", "field"],
        columns="judge_model_family",
        values="effective_vote",
    )
    result = {}
    for left, right in [("llama", "qwen"), ("llama", "gemma"), ("qwen", "gemma")]:
        both_valid = pivot[left].isin(POSITION_LABELS) & pivot[right].isin(POSITION_LABELS)
        same = both_valid & pivot[left].eq(pivot[right])
        result[f"{left}_vs_{right}"] = {
            "total_cases": len(pivot),
            "both_valid_case_count": int(both_valid.sum()),
            "same_candidate_count": int(same.sum()),
            "same_candidate_rate_among_both_valid": (
                int(same.sum()) / int(both_valid.sum()) if both_valid.any() else None
            ),
        }
    return result


def robust_by_field(jury: pd.DataFrame, judges: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in TASK2_FIELDS:
        jury_field = jury[jury["field"].eq(field)]
        judge_field = judges[judges["field"].eq(field)]
        row = {
            "field": field,
            "case_count": len(jury_field),
            "candidate_available": int(jury_field["candidate_available"].sum()),
            "v1_correct": int(jury_field["v1_llama_fallback_correct"].sum()),
            "v3_correct": int(jury_field["v3_correct"].sum()),
            "v6_robust_jury_correct": int(jury_field["v6_correct"].sum()),
        }
        for family in JUDGE_ORDER:
            subset = judge_field[judge_field["judge_model_family"].eq(family)]
            row[f"{family}_verifier_correct"] = int(subset["robust_correct"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(frame: pd.DataFrame, gold: pd.DataFrame) -> dict[str, Any]:
    return evaluate_predictions(
        frame[["docid", *EVAL_FIELDS]],
        gold,
        fields=EVAL_FIELDS,
        id_col="docid",
        require_all_gold=True,
    )


def assert_reference(name: str, summary: dict[str, Any], expected: dict[str, float]) -> None:
    for metric, expected_value in expected.items():
        actual = summary[metric]
        if not math.isclose(actual, expected_value, rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError(
                f"{name} reference changed: {metric}={actual}, expected {expected_value}"
            )


def build_comparisons(
    summaries: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    headline = []
    for metric in EXPECTED_V1_METRICS:
        v1 = summaries["ensemble_v1"][metric]
        v3 = summaries["ensemble_v3"][metric]
        v6 = summaries["ensemble_v6"][metric]
        headline.append(
            {
                "metric": metric,
                "ensemble_v1": v1,
                "ensemble_v3": v3,
                "ensemble_v6": v6,
                "v6_minus_v1": v6 - v1,
                "v6_minus_v3": v6 - v3,
            }
        )
    per_field = []
    for field in EVAL_FIELDS:
        row: dict[str, Any] = {"field": field}
        for metric in [
            "exact_precision",
            "exact_recall",
            "exact_f1",
            "token_f1",
            "jaccard_similarity",
        ]:
            for version in ["ensemble_v1", "ensemble_v3", "ensemble_v6"]:
                row[f"{version}_{metric}"] = summaries[version]["per_field"][field][metric]
            row[f"v6_minus_v1_{metric}"] = (
                row[f"ensemble_v6_{metric}"] - row[f"ensemble_v1_{metric}"]
            )
            row[f"v6_minus_v3_{metric}"] = (
                row[f"ensemble_v6_{metric}"] - row[f"ensemble_v3_{metric}"]
            )
        per_field.append(row)
    return pd.DataFrame(headline), pd.DataFrame(per_field)


def run_robust_abstention(
    args: argparse.Namespace,
    paths: dict[str, Path],
    output_dir: Path,
) -> None:
    """Evaluate only the frozen 65-case jury; never reconstruct full DEV."""
    raw_sha256_before = file_sha256(paths["judge_raw_outputs"])
    judge_predictions_sha256_before = file_sha256(paths["judge_predictions"])
    validate_manifest(
        paths["run_manifest"],
        args.expected_max_new_tokens,
        robust_abstention=True,
    )
    raw_rows = read_jsonl(paths["judge_raw_outputs"])
    validate_raw_outputs(raw_rows)
    v3_mapping = load_v3_mapping_without_gold(paths["v3_predictions"])
    judges = validate_judges(
        load_judges_without_gold(paths["judge_predictions"]),
        v3_mapping,
        args.expected_max_new_tokens,
        robust_abstention=True,
    )

    raw_keys = {
        (
            value_to_string(row["judge_model_family"]),
            value_to_string(row["docid"]),
            value_to_string(row["field"]),
        )
        for row in raw_rows
    }
    judge_keys = set(
        zip(judges["judge_model_family"], judges["docid"], judges["field"])
    )
    if raw_keys != judge_keys:
        raise ValueError("Raw and long-form judge output keys differ")

    valid_count = int(judges["valid_vote"].sum())
    abstention_count = len(judges) - valid_count
    invalid = judges[~judges["valid_vote"]]
    invalid_keys = set(
        zip(invalid["judge_model_family"], invalid["docid"], invalid["field"])
    )
    expected_invalid = {("llama", os.environ["FORCE_CASE_035"], "product")}
    if valid_count != 194 or abstention_count != 1 or invalid_keys != expected_invalid:
        raise RuntimeError(
            "Controlled maxnew320 validity pattern changed: "
            f"valid={valid_count}, abstentions={abstention_count}, "
            f"invalid={sorted(invalid_keys)}"
        )

    non_gold_judge_columns = [
        "sample_index",
        "docid",
        "field",
        "judge_model_family",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
        "valid_vote",
        "effective_vote",
    ]
    non_gold_v3_columns = [
        "sample_index",
        "docid",
        "field",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
        "selected_candidate",
    ]
    frozen_jury = aggregate_robust_jury(
        judges[non_gold_judge_columns].copy(),
        v3_mapping[non_gold_v3_columns].copy(),
    )

    # Aggregation is now frozen. Gold-bearing artifacts may be loaded only below.
    v1, decisions = validate_v1(
        load_csv(paths["v1_predictions"], "Ensemble V1 predictions"),
        load_csv(paths["v1_decisions"], "Ensemble V1 decisions"),
    )
    if len(v1) != EXPECTED_ROWS:
        raise ValueError(f"Expected 317 V1 DEV rows; found {len(v1)}")
    all_different = decisions[
        decisions["agreement_pattern"].eq("all_three_different")
    ].copy()
    v3 = validate_v3_verifier(
        load_csv(paths["v3_predictions"], "V3 verifier predictions"),
        all_different,
    )
    mapping_columns = non_gold_v3_columns
    if not v3[mapping_columns].reset_index(drop=True).equals(
        v3_mapping[mapping_columns].reset_index(drop=True)
    ):
        raise RuntimeError("Post-aggregation V3 artifact differs from frozen non-gold mapping")
    jury, judges_evaluated = attach_robust_evaluation(frozen_jury, judges, v3)

    if len(jury) != EXPECTED_CASES or jury["final_selected_candidate"].isin(
        POSITION_LABELS
    ).sum() != EXPECTED_CASES:
        raise RuntimeError("Robust jury did not produce 65/65 final candidate decisions")
    available = jury[jury["candidate_available"]]
    unavailable = jury[~jury["candidate_available"]]
    if len(available) != 42 or len(unavailable) != 23:
        raise RuntimeError(
            f"Candidate availability changed: available={len(available)}, "
            f"unavailable={len(unavailable)}"
        )
    if int(unavailable["v6_correct"].sum()) != 0:
        raise RuntimeError("Candidate-only V6 was correct where no candidate matched gold")
    if int(jury["v1_llama_fallback_correct"].sum()) != 14:
        raise RuntimeError("V1 Llama fallback reference is no longer 14/65")
    if int(jury["v3_correct"].sum()) != 15:
        raise RuntimeError("V3 Qwen verifier reference is no longer 15/65")

    aggregation_types = [
        "unanimous_3_0",
        "majority_2_1",
        "all_three_different_qwen_tiebreak",
        "two_valid_agree",
        "two_valid_disagree_qwen_tiebreak",
        "two_valid_disagree_llama_extractor_fallback",
        "one_valid_qwen",
        "one_valid_llama_extractor_fallback",
        "zero_valid_llama_extractor_fallback",
    ]
    aggregation_type_counts = {
        category: int(jury["aggregation_type"].eq(category).sum())
        for category in aggregation_types
    }
    aggregation_type_metrics = {}
    for category in aggregation_types:
        subset = jury[jury["aggregation_type"].eq(category)]
        correct = int(subset["v6_correct"].sum())
        aggregation_type_metrics[category] = {
            "case_count": len(subset),
            "correct_count": correct,
            "accuracy": correct / len(subset) if len(subset) else None,
        }
    abstention_cases = jury[jury["abstained_judge_count"].gt(0)].copy()
    comparison_counts = {
        category: int(jury["v3_vs_v6_category"].eq(category).sum())
        for category in [
            "both_correct",
            "V3_wrong_V6_correct",
            "V3_correct_V6_wrong",
            "both_wrong",
        ]
    }
    fixes = comparison_counts["V3_wrong_V6_correct"]
    breaks = comparison_counts["V3_correct_V6_wrong"]

    changed = jury[
        jury["final_selected_candidate"].ne(jury["v3_selected_candidate"])
    ].copy()
    changed["fix_or_break"] = changed["v3_vs_v6_category"].map(
        {
            "V3_wrong_V6_correct": "fix",
            "V3_correct_V6_wrong": "break",
            "both_correct": "both_correct_changed_candidate",
            "both_wrong": "both_wrong_changed_candidate",
        }
    )
    changed_columns = [
        "docid",
        "field",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
        "llama_vote",
        "qwen_vote",
        "gemma_vote",
        "v3_selected_candidate",
        "final_selected_candidate",
        "gold",
        "v3_correct",
        "v6_correct",
        "fix_or_break",
    ]

    by_field = robust_by_field(jury, judges_evaluated)
    judge_diagnostics = robust_judge_diagnostics(judges_evaluated)
    pairwise = robust_pairwise_agreement(judges_evaluated)
    solvable_agreement = {
        "unanimous_jury": int(
            available["aggregation_type"].eq("unanimous_3_0").sum()
        ),
        "majority_2_1": int(
            available["aggregation_type"].eq("majority_2_1").sum()
        ),
        "all_three_different_tie": int(
            available["aggregation_type"]
            .eq("all_three_different_qwen_tiebreak")
            .sum()
        ),
        "abstention_case": int(available["abstained_judge_count"].gt(0).sum()),
    }
    if sum(solvable_agreement.values()) != len(available):
        raise RuntimeError("Solvable-case agreement categories do not sum to 42")

    jury.to_csv(
        output_dir / "robust_jury_predictions.csv", index=False, encoding="utf-8"
    )
    by_field.to_csv(
        output_dir / "robust_jury_by_field.csv", index=False, encoding="utf-8"
    )
    changed[changed_columns].to_csv(
        output_dir / "robust_jury_vs_v3_cases.csv", index=False, encoding="utf-8"
    )
    abstention_cases.to_csv(
        output_dir / "robust_jury_abstention_cases.csv", index=False, encoding="utf-8"
    )

    v6_correct = int(jury["v6_correct"].sum())
    final_position_counts = {
        position: int(jury["final_selected_candidate"].eq(position).sum())
        for position in POSITION_LABELS
    }
    final_source_counts = {
        source: int(jury["final_selected_source"].eq(source).sum())
        for source in MODEL_ORDER
    }
    final_position_shares = {
        position: final_position_counts[position] / len(jury)
        for position in POSITION_LABELS
    }
    summary = {
        "experiment": "Ensemble V6 maxnew320 robust abstention jury on 65 SFT DEV disagreements",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "evaluation_mode": "robust_abstention",
        "official_validation_used": False,
        "model_inference_run": False,
        "training_run": False,
        "full_317_reconstruction_performed": False,
        "raw_outputs_modified": False,
        "gold_used_during_inference": False,
        "gold_used_during_aggregation": False,
        "expected_judge_outputs": EXPECTED_JUDGE_OUTPUTS,
        "valid_judge_outputs": valid_count,
        "abstained_judge_outputs": abstention_count,
        "abstention_cases": len(abstention_cases),
        "invalid_judge_outputs": invalid[
            [
                "judge_model_family",
                "docid",
                "field",
                "parse_success",
                "schema_success",
            ]
        ].to_dict("records"),
        "qwen_v6_matches_existing_v3_count": EXPECTED_CASES,
        "qwen_v6_matches_existing_v3_rate": 1.0,
        "standalone_judges": judge_diagnostics,
        "robust_jury": {
            "final_decision_count": len(jury),
            "exact_correct_count": v6_correct,
            "exact_accuracy": v6_correct / len(jury),
            "aggregation_type_counts": aggregation_type_counts,
            "aggregation_type_metrics": aggregation_type_metrics,
            "cases_with_any_abstention": len(abstention_cases),
            "correct_among_abstention_cases": int(
                abstention_cases["v6_correct"].sum()
            ),
            "accuracy_among_abstention_cases": (
                float(abstention_cases["v6_correct"].mean())
                if len(abstention_cases)
                else None
            ),
            "final_position_distribution": {
                "counts": final_position_counts,
                "shares": final_position_shares,
                "possible_position_bias": bool(
                    max(final_position_shares.values()) > 0.50
                    or min(final_position_shares.values()) < 0.15
                ),
                "position_bias_flag_rule": (
                    "flag if any final A/B/C share is <0.15 or >0.50"
                ),
            },
            "final_extractor_source_distribution": final_source_counts,
        },
        "method_comparison_65": {
            "v1_llama_fallback_correct": 14,
            "v3_qwen_verifier_correct": 15,
            "v4_maxnew512_correct": 14,
            "v5_field_aware_correct": 14,
            "v6_robust_jury_correct": v6_correct,
        },
        "v3_vs_v6": {
            **comparison_counts,
            "fixes": fixes,
            "breaks": breaks,
            "net_fixes_minus_breaks": fixes - breaks,
            "changed_final_candidate_count": len(changed),
        },
        "solvable_analysis": {
            "candidate_available_count": len(available),
            "v6_correct_among_candidate_available": int(
                available["v6_correct"].sum()
            ),
            "v6_accuracy_among_candidate_available": float(
                available["v6_correct"].mean()
            ),
            "candidate_unavailable_count": len(unavailable),
            "v6_correct_among_candidate_unavailable": int(
                unavailable["v6_correct"].sum()
            ),
            "agreement_distribution_among_solvable": solvable_agreement,
        },
        "pairwise_judge_agreement": pairwise,
        "per_field": by_field.to_dict("records"),
        "max_input_tokens": 32000,
        "max_new_tokens": args.expected_max_new_tokens,
        "do_sample": False,
        "candidate_only_selection": True,
        "new_candidate_generation_allowed": False,
        "input_paths": {
            name: str(path)
            for name, path in paths.items()
            if name != "jury_predictions"
        },
        "input_sha256": {
            name: file_sha256(path)
            for name, path in paths.items()
            if name != "jury_predictions"
        },
        "output_files": [
            "robust_jury_predictions.csv",
            "robust_jury_summary.json",
            "robust_jury_by_field.csv",
            "robust_jury_vs_v3_cases.csv",
            "robust_jury_abstention_cases.csv",
        ],
    }
    raw_sha256_after = file_sha256(paths["judge_raw_outputs"])
    judge_predictions_sha256_after = file_sha256(paths["judge_predictions"])
    if raw_sha256_after != raw_sha256_before:
        raise RuntimeError("Raw judge outputs changed during CPU-only evaluation")
    if judge_predictions_sha256_after != judge_predictions_sha256_before:
        raise RuntimeError("Long-form judge predictions changed during CPU-only evaluation")
    summary["raw_judge_outputs_sha256_before"] = raw_sha256_before
    summary["raw_judge_outputs_sha256_after"] = raw_sha256_after
    summary["judge_predictions_sha256_before"] = judge_predictions_sha256_before
    summary["judge_predictions_sha256_after"] = judge_predictions_sha256_after
    (output_dir / "robust_jury_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("ROBUST V6 ABSTENTION EVALUATION PASSED")
    print(f"Judge outputs: valid={valid_count}/195 abstain={abstention_count}/195")
    print("Qwen reproduction: 65/65")
    print(f"Final robust jury: {v6_correct}/65 ({v6_correct / 65:.6f})")
    print(f"V3 comparison: fixes={fixes} breaks={breaks} net={fixes - breaks:+d}")
    print("Full 317 DEV reconstruction: not performed")
    print(f"Saved robust 65-case evaluation to: {output_dir}")


def main() -> None:
    args = parse_args()
    paths = {
        "v1_predictions": resolve_path(args.v1_predictions),
        "v1_decisions": resolve_path(args.v1_decisions),
        "v3_predictions": resolve_path(args.v3_predictions),
        "judge_predictions": resolve_path(args.judge_predictions),
        "judge_raw_outputs": resolve_path(args.judge_raw_outputs),
        "jury_predictions": resolve_path(args.jury_predictions),
        "run_manifest": resolve_path(args.run_manifest),
    }
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.expected_max_new_tokens not in {160, 320}:
        raise ValueError("Expected max_new_tokens must be 160 or 320")
    if args.robust_abstention:
        if args.expected_max_new_tokens != 320:
            raise ValueError("The controlled robust-abstention evaluation requires max_new_tokens=320")
        run_robust_abstention(args, paths, output_dir)
        return
    validate_manifest(paths["run_manifest"], args.expected_max_new_tokens)
    validate_raw_outputs(read_jsonl(paths["judge_raw_outputs"]))
    v1, decisions = validate_v1(
        load_csv(paths["v1_predictions"], "Ensemble V1 predictions"),
        load_csv(paths["v1_decisions"], "Ensemble V1 decisions"),
    )
    if len(v1) != EXPECTED_ROWS:
        raise ValueError(f"Expected 317 V1 DEV rows; found {len(v1)}")
    all_different = decisions[decisions["agreement_pattern"].eq("all_three_different")].copy()
    v3 = validate_v3_verifier(
        load_csv(paths["v3_predictions"], "V3 verifier predictions"), all_different
    )
    judges = validate_judges(
        load_csv(paths["judge_predictions"], "V6 judge predictions"),
        v3,
        args.expected_max_new_tokens,
    )
    jury = validate_jury(load_csv(paths["jury_predictions"], "V6 jury predictions"), judges, v3)

    v6_verifier = jury[["docid", "field", "final_selected_value"]].rename(
        columns={"final_selected_value": "selected_value"}
    )
    ensemble_v3, v3_changes = reconstruct(v1, decisions, v3, "V3")
    ensemble_v6, v6_changes = reconstruct(v1, decisions, v6_verifier, "V6")
    gold = build_gold(v1)
    results = {
        "ensemble_v1": evaluate(v1, gold),
        "ensemble_v3": evaluate(ensemble_v3, gold),
        "ensemble_v6": evaluate(ensemble_v6, gold),
    }
    summaries = {name: metric_summary(result) for name, result in results.items()}
    assert_reference("V1", summaries["ensemble_v1"], EXPECTED_V1_METRICS)
    assert_reference("V3", summaries["ensemble_v3"], EXPECTED_V3_METRICS)

    headline, per_field = build_comparisons(summaries)
    ensemble_v6.to_csv(
        output_dir / "ensemble_v6_predictions.csv", index=False, encoding="utf-8"
    )
    headline.to_csv(
        output_dir / "ensemble_v6_metric_comparison.csv", index=False, encoding="utf-8"
    )
    per_field.to_csv(
        output_dir / "ensemble_v6_per_field_metrics.csv", index=False, encoding="utf-8"
    )
    summary = {
        "experiment": "Ensemble V6 multi-verifier jury reconstruction on SFT DEV",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "official_validation_used": False,
        "gold_used_for_verifier_selection": False,
        "strict_gate_passed": True,
        "judge_output_count": len(judges),
        "judge_parse_success_count": EXPECTED_JUDGE_OUTPUTS,
        "judge_schema_success_count": EXPECTED_JUDGE_OUTPUTS,
        "jury_case_count": len(jury),
        "max_new_tokens": args.expected_max_new_tokens,
        "qwen_v6_matches_existing_v3_count": EXPECTED_CASES,
        "qwen_v6_matches_existing_v3_rate": 1.0,
        "v1_unchanged_outside_65_case_scope": True,
        "v3_and_v6_candidate_mappings_identical": True,
        "v3_actual_prediction_value_change_count": v3_changes,
        "v6_actual_prediction_value_change_count": v6_changes,
        "metrics": summaries,
        "v6_minus_v1": {
            metric: summaries["ensemble_v6"][metric] - summaries["ensemble_v1"][metric]
            for metric in EXPECTED_V1_METRICS
        },
        "v6_minus_v3": {
            metric: summaries["ensemble_v6"][metric] - summaries["ensemble_v3"][metric]
            for metric in EXPECTED_V1_METRICS
        },
        "v4_reconstruction_in_this_evaluator": False,
        "v5_reconstruction_in_this_evaluator": False,
        "input_paths": {name: str(path) for name, path in paths.items()},
        "input_sha256": {name: file_sha256(path) for name, path in paths.items()},
        "output_files": [
            "ensemble_v6_predictions.csv",
            "ensemble_v6_metric_comparison.csv",
            "ensemble_v6_per_field_metrics.csv",
            "ensemble_v6_summary.json",
        ],
    }
    (output_dir / "ensemble_v6_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved Ensemble V6 reconstruction/evaluation to: {output_dir}")
    for row in headline.itertuples(index=False):
        print(
            f"{row.metric}: V1={row.ensemble_v1:.12f} "
            f"V3={row.ensemble_v3:.12f} V6={row.ensemble_v6:.12f} "
            f"V6-V1={row.v6_minus_v1:+.12f} V6-V3={row.v6_minus_v3:+.12f}"
        )


if __name__ == "__main__":
    main()
