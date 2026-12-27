"""Diagnose Ensemble V2 confidence rankings on the 65 SFT DEV disagreements.

This script is diagnostic only. It ranks candidates independently within each
scoring model using candidate_content_mean_logprob, then attaches gold solely
for evaluation. It does not compare raw scores across model families, tune a
threshold, define a final selector, or read official FORCE validation data.
"""

from __future__ import annotations

import os
import argparse
import hashlib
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
    conservative_vote_normalize,
)
from src.evaluate import EVAL_FIELDS, exact_match, value_to_string  # noqa: E402


MODEL_ORDER = ["llama", "qwen", "gemma"]
TASK2_FIELDS = EVAL_FIELDS[1:]
EXPECTED_CASES = 65
EXPECTED_SCORER_CASE_GROUPS = EXPECTED_CASES * len(MODEL_ORDER)
EXPECTED_RECORDS = EXPECTED_CASES * len(MODEL_ORDER) * len(MODEL_ORDER)
SCORE_COLUMN = "candidate_content_mean_logprob"
INVALID_DOCID = os.environ["FORCE_CASE_025"]

DEFAULT_INPUT = (
    "outputs/ensemble_llama_qwen_gemma/confidence_v2_sft_dev/"
    "combined_raw_candidate_confidence.csv"
)
DEFAULT_AUDIT = (
    "outputs/ensemble_llama_qwen_gemma/confidence_v2_sft_dev/"
    "confidence_collection_audit.json"
)
DEFAULT_OUTPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/confidence_v2_sft_dev/diagnostics"
)

RANKING_COLUMNS = [
    "sample_index",
    "docid",
    "field",
    "scoring_model",
    "candidate_source",
    "candidate_value",
    SCORE_COLUMN,
    "within_scorer_rank",
    "borda_points_from_scorer",
    "top1_minus_top2_candidate_gap",
    "scorer_top_choice",
    "candidate_correct",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--audit", default=DEFAULT_AUDIT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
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


def read_audit(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing confidence audit: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required_controls = {
        "status": "PASS",
        "official_validation_used": False,
        "gold_used_for_scoring": False,
        "selector_implemented": False,
        "thresholds_tuned": False,
        "case_count": EXPECTED_CASES,
        "total_candidate_score_count": EXPECTED_RECORDS,
        "expected_total_candidate_score_count": EXPECTED_RECORDS,
    }
    for key, expected in required_controls.items():
        if payload.get(key) != expected:
            raise ValueError(
                f"Confidence audit failed control {key}: "
                f"found {payload.get(key)!r}, expected {expected!r}"
            )
    if payload.get("scoring_models") != MODEL_ORDER:
        raise ValueError("Confidence audit scoring_models differ from llama/qwen/gemma")
    if payload.get("candidate_sources") != MODEL_ORDER:
        raise ValueError("Confidence audit candidate_sources differ from llama/qwen/gemma")
    per_scorer = payload.get("per_scorer")
    if not isinstance(per_scorer, dict):
        raise ValueError("Confidence audit has no per_scorer object")
    for scorer in MODEL_ORDER:
        values = per_scorer.get(scorer, {})
        if values.get("candidate_score_count") != EXPECTED_CASES * len(MODEL_ORDER):
            raise ValueError(f"Audit candidate count is incomplete for scorer={scorer}")
        if values.get("case_count") != EXPECTED_CASES:
            raise ValueError(f"Audit case count is incomplete for scorer={scorer}")
        if values.get("prompt_left_truncated_count") != 0:
            raise ValueError(f"Audit reports prompt truncation for scorer={scorer}")
    return payload


def load_and_validate_matrix(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing combined confidence file: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = [
        "sample_index",
        "docid",
        "field",
        "scoring_model",
        "candidate_source",
        "candidate_value",
        "llama_candidate",
        "qwen_candidate",
        "gemma_candidate",
        "gold",
        "gold_used_for_scoring",
        "max_input_tokens",
        "prompt_left_truncated",
        SCORE_COLUMN,
    ]
    require_columns(frame, required, "combined confidence matrix")
    if len(frame) != EXPECTED_RECORDS:
        raise ValueError(f"Found {len(frame)} records; expected {EXPECTED_RECORDS}")
    if INVALID_DOCID in set(frame["docid"]):
        raise ValueError(f"Invalid docid {INVALID_DOCID} entered the diagnostic matrix")
    if set(frame["scoring_model"]) != set(MODEL_ORDER):
        raise ValueError(f"Unexpected scoring models: {sorted(set(frame['scoring_model']))}")
    if set(frame["candidate_source"]) != set(MODEL_ORDER):
        raise ValueError(f"Unexpected candidate sources: {sorted(set(frame['candidate_source']))}")
    unexpected_fields = sorted(set(frame["field"]) - set(TASK2_FIELDS))
    if unexpected_fields:
        raise ValueError(f"Unexpected non-Task-2 fields: {unexpected_fields}")
    if set(frame["gold_used_for_scoring"].str.strip().str.lower()) != {"false"}:
        raise ValueError("Some records do not prove gold_used_for_scoring=false")
    if set(frame["prompt_left_truncated"].str.strip().str.lower()) != {"false"}:
        raise ValueError("Some records report prompt truncation")
    if set(frame["max_input_tokens"]) != {"3072"}:
        raise ValueError("Confidence records do not all use max_input_tokens=3072")

    frame[SCORE_COLUMN] = pd.to_numeric(frame[SCORE_COLUMN], errors="raise")
    if not frame[SCORE_COLUMN].map(math.isfinite).all():
        raise ValueError(f"{SCORE_COLUMN} contains non-finite values")

    key_columns = ["docid", "field", "scoring_model", "candidate_source"]
    if frame[key_columns].duplicated().any():
        duplicates = frame.loc[frame[key_columns].duplicated(), key_columns].head(10)
        raise ValueError(f"Duplicate matrix records:\n{duplicates.to_string(index=False)}")

    case_keys = frame[["docid", "field"]].drop_duplicates()
    if len(case_keys) != EXPECTED_CASES:
        raise ValueError(f"Found {len(case_keys)} unique cases; expected {EXPECTED_CASES}")
    scorer_case_groups = frame[["docid", "field", "scoring_model"]].drop_duplicates()
    if len(scorer_case_groups) != EXPECTED_SCORER_CASE_GROUPS:
        raise ValueError(
            f"Found {len(scorer_case_groups)} scorer/case groups; "
            f"expected {EXPECTED_SCORER_CASE_GROUPS}"
        )

    for (docid, field), case in frame.groupby(["docid", "field"], sort=False):
        if len(case) != 9:
            raise ValueError(f"docid={docid} field={field} has {len(case)} rows; expected 9")
        if set(case["scoring_model"]) != set(MODEL_ORDER):
            raise ValueError(f"Incomplete scorers for docid={docid} field={field}")
        for scorer, scorer_group in case.groupby("scoring_model", sort=False):
            if len(scorer_group) != 3 or set(scorer_group["candidate_source"]) != set(MODEL_ORDER):
                raise ValueError(
                    f"Incomplete candidates for docid={docid} field={field} scorer={scorer}"
                )
        for column in [
            "sample_index",
            "gold",
            "llama_candidate",
            "qwen_candidate",
            "gemma_candidate",
        ]:
            if case[column].nunique(dropna=False) != 1:
                raise ValueError(f"{column} differs within docid={docid} field={field}")
        for source in MODEL_ORDER:
            expected_value = case[f"{source}_candidate"].iloc[0]
            values = case.loc[case["candidate_source"] == source, "candidate_value"].unique()
            if len(values) != 1 or values[0] != expected_value:
                raise ValueError(
                    f"Candidate mismatch for docid={docid} field={field} source={source}"
                )
        normalized = {
            conservative_vote_normalize(case[f"{source}_candidate"].iloc[0])
            for source in MODEL_ORDER
        }
        if len(normalized) != 3:
            raise ValueError(
                f"docid={docid} field={field} is not all-three-different under V1 normalization"
            )
    return frame


def rank_candidates_without_gold(frame: pd.DataFrame) -> pd.DataFrame:
    """Rank within each scorer. This function deliberately never reads gold."""
    ranked_groups: list[pd.DataFrame] = []
    group_columns = ["docid", "field", "scoring_model"]
    for key, group in frame.groupby(group_columns, sort=False):
        ordered = group.sort_values(SCORE_COLUMN, ascending=False, kind="mergesort").copy()
        scores = ordered[SCORE_COLUMN].tolist()
        if len(scores) != 3:
            raise ValueError(f"Ranking group {key} has {len(scores)} rows; expected 3")
        if len(set(scores)) != 3:
            tied = ordered[["candidate_source", SCORE_COLUMN]].to_dict("records")
            raise ValueError(
                f"Exact within-scorer score tie for group={key}; refusing an arbitrary "
                f"tie-break: {tied}"
            )
        ordered["within_scorer_rank"] = [1, 2, 3]
        ordered["borda_points_from_scorer"] = [2, 1, 0]
        ordered["top1_minus_top2_candidate_gap"] = scores[0] - scores[1]
        ordered["scorer_top_choice"] = ordered["within_scorer_rank"].eq(1)
        ranked_groups.append(ordered)
    rankings = pd.concat(ranked_groups, ignore_index=True)
    if len(rankings) != EXPECTED_RECORDS:
        raise RuntimeError("Ranked matrix row count changed unexpectedly")
    return rankings


def attach_gold_evaluation(rankings: pd.DataFrame) -> pd.DataFrame:
    """Attach correctness only after score-only ranking is frozen."""
    evaluated = rankings.copy()
    evaluated["candidate_correct"] = evaluated.apply(
        lambda row: bool(exact_match(row["candidate_value"], row["gold"])),
        axis=1,
    )
    return evaluated


def exact_accuracy(correct_count: int, total: int) -> float | None:
    return correct_count / total if total else None


def build_case_preference_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (docid, field), case in rankings.groupby(["docid", "field"], sort=False):
        anchor = case.iloc[0]
        top = case[case["scorer_top_choice"]]
        if len(top) != 3 or set(top["scoring_model"]) != set(MODEL_ORDER):
            raise RuntimeError(f"Case docid={docid} field={field} lacks three unique top choices")
        top_by_scorer = top.set_index("scoring_model")["candidate_source"].to_dict()
        choice_counts = Counter(top_by_scorer.values())
        if len(choice_counts) == 1:
            agreement = "all_three_scorers_agree"
        elif len(choice_counts) == 2:
            agreement = "exactly_two_scorers_agree"
        else:
            agreement = "all_three_scorers_differ"
        majority_sources = [source for source, count in choice_counts.items() if count >= 2]
        majority_source = majority_sources[0] if len(majority_sources) == 1 else ""
        candidates = {
            source: value_to_string(anchor[f"{source}_candidate"]) for source in MODEL_ORDER
        }
        gold = value_to_string(anchor["gold"])
        majority_correct: bool | None = None
        if majority_source:
            majority_correct = bool(exact_match(candidates[majority_source], gold))

        points = {
            source: int(case.loc[case["candidate_source"] == source, "borda_points_from_scorer"].sum())
            for source in MODEL_ORDER
        }
        max_points = max(points.values())
        borda_winners = [source for source, value in points.items() if value == max_points]
        unique_borda = len(borda_winners) == 1
        borda_winner = borda_winners[0] if unique_borda else ""
        borda_correct: bool | None = None
        if unique_borda:
            borda_correct = bool(exact_match(candidates[borda_winner], gold))

        rows.append(
            {
                "sample_index": anchor["sample_index"],
                "docid": docid,
                "field": field,
                "gold": gold,
                "llama_candidate": candidates["llama"],
                "qwen_candidate": candidates["qwen"],
                "gemma_candidate": candidates["gemma"],
                "llama_scorer_top_choice": top_by_scorer["llama"],
                "qwen_scorer_top_choice": top_by_scorer["qwen"],
                "gemma_scorer_top_choice": top_by_scorer["gemma"],
                "scorer_agreement_pattern": agreement,
                "preference_majority_candidate": majority_source,
                "preference_majority_value": candidates[majority_source] if majority_source else "",
                "diagnostic_majority_correct": majority_correct,
                "llama_fallback_correct": bool(exact_match(candidates["llama"], gold)),
                "llama_candidate_correct": bool(exact_match(candidates["llama"], gold)),
                "qwen_candidate_correct": bool(exact_match(candidates["qwen"], gold)),
                "gemma_candidate_correct": bool(exact_match(candidates["gemma"], gold)),
                "llama_borda_points": points["llama"],
                "qwen_borda_points": points["qwen"],
                "gemma_borda_points": points["gemma"],
                "borda_status": "unique_winner" if unique_borda else "tie",
                "borda_winner": borda_winner,
                "borda_winner_correct": borda_correct,
            }
        )
    result = pd.DataFrame(rows)
    if len(result) != EXPECTED_CASES:
        raise RuntimeError(f"Built {len(result)} case summaries; expected {EXPECTED_CASES}")
    return result


def build_self_preference_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    rows = []
    top = rankings[rankings["scorer_top_choice"]].copy()
    for scorer in MODEL_ORDER:
        scorer_top = top[top["scoring_model"] == scorer]
        if len(scorer_top) != EXPECTED_CASES:
            raise RuntimeError(f"Scorer={scorer} has {len(scorer_top)} top choices")
        self_rows = scorer_top[scorer_top["candidate_source"] == scorer]
        nonself_rows = scorer_top[scorer_top["candidate_source"] != scorer]
        self_correct = int(self_rows["candidate_correct"].sum())
        nonself_correct = int(nonself_rows["candidate_correct"].sum())
        top_correct = int(scorer_top["candidate_correct"].sum())
        source_counts = scorer_top["candidate_source"].value_counts().to_dict()
        rows.append(
            {
                "scoring_model": scorer,
                "total_cases": len(scorer_top),
                "llama_candidate_rank1_count": int(source_counts.get("llama", 0)),
                "qwen_candidate_rank1_count": int(source_counts.get("qwen", 0)),
                "gemma_candidate_rank1_count": int(source_counts.get("gemma", 0)),
                "self_preference_count": len(self_rows),
                "self_preference_rate": len(self_rows) / len(scorer_top),
                "self_preference_percentage": 100 * len(self_rows) / len(scorer_top),
                "self_preference_correct_count": self_correct,
                "self_preference_accuracy": exact_accuracy(self_correct, len(self_rows)),
                "nonself_preference_count": len(nonself_rows),
                "nonself_preference_correct_count": nonself_correct,
                "nonself_preference_accuracy": exact_accuracy(nonself_correct, len(nonself_rows)),
                "top_choice_correct_count": top_correct,
                "top_choice_accuracy": top_correct / len(scorer_top),
            }
        )
    return pd.DataFrame(rows)


def describe_series(values: pd.Series, prefix: str) -> dict[str, float | None]:
    if len(values) == 0:
        return {
            f"{prefix}_mean": None,
            f"{prefix}_median": None,
            f"{prefix}_min": None,
            f"{prefix}_q1": None,
            f"{prefix}_q3": None,
            f"{prefix}_max": None,
        }
    return {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_median": float(values.median()),
        f"{prefix}_min": float(values.min()),
        f"{prefix}_q1": float(values.quantile(0.25)),
        f"{prefix}_q3": float(values.quantile(0.75)),
        f"{prefix}_max": float(values.max()),
    }


def build_confidence_gap_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    top = rankings[rankings["scorer_top_choice"]].copy()
    rows = []
    for scorer in MODEL_ORDER:
        scorer_top = top[top["scoring_model"] == scorer]
        correct = scorer_top[scorer_top["candidate_correct"]]
        wrong = scorer_top[~scorer_top["candidate_correct"]]
        rows.append(
            {
                "scoring_model": scorer,
                "total_cases": len(scorer_top),
                "correct_top_choice_count": len(correct),
                "wrong_top_choice_count": len(wrong),
                **describe_series(scorer_top["top1_minus_top2_candidate_gap"], "all_gap"),
                **describe_series(correct["top1_minus_top2_candidate_gap"], "correct_gap"),
                **describe_series(wrong["top1_minus_top2_candidate_gap"], "wrong_gap"),
            }
        )
    return pd.DataFrame(rows)


def build_per_field_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    top = rankings[rankings["scorer_top_choice"]].copy()
    rows = []
    for scorer in MODEL_ORDER:
        for field in TASK2_FIELDS:
            selected = top[(top["scoring_model"] == scorer) & (top["field"] == field)]
            correct_count = int(selected["candidate_correct"].sum())
            source_counts = selected["candidate_source"].value_counts().to_dict()
            rows.append(
                {
                    "scoring_model": scorer,
                    "field": field,
                    "case_count": len(selected),
                    "top_choice_exact_correct_count": correct_count,
                    "top_choice_exact_accuracy": exact_accuracy(correct_count, len(selected)),
                    "llama_candidate_rank1_count": int(source_counts.get("llama", 0)),
                    "qwen_candidate_rank1_count": int(source_counts.get("qwen", 0)),
                    "gemma_candidate_rank1_count": int(source_counts.get("gemma", 0)),
                    "self_preference_count": int((selected["candidate_source"] == scorer).sum()),
                }
            )
    return pd.DataFrame(rows)


def frame_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [json_safe(row) for row in frame.to_dict("records")]


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def summarize(
    rankings: pd.DataFrame,
    cases: pd.DataFrame,
    self_preference: pd.DataFrame,
    gaps: pd.DataFrame,
    per_field: pd.DataFrame,
) -> dict[str, Any]:
    top = rankings[rankings["scorer_top_choice"]]
    agreement_counts = cases["scorer_agreement_pattern"].value_counts().to_dict()
    agreement = {}
    for pattern in [
        "all_three_scorers_agree",
        "exactly_two_scorers_agree",
        "all_three_scorers_differ",
    ]:
        count = int(agreement_counts.get(pattern, 0))
        agreement[pattern] = {
            "count": count,
            "percentage": 100 * count / EXPECTED_CASES,
        }

    resolved = cases[cases["preference_majority_candidate"] != ""]
    resolved_correct = int(resolved["diagnostic_majority_correct"].sum())
    fallback_correct = int(resolved["llama_fallback_correct"].sum())
    unresolved = cases[cases["scorer_agreement_pattern"] == "all_three_scorers_differ"]
    at_least_one = unresolved[
        ["llama_candidate_correct", "qwen_candidate_correct", "gemma_candidate_correct"]
    ].any(axis=1)
    unique_borda = cases[cases["borda_status"] == "unique_winner"]
    borda_correct = int(unique_borda["borda_winner_correct"].sum())

    top_choice_accuracy = {}
    for scorer in MODEL_ORDER:
        selected = top[top["scoring_model"] == scorer]
        correct = int(selected["candidate_correct"].sum())
        top_choice_accuracy[scorer] = {
            "correct_count": correct,
            "case_count": len(selected),
            "accuracy": correct / len(selected),
        }

    return {
        "matrix": {
            "case_count": int(cases.shape[0]),
            "scorer_case_group_count": int(
                rankings[["docid", "field", "scoring_model"]].drop_duplicates().shape[0]
            ),
            "record_count": int(rankings.shape[0]),
            "primary_score": SCORE_COLUMN,
        },
        "top_choice_accuracy_by_scorer": top_choice_accuracy,
        "self_preference": {
            row["scoring_model"]: json_safe(row)
            for row in self_preference.to_dict("records")
        },
        "scorer_preference_agreement": agreement,
        "diagnostic_preference_majority": {
            "resolved_case_count": len(resolved),
            "correct_count": resolved_correct,
            "accuracy_among_resolved": exact_accuracy(resolved_correct, len(resolved)),
            "llama_fallback_correct_on_same_cases": fallback_correct,
            "llama_fallback_accuracy_on_same_cases": exact_accuracy(
                fallback_correct, len(resolved)
            ),
        },
        "unresolved_all_three_preferences_differ": {
            "case_count": len(unresolved),
            "llama_candidate_correct_count": int(unresolved["llama_candidate_correct"].sum()),
            "qwen_candidate_correct_count": int(unresolved["qwen_candidate_correct"].sum()),
            "gemma_candidate_correct_count": int(unresolved["gemma_candidate_correct"].sum()),
            "at_least_one_candidate_correct_count": int(at_least_one.sum()),
            "none_correct_count": int((~at_least_one).sum()),
        },
        "borda_diagnostic": {
            "unique_winner_count": len(unique_borda),
            "unique_winner_correct_count": borda_correct,
            "unique_winner_accuracy": exact_accuracy(borda_correct, len(unique_borda)),
            "tie_count": int((cases["borda_status"] == "tie").sum()),
            "ties_resolved": False,
        },
        "confidence_gap_by_scorer": {
            row["scoring_model"]: json_safe(row) for row in gaps.to_dict("records")
        },
        "top_choice_accuracy_by_field": frame_records(per_field),
    }


def sort_outputs(rankings: pd.DataFrame, cases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    scorer_order = {name: index for index, name in enumerate(MODEL_ORDER)}
    source_order = scorer_order
    field_order = {name: index for index, name in enumerate(TASK2_FIELDS)}
    ranked = rankings.copy()
    ranked["_sample"] = pd.to_numeric(ranked["sample_index"], errors="raise")
    ranked["_field"] = ranked["field"].map(field_order)
    ranked["_scorer"] = ranked["scoring_model"].map(scorer_order)
    ranked["_source"] = ranked["candidate_source"].map(source_order)
    ranked = ranked.sort_values(["_sample", "_field", "_scorer", "_source"]).drop(
        columns=["_sample", "_field", "_scorer", "_source"]
    )
    case_rows = cases.copy()
    case_rows["_sample"] = pd.to_numeric(case_rows["sample_index"], errors="raise")
    case_rows["_field"] = case_rows["field"].map(field_order)
    case_rows = case_rows.sort_values(["_sample", "_field"]).drop(
        columns=["_sample", "_field"]
    )
    return ranked, case_rows


def main() -> None:
    args = parse_args()
    input_path = resolve_path(args.input)
    audit_path = resolve_path(args.audit)
    output_dir = resolve_path(args.output_dir)

    audit = read_audit(audit_path)
    raw = load_and_validate_matrix(input_path)
    score_only_rankings = rank_candidates_without_gold(raw)
    rankings = attach_gold_evaluation(score_only_rankings)
    cases = build_case_preference_summary(rankings)
    self_preference = build_self_preference_summary(rankings)
    gaps = build_confidence_gap_summary(rankings)
    per_field = build_per_field_summary(rankings)
    rankings, cases = sort_outputs(rankings, cases)

    summary = summarize(rankings, cases, self_preference, gaps, per_field)
    summary.update(
        {
            "experiment": "Ensemble V2 SFT DEV confidence diagnostics only",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "input": str(input_path),
            "input_sha256": file_sha256(input_path),
            "audit": str(audit_path),
            "audit_sha256": file_sha256(audit_path),
            "audit_status": audit["status"],
            "scope": "65 all-three-different field cases from 317-example SFT DEV",
            "official_validation_used": False,
            "gold_used_for_ranking": False,
            "gold_used_after_ranking_for_evaluation": True,
            "raw_cross_model_logprobs_compared": False,
            "thresholds_tuned": False,
            "final_selector_implemented": False,
            "v3_evidence_verifier_used": False,
            "exact_match_function": "src.evaluate.exact_match",
            "ranking_rule": (
                "Within each scoring model only, sort candidate_content_mean_logprob "
                "descending. Exact score ties abort instead of receiving an arbitrary winner."
            ),
            "borda_rule": "Within-scorer rank 1/2/3 receives 2/1/0 points; ties remain unresolved.",
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    rankings[RANKING_COLUMNS].to_csv(
        output_dir / "scorer_candidate_rankings.csv", index=False, encoding="utf-8"
    )
    cases.to_csv(output_dir / "case_preference_summary.csv", index=False, encoding="utf-8")
    self_preference.to_csv(
        output_dir / "self_preference_summary.csv", index=False, encoding="utf-8"
    )
    gaps.to_csv(output_dir / "confidence_gap_summary.csv", index=False, encoding="utf-8")
    per_field.to_csv(
        output_dir / "scorer_top_choice_accuracy_by_field.csv", index=False, encoding="utf-8"
    )
    (output_dir / "diagnostic_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(json_safe(summary), indent=2, ensure_ascii=False))
    print(f"Saved Ensemble V2 DEV diagnostics to: {output_dir}")
    print("No selector was frozen and no threshold was tuned.")


if __name__ == "__main__":
    main()
