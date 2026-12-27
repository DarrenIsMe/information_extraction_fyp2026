"""Run three independent base-model verifiers and aggregate their A/B/C votes."""

from __future__ import annotations

import os
import argparse
import gc
import hashlib
import json
import re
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

from scripts.model_loading import add_model_loading_args, validate_revision
from scripts.ensemble.run_ensemble_v3_evidence_verifier import (  # noqa: E402
    append_jsonl,
    file_sha256,
    generate,
    load_base_model,
    load_prompt,
    load_tokenizer,
    parse_strict_json as parse_v3_strict_json,
    prompt_input_ids,
    render_prompt,
    require_columns,
    resolve_path,
)
from scripts.ensemble.run_ensemble_v4_reasoning_adjudicator import (  # noqa: E402
    DEFAULT_CASES,
    DEFAULT_V3_PREDICTIONS,
    EXPECTED_CANDIDATE_UNAVAILABLE,
    EXPECTED_CASES,
    EXPECTED_LLAMA_CORRECT,
    EXPECTED_ORACLE_AVAILABLE,
    MODEL_ORDER,
    POSITION_LABELS,
    PREDICTION_PATHS,
    TASK2_FIELDS,
    evidence_summary,
    frame_sha256,
    load_preflight_inputs,
    parse_bool,
    read_columns,
)
from src.evaluate import EVAL_FIELDS, exact_match, value_to_string  # noqa: E402


JUDGE_MODELS = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "gemma": "google/gemma-2-9b-it",
}
JUDGE_ORDER = ["llama", "qwen", "gemma"]
EXPECTED_JUDGE_OUTPUTS = EXPECTED_CASES * len(JUDGE_ORDER)
EXPECTED_V3_CORRECT = 15
EXPECTED_V4_CORRECT = 14
EXPECTED_V5_CORRECT = 14
SMOKE_CASES = [
    (os.environ["FORCE_CASE_038"], "cause"),
    (os.environ["FORCE_CASE_040"], "number_of_people_affected"),
    (os.environ["FORCE_CASE_039"], "disease"),
]

DEFAULT_PROMPT = "prompts/evidence_verifier_v6_common.txt"
DEFAULT_V3_PROMPT = "prompts/qwen_evidence_verifier_v3.txt"
DEFAULT_OUTPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/multiverifier_jury_v6_sft_dev"
)

OUTER_MARKDOWN_FENCE = re.compile(
    r"\A```(?:json)?[ \t]*\r?\n(?P<payload>[\s\S]*?)\r?\n```[ \t]*\Z"
)

JURY_COLUMNS = [
    "sample_index",
    "docid",
    "field",
    "gold",
    "candidate_A",
    "candidate_B",
    "candidate_C",
    "source_A",
    "source_B",
    "source_C",
    "llama_vote",
    "qwen_vote",
    "gemma_vote",
    "llama_selected_source",
    "qwen_selected_source",
    "gemma_selected_source",
    "agreement_type",
    "majority_candidate",
    "fallback_used",
    "fallback_source",
    "final_selected_candidate",
    "final_selected_source",
    "final_selected_value",
    "jury_correct",
    "candidate_available",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--v3-predictions", default=DEFAULT_V3_PREDICTIONS)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--v3-prompt", default=DEFAULT_V3_PROMPT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-input-tokens", type=int, default=32000)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--smoke-three", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-smoke-checks", action="store_true")
    add_model_loading_args(parser, revision=False)
    for family in JUDGE_ORDER:
        parser.add_argument(f"--{family}-revision", type=validate_revision, help=f"Hub revision for the {family} judge.")
    for model_name in MODEL_ORDER:
        parser.add_argument(
            f"--{model_name}-predictions", default=PREDICTION_PATHS[model_name]
        )
    return parser.parse_args()


def raw_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        value_to_string(row["judge_model_family"]),
        value_to_string(row["docid"]),
        value_to_string(row["field"]),
    )


def normalize_outer_markdown_fence(raw_output: str) -> tuple[str, bool, bool]:
    """Strip only one complete outer ```json or ``` fence, never arbitrary prose."""
    stripped = raw_output.strip()
    contains_markdown = "```" in raw_output
    match = OUTER_MARKDOWN_FENCE.fullmatch(stripped)
    exactly_one_fence = stripped.count("```") == 2
    if match is None or not exactly_one_fence:
        return stripped, contains_markdown, False
    return match.group("payload").strip(), contains_markdown, True


def parse_strict_json(
    raw_output: str,
) -> tuple[dict[str, Any] | None, bool, bool, bool, bool]:
    normalized, contains_markdown, fence_stripped = normalize_outer_markdown_fence(
        raw_output
    )
    parsed, parse_success, schema_success = parse_v3_strict_json(normalized)
    return (
        parsed,
        parse_success,
        schema_success,
        contains_markdown,
        fence_stripped,
    )


def refresh_output_diagnostics(row: dict[str, Any]) -> dict[str, Any]:
    """Revalidate resumed rows from the unchanged original model output."""
    raw_output = value_to_string(row.get("raw_model_output"))
    parsed, parse_success, schema_success, contains_markdown, fence_stripped = (
        parse_strict_json(raw_output)
    )
    selected_candidate = parsed["selected_candidate"] if schema_success else ""
    evidence = parsed["evidence_span"] if schema_success else ""
    brief_reason = parsed["brief_reason"] if schema_success else ""
    article = value_to_string(row.get("article"))
    refreshed = dict(row)
    refreshed.update(
        {
            "selected_candidate": selected_candidate,
            "evidence_span": evidence,
            "brief_reason": brief_reason,
            "evidence_exact_in_article": bool(evidence and evidence in article),
            "evidence_case_insensitive_in_article": bool(
                evidence and evidence.lower() in article.lower()
            ),
            "output_contains_markdown": contains_markdown,
            "outer_markdown_fence_stripped": fence_stripped,
            "parse_success": parse_success,
            "schema_success": schema_success,
        }
    )
    return refreshed


def read_judge_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    diagnostics_changed = False
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                original = json.loads(line)
                refreshed = refresh_output_diagnostics(original)
                diagnostics_changed = diagnostics_changed or refreshed != original
                rows.append(refreshed)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL {path}:{line_number}: {exc}") from exc
    keys = [raw_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate judge/docid/field records in raw JSONL")
    if diagnostics_changed:
        temporary = path.with_name(f"{path.name}.normalization.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(path)
        print(
            "Refreshed saved parse diagnostics using the narrow outer-fence "
            "normalization; raw_model_output values were preserved unchanged."
        )
    return rows


def select_smoke_cases(cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for docid, field in SMOKE_CASES:
        matches = cases[cases["docid"].eq(docid) & cases["field"].eq(field)]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one V6 smoke case docid={docid} field={field}; found {len(matches)}"
            )
        rows.append(matches.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def select_mapping_rows(v3_mapping: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    index = v3_mapping.set_index(["docid", "field"], drop=False)
    return pd.DataFrame(
        [index.loc[(row.docid, row.field)] for row in cases.itertuples(index=False)]
    ).reset_index(drop=True)


def semantic_prompt_for_case(template: str, case: Any) -> str:
    candidates = {
        position: value_to_string(getattr(case, f"candidate_{position}"))
        for position in POSITION_LABELS
    }
    return render_prompt(
        template,
        value_to_string(case.article),
        value_to_string(case.field),
        candidates,
    )


def build_raw_record(
    case: Any,
    judge_family: str,
    judge_model_name: str,
    semantic_prompt: str,
    messages: list[dict[str, str]],
    rendered_chat_prompt: str,
    prompt_token_count: int,
    raw_output: str,
    elapsed: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    (
        parsed,
        parse_success,
        schema_success,
        contains_markdown,
        fence_stripped,
    ) = parse_strict_json(raw_output)
    selected_candidate = parsed["selected_candidate"] if schema_success else ""
    evidence = parsed["evidence_span"] if schema_success else ""
    brief_reason = parsed["brief_reason"] if schema_success else ""
    article = value_to_string(case.article)
    evidence_nonempty = bool(evidence)
    return {
        "sample_index": value_to_string(case.sample_index),
        "docid": value_to_string(case.docid),
        "field": value_to_string(case.field),
        "article": article,
        "judge_model_family": judge_family,
        "judge_model_name": judge_model_name,
        **{
            f"candidate_{position}": value_to_string(
                getattr(case, f"candidate_{position}")
            )
            for position in POSITION_LABELS
        },
        **{
            f"source_{position}": value_to_string(getattr(case, f"source_{position}"))
            for position in POSITION_LABELS
        },
        "selected_candidate": selected_candidate,
        "evidence_span": evidence,
        "brief_reason": brief_reason,
        "evidence_exact_in_article": bool(evidence_nonempty and evidence in article),
        "evidence_case_insensitive_in_article": bool(
            evidence_nonempty and evidence.lower() in article.lower()
        ),
        "raw_model_output": raw_output,
        "parse_success": parse_success,
        "schema_success": schema_success,
        "output_contains_markdown": contains_markdown,
        "outer_markdown_fence_stripped": fence_stripped,
        "candidate_mapping_matches_v3": True,
        "gold_used_for_verification": False,
        "extraction_adapter_loaded": False,
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "prompt_token_count": prompt_token_count,
        "prompt_truncated": False,
        "full_article_retained": True,
        "generation_seconds": elapsed,
        "semantic_prompt": semantic_prompt,
        "messages": messages,
        "rendered_chat_prompt": rendered_chat_prompt,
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
            "other_judge_outputs_present": False,
            "semantic_prompt_sha256": hashlib.sha256(
                semantic_prompt.encode("utf-8")
            ).hexdigest(),
            "rendered_chat_prompt_sha256": hashlib.sha256(
                rendered_chat_prompt.encode("utf-8")
            ).hexdigest(),
        },
    }


def release_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def load_post_generation_evaluation(
    records: list[dict[str, Any]],
    cases_path: Path,
    v3_path: Path,
    prediction_paths: dict[str, Path],
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    gold_cases = read_columns(
        cases_path, ["docid", "field", "gold"], "post-generation case gold"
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
    v3 = read_columns(v3_path, v3_columns, "post-generation V3 evaluation")
    v3_index = v3.set_index(["docid", "field"], drop=False)
    enriched = []
    for raw in records:
        key = (value_to_string(raw["docid"]), value_to_string(raw["field"]))
        if key not in gold_cases.index or key not in v3_index.index:
            raise ValueError(f"Missing post-generation evaluation key: {key}")
        docid, field = key
        gold = value_to_string(gold_cases.loc[key, "gold"])
        gold_values = {
            value_to_string(extractor_gold[name].loc[docid, f"gold_{field}"])
            for name in MODEL_ORDER
        }
        if gold_values != {gold} or value_to_string(v3_index.loc[key, "gold"]) != gold:
            raise ValueError(f"Gold differs across frozen artifacts: {key}")
        selected = value_to_string(raw["selected_candidate"])
        selected_source = (
            value_to_string(raw[f"source_{selected}"])
            if selected in POSITION_LABELS
            else ""
        )
        selected_value = (
            value_to_string(raw[f"candidate_{selected}"])
            if selected in POSITION_LABELS
            else ""
        )
        correct = bool(raw["schema_success"] and exact_match(selected_value, gold))
        candidate_available = any(
            bool(exact_match(raw[f"candidate_{position}"], gold))
            for position in POSITION_LABELS
        )
        judge_family = value_to_string(raw["judge_model_family"])
        self_family_selection = selected_source == judge_family
        enriched.append(
            {
                **raw,
                "gold": gold,
                "selected_source": selected_source,
                "selected_value": selected_value,
                "verifier_correct": correct,
                "candidate_available": candidate_available,
                "self_family_selection": self_family_selection,
            }
        )
    return enriched, v3, gold_cases.reset_index(drop=True)


def qwen_reproduction(
    records: list[dict[str, Any]], v3: pd.DataFrame, output_dir: Path
) -> dict[str, Any]:
    qwen = pd.DataFrame(
        [row for row in records if row["judge_model_family"] == "qwen"]
    )
    v3_index = v3.set_index(["docid", "field"], drop=False)
    rows = []
    for row in qwen.itertuples(index=False):
        key = (value_to_string(row.docid), value_to_string(row.field))
        expected = value_to_string(v3_index.loc[key, "selected_candidate"])
        actual = value_to_string(row.selected_candidate)
        rows.append(
            {
                "sample_index": value_to_string(row.sample_index),
                "docid": key[0],
                "field": key[1],
                "existing_v3_selected_candidate": expected,
                "qwen_v6_selected_candidate": actual,
                "matches": actual == expected,
            }
        )
    comparison = pd.DataFrame(rows)
    mismatches = comparison[~comparison["matches"]]
    comparison.to_csv(
        output_dir / "qwen_v3_reproduction.csv", index=False, encoding="utf-8"
    )
    mismatches.to_csv(
        output_dir / "qwen_v3_reproduction_mismatches.csv",
        index=False,
        encoding="utf-8",
    )
    match_count = int(comparison["matches"].sum())
    return {
        "case_count": len(comparison),
        "match_count": match_count,
        "match_rate": match_count / len(comparison) if len(comparison) else 0.0,
        "qwen_v6_matches_existing_v3_count": match_count,
        "qwen_v6_matches_existing_v3_rate": (
            match_count / len(comparison) if len(comparison) else 0.0
        ),
        "exact_reproduction": bool(len(comparison) and match_count == len(comparison)),
        "mismatch_count": len(mismatches),
        "mismatch_docid_fields": list(
            zip(mismatches["docid"].tolist(), mismatches["field"].tolist())
        ),
    }


def aggregate_jury(records: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    rows = []
    for (docid, field), group in frame.groupby(["docid", "field"], sort=False):
        if len(group) != len(JUDGE_ORDER):
            raise ValueError(f"Expected three judge rows for docid={docid} field={field}")
        by_judge = group.set_index("judge_model_family", drop=False)
        if set(by_judge.index) != set(JUDGE_ORDER):
            raise ValueError(f"Judge families incomplete for docid={docid} field={field}")
        votes = {
            judge: value_to_string(by_judge.loc[judge, "selected_candidate"])
            for judge in JUDGE_ORDER
        }
        counts = Counter(votes.values())
        top_candidate, top_count = counts.most_common(1)[0]
        if top_count == 3:
            agreement_type = "unanimous"
            majority_candidate = top_candidate
            final_candidate = top_candidate
            fallback_used = False
            fallback_source = ""
        elif top_count == 2:
            agreement_type = "majority_2_1"
            majority_candidate = top_candidate
            final_candidate = top_candidate
            fallback_used = False
            fallback_source = ""
        elif len(counts) == 3:
            agreement_type = "all_three_different"
            majority_candidate = ""
            final_candidate = votes["qwen"]
            fallback_used = True
            fallback_source = "qwen_verifier"
        else:
            raise RuntimeError(f"Unexpected jury vote pattern: {votes}")
        anchor = by_judge.loc["qwen"]
        final_source = value_to_string(anchor[f"source_{final_candidate}"])
        final_value = value_to_string(anchor[f"candidate_{final_candidate}"])
        gold = value_to_string(anchor["gold"])
        rows.append(
            {
                "sample_index": value_to_string(anchor["sample_index"]),
                "docid": docid,
                "field": field,
                "gold": gold,
                **{
                    f"candidate_{position}": value_to_string(
                        anchor[f"candidate_{position}"]
                    )
                    for position in POSITION_LABELS
                },
                **{
                    f"source_{position}": value_to_string(anchor[f"source_{position}"])
                    for position in POSITION_LABELS
                },
                **{f"{judge}_vote": votes[judge] for judge in JUDGE_ORDER},
                **{
                    f"{judge}_selected_source": value_to_string(
                        by_judge.loc[judge, "selected_source"]
                    )
                    for judge in JUDGE_ORDER
                },
                "agreement_type": agreement_type,
                "majority_candidate": majority_candidate,
                "fallback_used": fallback_used,
                "fallback_source": fallback_source,
                "final_selected_candidate": final_candidate,
                "final_selected_source": final_source,
                "final_selected_value": final_value,
                "jury_correct": bool(exact_match(final_value, gold)),
                "candidate_available": bool(anchor["candidate_available"]),
            }
        )
    return pd.DataFrame(rows)


def position_distribution(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    counts = {
        position: int((frame[column] == position).sum()) for position in POSITION_LABELS
    }
    valid = sum(counts.values())
    shares = {
        position: count / valid if valid else 0.0 for position, count in counts.items()
    }
    return {
        "counts": counts,
        "shares": shares,
        "possible_position_bias": bool(
            valid and (max(shares.values()) > 0.50 or min(shares.values()) < 0.15)
        ),
        "flag_rule": "flag if any valid position share is <0.15 or >0.50",
    }


def pairwise_agreement(judge_frame: pd.DataFrame) -> dict[str, Any]:
    pivot = judge_frame.pivot(
        index=["docid", "field"],
        columns="judge_model_family",
        values="selected_candidate",
    )
    result = {}
    for left, right in [("llama", "qwen"), ("llama", "gemma"), ("qwen", "gemma")]:
        count = int((pivot[left] == pivot[right]).sum())
        result[f"{left}_vs_{right}"] = {
            "same_candidate_count": count,
            "case_count": len(pivot),
            "same_candidate_rate": count / len(pivot) if len(pivot) else 0.0,
        }
    return result


def agreement_analysis(jury: pd.DataFrame) -> dict[str, Any]:
    result = {}
    scopes = {
        "all_cases": jury,
        "candidate_available": jury[jury["candidate_available"]],
        "candidate_unavailable": jury[~jury["candidate_available"]],
    }
    for scope, subset in scopes.items():
        categories = {}
        for category in ["unanimous", "majority_2_1", "all_three_different"]:
            group = subset[subset["agreement_type"] == category]
            correct = int(group["jury_correct"].sum())
            categories[category] = {
                "case_count": len(group),
                "correct_count": correct,
                "accuracy": correct / len(group) if len(group) else None,
            }
        result[scope] = {"case_count": len(subset), "agreement": categories}
    return result


def comparison_category(jury_correct: bool, baseline_correct: bool, baseline: str) -> str:
    if jury_correct and not baseline_correct:
        return f"jury_corrected_{baseline}"
    if not jury_correct and baseline_correct:
        return f"jury_broke_correct_{baseline}"
    if jury_correct and baseline_correct:
        return "both_correct"
    return "both_wrong"


def save_gate_failure(
    records: list[dict[str, Any]],
    output_dir: Path,
    qwen_check: dict[str, Any],
    expected_count: int,
) -> None:
    frame = pd.DataFrame(records)
    invalid = frame[
        ~frame["parse_success"].astype(bool) | ~frame["schema_success"].astype(bool)
    ].copy()
    invalid.to_csv(
        output_dir / "invalid_judge_outputs.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(columns=JURY_COLUMNS).to_csv(
        output_dir / "jury_predictions.csv", index=False, encoding="utf-8"
    )
    summary = {
        "status": "blocked_by_strict_validity_gate",
        "expected_judge_outputs": expected_count,
        "actual_judge_outputs": len(frame),
        "parse_success_count": int(frame["parse_success"].sum()),
        "schema_success_count": int(frame["schema_success"].sum()),
        "invalid_judge_outputs": invalid[
            ["judge_model_family", "docid", "field", "parse_success", "schema_success"]
        ].to_dict("records"),
        "qwen_v3_reproduction": qwen_check,
        "jury_aggregation_performed": False,
        "full_317_reconstruction_permitted": False,
        "official_validation_used": False,
    }
    (output_dir / "jury_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_success_outputs(
    records: list[dict[str, Any]],
    jury: pd.DataFrame,
    output_dir: Path,
    qwen_check: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    judge_frame = pd.DataFrame(records)
    excluded = {"semantic_prompt", "messages", "rendered_chat_prompt", "prompt_metadata"}
    judge_frame[[column for column in judge_frame if column not in excluded]].to_csv(
        output_dir / "judge_predictions_long.csv", index=False, encoding="utf-8"
    )
    jury.to_csv(output_dir / "jury_predictions.csv", index=False, encoding="utf-8")

    judge_summary_rows = []
    judge_diagnostics = {}
    for judge in JUDGE_ORDER:
        subset = judge_frame[judge_frame["judge_model_family"] == judge]
        correct = int(subset["verifier_correct"].sum())
        self_subset = subset[subset["self_family_selection"]]
        other_subset = subset[~subset["self_family_selection"]]
        diagnostics = {
            "case_count": len(subset),
            "correct_count": correct,
            "accuracy": correct / len(subset) if len(subset) else 0.0,
            "position_distribution": position_distribution(subset, "selected_candidate"),
            "selected_source_distribution": {
                source: int((subset["selected_source"] == source).sum())
                for source in MODEL_ORDER
            },
            "self_family_selection_count": len(self_subset),
            "self_family_selection_rate": len(self_subset) / len(subset) if len(subset) else 0.0,
            "correct_on_self_family_selections": int(self_subset["verifier_correct"].sum()),
            "accuracy_on_self_family_selections": (
                float(self_subset["verifier_correct"].mean()) if len(self_subset) else None
            ),
            "non_self_family_selection_count": len(other_subset),
            "correct_on_non_self_family_selections": int(
                other_subset["verifier_correct"].sum()
            ),
            "accuracy_on_non_self_family_selections": (
                float(other_subset["verifier_correct"].mean()) if len(other_subset) else None
            ),
            "evidence_validity": evidence_summary(
                subset,
                "evidence_span",
                "evidence_exact_in_article",
                "evidence_case_insensitive_in_article",
            ),
        }
        judge_diagnostics[judge] = diagnostics
        judge_summary_rows.append(
            {
                "judge_model_family": judge,
                "judge_model_name": JUDGE_MODELS[judge],
                "case_count": len(subset),
                "parse_success": int(subset["parse_success"].sum()),
                "schema_success": int(subset["schema_success"].sum()),
                "correct_count": correct,
                "accuracy": correct / len(subset) if len(subset) else 0.0,
                "self_family_selection_count": len(self_subset),
                "self_family_selection_rate": (
                    len(self_subset) / len(subset) if len(subset) else 0.0
                ),
            }
        )
    pd.DataFrame(judge_summary_rows).to_csv(
        output_dir / "judge_summary.csv", index=False, encoding="utf-8"
    )

    v3_correct_by_key = {
        (row["docid"], row["field"]): bool(row["verifier_correct"])
        for row in records
        if row["judge_model_family"] == "qwen"
    }
    llama_candidate_correct = {}
    for row in records:
        key = (row["docid"], row["field"])
        if key in llama_candidate_correct:
            continue
        llama_value = next(
            row[f"candidate_{position}"]
            for position in POSITION_LABELS
            if row[f"source_{position}"] == "llama"
        )
        llama_candidate_correct[key] = bool(exact_match(llama_value, row["gold"]))

    jury = jury.copy()
    jury["v3_correct"] = [
        v3_correct_by_key[(row.docid, row.field)] for row in jury.itertuples(index=False)
    ]
    jury["llama_fallback_correct"] = [
        llama_candidate_correct[(row.docid, row.field)] for row in jury.itertuples(index=False)
    ]
    jury["jury_vs_v3_category"] = [
        comparison_category(bool(row.jury_correct), bool(row.v3_correct), "v3")
        for row in jury.itertuples(index=False)
    ]
    jury["jury_vs_llama_category"] = [
        comparison_category(
            bool(row.jury_correct), bool(row.llama_fallback_correct), "llama"
        )
        for row in jury.itertuples(index=False)
    ]
    jury.to_csv(output_dir / "jury_predictions.csv", index=False, encoding="utf-8")
    jury[
        [
            "sample_index",
            "docid",
            "field",
            "gold",
            "final_selected_candidate",
            "final_selected_source",
            "final_selected_value",
            "jury_correct",
            "v3_correct",
            "jury_vs_v3_category",
        ]
    ].to_csv(output_dir / "jury_vs_v3_cases.csv", index=False, encoding="utf-8")
    jury[
        [
            "sample_index",
            "docid",
            "field",
            "gold",
            "final_selected_candidate",
            "final_selected_source",
            "final_selected_value",
            "jury_correct",
            "llama_fallback_correct",
            "jury_vs_llama_category",
        ]
    ].to_csv(output_dir / "jury_vs_llama_cases.csv", index=False, encoding="utf-8")

    by_field_rows = []
    for field in TASK2_FIELDS:
        judge_field = judge_frame[judge_frame["field"] == field]
        jury_field = jury[jury["field"] == field]
        by_field_rows.append(
            {
                "field": field,
                "case_count": len(jury_field),
                "llama_verifier_correct": int(
                    judge_field.loc[
                        judge_field["judge_model_family"].eq("llama"), "verifier_correct"
                    ].sum()
                ),
                "qwen_verifier_correct": int(
                    judge_field.loc[
                        judge_field["judge_model_family"].eq("qwen"), "verifier_correct"
                    ].sum()
                ),
                "gemma_verifier_correct": int(
                    judge_field.loc[
                        judge_field["judge_model_family"].eq("gemma"), "verifier_correct"
                    ].sum()
                ),
                "v6_jury_correct": int(jury_field["jury_correct"].sum()),
                "v3_correct": int(jury_field["v3_correct"].sum()),
                "v1_llama_fallback_correct": int(
                    jury_field["llama_fallback_correct"].sum()
                ),
                "oracle_candidate_available": int(
                    jury_field["candidate_available"].sum()
                ),
            }
        )
    pd.DataFrame(by_field_rows).to_csv(
        output_dir / "jury_by_field.csv", index=False, encoding="utf-8"
    )

    pairs = pairwise_agreement(judge_frame)
    agreements = agreement_analysis(jury)
    agreement_payload = {
        "pairwise_judge_agreement": pairs,
        "jury_agreement_by_candidate_availability": agreements,
    }
    (output_dir / "jury_agreement_analysis.json").write_text(
        json.dumps(agreement_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    available = jury[jury["candidate_available"]]
    unavailable = jury[~jury["candidate_available"]]
    correct_count = int(jury["jury_correct"].sum())
    agreement_counts = {
        category: int((jury["agreement_type"] == category).sum())
        for category in ["unanimous", "majority_2_1", "all_three_different"]
    }
    summary = {
        "experiment": "Ensemble V6 multi-verifier jury on SFT DEV disagreements",
        "total_cases": len(jury),
        "judge_output_validity": {
            "expected": len(jury) * len(JUDGE_ORDER),
            "parse_success": int(judge_frame["parse_success"].sum()),
            "schema_success": int(judge_frame["schema_success"].sum()),
        },
        "standalone_judges": judge_diagnostics,
        "references": {
            "v1_llama_fallback_correct": EXPECTED_LLAMA_CORRECT,
            "v3_qwen_verifier_correct": EXPECTED_V3_CORRECT,
            "v4_maxnew512_correct": EXPECTED_V4_CORRECT,
            "v5_field_aware_correct": EXPECTED_V5_CORRECT,
        },
        "jury_exact_correct_count": correct_count,
        "jury_exact_accuracy": correct_count / len(jury) if len(jury) else 0.0,
        "jury": {
            "exact_correct_count": correct_count,
            "exact_accuracy": correct_count / len(jury) if len(jury) else 0.0,
        },
        "agreement_counts": agreement_counts,
        "agreement": agreements,
        "candidate_available_count": len(available),
        "candidate_unavailable_count": len(unavailable),
        "jury_correct_among_candidate_available": int(available["jury_correct"].sum()),
        "jury_accuracy_among_candidate_available": (
            float(available["jury_correct"].mean()) if len(available) else None
        ),
        "jury_correct_among_candidate_unavailable": int(
            unavailable["jury_correct"].sum()
        ),
        "jury_final_position_distribution": position_distribution(
            jury, "final_selected_candidate"
        ),
        "jury_final_source_distribution": {
            source: int((jury["final_selected_source"] == source).sum())
            for source in MODEL_ORDER
        },
        "self_family_preference": judge_diagnostics,
        "pairwise_verifier_agreement": pairs,
        "qwen_v3_reproduction": qwen_check,
        "do_sample": False,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "models_loaded_sequentially": True,
        "qwen_fallback_for_all_three_different": True,
        "official_validation_used": False,
        "gold_used_for_verification": False,
        "candidate_only_selection": True,
        "new_candidate_generation_allowed": False,
        "confidence_used": False,
        "structured_cot_used": False,
        "jury_aggregation_performed": True,
        "full_317_reconstruction_permitted": bool(
            len(jury) == EXPECTED_CASES and qwen_check["exact_reproduction"]
        ),
        "full_317_reconstruction_performed": False,
        "by_field": by_field_rows,
        "output_files": [
            "run_manifest.json",
            "judge_predictions_long.csv",
            "judge_raw_outputs.jsonl",
            "judge_summary.csv",
            "jury_predictions.csv",
            "jury_summary.json",
            "jury_by_field.csv",
            "jury_agreement_analysis.json",
            "jury_vs_v3_cases.csv",
            "jury_vs_llama_cases.csv",
            "qwen_v3_reproduction.csv",
            "qwen_v3_reproduction_mismatches.csv",
        ],
    }
    if len(jury) == EXPECTED_CASES:
        if len(available) != EXPECTED_ORACLE_AVAILABLE:
            raise RuntimeError("Candidate-available reference count changed")
        if len(unavailable) != EXPECTED_CANDIDATE_UNAVAILABLE:
            raise RuntimeError("Candidate-unavailable reference count changed")
        if int(unavailable["jury_correct"].sum()) != 0:
            raise RuntimeError("Candidate-only jury was correct where no candidate matched gold")
        if int(jury["v3_correct"].sum()) != EXPECTED_V3_CORRECT:
            raise RuntimeError("V3 correctness reference changed")
        if int(jury["llama_fallback_correct"].sum()) != EXPECTED_LLAMA_CORRECT:
            raise RuntimeError("V1 Llama fallback correctness reference changed")
    (output_dir / "jury_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def validate_smoke(
    records: list[dict[str, Any]],
    jury: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    failures = []
    if len(jury) != 3:
        failures.append(f"expected 3 jury cases, found {len(jury)}")
    if len(records) != 9:
        failures.append(f"expected 9 judge outputs, found {len(records)}")
    if set(row["judge_model_family"] for row in records) != set(JUDGE_ORDER):
        failures.append("judge families are incomplete")
    if summary["judge_output_validity"]["parse_success"] != 9:
        failures.append("parse success is not 9/9")
    if summary["judge_output_validity"]["schema_success"] != 9:
        failures.append("schema success is not 9/9")
    if not summary["qwen_v3_reproduction"]["exact_reproduction"]:
        failures.append("Qwen smoke votes do not exactly reproduce V3")
    for row in records:
        family = row["judge_model_family"]
        if row["judge_model_name"] != JUDGE_MODELS[family]:
            failures.append(f"wrong model identifier for {family}")
        if row["extraction_adapter_loaded"]:
            failures.append(f"adapter loaded for {family}")
        if not row["candidate_mapping_matches_v3"]:
            failures.append(f"mapping differs from V3 for {family} docid={row['docid']}")
        if row["gold_used_for_verification"]:
            failures.append(f"gold leakage for {family} docid={row['docid']}")
        if row["prompt_metadata"]["source_identity_fields_present"]:
            failures.append(f"source identity in prompt for {family} docid={row['docid']}")
        if row["prompt_metadata"]["other_judge_outputs_present"]:
            failures.append(f"other judge output in prompt for {family} docid={row['docid']}")
        if row["prompt_truncated"] or not row["full_article_retained"]:
            failures.append(f"prompt/article truncation for {family} docid={row['docid']}")
        if row["do_sample"] or row["max_new_tokens"] != 160:
            failures.append(f"generation settings differ for {family} docid={row['docid']}")
        if row["outer_markdown_fence_stripped"] and not row["output_contains_markdown"]:
            failures.append(
                f"inconsistent Markdown diagnostics for {family} docid={row['docid']}"
            )
        if row["selected_candidate"] not in POSITION_LABELS:
            failures.append(f"invalid selection for {family} docid={row['docid']}")
    prompt_hashes = pd.DataFrame(records).groupby(["docid", "field"])[
        "semantic_prompt"
    ].nunique()
    if not prompt_hashes.eq(1).all():
        failures.append("judges did not receive identical semantic task content")
    if failures:
        raise RuntimeError("STRICT V6 SMOKE CHECK FAILED:\n- " + "\n- ".join(failures))
    print("STRICT V6 SMOKE CHECK PASSED")
    print("- exactly 3 cases x 3 independent base-model judges")
    print("- 9/9 outputs parsed after narrowly scoped outer-fence normalization")
    print("- 9/9 outputs passed the exact three-key V3 schema")
    print("- all model identifiers were exact and no PEFT adapters loaded")
    print("- all judges received identical semantic article/field/A/B/C content")
    print("- V3 mappings were preserved and candidates remained anonymous")
    print("- Qwen votes exactly reproduced existing V3 votes")
    print("- gold and other judges' outputs were absent during inference")
    print("- full articles were retained without truncation")
    print("- do_sample=false and max_new_tokens=160")
    print("- exactly 3 final jury decisions were produced")


def main() -> None:
    args = parse_args()
    if args.max_input_tokens != 32000 or args.max_new_tokens not in {160, 320}:
        raise ValueError(
            "Controlled V6 requires max_input_tokens=32000 and "
            "max_new_tokens in {160, 320}"
        )
    if args.strict_smoke_checks and not args.smoke_three:
        raise ValueError("--strict-smoke-checks requires --smoke-three")
    cases_path = resolve_path(args.cases)
    v3_path = resolve_path(args.v3_predictions)
    prompt_path = resolve_path(args.prompt)
    v3_prompt_path = resolve_path(args.v3_prompt)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = {
        name: resolve_path(getattr(args, f"{name}_predictions")) for name in MODEL_ORDER
    }
    template = load_prompt(prompt_path)
    v3_template = load_prompt(v3_prompt_path)
    if template != v3_template:
        raise ValueError("V6 common semantic prompt is not byte-identical to V3 prompt")
    cases, v3_mapping, predictions = load_preflight_inputs(
        cases_path, v3_path, prediction_paths
    )
    full_cases_sha = frame_sha256(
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
    )
    full_mapping_sha = frame_sha256(v3_mapping)
    extractor_hashes = {
        name: frame_sha256(frame) for name, frame in predictions.items()
    }
    del predictions
    if args.smoke_three:
        cases = select_smoke_cases(cases)
    v3_mapping = select_mapping_rows(v3_mapping, cases)

    revisions = {family: getattr(args, f"{family}_revision") for family in JUDGE_ORDER}
    controls = {
        "judge_models": JUDGE_MODELS,
        "judge_revisions": revisions if any(revisions.values()) else None,
        "judge_order": JUDGE_ORDER,
        "models_loaded_sequentially": True,
        "cases_path": str(cases_path),
        "cases_non_gold_sha256": full_cases_sha,
        "v3_predictions_path": str(v3_path),
        "full_v3_mapping_sha256": full_mapping_sha,
        "selected_v3_mapping_sha256": frame_sha256(v3_mapping),
        "extractor_prediction_paths": {
            name: str(path) for name, path in prediction_paths.items()
        },
        "extractor_non_gold_sha256": extractor_hashes,
        "prompt_path": str(prompt_path),
        "prompt_sha256": file_sha256(prompt_path),
        "v3_prompt_path": str(v3_prompt_path),
        "v3_prompt_sha256": file_sha256(v3_prompt_path),
        "prompt_byte_identical_to_v3": True,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "selected_case_count": len(cases),
        "expected_judge_output_count": len(cases) * len(JUDGE_ORDER),
        "mapping_loaded_from_v3": True,
        "candidate_only_selection": True,
        "qwen_fallback_for_all_three_different": True,
        "qwen_v3_exact_reproduction_required": True,
        "gold_loaded_before_generation": False,
        "gold_used_for_verification": False,
        "official_validation_used": False,
        "extraction_adapters_loaded": False,
        "confidence_used": False,
        "structured_reasoning_used": False,
        "field_rubrics_used": False,
        "few_shot_used": False,
        "retrieval_used": False,
    }
    manifest_path = output_dir / "run_manifest.json"
    raw_path = output_dir / "judge_raw_outputs.jsonl"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, expected in controls.items():
            if existing.get(key) != expected:
                raise ValueError(
                    f"Refusing incompatible resume: {key}={existing.get(key)!r}, "
                    f"expected {expected!r}"
                )
    elif raw_path.exists() and args.resume:
        raise ValueError("Cannot resume judge outputs without a matching run manifest")
    if not args.resume:
        for filename in [
            "run_manifest.json",
            "judge_raw_outputs.jsonl",
            "judge_predictions_long.csv",
            "judge_summary.csv",
            "jury_predictions.csv",
            "jury_summary.json",
            "jury_by_field.csv",
            "jury_agreement_analysis.json",
            "jury_vs_v3_cases.csv",
            "jury_vs_llama_cases.csv",
            "qwen_v3_reproduction.csv",
            "qwen_v3_reproduction_mismatches.csv",
            "invalid_judge_outputs.csv",
        ]:
            (output_dir / filename).unlink(missing_ok=True)
    manifest_path.write_text(
        json.dumps(
            {**controls, "started_at": datetime.now().isoformat(timespec="seconds")},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    records = read_judge_jsonl(raw_path) if args.resume else []
    expected_keys = {
        (judge, value_to_string(row.docid), value_to_string(row.field))
        for judge in JUDGE_ORDER
        for row in cases.itertuples(index=False)
    }
    completed = {raw_key(row) for row in records}
    if not completed.issubset(expected_keys):
        raise ValueError("Raw outputs contain judge/case combinations outside this run")

    for judge_family in JUDGE_ORDER:
        model_name = JUDGE_MODELS[judge_family]
        judge_keys = {key for key in expected_keys if key[0] == judge_family}
        if judge_keys.issubset(completed):
            print(f"Judge already complete; reusing outputs: {judge_family}")
            continue
        tokenizer = load_tokenizer(model_name, args.trust_remote_code, revisions[judge_family])
        prepared = []
        for case in cases.itertuples(index=False):
            semantic_prompt = semantic_prompt_for_case(template, case)
            messages = [{"role": "user", "content": semantic_prompt}]
            rendered_chat_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            input_ids = prompt_input_ids(tokenizer, semantic_prompt)
            token_count = int(input_ids.shape[-1])
            if token_count > args.max_input_tokens:
                raise RuntimeError(
                    f"Full V6 prompt exceeds max_input_tokens for judge={judge_family} "
                    f"docid={case.docid} field={case.field}: "
                    f"{token_count} > {args.max_input_tokens}. No truncation was performed."
                )
            prepared.append(
                {
                    "case": case,
                    "semantic_prompt": semantic_prompt,
                    "messages": messages,
                    "rendered_chat_prompt": rendered_chat_prompt,
                    "input_ids": input_ids,
                    "prompt_token_count": token_count,
                }
            )
        print(
            f"Prompt preflight passed for judge={judge_family}: cases={len(prepared)} "
            f"max_tokens={max(item['prompt_token_count'] for item in prepared)}"
        )
        model = load_base_model(model_name, args.trust_remote_code, revisions[judge_family])
        print(f"Loaded base judge={judge_family} model={model_name}; PEFT adapter=false")
        for index, item in enumerate(prepared, start=1):
            case = item["case"]
            key = (judge_family, value_to_string(case.docid), value_to_string(case.field))
            if key in completed:
                continue
            started = time.perf_counter()
            raw_output = generate(
                model, tokenizer, item["input_ids"], args.max_new_tokens
            )
            elapsed = time.perf_counter() - started
            record = build_raw_record(
                case,
                judge_family,
                model_name,
                item["semantic_prompt"],
                item["messages"],
                item["rendered_chat_prompt"],
                item["prompt_token_count"],
                raw_output,
                elapsed,
                args.max_new_tokens,
            )
            append_jsonl(raw_path, record)
            records.append(record)
            completed.add(key)
            print(
                f"[{index}/{len(prepared)}] judge={judge_family} docid={case.docid} "
                f"field={case.field} selected={record['selected_candidate'] or 'INVALID'} "
                f"schema={record['schema_success']} seconds={elapsed:.2f}"
            )
        del model
        del tokenizer
        release_cuda()
        print(f"Released judge={judge_family} model and CUDA cache")

    if completed != expected_keys or len(records) != len(expected_keys):
        raise RuntimeError(
            f"Judge generations={len(records)}; expected={len(expected_keys)}"
        )
    judge_rank = {judge: index for index, judge in enumerate(JUDGE_ORDER)}
    case_rank = {
        (value_to_string(row.docid), value_to_string(row.field)): index
        for index, row in enumerate(cases.itertuples(index=False))
    }
    records = sorted(
        records,
        key=lambda row: (
            judge_rank[row["judge_model_family"]],
            case_rank[(row["docid"], row["field"])],
        ),
    )
    print("All judge generations exist. Loading gold and V3 evaluation data now.")
    enriched, v3_eval, _ = load_post_generation_evaluation(
        records, cases_path, v3_path, prediction_paths
    )
    qwen_check = qwen_reproduction(enriched, v3_eval, output_dir)

    judge_frame = pd.DataFrame(enriched)
    excluded = {"semantic_prompt", "messages", "rendered_chat_prompt", "prompt_metadata"}
    judge_frame[[column for column in judge_frame if column not in excluded]].to_csv(
        output_dir / "judge_predictions_long.csv", index=False, encoding="utf-8"
    )
    parse_count = int(judge_frame["parse_success"].sum())
    schema_count = int(judge_frame["schema_success"].sum())
    gate_passed = (
        parse_count == len(expected_keys)
        and schema_count == len(expected_keys)
        and qwen_check["exact_reproduction"]
        and not judge_frame["prompt_truncated"].any()
        and not judge_frame["extraction_adapter_loaded"].any()
        and not judge_frame["gold_used_for_verification"].any()
    )
    if not gate_passed:
        save_gate_failure(enriched, output_dir, qwen_check, len(expected_keys))
        raise RuntimeError(
            "STRICT V6 VALIDITY GATE FAILED: jury aggregation was not performed. "
            "Inspect invalid_judge_outputs.csv and qwen_v3_reproduction_mismatches.csv."
        )

    jury = aggregate_jury(enriched)
    summary = save_success_outputs(enriched, jury, output_dir, qwen_check, args)
    if args.strict_smoke_checks:
        validate_smoke(enriched, jury, summary)
    completed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed_manifest.update(
        {
            "status": "complete",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "gold_loaded_only_after_all_generations": True,
            "parse_success_count": parse_count,
            "schema_success_count": schema_count,
            "qwen_v3_exact_reproduction": True,
            "jury_aggregation_performed": True,
        }
    )
    manifest_path.write_text(
        json.dumps(completed_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
