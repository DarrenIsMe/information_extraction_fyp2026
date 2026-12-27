"""Run the frozen Qwen V5 field-aware adjudicator on SFT DEV disagreements."""

from __future__ import annotations

import os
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
from scripts.ensemble.run_ensemble_v3_evidence_verifier import (  # noqa: E402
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
from scripts.ensemble.run_ensemble_v4_reasoning_adjudicator import (  # noqa: E402
    DEFAULT_CASES,
    DEFAULT_V3_PREDICTIONS,
    EXPECTED_CASES,
    MODEL_NAME,
    MODEL_ORDER,
    POSITION_LABELS,
    PREDICTION_PATHS,
    TASK2_FIELDS,
    comparison_category,
    enrich_after_generation as enrich_v4_base,
    evidence_summary,
    frame_sha256,
    generation_record as build_v4_generation_record,
    load_preflight_inputs,
    parse_bool,
)
from src.evaluate import value_to_string  # noqa: E402


EXPECTED_V3_CORRECT = 15
EXPECTED_V4_512_CORRECT = 14
DEFAULT_V4_512_DIR = (
    "outputs/ensemble_llama_qwen_gemma/"
    "reasoning_adjudicator_v4_sft_dev_maxnew512"
)
DEFAULT_V4_512_PREDICTIONS = f"{DEFAULT_V4_512_DIR}/verifier_predictions.csv"
DEFAULT_V4_512_MANIFEST = f"{DEFAULT_V4_512_DIR}/run_manifest.json"
DEFAULT_PROMPT = "prompts/qwen_field_aware_adjudicator_v5.txt"
DEFAULT_OUTPUT_DIR = (
    "outputs/ensemble_llama_qwen_gemma/field_aware_adjudicator_v5_sft_dev"
)

SMOKE_DOCIDS_BY_FIELD = {
    "organization": os.environ["FORCE_CASE_036"],
    "product": os.environ["FORCE_CASE_037"],
    "cause": os.environ["FORCE_CASE_038"],
    "disease": os.environ["FORCE_CASE_039"],
    "number_of_people_affected": os.environ["FORCE_CASE_040"],
    "location": os.environ["FORCE_CASE_041"],
}

FIELD_RUBRICS = {
    "organization": """Goal:
Identify the organization that corresponds to the target organization for the food-safety event.

Reasoning checks:
1. Identify every organization mentioned in the article.
2. Determine the role of each organization: manufacturer, producer, processor, distributor, retailer, restaurant, farm, recalling company, regulator, public-health agency, laboratory, or unrelated organization.
3. Determine which organization is directly associated with the implicated product or food-safety event.
4. Do not automatically choose a regulator or public-health agency merely because it appears prominently in the article.
5. Distinguish the responsible or implicated organization from an organization merely reporting or investigating the event.
6. Compare the scope and specificity of A/B/C.
7. Select the candidate that best represents the target organization supported by the article.""",
    "product": """Goal:
Identify the actual implicated or recalled food product.

Reasoning checks:
1. Identify the food item associated with the event.
2. Distinguish company name, brand, product, product category, flavor, variety, package size, and product line.
3. Do not choose an organization name when the requested field is product.
4. Determine whether a candidate is too broad, too narrow, incomplete, or directly supported.
5. If the article discusses multiple products, determine which product or group of products is actually involved in the event.
6. Do not automatically prefer the longest or most specific candidate. Prefer the candidate whose scope best matches the implicated product.
7. Compare A/B/C and select the best-supported product answer.""",
    "cause": """Goal:
Identify the cause or reason for the food-safety event.

Reasoning checks:
1. Identify what triggered the recall or outbreak.
2. Determine whether the cause is pathogen contamination, an allergen, an undeclared ingredient, foreign material, chemical contamination, a manufacturing problem, under-processing, a labeling problem, a temperature or storage problem, or another explicit food-safety hazard.
3. Distinguish cause from disease. For example, Salmonella contamination can be a cause, while salmonellosis or Salmonella infection is a disease.
4. Distinguish the actual hazard from regulatory action, investigation, consequence, symptom, or company statement.
5. Do not automatically choose the most detailed candidate. Determine whether every important part of the candidate is supported.
6. Compare A/B/C and select the candidate that most accurately describes why the food-safety event occurred.""",
    "disease": """Goal:
Identify the disease, illness, infection, or outbreak condition associated with the food-safety event.

Reasoning checks:
1. Identify disease or illness expressions in the article.
2. Distinguish pathogen, strain, contamination, infection, disease, and outbreak description.
3. A pathogen or strain alone is not automatically the best disease answer. For example, E. coli O55 and E. coli O55 infection represent different semantic scopes.
4. Do not automatically prefer the most taxonomically precise candidate.
5. Determine how the article describes the illness or outbreak itself.
6. Distinguish the disease field from the cause field.
7. Compare A/B/C and select the candidate whose semantic role and scope best match the requested disease field.""",
    "number_of_people_affected": """Goal:
Identify the number or description of people affected by the event. This field requires explicit numerical role analysis.

Reasoning checks:
1. Identify every relevant count in the article.
2. Determine whether each number represents total cases, confirmed cases, suspected cases, hospitalizations, deaths, students, staff, children, customers, subgroup counts, cases in one region, cumulative cases, or newly reported cases.
3. Do not confuse total affected with hospitalized, dead, or subgroup-only counts.
4. Check whether the correct answer requires combining multiple affected groups mentioned in the article. For example, 391 students and staff plus 73 preschool children may represent two affected populations that both matter.
5. Distinguish the current total from an earlier or intermediate count.
6. Determine whether each candidate is complete, incomplete, overly inclusive, or describes the wrong numerical quantity.
7. Compare A/B/C and select the candidate whose scope best represents the people affected by the event.""",
    "location": """Goal:
Identify the location or locations relevant to the food-safety event.

Reasoning checks:
1. Identify all geographic locations in the article.
2. Determine whether each location is the outbreak or event location, affected population location, company headquarters, manufacturing location, product distribution area, patient travel location, regulator jurisdiction, or reporting agency location.
3. Do not automatically select a location simply because it appears often.
4. Determine what geographic scope the event actually concerns.
5. If several locations are part of the event, determine whether the candidate appropriately represents the full affected scope.
6. Distinguish event location from company location and distribution location.
7. Compare A/B/C and select the candidate whose geographic role best matches the requested location field.""",
}

FIELD_RUBRIC_IDS = {
    field: f"{field}_field_rubric_v1" for field in FIELD_RUBRICS
}

EXPECTED_FIELD_REFERENCES = {
    "organization": {"cases": 1, "llama": 0, "v3": 0, "v4": 1, "oracle": 1},
    "product": {"cases": 10, "llama": 3, "v3": 6, "v4": 3, "oracle": 8},
    "cause": {"cases": 13, "llama": 3, "v3": 3, "v4": 3, "oracle": 7},
    "disease": {"cases": 9, "llama": 2, "v3": 1, "v4": 1, "oracle": 5},
    "number_of_people_affected": {
        "cases": 15,
        "llama": 2,
        "v3": 4,
        "v4": 3,
        "oracle": 11,
    },
    "location": {"cases": 17, "llama": 4, "v3": 1, "v4": 3, "oracle": 10},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--v3-predictions", default=DEFAULT_V3_PREDICTIONS)
    parser.add_argument("--v4-predictions", default=DEFAULT_V4_512_PREDICTIONS)
    parser.add_argument("--v4-reference-manifest", default=DEFAULT_V4_512_MANIFEST)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--max-input-tokens", type=int, default=32000)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--smoke-six", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strict-smoke-checks", action="store_true")
    add_model_loading_args(parser)
    for model_name in MODEL_ORDER:
        parser.add_argument(
            f"--{model_name}-predictions", default=PREDICTION_PATHS[model_name]
        )
    return parser.parse_args()


def rubric_sha256(field: str) -> str:
    return hashlib.sha256(FIELD_RUBRICS[field].encode("utf-8")).hexdigest()


def validate_field_rubrics() -> None:
    expected = set(TASK2_FIELDS)
    actual = set(FIELD_RUBRICS)
    if actual != expected or len(FIELD_RUBRICS) != 6:
        raise ValueError(
            f"FIELD_RUBRICS keys={sorted(actual)}; expected exactly {sorted(expected)}"
        )
    if set(FIELD_RUBRIC_IDS) != expected:
        raise ValueError("FIELD_RUBRIC_IDS do not match FIELD_RUBRICS")
    for field in TASK2_FIELDS:
        if not FIELD_RUBRICS[field].strip():
            raise ValueError(f"Empty field rubric: {field}")


def load_prompt(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing V5 prompt: {path}")
    template = path.read_text(encoding="utf-8")
    fields = {
        field_name
        for _, field_name, _, _ in string.Formatter().parse(template)
        if field_name is not None
    }
    allowed = {
        "article",
        "field_name",
        "field_rubric",
        "candidate_A",
        "candidate_B",
        "candidate_C",
    }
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
        "training example",
        "few-shot example",
        "v1 result",
        "v2 result",
        "v3 result",
        "v4 result",
    ]
    present = [phrase for phrase in forbidden if phrase in lowered]
    if present:
        raise ValueError(f"Prompt leaks forbidden phrases: {present}")
    return template


def render_prompt(
    template: str,
    article: str,
    field: str,
    field_rubric: str,
    candidates_by_position: dict[str, str],
) -> str:
    """The signature deliberately excludes gold, sources, and previous results."""
    return template.format(
        article=article,
        field_name=field,
        field_rubric=field_rubric,
        candidate_A=candidates_by_position["A"],
        candidate_B=candidates_by_position["B"],
        candidate_C=candidates_by_position["C"],
    )


def select_smoke_cases(cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in TASK2_FIELDS:
        expected_docid = SMOKE_DOCIDS_BY_FIELD[field]
        matches = cases[
            cases["field"].eq(field) & cases["docid"].eq(expected_docid)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one V5 smoke case field={field} docid={expected_docid}; "
                f"found {len(matches)}"
            )
        rows.append(matches.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def select_mapping_rows(v3_mapping: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    index = v3_mapping.set_index(["docid", "field"], drop=False)
    rows = [index.loc[(row.docid, row.field)] for row in cases.itertuples(index=False)]
    return pd.DataFrame(rows).reset_index(drop=True)


def validate_v4_reference(
    path: Path,
    controls: dict[str, Any],
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing V4-512 reference manifest: {path}")
    reference = json.loads(path.read_text(encoding="utf-8"))
    controlled_keys = [
        "model_name",
        "model_revision",
        "cases_path",
        "cases_non_gold_sha256",
        "v3_predictions_path",
        "full_v3_mapping_sha256",
        "extractor_prediction_paths",
        "extractor_non_gold_sha256",
        "max_input_tokens",
        "max_new_tokens",
        "mapping_loaded_from_v3",
        "gold_loaded_before_generation",
        "gold_used_for_verification",
        "official_validation_used",
        "extraction_adapter_loaded",
        "structured_reasoning_used",
    ]
    mismatches = {
        key: {"v4": reference.get(key), "v5": controls.get(key)}
        for key in controlled_keys
        if reference.get(key) != controls.get(key)
    }
    if mismatches:
        raise ValueError(
            "V5 controlled preflight differs from V4-512 outside the field-aware prompt: "
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )
    if reference.get("selected_case_count") != EXPECTED_CASES:
        raise ValueError("V4-512 reference manifest is not the full 65-case run")
    return {
        "v4_reference_manifest_path": str(path),
        "v4_reference_manifest_sha256": file_sha256(path),
        "controlled_keys_identical": True,
        "intended_methodological_difference": (
            "V4 generic structured reasoning -> V5 fixed field-specific reasoning rubric"
        ),
    }


def add_rubric_metadata(record: dict[str, Any], field: str) -> dict[str, Any]:
    record["field_rubric_id"] = FIELD_RUBRIC_IDS[field]
    record["field_rubric_sha256"] = rubric_sha256(field)
    record["field_rubric_text"] = FIELD_RUBRICS[field]
    record["prompt_metadata"]["input_fields"] = [
        "article",
        "field",
        "field_rubric",
        "candidate_A",
        "candidate_B",
        "candidate_C",
    ]
    record["prompt_metadata"]["field_rubric_id"] = FIELD_RUBRIC_IDS[field]
    record["prompt_metadata"]["field_rubric_sha256"] = rubric_sha256(field)
    record["prompt_metadata"]["training_examples_present"] = False
    record["prompt_metadata"]["retrieval_present"] = False
    return record


def enrich_after_generation(
    records: list[dict[str, Any]],
    cases_path: Path,
    v3_path: Path,
    v4_path: Path,
    prediction_paths: dict[str, Path],
) -> list[dict[str, Any]]:
    enriched = enrich_v4_base(records, cases_path, v3_path, prediction_paths)
    v4_columns = [
        "docid",
        "field",
        "gold",
        "candidate_A",
        "candidate_B",
        "candidate_C",
        "source_A",
        "source_B",
        "source_C",
        "selected_candidate",
        "selected_source",
        "selected_value",
        "verifier_correct",
        "max_new_tokens",
    ]
    if not v4_path.is_file():
        raise FileNotFoundError(f"Missing V4-512 predictions: {v4_path}")
    header = pd.read_csv(v4_path, nrows=0)
    require_columns(header, v4_columns, "V4-512 predictions")
    v4 = pd.read_csv(
        v4_path, usecols=v4_columns, dtype=str, keep_default_na=False
    )
    if len(v4) != EXPECTED_CASES or v4[["docid", "field"]].duplicated().any():
        raise ValueError("V4-512 predictions are not exactly 65 unique cases")
    if set(v4["max_new_tokens"]) != {"512"}:
        raise ValueError("V4 comparison does not uniformly use max_new_tokens=512")
    v4_index = v4.set_index(["docid", "field"], drop=False)
    result = []
    for row in enriched:
        key = record_key(row["docid"], row["field"])
        if key not in v4_index.index:
            raise ValueError(f"V4-512 comparison case missing: {key}")
        baseline = v4_index.loc[key]
        if value_to_string(baseline["gold"]) != value_to_string(row["gold"]):
            raise ValueError(f"V4-512 gold mismatch: {key}")
        for position in POSITION_LABELS:
            if value_to_string(baseline[f"source_{position}"]) != value_to_string(
                row[f"source_{position}"]
            ):
                raise ValueError(f"V4-512 source mapping mismatch: {key} {position}")
            if value_to_string(baseline[f"candidate_{position}"]) != value_to_string(
                row[f"candidate_{position}"]
            ):
                raise ValueError(f"V4-512 candidate mapping mismatch: {key} {position}")
        v4_correct = parse_bool(baseline["verifier_correct"], "V4 verifier_correct")
        v5_correct = bool(row["verifier_correct"])
        result.append(
            {
                **row,
                "v4_selected_candidate": value_to_string(
                    baseline["selected_candidate"]
                ),
                "v4_selected_source": value_to_string(baseline["selected_source"]),
                "v4_selected_value": value_to_string(baseline["selected_value"]),
                "v4_verifier_correct": v4_correct,
                "v5_vs_v4_category": comparison_category(
                    v5_correct, v4_correct, "v4"
                ).replace("v4_", "v5_"),
                "v5_vs_v3_category": comparison_category(
                    v5_correct, bool(row["v3_verifier_correct"]), "v3"
                ).replace("v4_", "v5_"),
                "v5_vs_llama_category": comparison_category(
                    v5_correct, bool(row["llama_fallback_correct"]), "llama"
                ).replace("v4_", "v5_"),
            }
        )
    if len(result) == EXPECTED_CASES:
        v4_correct_count = sum(row["v4_verifier_correct"] for row in result)
        if v4_correct_count != EXPECTED_V4_512_CORRECT:
            raise RuntimeError(
                f"V4-512 correct={v4_correct_count}; expected {EXPECTED_V4_512_CORRECT}"
            )
        if sum(row["v3_verifier_correct"] for row in result) != EXPECTED_V3_CORRECT:
            raise RuntimeError("V3 correctness reference changed")
        for field, expected in EXPECTED_FIELD_REFERENCES.items():
            subset = [row for row in result if row["field"] == field]
            observed = {
                "cases": len(subset),
                "llama": sum(row["llama_fallback_correct"] for row in subset),
                "v3": sum(row["v3_verifier_correct"] for row in subset),
                "v4": sum(row["v4_verifier_correct"] for row in subset),
                "oracle": sum(row["oracle_candidate_available"] for row in subset),
            }
            if observed != expected:
                raise RuntimeError(
                    f"Post-generation reference counts changed for {field}: "
                    f"observed={observed}, expected={expected}"
                )
    return result


def prediction_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    excluded = {
        "verifier_prompt",
        "prompt_metadata",
        "position_to_source",
        "field_rubric_text",
    }
    return [{key: value for key, value in row.items() if key not in excluded} for row in records]


def save_outputs(
    records: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace
) -> dict[str, Any]:
    frame = pd.DataFrame(prediction_rows(records))
    frame.to_csv(output_dir / "verifier_predictions.csv", index=False, encoding="utf-8")
    total = len(frame)
    by_field_rows = []
    for field in TASK2_FIELDS:
        subset = frame[frame["field"] == field]
        correct = int(subset["verifier_correct"].sum())
        by_field_rows.append(
            {
                "field": field,
                "case_count": len(subset),
                "v5_correct": correct,
                "v5_accuracy": correct / len(subset) if len(subset) else None,
                "v4_correct": int(subset["v4_verifier_correct"].sum()),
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
        ("v4", "v4_verifier_correct", "v5_vs_v4_category", "v5_vs_v4_cases.csv"),
        ("v3", "v3_verifier_correct", "v5_vs_v3_category", "v5_vs_v3_cases.csv"),
        (
            "llama",
            "llama_fallback_correct",
            "v5_vs_llama_category",
            "v5_vs_llama_cases.csv",
        ),
    ]
    comparison_counts = {}
    for baseline, baseline_column, category_column, filename in comparison_specs:
        columns = [
            "sample_index",
            "docid",
            "field",
            "gold",
            "selected_candidate",
            "selected_source",
            "selected_value",
            "verifier_correct",
            baseline_column,
            category_column,
        ]
        frame[columns].to_csv(output_dir / filename, index=False, encoding="utf-8")
        counts = frame[category_column].value_counts().to_dict()
        corrected_key = f"v5_corrected_{baseline}"
        broke_key = f"v5_broke_correct_{baseline}"
        comparison_counts[baseline] = {
            corrected_key: int(counts.get(corrected_key, 0)),
            broke_key: int(counts.get(broke_key, 0)),
            "both_correct": int(counts.get("both_correct", 0)),
            "both_wrong": int(counts.get("both_wrong", 0)),
            f"net_fixes_minus_breaks_vs_{baseline}": int(
                counts.get(corrected_key, 0) - counts.get(broke_key, 0)
            ),
        }

    selected_sources = {
        source: int((frame["selected_source"] == source).sum()) for source in MODEL_ORDER
    }
    selected_positions = {
        position: int((frame["selected_candidate"] == position).sum())
        for position in POSITION_LABELS
    }
    valid_selected = sum(selected_positions.values())
    position_shares = {
        position: count / valid_selected if valid_selected else 0.0
        for position, count in selected_positions.items()
    }
    evidence = {
        f"candidate_{position}": evidence_summary(
            frame,
            f"candidate_{position}_evidence",
            f"candidate_{position}_evidence_exact_in_article",
            f"candidate_{position}_evidence_case_insensitive_in_article",
        )
        for position in POSITION_LABELS
    }
    evidence["final"] = evidence_summary(
        frame,
        "final_evidence_span",
        "final_evidence_exact_in_article",
        "final_evidence_case_insensitive_in_article",
    )
    available = frame[frame["oracle_candidate_available"]]
    unavailable = frame[~frame["oracle_candidate_available"]]
    v5_correct = int(frame["verifier_correct"].sum())
    v4_correct = int(frame["v4_verifier_correct"].sum())
    v3_correct = int(frame["v3_verifier_correct"].sum())
    llama_correct = int(frame["llama_fallback_correct"].sum())
    summary = {
        "experiment": "Ensemble V5 field-aware structured adjudication on SFT DEV",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_name": args.model_name,
        "total_cases": total,
        "full_65_case_scope": total == EXPECTED_CASES,
        "parse_success_count": int(frame["parse_success"].sum()),
        "schema_success_count": int(frame["schema_success"].sum()),
        "exact_correct_count": v5_correct,
        "exact_accuracy": v5_correct / total if total else 0.0,
        "v1_llama_fallback_correct_count": llama_correct,
        "v3_correct_count": v3_correct,
        "v4_maxnew512_correct_count": v4_correct,
        "delta_correct_vs_v1": v5_correct - llama_correct,
        "delta_correct_vs_v3": v5_correct - v3_correct,
        "delta_correct_vs_v4": v5_correct - v4_correct,
        "oracle_candidate_available_count": len(available),
        "candidate_unavailable_count": len(unavailable),
        "correct_among_candidate_available": int(available["verifier_correct"].sum()),
        "accuracy_among_candidate_available": (
            float(available["verifier_correct"].mean()) if len(available) else None
        ),
        "correct_among_candidate_unavailable": int(
            unavailable["verifier_correct"].sum()
        ),
        "selected_source_distribution": selected_sources,
        "selected_position_distribution": selected_positions,
        "selected_position_shares": position_shares,
        "position_bias_flag_rule": "flag if any valid position share is <0.15 or >0.50",
        "possible_position_bias": bool(
            valid_selected
            and (max(position_shares.values()) > 0.50 or min(position_shares.values()) < 0.15)
        ),
        "evidence_validity": evidence,
        "comparisons": comparison_counts,
        "field_rubric_ids": FIELD_RUBRIC_IDS,
        "field_rubric_sha256": {
            field: rubric_sha256(field) for field in TASK2_FIELDS
        },
        "do_sample": False,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "candidate_mapping_matches_v3": bool(
            frame["candidate_mapping_matches_v3"].all()
        ),
        "candidate_only_selection": True,
        "new_candidate_generation_allowed": False,
        "field_specific_reasoning_used": True,
        "training_examples_used": False,
        "few_shot_used": False,
        "retrieval_used": False,
        "v2_confidence_used": False,
        "gold_used_for_verification": False,
        "extraction_adapter_loaded": False,
        "official_validation_used": False,
        "full_article_used": True,
        "prompt_truncation_used": False,
        "by_field": by_field_rows,
        "full_317_reconstruction_permitted": bool(
            total == EXPECTED_CASES and frame["schema_success"].all()
        ),
        "full_317_reconstruction_performed": False,
        "output_files": [
            "verifier_predictions.csv",
            "verifier_raw_outputs.jsonl",
            "verifier_summary.json",
            "verifier_by_field.csv",
            "v5_vs_v4_cases.csv",
            "v5_vs_v3_cases.csv",
            "v5_vs_llama_cases.csv",
            "run_manifest.json",
        ],
    }
    (output_dir / "verifier_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def validate_smoke(records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    failures = []
    if len(records) != 6 or summary["total_cases"] != 6:
        failures.append(f"expected 6 records, found {len(records)}")
    counts = pd.Series([row["field"] for row in records]).value_counts().to_dict()
    if counts != {field: 1 for field in TASK2_FIELDS}:
        failures.append(f"expected exactly one case per Task-2 field; found {counts}")
    for row in records:
        field = row["field"]
        if row["docid"] != SMOKE_DOCIDS_BY_FIELD.get(field):
            failures.append(f"unexpected smoke docid for field={field}: {row['docid']}")
        if row["field_rubric_id"] != FIELD_RUBRIC_IDS.get(field):
            failures.append(f"wrong rubric id for field={field}")
        if row["field_rubric_sha256"] != rubric_sha256(field):
            failures.append(f"wrong rubric hash for field={field}")
        if row["model_name"] != MODEL_NAME:
            failures.append(f"wrong verifier model for docid={row['docid']}")
        if row["extraction_adapter_loaded"]:
            failures.append(f"adapter loaded for docid={row['docid']}")
        if not row["candidate_mapping_matches_v3"]:
            failures.append(f"mapping differs from V3 for docid={row['docid']}")
        if not row["schema_success"]:
            failures.append(f"schema failure for docid={row['docid']}")
        if row["gold_used_for_verification"]:
            failures.append(f"gold leakage for docid={row['docid']}")
        if row["prompt_metadata"]["source_identity_fields_present"]:
            failures.append(f"source identity entered prompt for docid={row['docid']}")
        if row["prompt_truncated"] or not row["full_article_retained"]:
            failures.append(f"article/prompt truncation for docid={row['docid']}")
        if row["output_contains_markdown"]:
            failures.append(f"markdown output for docid={row['docid']}")
        if row["selected_candidate"] not in POSITION_LABELS:
            failures.append(f"invalid selected candidate for docid={row['docid']}")
        if row["max_new_tokens"] != 512 or row["do_sample"]:
            failures.append(f"generation controls differ for docid={row['docid']}")
    if failures:
        raise RuntimeError("STRICT V5 SMOKE CHECK FAILED:\n- " + "\n- ".join(failures))
    print("STRICT V5 SMOKE CHECK PASSED")
    print("- exactly one locked case per Task-2 field")
    print("- every field used its fixed rubric id and SHA-256")
    print("- direct Qwen base model loaded without PEFT")
    print("- V3 A/B/C mappings were preserved")
    print("- all six outputs passed the locked V4 schema")
    print("- gold was loaded only after all six generations")
    print("- source identities were absent from prompts")
    print("- full articles were retained without truncation")
    print("- max_new_tokens=512 and do_sample=false")


def main() -> None:
    args = parse_args()
    if args.model_name != MODEL_NAME:
        raise ValueError(f"Controlled V5 requires model_name={MODEL_NAME}")
    if args.max_input_tokens != 32000 or args.max_new_tokens != 512:
        raise ValueError("Controlled V5 requires max_input_tokens=32000 and max_new_tokens=512")
    if args.strict_smoke_checks and not args.smoke_six:
        raise ValueError("--strict-smoke-checks requires --smoke-six")
    validate_field_rubrics()

    cases_path = resolve_path(args.cases)
    v3_path = resolve_path(args.v3_predictions)
    v4_path = resolve_path(args.v4_predictions)
    v4_manifest_path = resolve_path(args.v4_reference_manifest)
    prompt_path = resolve_path(args.prompt)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_paths = {
        name: resolve_path(getattr(args, f"{name}_predictions")) for name in MODEL_ORDER
    }
    cases, v3_mapping, predictions = load_preflight_inputs(
        cases_path, v3_path, prediction_paths
    )
    full_cases_non_gold_sha256 = frame_sha256(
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
    full_v3_mapping_sha256 = frame_sha256(v3_mapping)
    extractor_non_gold_sha256 = {
        name: frame_sha256(frame) for name, frame in predictions.items()
    }
    del predictions
    if args.smoke_six:
        cases = select_smoke_cases(cases)
    v3_mapping = select_mapping_rows(v3_mapping, cases)
    template = load_prompt(prompt_path)

    controls = {
        "model_revision": args.model_revision,
        "model_name": args.model_name,
        "cases_path": str(cases_path),
        "cases_non_gold_sha256": full_cases_non_gold_sha256,
        "v3_predictions_path": str(v3_path),
        "full_v3_mapping_sha256": full_v3_mapping_sha256,
        "selected_v3_mapping_sha256": frame_sha256(v3_mapping),
        "extractor_prediction_paths": {
            name: str(path) for name, path in prediction_paths.items()
        },
        "extractor_non_gold_sha256": extractor_non_gold_sha256,
        "prompt_path": str(prompt_path),
        "prompt_sha256": file_sha256(prompt_path),
        "field_rubric_ids": FIELD_RUBRIC_IDS,
        "field_rubric_sha256": {
            field: rubric_sha256(field) for field in TASK2_FIELDS
        },
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "selected_case_count": len(cases),
        "mapping_loaded_from_v3": True,
        "candidate_only_selection": True,
        "gold_loaded_before_generation": False,
        "gold_used_for_verification": False,
        "official_validation_used": False,
        "extraction_adapter_loaded": False,
        "structured_reasoning_used": True,
        "field_specific_reasoning_used": True,
        "training_examples_used": False,
        "few_shot_used": False,
        "retrieval_used": False,
        "v2_confidence_used": False,
    }
    reference_check = validate_v4_reference(v4_manifest_path, controls)
    print("CONTROLLED V5 PREFLIGHT PASSED")
    print("V4-512 controls match; intended change is field-specific reasoning rubric")

    manifest_path = output_dir / "run_manifest.json"
    raw_path = output_dir / "verifier_raw_outputs.jsonl"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, expected in controls.items():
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
            "v5_vs_v4_cases.csv",
            "v5_vs_v3_cases.csv",
            "v5_vs_llama_cases.csv",
            "run_manifest.json",
        ]:
            (output_dir / filename).unlink(missing_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                **controls,
                "controlled_v4_reference_check": reference_check,
                "started_at": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    tokenizer = load_tokenizer(args.model_name, args.trust_remote_code, args.model_revision)
    prepared = []
    for case in cases.itertuples(index=False):
        field = value_to_string(case.field)
        if field not in FIELD_RUBRICS:
            raise ValueError(f"No V5 rubric for field={field}")
        candidates = {
            position: value_to_string(getattr(case, f"candidate_{position}"))
            for position in POSITION_LABELS
        }
        prompt = render_prompt(
            template,
            value_to_string(case.article),
            field,
            FIELD_RUBRICS[field],
            candidates,
        )
        input_ids = prompt_input_ids(tokenizer, prompt)
        token_count = int(input_ids.shape[-1])
        if token_count > args.max_input_tokens:
            raise RuntimeError(
                f"Full V5 prompt exceeds max_input_tokens for docid={case.docid} "
                f"field={field}: {token_count} > {args.max_input_tokens}. "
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
        f"Prompt preflight passed for {len(prepared)} cases: all fixed rubrics selected, "
        f"full articles retained, max_tokens={max(x['prompt_token_count'] for x in prepared)}"
    )
    print("Gold columns loaded before generation: false")

    records = read_jsonl(raw_path) if args.resume else []
    completed = {record_key(row["docid"], row["field"]) for row in records}
    expected_keys = {
        record_key(item["case"].docid, item["case"].field) for item in prepared
    }
    if not completed.issubset(expected_keys):
        raise ValueError("Raw resume outputs contain cases outside this V5 run")
    if len(completed) < len(prepared):
        model = load_base_model(args.model_name, args.trust_remote_code, args.model_revision)
        print(f"Loaded direct base adjudicator: {args.model_name}")
        print("Extraction adapter loaded: false")
    else:
        model = None
        print("All requested V5 generations exist; evaluating saved raw outputs")

    for index, item in enumerate(prepared, start=1):
        case = item["case"]
        key = record_key(case.docid, case.field)
        if key in completed:
            continue
        started = time.perf_counter()
        raw_output = generate(model, tokenizer, item["input_ids"], args.max_new_tokens)
        elapsed = time.perf_counter() - started
        record = build_v4_generation_record(
            item, raw_output, elapsed, args.model_name, args.max_new_tokens
        )
        record = add_rubric_metadata(record, value_to_string(case.field))
        append_jsonl(raw_path, record)
        records.append(record)
        completed.add(key)
        print(
            f"[{index}/{len(prepared)}] docid={case.docid} field={case.field} "
            f"rubric={record['field_rubric_id']} "
            f"selected={record['selected_candidate'] or 'INVALID'} "
            f"schema={record['schema_success']} seconds={elapsed:.2f}"
        )

    if completed != expected_keys or len(records) != len(prepared):
        raise RuntimeError(f"Generated {len(records)} records; expected {len(prepared)}")
    records = sorted(
        records,
        key=lambda row: TASK2_FIELDS.index(value_to_string(row["field"])),
    ) if args.smoke_six else sorted(
        records,
        key=lambda row: (
            int(row["sample_index"]), TASK2_FIELDS.index(value_to_string(row["field"]))
        ),
    )
    print("All V5 generations exist. Loading gold, V3, and V4 evaluation data now.")
    enriched = enrich_after_generation(
        records, cases_path, v3_path, v4_path, prediction_paths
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
