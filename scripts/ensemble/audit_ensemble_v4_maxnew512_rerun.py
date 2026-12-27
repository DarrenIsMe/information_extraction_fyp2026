"""Audit the controlled V4 max_new_tokens=512 rerun without reconstructing DEV."""

from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ensemble.run_ensemble_v4_reasoning_adjudicator import (  # noqa: E402
    EXPECTED_CASES,
    MODEL_ORDER,
    POSITION_LABELS,
    TASK2_FIELDS,
    parse_bool,
    require_columns,
    resolve_path,
)
from src.evaluate import value_to_string  # noqa: E402


ORIGINAL_TRUNCATED_DOCIDS = [os.environ["FORCE_CASE_027"], os.environ["FORCE_CASE_028"], os.environ["FORCE_CASE_029"], os.environ["FORCE_CASE_030"]]
ORIGINAL_GENUINE_SCHEMA_FAILURE_DOCIDS = [os.environ["FORCE_CASE_031"], os.environ["FORCE_CASE_032"], os.environ["FORCE_CASE_033"], os.environ["FORCE_CASE_034"]]
EXPECTED_ORIGINAL_INVALID_DOCIDS = set(
    ORIGINAL_TRUNCATED_DOCIDS + ORIGINAL_GENUINE_SCHEMA_FAILURE_DOCIDS
)
DEFAULT_ORIGINAL_DIR = (
    "outputs/ensemble_llama_qwen_gemma/reasoning_adjudicator_v4_sft_dev"
)
DEFAULT_RERUN_DIR = (
    "outputs/ensemble_llama_qwen_gemma/"
    "reasoning_adjudicator_v4_sft_dev_maxnew512"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", default=DEFAULT_ORIGINAL_DIR)
    parser.add_argument("--rerun-dir", default=DEFAULT_RERUN_DIR)
    return parser.parse_args()


def load_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def bool_series(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].map(lambda value: parse_bool(value, column))


def case_key_frame(frame: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(frame["docid"], frame["field"]))


def main() -> None:
    args = parse_args()
    original_dir = resolve_path(args.original_dir)
    rerun_dir = resolve_path(args.rerun_dir)
    original = load_csv(
        original_dir / "verifier_predictions.csv", "original V4 predictions"
    )
    rerun = load_csv(
        rerun_dir / "verifier_predictions.csv", "maxnew512 V4 predictions"
    )
    original_manifest = load_json(
        original_dir / "run_manifest.json", "original V4 manifest"
    )
    rerun_manifest = load_json(
        rerun_dir / "run_manifest.json", "maxnew512 V4 manifest"
    )

    required = [
        "sample_index",
        "docid",
        "field",
        "article",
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
        "parse_success",
        "schema_success",
        "verifier_correct",
        "v3_verifier_correct",
        "llama_fallback_correct",
        "oracle_candidate_available",
        "v4_vs_v3_category",
        "max_new_tokens",
    ]
    require_columns(original, required, "original V4 predictions")
    require_columns(rerun, required, "maxnew512 V4 predictions")
    for label, frame in [("original", original), ("rerun", rerun)]:
        if len(frame) != EXPECTED_CASES or frame[["docid", "field"]].duplicated().any():
            raise ValueError(f"{label} V4 is not exactly 65 unique cases")
    if case_key_frame(original) != case_key_frame(rerun):
        raise ValueError("Original and maxnew512 case membership/order differ")

    controlled_columns = [
        "sample_index",
        "docid",
        "field",
        "article",
        *[f"candidate_{position}" for position in POSITION_LABELS],
        *[f"source_{position}" for position in POSITION_LABELS],
    ]
    differences = []
    for column in controlled_columns:
        if original[column].tolist() != rerun[column].tolist():
            differences.append(column)
    if differences:
        raise ValueError(f"Controlled V4 inputs/mappings changed: {differences}")
    if set(original["max_new_tokens"]) != {"320"}:
        raise ValueError("Original V4 does not uniformly record max_new_tokens=320")
    if set(rerun["max_new_tokens"]) != {"512"}:
        raise ValueError("Rerun V4 does not uniformly record max_new_tokens=512")

    reference_check = rerun_manifest.get("controlled_reference_check")
    if not isinstance(reference_check, dict):
        raise ValueError("Rerun manifest lacks controlled_reference_check")
    if reference_check.get("controlled_keys_identical") is not True:
        raise ValueError("Rerun manifest did not verify identical controlled keys")
    expected_difference = {
        "field": "max_new_tokens",
        "reference": 320,
        "current": 512,
    }
    if reference_check.get("only_methodological_config_difference") != expected_difference:
        raise ValueError("Rerun manifest does not identify only max_new_tokens 320 -> 512")
    if original_manifest.get("max_new_tokens") != 320:
        raise ValueError("Original manifest max_new_tokens is not 320")
    if rerun_manifest.get("max_new_tokens") != 512:
        raise ValueError("Rerun manifest max_new_tokens is not 512")

    original_schema = bool_series(original, "schema_success")
    rerun_parse = bool_series(rerun, "parse_success")
    rerun_schema = bool_series(rerun, "schema_success")
    original_invalid = set(original.loc[~original_schema, "docid"])
    if int((~original_schema).sum()) != 8 or original_invalid != EXPECTED_ORIGINAL_INVALID_DOCIDS:
        raise ValueError(
            f"Original invalid docids={sorted(original_invalid)}; expected "
            f"{sorted(EXPECTED_ORIGINAL_INVALID_DOCIDS)}"
        )

    original_index = original.set_index(["docid", "field"], drop=False)
    rerun_index = rerun.set_index(["docid", "field"], drop=False)
    truncated_case_rows = []
    for docid in ORIGINAL_TRUNCATED_DOCIDS:
        original_matches = original.loc[
            original["docid"].eq(docid) & ~original_schema
        ]
        if len(original_matches) != 1:
            raise ValueError(f"Expected one original invalid case for docid={docid}")
        field = value_to_string(original_matches.iloc[0]["field"])
        key = (docid, field)
        old_raw = value_to_string(original_index.loc[key, "raw_model_output"])
        new_raw = value_to_string(rerun_index.loc[key, "raw_model_output"])
        truncated_case_rows.append(
            {
                "docid": docid,
                "field": field,
                "original_parse_success": parse_bool(
                    original_index.loc[key, "parse_success"], "parse_success"
                ),
                "original_schema_success": parse_bool(
                    original_index.loc[key, "schema_success"], "schema_success"
                ),
                "rerun_parse_success": parse_bool(
                    rerun_index.loc[key, "parse_success"], "parse_success"
                ),
                "rerun_schema_success": parse_bool(
                    rerun_index.loc[key, "schema_success"], "schema_success"
                ),
                "rerun_preserves_original_text_prefix": new_raw.startswith(old_raw),
                "original_raw_character_count": len(old_raw),
                "rerun_raw_character_count": len(new_raw),
            }
        )
    truncated_frame = pd.DataFrame(truncated_case_rows)
    truncated_frame.to_csv(
        rerun_dir / "original_truncated_case_outcomes.csv",
        index=False,
        encoding="utf-8",
    )

    genuine_case_rows = []
    for docid in ORIGINAL_GENUINE_SCHEMA_FAILURE_DOCIDS:
        original_matches = original.loc[
            original["docid"].eq(docid) & ~original_schema
        ]
        if len(original_matches) != 1:
            raise ValueError(f"Expected one original invalid case for docid={docid}")
        field = value_to_string(original_matches.iloc[0]["field"])
        key = (docid, field)
        old_raw = value_to_string(original_index.loc[key, "raw_model_output"])
        new_raw = value_to_string(rerun_index.loc[key, "raw_model_output"])
        genuine_case_rows.append(
            {
                "docid": docid,
                "field": field,
                "original_schema_success": parse_bool(
                    original_index.loc[key, "schema_success"], "schema_success"
                ),
                "rerun_parse_success": parse_bool(
                    rerun_index.loc[key, "parse_success"], "parse_success"
                ),
                "rerun_schema_success": parse_bool(
                    rerun_index.loc[key, "schema_success"], "schema_success"
                ),
                "raw_output_identical": old_raw == new_raw,
            }
        )
    pd.DataFrame(genuine_case_rows).to_csv(
        rerun_dir / "original_genuine_schema_failure_outcomes.csv",
        index=False,
        encoding="utf-8",
    )

    remaining_invalid = rerun.loc[
        ~(rerun_parse & rerun_schema),
        [
            "sample_index",
            "docid",
            "field",
            "parse_success",
            "schema_success",
            "raw_model_output",
        ],
    ].copy()
    remaining_invalid.to_csv(
        rerun_dir / "remaining_invalid_cases.csv", index=False, encoding="utf-8"
    )

    verifier_correct = bool_series(rerun, "verifier_correct")
    v3_correct = bool_series(rerun, "v3_verifier_correct")
    llama_correct = bool_series(rerun, "llama_fallback_correct")
    category_counts = rerun["v4_vs_v3_category"].value_counts().to_dict()
    source_distribution = {
        source: int((rerun["selected_source"] == source).sum()) for source in MODEL_ORDER
    }
    position_distribution = {
        position: int((rerun["selected_candidate"] == position).sum())
        for position in POSITION_LABELS
    }
    per_field = []
    for field in TASK2_FIELDS:
        subset = rerun[rerun["field"] == field]
        subset_correct = bool_series(subset, "verifier_correct")
        subset_schema = bool_series(subset, "schema_success")
        subset_v3 = bool_series(subset, "v3_verifier_correct")
        subset_llama = bool_series(subset, "llama_fallback_correct")
        subset_oracle = bool_series(subset, "oracle_candidate_available")
        per_field.append(
            {
                "field": field,
                "case_count": len(subset),
                "parse_success": int(bool_series(subset, "parse_success").sum()),
                "schema_success": int(subset_schema.sum()),
                "exact_correct": int(subset_correct.sum()),
                "exact_accuracy": (
                    float(subset_correct.mean()) if len(subset) else None
                ),
                "v3_correct": int(subset_v3.sum()),
                "llama_fallback_correct": int(subset_llama.sum()),
                "oracle_candidate_available": int(subset_oracle.sum()),
            }
        )
    pd.DataFrame(per_field).to_csv(
        rerun_dir / "maxnew512_per_field_audit.csv", index=False, encoding="utf-8"
    )

    completed_original_truncations = truncated_frame.loc[
        truncated_frame["rerun_schema_success"], "docid"
    ].tolist()
    report = {
        "experiment": "Controlled V4 max_new_tokens 320 -> 512 rerun audit",
        "only_methodological_config_difference": expected_difference,
        "candidate_inputs_and_mappings_identical": True,
        "parse_success_count": int(rerun_parse.sum()),
        "schema_success_count": int(rerun_schema.sum()),
        "original_truncated_docids": ORIGINAL_TRUNCATED_DOCIDS,
        "original_truncated_cases_now_complete": completed_original_truncations,
        "remaining_invalid_docids": remaining_invalid["docid"].tolist(),
        "remaining_invalid_count": len(remaining_invalid),
        "exact_correct_count": int(verifier_correct.sum()),
        "v3_correct_count": int(v3_correct.sum()),
        "llama_fallback_correct_count": int(llama_correct.sum()),
        "v4_vs_v3_category_counts": {
            "v4_corrected_v3": int(category_counts.get("v4_corrected_v3", 0)),
            "v4_broke_correct_v3": int(
                category_counts.get("v4_broke_correct_v3", 0)
            ),
            "both_correct": int(category_counts.get("both_correct", 0)),
            "both_wrong": int(category_counts.get("both_wrong", 0)),
        },
        "net_fixes_minus_breaks_vs_v3": int(
            category_counts.get("v4_corrected_v3", 0)
            - category_counts.get("v4_broke_correct_v3", 0)
        ),
        "selected_source_distribution": source_distribution,
        "selected_position_distribution": position_distribution,
        "invalid_or_unselected_count": int((rerun["selected_candidate"] == "").sum()),
        "per_field": per_field,
        "full_317_reconstruction_permitted": bool(rerun_schema.all()),
        "full_317_reconstruction_performed": False,
        "official_validation_used": False,
        "output_files": [
            "maxnew512_rerun_audit.json",
            "original_truncated_case_outcomes.csv",
            "original_genuine_schema_failure_outcomes.csv",
            "remaining_invalid_cases.csv",
            "maxnew512_per_field_audit.csv",
        ],
    }
    (rerun_dir / "maxnew512_rerun_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
