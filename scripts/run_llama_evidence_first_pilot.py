#!/usr/bin/env python
"""
Run a 50-example DEV-only LLaMA evidence-first extraction pilot.

This script performs inference only. It does not train, fine-tune, use official
validation data, or modify existing direct-extraction predictions/evaluations.
Gold labels are loaded only after generation for the selected examples is
complete, and are used only for offline comparison.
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

from scripts.model_loading import add_model_loading_args
from scripts.predict_lora_sft import generate_response, load_model, load_tokenizer, print_model_device_report
from src.evaluate import evaluate_predictions, normalize_text, parse_json_safely


BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH = Path("outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter")
DEV_CHAT_JSONL = Path("data/sft/direct_json_v2/dev_chat.jsonl")
DIRECT_BASELINE_PATH = Path(
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
)
PROMPT_PATH = Path("prompts/llama_evidence_first_v1.txt")
OUTPUT_DIR = Path("outputs/llama_evidence_first/pilot50_v1")

PILOT_SIZE = 50
EXPECTED_DEV_DOCIDS = 317
MAX_INPUT_TOKENS = 3072
MAX_NEW_TOKENS = 512
FIELDS = ["product", "cause", "disease", "number_of_people_affected", "location"]
EXPECTED_COMPARISON_ROWS = PILOT_SIZE * len(FIELDS)
NA_VALUE = "N/A"


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLaMA evidence-first DEV pilot inference.")
    parser.add_argument("--base_model", default=BASE_MODEL)
    parser.add_argument("--adapter_path", default=str(ADAPTER_PATH))
    parser.add_argument("--dev_chat_jsonl", default=str(DEV_CHAT_JSONL))
    parser.add_argument("--direct_baseline_path", default=str(DIRECT_BASELINE_PATH))
    parser.add_argument("--prompt_path", default=str(PROMPT_PATH))
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR))
    parser.add_argument("--pilot_size", type=int, default=PILOT_SIZE)
    parser.add_argument("--max_input_tokens", type=int, default=MAX_INPUT_TOKENS)
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    add_model_loading_args(parser)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    return parser.parse_args()


def article_text_from_messages(messages: list[dict[str, Any]]) -> str:
    user_messages = [message for message in messages if message.get("role") == "user"]
    if not user_messages:
        raise ValueError("DEV chat row has no user message.")
    content = str(user_messages[-1].get("content", ""))
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start >= 0 and end > start:
        return content[start + len(marker) : end]
    return content


def load_dev_articles(dev_chat_jsonl: Path) -> pd.DataFrame:
    rows = []
    with project_path(dev_chat_jsonl).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            docid = str(record.get("docid", ""))
            if not docid:
                raise ValueError(f"{dev_chat_jsonl}:{line_number} has an empty docid.")
            rows.append(
                {
                    "docid": docid,
                    "text": article_text_from_messages(record.get("messages", [])),
                }
            )

    df = pd.DataFrame(rows)
    validate_docid_frame(df, "DEV article records", EXPECTED_DEV_DOCIDS)
    return df


def load_dev_gold(dev_chat_jsonl: Path) -> pd.DataFrame:
    rows = []
    with project_path(dev_chat_jsonl).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            docid = str(record.get("docid", ""))
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{dev_chat_jsonl}:{line_number} has no assistant message.")
            labels = parse_json_safely(assistant_messages[-1].get("content", ""))
            if labels is None:
                raise ValueError(f"{dev_chat_jsonl}:{line_number} assistant JSON could not be parsed.")
            row = {"docid": docid}
            for field in FIELDS:
                row[field] = str(labels.get(field, NA_VALUE))
            rows.append(row)

    df = pd.DataFrame(rows)
    validate_docid_frame(df, "DEV gold records", EXPECTED_DEV_DOCIDS)
    return df


def validate_docid_frame(df: pd.DataFrame, label: str, expected_docids: int) -> None:
    if "docid" not in df.columns:
        raise ValueError(f"{label} is missing docid.")
    duplicate_docids = df.loc[df["docid"].duplicated(), "docid"].tolist()
    if duplicate_docids:
        raise ValueError(f"{label} has duplicate docids. Examples: {duplicate_docids[:10]}")
    unique_docids = df["docid"].nunique()
    if unique_docids != expected_docids:
        raise ValueError(f"{label} has {unique_docids} unique docids; expected {expected_docids}.")


def select_pilot_articles(dev_articles: pd.DataFrame, pilot_size: int) -> pd.DataFrame:
    if pilot_size != PILOT_SIZE:
        raise ValueError(f"This pilot must use exactly {PILOT_SIZE} DEV articles; got {pilot_size}.")
    selected = dev_articles.sort_values("docid", kind="stable").head(pilot_size).reset_index(drop=True)
    if len(selected) != PILOT_SIZE or selected["docid"].nunique() != PILOT_SIZE:
        raise ValueError(f"Selected {len(selected)} rows / {selected['docid'].nunique()} unique docids; expected 50.")
    return selected


def build_messages(prompt_text: str, article_text: str) -> list[dict[str, str]]:
    user_content = f'{prompt_text}\n\nArticle:\n"""\n{article_text}\n"""'
    return [
        {
            "role": "system",
            "content": "You are a precise food-safety information extraction assistant. Return valid JSON only.",
        },
        {"role": "user", "content": user_content},
    ]


def empty_prediction_record(docid: str, raw_response: str, parse_success: bool, schema_success: bool) -> dict[str, Any]:
    record: dict[str, Any] = {
        "docid": docid,
        "raw_response": raw_response,
        "parse_success": parse_success,
        "schema_success": schema_success,
    }
    for field in FIELDS:
        record[f"{field}_evidence"] = NA_VALUE
        record[f"{field}_value"] = NA_VALUE
    return record


def parse_evidence_response(docid: str, raw_response: str) -> dict[str, Any]:
    parsed = parse_json_safely(raw_response)
    if not isinstance(parsed, dict):
        return empty_prediction_record(docid, raw_response, parse_success=False, schema_success=False)

    record = empty_prediction_record(docid, raw_response, parse_success=True, schema_success=True)
    for field in FIELDS:
        if field not in parsed:
            record["schema_success"] = False
            continue

        field_obj = parsed[field]
        if not isinstance(field_obj, dict):
            record["schema_success"] = False
            continue

        if "evidence" not in field_obj or "value" not in field_obj:
            record["schema_success"] = False

        evidence = field_obj.get("evidence", NA_VALUE)
        value = field_obj.get("value", NA_VALUE)
        if isinstance(evidence, (dict, list)):
            record["schema_success"] = False
            evidence = NA_VALUE
        if isinstance(value, (dict, list)):
            record["schema_success"] = False
            value = NA_VALUE
        record[f"{field}_evidence"] = str(evidence)
        record[f"{field}_value"] = str(value)
    return record


def load_existing_details(details_path: Path, selected_docids: set[str]) -> list[dict[str, Any]]:
    if not details_path.exists():
        return []
    existing = pd.read_csv(details_path, dtype=str, keep_default_na=False)
    if "docid" not in existing.columns:
        raise ValueError(f"Existing details file is missing docid: {details_path}")
    existing["docid"] = existing["docid"].astype(str)
    duplicate_docids = existing.loc[existing["docid"].duplicated(), "docid"].tolist()
    if duplicate_docids:
        raise ValueError(f"Existing details file has duplicate docids: {duplicate_docids[:10]}")
    unexpected = sorted(set(existing["docid"]) - selected_docids)
    if unexpected:
        raise ValueError(f"Existing details file contains non-selected docids: {unexpected[:10]}")
    return existing.to_dict("records")


def save_details(records: list[dict[str, Any]], details_path: Path) -> None:
    details_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["docid"]
    for field in FIELDS:
        columns.extend([f"{field}_evidence", f"{field}_value"])
    columns.extend(["raw_response", "parse_success", "schema_success"])
    pd.DataFrame(records).to_csv(details_path, index=False, encoding="utf-8", columns=columns)


def save_predictions(details: pd.DataFrame, prediction_path: Path) -> pd.DataFrame:
    rows = []
    for _, row in details.iterrows():
        prediction_row = {"docid": row["docid"]}
        for field in FIELDS:
            prediction_row[field] = row[f"{field}_value"]
        rows.append(prediction_row)
    predictions = pd.DataFrame(rows, columns=["docid", *FIELDS])
    predictions.to_csv(prediction_path, index=False, encoding="utf-8")
    return predictions


def evidence_appears_in_article(evidence: Any, article_text: Any) -> bool:
    evidence_text = str(evidence).strip()
    if not evidence_text or normalize_text(evidence_text) in {"", "n/a", "na", "none", "null", "unknown"}:
        return False
    return evidence_text.lower() in str(article_text).lower()


def build_comparison(
    selected_articles: pd.DataFrame,
    evidence_predictions: pd.DataFrame,
    details: pd.DataFrame,
    direct_baseline_path: Path,
    dev_gold_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    gold = load_dev_gold(dev_gold_path)
    baseline = pd.read_csv(project_path(direct_baseline_path), dtype=str, keep_default_na=False)

    for label, frame in [("direct baseline", baseline), ("evidence-first predictions", evidence_predictions)]:
        missing_columns = [column for column in ["docid", *FIELDS] if column not in frame.columns]
        if missing_columns:
            raise ValueError(f"{label} is missing columns: {missing_columns}")
        duplicate_docids = frame.loc[frame["docid"].duplicated(), "docid"].astype(str).tolist()
        if duplicate_docids:
            raise ValueError(f"{label} has duplicate docids. Examples: {duplicate_docids[:10]}")

    selected_docids = set(selected_articles["docid"].astype(str))
    if not selected_docids.issubset(set(baseline["docid"].astype(str))):
        missing = sorted(selected_docids - set(baseline["docid"].astype(str)))[:10]
        raise ValueError(f"Direct baseline is missing selected pilot docids: {missing}")

    article_by_docid = selected_articles.set_index("docid")["text"].to_dict()
    gold_by_docid = gold.set_index("docid", drop=False)
    baseline_by_docid = baseline.astype({"docid": str}).set_index("docid", drop=False)
    evidence_by_docid = evidence_predictions.astype({"docid": str}).set_index("docid", drop=False)
    details_by_docid = details.astype({"docid": str}).set_index("docid", drop=False)

    rows = []
    for docid in sorted(selected_docids):
        for field in FIELDS:
            gold_value = gold_by_docid.loc[docid, field]
            direct_prediction = baseline_by_docid.loc[docid, field]
            evidence_prediction = evidence_by_docid.loc[docid, field]
            evidence = details_by_docid.loc[docid, f"{field}_evidence"]
            direct_correct = normalize_text(direct_prediction) == normalize_text(gold_value)
            evidence_correct = normalize_text(evidence_prediction) == normalize_text(gold_value)
            rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "gold": gold_value,
                    "direct_prediction": direct_prediction,
                    "evidence_first_prediction": evidence_prediction,
                    "direct_correct": direct_correct,
                    "evidence_first_correct": evidence_correct,
                    "evidence_first_fixed_direct_error": evidence_correct and not direct_correct,
                    "evidence_first_broke_direct_correct": direct_correct and not evidence_correct,
                    "evidence": evidence,
                    "evidence_appears_in_article": evidence_appears_in_article(evidence, article_by_docid[docid]),
                }
            )

    comparison = pd.DataFrame(rows)
    if len(comparison) != EXPECTED_COMPARISON_ROWS:
        raise ValueError(f"Built {len(comparison)} comparison rows; expected {EXPECTED_COMPARISON_ROWS}.")

    selected_docid_list = sorted(selected_docids)
    gold_selected = gold_by_docid.loc[selected_docid_list, ["docid", *FIELDS]].reset_index(drop=True)
    direct_selected = baseline_by_docid.loc[selected_docid_list, ["docid", *FIELDS]].reset_index(drop=True)
    evidence_selected = evidence_predictions.astype({"docid": str}).set_index("docid", drop=False).loc[
        selected_docid_list,
        ["docid", *FIELDS],
    ].reset_index(drop=True)

    direct_evaluation = evaluate_predictions(
        predictions=direct_selected,
        gold=gold_selected,
        fields=FIELDS,
    )
    evidence_evaluation = evaluate_predictions(
        predictions=evidence_selected,
        gold=gold_selected,
        fields=FIELDS,
    )
    direct_per_field_evaluation = direct_evaluation["per_field"]
    evidence_first_per_field_evaluation = evidence_evaluation["per_field"]
    direct_overall = direct_evaluation["overall"]
    evidence_overall = evidence_evaluation["overall"]

    per_field_rows = []
    for field in FIELDS:
        field_rows = comparison[comparison["field"] == field]
        direct_correct_count = int(field_rows["direct_correct"].sum())
        evidence_correct_count = int(field_rows["evidence_first_correct"].sum())
        fixes = int(field_rows["evidence_first_fixed_direct_error"].sum())
        breaks = int(field_rows["evidence_first_broke_direct_correct"].sum())
        per_field_rows.append(
            {
                "field": field,
                "n_examples": int(len(field_rows)),
                "direct_exact_correct": direct_correct_count,
                "evidence_first_exact_correct": evidence_correct_count,
                "direct_exact_accuracy": direct_correct_count / len(field_rows),
                "evidence_first_exact_accuracy": evidence_correct_count / len(field_rows),
                "difference": (evidence_correct_count - direct_correct_count) / len(field_rows),
                "fixed_direct_errors": fixes,
                "broke_direct_correct": breaks,
                "net_fixes_minus_breaks": fixes - breaks,
            }
        )

    per_field = pd.DataFrame(per_field_rows)
    total_direct = int(comparison["direct_correct"].sum())
    total_evidence = int(comparison["evidence_first_correct"].sum())
    total_fixes = int(comparison["evidence_first_fixed_direct_error"].sum())
    total_breaks = int(comparison["evidence_first_broke_direct_correct"].sum())
    summary = {
        "pilot_size": PILOT_SIZE,
        "selected_docid_rule": "first 50 docids after sorting all 317 DEV docids as strings",
        "model": BASE_MODEL,
        "adapter": str(ADAPTER_PATH),
        "five_evaluated_fields": FIELDS,
        "parse_success_count": int(details["parse_success"].map(parse_bool).sum()),
        "schema_success_count": int(details["schema_success"].map(parse_bool).sum()),
        "direct_overall_pair_accuracy_on_250_field_pairs": total_direct / EXPECTED_COMPARISON_ROWS,
        "evidence_first_overall_pair_accuracy_on_250_field_pairs": total_evidence / EXPECTED_COMPARISON_ROWS,
        "improvement": (total_evidence - total_direct) / EXPECTED_COMPARISON_ROWS,
        "direct_average_exact_f1": direct_overall["average_exact_f1"],
        "evidence_first_average_exact_f1": evidence_overall["average_exact_f1"],
        "exact_f1_improvement": evidence_overall["average_exact_f1"] - direct_overall["average_exact_f1"],
        "direct_average_exact_match": direct_overall["average_exact_match"],
        "evidence_first_average_exact_match": evidence_overall["average_exact_match"],
        "direct_average_token_f1": direct_overall["average_token_f1"],
        "evidence_first_average_token_f1": evidence_overall["average_token_f1"],
        "direct_average_jaccard_similarity": direct_overall["average_jaccard_similarity"],
        "evidence_first_average_jaccard_similarity": evidence_overall["average_jaccard_similarity"],
        "total_fixes": total_fixes,
        "total_breaks": total_breaks,
        "net_fixes_minus_breaks": total_fixes - total_breaks,
        "per_field_comparison": per_field.to_dict("records"),
        "gold_loaded_only_after_generation_complete": True,
        "official_validation_used": False,
    }
    return comparison, per_field, direct_per_field_evaluation, evidence_first_per_field_evaluation, summary


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def run_generation(args: argparse.Namespace, selected_articles: pd.DataFrame, prompt_text: str) -> pd.DataFrame:
    output_dir = project_path(Path(args.output_dir))
    details_path = output_dir / "evidence_first_details.csv"
    selected_docids = set(selected_articles["docid"])
    records = load_existing_details(details_path, selected_docids) if args.resume else []
    completed_docids = {str(record["docid"]) for record in records}

    if completed_docids == selected_docids:
        print("All selected docids already have evidence-first details; resume skipped generation.")
        return pd.DataFrame(records)

    adapter_path = project_path(Path(args.adapter_path))
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

    tokenizer = load_tokenizer(args.base_model, adapter_path, args.trust_remote_code, args.model_revision)
    model = load_model(args.base_model, adapter_path, args.trust_remote_code, args.model_revision)
    print_model_device_report(model)

    for sample_index, row in selected_articles.reset_index(drop=True).iterrows():
        docid = str(row["docid"])
        if docid in completed_docids:
            print(f"Skipping completed docid={docid}")
            continue

        started = time.time()
        messages = build_messages(prompt_text, str(row["text"]))
        raw_response = generate_response(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            max_new_tokens=args.max_new_tokens,
            max_input_tokens=args.max_input_tokens,
            sample_index=sample_index,
            total_samples=len(selected_articles),
            docid=docid,
            debug=False,
        )
        record = parse_evidence_response(docid, raw_response)
        record["elapsed_seconds"] = time.time() - started
        records.append(record)
        completed_docids.add(docid)
        save_details(records, details_path)

    return pd.DataFrame(records)


def main() -> None:
    args = parse_args()
    if args.max_input_tokens != MAX_INPUT_TOKENS:
        raise ValueError(f"This pilot must use max_input_tokens={MAX_INPUT_TOKENS}.")
    if args.max_new_tokens != MAX_NEW_TOKENS:
        raise ValueError(f"This pilot must use max_new_tokens={MAX_NEW_TOKENS}.")
    if args.pilot_size != PILOT_SIZE:
        raise ValueError(f"This pilot must use exactly {PILOT_SIZE} DEV articles.")

    require_paths = [
        project_path(Path(args.dev_chat_jsonl)),
        project_path(Path(args.direct_baseline_path)),
        project_path(Path(args.prompt_path)),
    ]
    missing = [path for path in require_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input file(s):\n" + "\n".join(f"- {path}" for path in missing))

    output_dir = project_path(Path(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    dev_articles = load_dev_articles(Path(args.dev_chat_jsonl))
    selected_articles = select_pilot_articles(dev_articles, args.pilot_size)
    selected_articles[["docid"]].to_csv(output_dir / "selected_dev_docids.csv", index=False, encoding="utf-8")
    prompt_text = project_path(Path(args.prompt_path)).read_text(encoding="utf-8")

    details = run_generation(args, selected_articles, prompt_text)
    if len(details) != PILOT_SIZE or details["docid"].nunique() != PILOT_SIZE:
        raise ValueError(f"Generated/resumed {len(details)} rows; expected exactly {PILOT_SIZE}.")

    details = details.sort_values("docid", kind="stable").reset_index(drop=True)
    save_details(details.to_dict("records"), output_dir / "evidence_first_details.csv")
    predictions = save_predictions(details, output_dir / "evidence_first_predictions.csv")

    # DEV gold is loaded only after generation is complete for all selected examples.
    (
        comparison,
        per_field,
        direct_per_field_evaluation,
        evidence_first_per_field_evaluation,
        run_summary,
    ) = build_comparison(
        selected_articles=selected_articles,
        evidence_predictions=predictions,
        details=details,
        direct_baseline_path=Path(args.direct_baseline_path),
        dev_gold_path=Path(args.dev_chat_jsonl),
    )
    comparison.to_csv(output_dir / "comparison_with_direct_baseline.csv", index=False, encoding="utf-8")
    per_field.to_csv(output_dir / "per_field_comparison.csv", index=False, encoding="utf-8")
    direct_per_field_evaluation.to_csv(
        output_dir / "direct_per_field_evaluation.csv",
        index=False,
        encoding="utf-8",
    )
    evidence_first_per_field_evaluation.to_csv(
        output_dir / "evidence_first_per_field_evaluation.csv",
        index=False,
        encoding="utf-8",
    )
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("LLaMA evidence-first pilot completed.")
    print(f"Selected DEV docids: {len(selected_articles)}")
    print(f"Comparison rows: {len(comparison)}")
    print(f"Evidence-first pair accuracy: {run_summary['evidence_first_overall_pair_accuracy_on_250_field_pairs']}")
    print(f"Direct baseline pair accuracy: {run_summary['direct_overall_pair_accuracy_on_250_field_pairs']}")
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
