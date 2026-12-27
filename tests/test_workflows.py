"""Public commands use only synthetic inputs in these tests."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from src.data_loader import LABEL_COLUMNS, load_processed_data
from src.evaluate import EVAL_FIELDS
from src.prepare import merge_labelled

ROOT = Path(__file__).resolve().parents[1]


def invoke(cwd, command, *args, success=True):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / command), *map(str, args)],
        cwd=cwd, capture_output=True, text=True, timeout=60,
    )
    if success:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
    return result


def sheets():
    events = pd.DataFrame({
        " docid ": ["left", "right"],
        "text": ["  Green  ", "Blue"],
        "Subtask1_Label": ["Food Recall", "Neither"],
    })
    extracted = pd.DataFrame({
        "docid": ["right", "left"],
        " text ": ["Not the same article", "  Green  "],
        **dict.fromkeys(EVAL_FIELDS[1:], None),
    })
    return events, extracted


def test_article_text_is_part_of_join_and_missing_values_are_filled():
    result = merge_labelled(*sheets())
    assert list(result.columns) == ["docid", "text", *LABEL_COLUMNS]
    assert result["docid"].tolist() == ["left"]
    assert result["text"].tolist() == ["  Green  "]
    assert result["food_safety_event"].tolist() == ["Food Recall"]
    assert result["organization"].tolist() == ["N/A"]


def test_preparation_and_loading_outside_checkout(tmp_path):
    raw = tmp_path / "workbooks"
    output = tmp_path / "local results"
    raw.mkdir()
    events, extracted = sheets()
    for name in ("Train", "Validation"):
        with pd.ExcelWriter(raw / f"SMM4H-2025-Task5-{name}.xlsx", engine="openpyxl") as writer:
            events.to_excel(writer, sheet_name="subtask_1", index=False)
            extracted.to_excel(writer, sheet_name="subtask_2", index=False)
    events.to_excel(raw / "SMM4H-2025-Task5-Test.xlsx", sheet_name="Sheet1", index=False, engine="openpyxl")
    command = ("src/prepare.py", "--raw-dir", raw, "--output-dir", output)
    invoke(tmp_path, *command)
    train, valid, test = load_processed_data(output)
    assert train.equals(valid)
    assert train.loc[0, "product"] == "N/A"
    assert list(test.columns) == ["docid", "text"]
    assert test["docid"].tolist() == ["left", "right"]
    assert "already exists" in invoke(tmp_path, *command, success=False).stderr


def test_loader_errors_for_missing_file_or_column(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.csv"):
        load_processed_data(tmp_path)
    for name in ("train", "validation", "test_unlabelled"):
        (tmp_path / f"{name}.csv").write_text("docid,text\nfiction,tea\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_processed_data(tmp_path)


@pytest.mark.parametrize(("model", "base_model", "run"), [
    ("llama3_1_8b", "meta-llama/Llama-3.1-8B-Instruct", "full_1epoch"),
    ("qwen2_5_7b", "Qwen/Qwen2.5-7B-Instruct", "full_1epoch"),
    ("mistral_7b_instruct_v0_3", "mistralai/Mistral-7B-Instruct-v0.3", "truncation_fixed_full_1epoch"),
    ("gemma2_9b_it", "google/gemma-2-9b-it", "full_1epoch"),
])
def test_principal_configs(model, base_model, run):
    path = ROOT / "configs" / f"{model}_lora_sft_direct_json_v2_response_only_{run}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    assert config["model_name"] == base_model
    assert config["seed"] == 42 and config["num_train_epochs"] == 1
    assert config["max_seq_length"] == 4096
    assert config["response_only_loss"] and config["use_4bit"]
    assert (config["lora_r"], config["lora_alpha"]) == (16, 32)
    assert Path(config["train_file"]) == Path("data/sft/direct_json_v2/train_chat.jsonl")


def test_cli_demo_covers_every_branch(tmp_path):
    result = json.loads(invoke(tmp_path, "examples/demo.py").stdout)
    assert "Synthetic" in result["mode"]
    assert result["prediction"] == {
        "food_safety_event": "Foodborne Disease Outbreak",
        "organization": "Kiteglass & Co.",
        "product": "Honey Rolls",
        "cause": "",
        "disease": "violet fever",
        "number_of_people_affected": "8",
        "location": "Cloudmere",
    }
    assert {d["selected_source"] for d in result["decisions"].values()} == {
        "all_three", "llama_qwen", "llama_mistral", "qwen_mistral", "llama_fallback",
    }
    scores = result["scores"]
    assert scores["task1_exact_f1"] == 1
    assert scores["task2_average_exact_f1"] == pytest.approx(4 / 6)
    assert scores["average_exact_f1"] == pytest.approx(5 / 7)
    assert scores["average_token_f1"] == pytest.approx((5 + 2 / 3) / 7)
    assert scores["average_jaccard_similarity"] == pytest.approx((5 + 0.5) / 7)
    assert not list(tmp_path.iterdir())


def test_combine_and_score_cli(tmp_path):
    gold = {"docid": "fiction", **dict.fromkeys(EVAL_FIELDS, "example")}
    pd.DataFrame([gold]).to_csv(tmp_path / "gold.csv", index=False)
    for model, value in (("llama", "other"), ("qwen", "Example!"), ("mistral", "example")):
        pd.DataFrame([{**gold, "product": value}]).to_csv(tmp_path / f"{model}.csv", index=False)
    args = (
        "final_framework/combine_predictions.py",
        "--llama", "llama.csv", "--qwen", "qwen.csv", "--mistral", "mistral.csv",
        "--output", "voted.csv",
    )
    invoke(tmp_path, *args)
    assert pd.read_csv(tmp_path / "voted.csv").loc[0, "product"] == "Example!"
    scored = invoke(tmp_path, "scripts/evaluate_csv.py", "--predictions", "voted.csv", "--gold", "gold.csv")
    summary = json.loads(scored.stdout)
    assert summary["n_evaluated_examples"] == 1 and summary["average_exact_f1"] == 1
    assert len(summary["per_field"]) == 7
    assert "FileExistsError" in invoke(tmp_path, *args, success=False).stderr


def test_missing_input_shows_readable_error(tmp_path):
    result = invoke(
        tmp_path, "src/prepare.py", "--raw-dir", tmp_path, "--output-dir", tmp_path, success=False
    )
    assert "Missing SMM4H" in result.stderr
    assert "Traceback" not in result.stderr
