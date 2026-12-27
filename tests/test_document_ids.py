"""The public wrappers must never align predictions by row number or cleaned ID."""

import sys

import pandas as pd
import pytest

from final_framework.combine_predictions import combine, indexed
from scripts import evaluate_csv, predict_hf_prompt, predict_lora_sft, qwen_prompt_smoke_test
from src.evaluate import EVAL_FIELDS


def records(ids):
    return pd.DataFrame({"docid": ids, **dict.fromkeys(EVAL_FIELDS, "synthetic")})


@pytest.mark.parametrize("ids", [
    [""], [" \t "], ["\u2003"], [None], [pd.NA], [float("nan")], ["key", "key"], [],
])
def test_invalid_ids_in_files_and_direct_inputs(tmp_path, ids):
    frame = records(ids)
    path = tmp_path / "model.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="populated document IDs"):
        indexed(path)
    bad = frame.set_index("docid")
    good = records(["ok"]).set_index("docid")
    for inputs in ((bad, good, good), (good, bad, good), (good, good, bad)):
        with pytest.raises(ValueError, match="populated document IDs"):
            combine(*inputs)
    with pytest.raises(ValueError, match="populated document IDs"):
        evaluate_csv.score(frame, frame)


@pytest.mark.parametrize("missing", ["docid", *EVAL_FIELDS])
def test_each_required_column_is_checked_on_both_sides(tmp_path, missing):
    frame = records(["ok"])
    partial = frame.drop(columns=missing)
    path = tmp_path / "incomplete.csv"
    partial.to_csv(path, index=False)
    with pytest.raises(ValueError, match=missing):
        indexed(path)
    for pair in ((frame, partial), (partial, frame)):
        with pytest.raises(ValueError, match=missing):
            evaluate_csv.score(*pair)
    unindexed = partial if missing == "docid" else partial.set_index("docid")
    with pytest.raises(ValueError, match=missing):
        combine(unindexed, unindexed, unindexed)


def test_exact_ids_are_preserved_and_matched_without_trimming(tmp_path):
    ids = ["001", "1", " 001 ", "NA"]
    frame = records(ids)
    frame["product"] = ["oats", "tea", "rice", "rye"]
    path = tmp_path / "predictions.csv"
    frame.to_csv(path, index=False)
    first = indexed(path)
    voted = combine(first, first.iloc[::-1], first)
    assert voted["docid"].tolist() == ids
    assert voted["product"].tolist() == frame["product"].tolist()
    assert evaluate_csv.score(voted, frame.iloc[::-1])["average_exact_f1"] == 1


@pytest.mark.parametrize("other", [["1"], [" 001 "], ["001", "extra"]])
def test_mismatched_document_sets_are_errors(other):
    frame, variant = records(["001"]), records(other)
    for pair in ((frame, variant), (variant, frame)):
        with pytest.raises(ValueError, match="same documents"):
            evaluate_csv.score(*pair)
    first, second = frame.set_index("docid"), variant.set_index("docid")
    for models in ((first, second, first), (first, first, second)):
        with pytest.raises(ValueError, match="different document sets"):
            combine(*models)


@pytest.mark.parametrize(("prefix", "values", "message"), [
    ("", "\n", "missing or blank"),
    ("", ",shifted,a,b,c,d,e,f,g\n", "row width"),
    ("", "too,few\n", "row width"),
    ("docid,", "1,2,a,b,c,d,e,f,g\n", "Duplicate column"),
])
def test_csv_commands_reject_ambiguous_records(tmp_path, monkeypatch, capsys, prefix, values, message):
    path = tmp_path / "invalid.csv"
    header = ",".join(["docid", *EVAL_FIELDS]) + "\n"
    path.write_text(prefix + header + values, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        indexed(path)
    monkeypatch.setattr(sys, "argv", ["evaluate_csv.py", "--gold", str(path), "--predictions", str(path)])
    with pytest.raises(SystemExit) as exc:
        evaluate_csv.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_csv_quotes_newlines_and_missing_like_strings_are_literal(tmp_path):
    frame = records(["0001"])
    frame["product"] = ['"Oats", tea\nand rye']
    frame["cause"] = ["N/A"]
    path = tmp_path / "valid.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    loaded = indexed(path)
    assert loaded.loc["0001", "product"] == frame.loc[0, "product"]
    assert loaded.loc["0001", "cause"] == "N/A"


@pytest.mark.parametrize("ids", [["ok", "ok"], ["ok", "  "], ["ok", ""]])
def test_predictors_check_the_whole_split_before_sampling(tmp_path, ids):
    records(ids).assign(text="synthetic").to_csv(tmp_path / "validation.csv", index=False)
    with pytest.raises(ValueError, match="document IDs"):
        predict_lora_sft.load_split("validation", tmp_path)
    for prompt in (predict_hf_prompt, qwen_prompt_smoke_test):
        with pytest.raises(ValueError, match="document IDs"):
            prompt.load_validation_data(tmp_path, max_samples=1)


def test_prediction_inputs_and_partial_checkpoints_retain_exact_ids(tmp_path):
    ids = ["001", "1", " 001 ", "NA"]
    frame = records(ids).assign(text="synthetic")
    for split, filename in (("train", "train.csv"), ("validation", "validation.csv"),
                            ("test", "test_unlabelled.csv")):
        data = frame[["docid", "text"]] if split == "test" else frame
        data.to_csv(tmp_path / filename, index=False)
        assert predict_lora_sft.load_split(split, tmp_path)["docid"].tolist() == ids

    path = tmp_path / "partial.csv"
    assert predict_lora_sft.load_existing_predictions(path).empty
    frame.iloc[[2, 0]].to_csv(path, index=False)
    partial = predict_lora_sft.load_existing_predictions(path, selected_docids=ids)
    assert partial["docid"].tolist() == [" 001 ", "001"]
    with pytest.raises(ValueError, match="outside"):
        predict_lora_sft.load_existing_predictions(path, selected_docids=["001", "1"])
    frame.drop(columns="product").to_csv(path, index=False)
    with pytest.raises(ValueError, match="product"):
        predict_lora_sft.load_existing_predictions(path)


@pytest.mark.parametrize("problem", ["blank", "duplicate", "outside", "missing diagnostics"])
def test_bad_resume_stops_before_any_model_load(tmp_path, monkeypatch, problem):
    records(["a", "b"]).assign(text="synthetic").to_csv(tmp_path / "validation.csv", index=False)
    bad = {"blank": ["\t"], "duplicate": ["a", "a"], "outside": ["c"], "missing diagnostics": ["a"]}
    resume = records(bad[problem]).assign(parse_success=True, schema_success=True)
    if problem != "missing diagnostics":
        for name in predict_lora_sft.PROMPT_DIAGNOSTIC_COLUMNS:
            resume[name] = 0
    path = tmp_path / "resume_predictions.csv"
    resume.to_csv(path, index=False)
    original = path.read_bytes()
    monkeypatch.setattr(sys, "argv", [
        "predict_lora_sft", "--adapter_path", str(tmp_path), "--processed_dir", str(tmp_path),
        "--output_dir", str(tmp_path), "--run_name", "resume", "--resume",
    ])

    def forbidden(*args, **kwargs):
        pytest.fail("Model or tokeniser requested for invalid input")

    monkeypatch.setattr(predict_lora_sft, "load_tokenizer", forbidden)
    monkeypatch.setattr(predict_lora_sft, "load_model", forbidden)
    with pytest.raises(ValueError, match="resume CSV|Resume CSV"):
        predict_lora_sft.main()
    assert path.read_bytes() == original


@pytest.mark.parametrize("prompt,raw_field", [
    (predict_hf_prompt, "raw_model_output"),
    (qwen_prompt_smoke_test, "raw_response"),
])
@pytest.mark.parametrize("ahead", ["raw", "predictions"])
def test_resume_retries_an_unpaired_row_only_once(prompt, raw_field, ahead):
    selected = ["first", "next"]
    raw = pd.DataFrame({"docid": selected, raw_field: ["result", "partial"]})
    parsed = records(selected)
    if ahead == "raw":
        parsed = parsed.iloc[:1]
    else:
        raw = raw.iloc[:1]

    complete = prompt.completed_docids_from_checkpoints(raw, parsed, selected)
    assert complete == {"first"}
    assert prompt.completed_rows(raw, set()) == []
    raw_rows = prompt.completed_rows(raw, complete)
    prediction_rows = prompt.completed_rows(parsed, complete)
    assert [row["docid"] for row in raw_rows] == ["first"]
    assert [row["docid"] for row in prediction_rows] == ["first"]

    # Supply a synthetic retry directly, without contacting a model.
    raw_rows.append({"docid": "next", raw_field: "retry"})
    prediction_rows.extend(records(["next"]).to_dict("records"))
    raw, parsed = pd.DataFrame(raw_rows), pd.DataFrame(prediction_rows)
    ordered = prompt.order_and_validate_outputs(raw, parsed.iloc[::-1], selected)
    assert all(frame["docid"].tolist() == selected for frame in ordered)
    with pytest.raises(ValueError, match="duplicate docid"):
        prompt.order_and_validate_outputs(pd.concat([raw, raw]), parsed, selected)
    with pytest.raises(ValueError, match="duplicate docid"):
        prompt.order_and_validate_outputs(raw, pd.concat([parsed, parsed]), selected)
    with pytest.raises(ValueError, match="different document sets"):
        prompt.order_and_validate_outputs(raw, parsed.iloc[:1], selected)
