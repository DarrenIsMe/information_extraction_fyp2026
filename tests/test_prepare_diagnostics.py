"""Only synthetic articles and workbooks are used for preprocessing checks."""

import sys
import warnings

import pandas as pd
import pytest

from src import prepare
from src.data_loader import LABEL_COLUMNS, TRAIN_VALID_COLUMNS


def sheets():
    events = pd.DataFrame({
        "docid": ["0002", "0001"],
        "text": ["  first article  ", "second article"],
        "Subtask1_Label": ["Recall", "Neither"],
    })
    extractions = events[["docid", "text"]].iloc[::-1].copy()
    for field in LABEL_COLUMNS[1:]:
        extractions[field] = ["sample", None]
    return events, extractions


def test_valid_join_preserves_order_text_missing_values_and_input_frames():
    events, extractions = sheets()
    originals = events.copy(), extractions.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = prepare.merge_labelled(events, extractions, strict=True)
    assert result.columns.tolist() == TRAIN_VALID_COLUMNS
    assert result["docid"].tolist() == ["0002", "0001"]
    assert result["text"].tolist() == ["  first article  ", "second article"]
    assert result["product"].tolist() == ["N/A", "sample"]
    assert events.equals(originals[0]) and extractions.equals(originals[1])


@pytest.mark.parametrize(("side", "column"), [
    (0, "docid"), (0, "text"), (0, "Subtask1_Label"),
    (1, "docid"), (1, "text"), (1, "cause"),
])
def test_missing_required_sheet_columns(side, column):
    frames = sheets()
    frames[side].drop(columns=column, inplace=True)
    with pytest.raises(ValueError, match=column):
        prepare.merge_labelled(*frames)


@pytest.mark.parametrize("side", [0, 1])
def test_empty_input_and_invalid_document_ids(side):
    frames = list(sheets())
    for bad in ("", "\t ", None, pd.NA):
        frames[side].loc[0, "docid"] = bad
        with pytest.raises(ValueError, match="missing or blank"):
            prepare.merge_labelled(*frames)
    frames[side] = frames[side].iloc[0:0]
    with pytest.raises(ValueError, match="empty input"):
        prepare.merge_labelled(*frames)


@pytest.mark.parametrize("side", [0, 1])
def test_duplicate_ids_and_duplicate_pairs_are_distinguished(side):
    frames = sheets()
    frame = frames[side]
    frame.loc[1, "docid"] = frame.loc[0, "docid"]
    with pytest.raises(ValueError, match="duplicate docid"):
        prepare.merge_labelled(*frames)
    frame.loc[1, "text"] = frame.loc[0, "text"]
    with pytest.raises(ValueError, match="duplicate join keys"):
        prepare.merge_labelled(*frames)


def test_many_to_many_expansion_is_blocked_before_merge(monkeypatch):
    frames = [pd.concat([frame, frame], ignore_index=True) for frame in sheets()]

    def unexpected(*args, **kwargs):
        pytest.fail("Duplicated keys reached the merge")

    monkeypatch.setattr(pd.DataFrame, "merge", unexpected)
    with pytest.raises(ValueError, match="many-to-many"):
        prepare.merge_labelled(*frames)


def test_join_reports_both_kinds_of_loss_and_masks_private_values():
    events, extractions = sheets()
    extractions.loc[1, "text"] = "not the same article"
    events.loc[2] = ["event-only", "unique event", "Neither"]
    extractions.loc[2] = ["extraction-only", "unique extraction", *([""] * 6)]
    with pytest.warns(UserWarning, match="row count changed") as warnings_seen:
        joined = prepare.merge_labelled(events, extractions)
    assert joined["docid"].tolist() == ["0002"]
    message = str(warnings_seen[0].message)
    assert "Unmatched event records = 2" in message
    assert "unmatched extraction records = 2" in message
    assert "text mismatches for shared IDs = 1" in message
    for frame in (events, extractions):
        for value in [*frame["docid"], *frame["text"]]:
            assert value not in message
    with pytest.raises(ValueError) as strict:
        prepare.merge_labelled(events, extractions, strict=True)
    assert str(strict.value) == message


def test_no_matching_rows_is_an_error_even_with_default_options():
    events, extractions = sheets()
    extractions["text"] = "mismatch"
    with pytest.raises(ValueError, match="0 joined rows"):
        prepare.merge_labelled(events, extractions)


def workbooks(folder, *, mismatch=False, test_ids=("001", "NA")):
    events, extractions = sheets()
    events = events.rename(columns={"docid": " docid "})
    for split in ("Train", "Validation"):
        if mismatch and split == "Validation":
            extractions.loc[0, "text"] = "changed"
        with pd.ExcelWriter(folder / f"SMM4H-2025-Task5-{split}.xlsx", engine="openpyxl") as writer:
            events.to_excel(writer, sheet_name="subtask_1", index=False)
            extractions.to_excel(writer, sheet_name="subtask_2", index=False)
    test = pd.DataFrame({"docid": test_ids, "text": ["article"] * len(test_ids)})
    test.to_excel(folder / "SMM4H-2025-Task5-Test.xlsx", index=False, engine="openpyxl")


def test_workbooks_preserve_text_ids_and_missing_labels(tmp_path):
    workbooks(tmp_path)
    output = tmp_path / "csv"
    prepare.prepare(tmp_path, output, strict=True)
    for name in ("train.csv", "validation.csv"):
        frame = pd.read_csv(output / name, dtype=str, keep_default_na=False)
        assert frame["docid"].tolist() == ["0002", "0001"]
        assert frame["product"].tolist() == ["N/A", "sample"]
    test = pd.read_csv(output / "test_unlabelled.csv", dtype=str, keep_default_na=False)
    assert test["docid"].tolist() == ["001", "NA"]


@pytest.mark.parametrize("ids", [("k", "k"), ("k", "  "), ("k", None)])
def test_invalid_test_sheet_aborts_before_any_exports(tmp_path, ids):
    workbooks(tmp_path, test_ids=ids)
    output = tmp_path / "csv"
    with pytest.raises(ValueError, match="Test Sheet1"):
        prepare.prepare(tmp_path, output)
    assert not output.exists()


@pytest.mark.parametrize(("ids", "problem"), [
    ((1, "1"), "duplicate docid after CSV export"),
    (("01", None, "02"), "missing or blank docid"),
    ((1, None, 2), "missing or blank docid"),
])
def test_excel_ids_cannot_collide_or_shift_between_rows(tmp_path, ids, problem):
    workbooks(tmp_path, test_ids=ids)
    with pytest.raises(ValueError, match=problem):
        prepare.prepare(tmp_path, tmp_path / "csv")
    assert not (tmp_path / "csv").exists()


def test_text_and_numeric_ids_with_different_spellings_remain_distinct(tmp_path):
    workbooks(tmp_path, test_ids=("01", 1, "0001"))
    prepare.prepare(tmp_path, tmp_path / "csv")
    test = pd.read_csv(tmp_path / "csv/test_unlabelled.csv", dtype=str, keep_default_na=False)
    assert test["docid"].tolist() == ["01", "1", "0001"]


@pytest.mark.parametrize("column", ["docid", " docid "])
def test_repeated_excel_headers_are_rejected_before_pandas_renames_them(tmp_path, column):
    workbooks(tmp_path)
    test = pd.DataFrame([["01", "02", "article"]], columns=["docid", column, "text"])
    test.to_excel(tmp_path / "SMM4H-2025-Task5-Test.xlsx", index=False, engine="openpyxl")
    with pytest.raises(ValueError, match="Duplicate column names"):
        prepare.prepare(tmp_path, tmp_path / "csv")
    assert not (tmp_path / "csv").exists()


def test_strict_cli_rejects_partial_join_before_writing(tmp_path, monkeypatch, capsys):
    workbooks(tmp_path, mismatch=True)
    output = tmp_path / "csv"
    monkeypatch.setattr(sys, "argv", [
        "prepare.py", "--raw-dir", str(tmp_path), "--output-dir", str(output), "--strict",
    ])
    with pytest.raises(SystemExit) as exc:
        prepare.main()
    assert exc.value.code == 2
    assert "Validation row count changed" in capsys.readouterr().err
    assert not output.exists()
