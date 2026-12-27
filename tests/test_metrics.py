"""Synthetic checks for the historical FORCE scoring conventions."""

import pandas as pd
import pytest

from scripts.evaluate_csv import score
from src import evaluate as metric


@pytest.mark.parametrize("value", [
    None, pd.NA, float("nan"), "", " ", "N/A", "n.a.", "NULL", "not applicable",
    "Not Mentioned", "Unknown", "missing", "not specified", "-",
])
def test_missing_values(value):
    assert metric.normalize_text(value) == ""


@pytest.mark.parametrize(("value", "normal"), [
    (" Ｆrost & Ember’s   Oats!", "frost and embers oats"),
    ("Ice-Cream\tCone", "ice cream cone"),
    ("Rock'n'Roll", "rocknroll"),
    ("na flavour", "na flavour"),
    (0, "0"),
    (["mint", "leaf"], "mint leaf"),
])
def test_normalisation(value, normal):
    assert metric.normalize_text(value) == normal


@pytest.mark.parametrize(("pred", "gold", "counts"), [
    ("PEAR!", "pear", (1, 0, 0)),
    ("pear juice", "pear", (0, 1, 1)),
    ("pear", None, (0, 1, 0)),
    ("Unknown", "pear", (0, 0, 1)),
    ("N/A", None, (0, 0, 0)),
])
def test_contingency_counts(pred, gold, counts):
    result = metric.exact_prf([pred], [gold])
    assert (result["tp"], result["fp"], result["fn"]) == counts
    assert result["exact_f1"] == float(counts[0])


def test_precision_and_recall_use_different_denominators():
    result = metric.exact_prf(
        ["A", "B", "C", "", "", "spare"],
        ["a", "b", "different", "lost", "lost again", ""],
    )
    assert result["tp"] == 2 and result["fp"] == 2 and result["fn"] == 3
    assert result["exact_precision"] == 2 / 4
    assert result["exact_recall"] == 2 / 5
    assert result["exact_f1"] == pytest.approx(4 / 9)


def test_missing_on_both_sides_is_match_but_not_positive():
    result = metric.exact_prf([""], ["N/A"])
    for name in ("exact_precision", "exact_recall", "exact_f1"):
        assert result[name] == 0
    for compare in (metric.exact_match, metric.token_f1, metric.jaccard_similarity):
        assert compare("", "N/A") == 1
        assert compare("milk", "N/A") == 0
        assert compare(None, "milk") == 0


def test_tokens_keep_multiplicity_while_jaccard_uses_sets():
    assert metric.exact_match("pear pear tart", "pear tart") == 0
    assert metric.token_f1("pear pear tart", "pear tart") == pytest.approx(4 / 5)
    assert metric.jaccard_similarity("pear pear tart", "pear tart") == 1
    assert metric.token_f1("pear tart", "pear tea") == 0.5
    assert metric.jaccard_similarity("pear tart", "pear tea") == pytest.approx(1 / 3)
    assert metric.token_f1("pear", "tea") == 0


@pytest.mark.parametrize("bad", [None, "[]", "plain text", '{"x":', "{bad}", "{} {}"])
def test_bad_output_becomes_blank_fields(bad):
    assert not metric.is_valid_json_object(bad)
    result = metric.json_to_prediction_row("fiction", bad)
    assert result == {"docid": "fiction", **dict.fromkeys(metric.EVAL_FIELDS, "")}


def test_json_object_with_model_comment_and_unknown_field():
    text = 'Extracted {"product": "malted tea", "number_of_people_affected": 0, "extra": 1} done.'
    assert metric.parse_json_safely(text)["extra"] == 1
    row = metric.json_to_prediction_row("fiction", text)
    assert row["product"] == "malted tea" and row["number_of_people_affected"] == "0"
    assert row["location"] == "" and "extra" not in row


def test_task_splits_and_unweighted_macro_average():
    # Two documents. Event values are both correct. The product has one true
    # positive and one false negative. The other five fields are absent.
    gold = pd.DataFrame([
        {"docid": key, **dict.fromkeys(metric.EVAL_FIELDS, ""),
         "food_safety_event": "Food Recall", "product": "loaf"}
        for key in ("left", "right")
    ])
    pred = gold.copy()
    pred.loc[0, "product"] = ""
    result = score(pred.iloc[::-1], gold)
    assert result["task1_exact_f1"] == 1
    assert result["task2_average_exact_f1"] == pytest.approx((2 / 3) / 6)
    assert result["average_exact_f1"] == pytest.approx((1 + 2 / 3) / 7)
    assert result["average_exact_match"] == pytest.approx(13 / 14)
    by_field = {row["field"]: row for row in result["per_field"]}
    assert by_field["product"]["fn"] == 1
    assert by_field["cause"]["exact_f1"] == 0
    assert by_field["cause"]["exact_match"] == 1


def test_historical_partial_scoring_reports_coverage():
    gold = pd.DataFrame({"docid": ["a", "b"], "cause": ["seed", "flour"]})
    pred = pd.DataFrame({"docid": ["other", "a"], "cause": ["dust", "seed"]})
    with pytest.raises(ValueError, match="without predictions"):
        metric.evaluate_predictions(pred, gold, fields=["cause"])
    result = metric.evaluate_predictions(pred, gold, fields=["cause"], require_all_gold=False)
    assert result["overall"]["n_evaluated_examples"] == 1
    assert result["overall"]["n_extra_prediction_docids"] == 1
    assert result["overall"]["average_exact_f1"] == 1
    with pytest.raises(ValueError, match="same documents"):
        score(pred, gold)


def test_evaluator_rejects_duplicate_ids_or_missing_columns():
    frame = pd.DataFrame({"docid": ["a", "a"], "product": ["plum", "fig"]})
    with pytest.raises(ValueError, match="duplicated"):
        metric.evaluate_predictions(frame, frame, fields=["product"])
    with pytest.raises(ValueError, match="required columns"):
        metric.evaluate_predictions(frame, frame)
