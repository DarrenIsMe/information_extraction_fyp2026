"""The vote compares normalised values but must preserve the winning raw value."""

import pandas as pd
import pytest

from examples import demo
from final_framework.combine_predictions import combine, indexed
from scripts import analyze_llama_qwen_mistral_majority_vote as voting
from src.evaluate import EVAL_FIELDS


@pytest.mark.parametrize(("candidates", "source", "winner"), [
    (("Late Frost", "LATE FROST", "late-frost"), "all_three", "Late Frost"),
    ((" oats ", "Oats", "rice"), "llama_qwen", " oats "),
    (("A & B", "C", "a and b"), "llama_mistral", "A & B"),
    (("honey", "Blue-pear", "blue pear"), "qwen_mistral", "Blue-pear"),
    (("Plum", "leaf", "root"), "llama_fallback", "Plum"),
    (("fig", "N/A", None), "qwen_mistral", "N/A"),
    ((None, "missing", "tea"), "llama_qwen", None),
    (("0", "", "zero"), "llama_fallback", "0"),
])
def test_agreements_and_fallback(candidates, source, winner):
    result = voting.choose_majority_value(*candidates)
    assert result["selected_source"] == source
    assert result["selected_value"] == winner


def test_vote_uses_document_keys_not_row_order():
    first = pd.DataFrame([dict.fromkeys(EVAL_FIELDS, name) for name in ("red", "blue")], index=["a", "b"])
    second = first.iloc[::-1].copy()
    third = first.copy()
    first.loc["b", "product"] = "orange"
    result = combine(first, second, third).set_index("docid")
    assert result.loc["b", "product"] == "blue"
    assert result.loc["a", "product"] == "red"
    with pytest.raises(ValueError, match="different document sets"):
        combine(first, second, third.iloc[:1])


@pytest.mark.parametrize("ids", [["same", "same"], [""], []])
def test_prediction_csv_rejects_unusable_document_keys(tmp_path, ids):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"docid": ids, **dict.fromkeys(EVAL_FIELDS, "test")}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique, populated"):
        indexed(path)


def test_prediction_csv_requires_all_seven_fields(tmp_path):
    path = tmp_path / "partial.csv"
    path.write_text("docid,product\nsynthetic,tea\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing fields"):
        indexed(path)


def test_demo_delegates_every_choice_and_recomputes_scores(monkeypatch):
    calls = []

    def changed_vote(*candidates):
        calls.append(candidates)
        return {"selected_value": "invented override"}

    monkeypatch.setattr(voting, "choose_majority_value", changed_vote)
    result = demo.demonstrate()
    assert calls == [demo.CANDIDATES[field] for field in EVAL_FIELDS]
    assert set(result["prediction"].values()) == {"invented override"}
    assert result["scores"]["average_exact_f1"] == 0
