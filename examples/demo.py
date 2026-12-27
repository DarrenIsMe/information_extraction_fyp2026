"""Walk through the historical vote on fictional model outputs, entirely offline."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import analyze_llama_qwen_mistral_majority_vote as voting
from scripts.evaluate_csv import score
from src.evaluate import EVAL_FIELDS


ARTICLE = (
    "Cloudmere East traced 8 cases of violet fever to honey rolls from "
    "Kiteglass & Co. Tests identified the fictional agent violet spore."
)
GOLD = {
    "food_safety_event": "Foodborne Disease Outbreak",
    "organization": "Kiteglass & Co.",
    "product": "honey rolls",
    "cause": "violet spore",
    "disease": "violet fever",
    "number_of_people_affected": "8",
    "location": "Cloudmere East",
}

# Each tuple contains the synthetic Llama, Qwen and Mistral candidates, in order.
CANDIDATES = {
    "food_safety_event": ("Foodborne Disease Outbreak", "Foodborne Disease Outbreak", "Foodborne Disease Outbreak"),
    "organization": ("Kiteglass & Co.", "Kiteglass and Co", "Kiteglass"),
    "product": ("rolls", "Honey Rolls", "honey-rolls"),
    "cause": ("violet spore", "", "N/A"),
    "disease": ("violet fever", "fever", "Violet Fever"),
    "number_of_people_affected": ("8", "8", "8"),
    "location": ("Cloudmere", "Cloudmere East", "East"),
}


def demonstrate():
    decisions = {
        field: voting.choose_majority_value(*CANDIDATES[field])
        for field in EVAL_FIELDS
    }
    prediction = {field: choice["selected_value"] for field, choice in decisions.items()}
    evaluation = score(
        pd.DataFrame([{"docid": "fiction", **prediction}]),
        pd.DataFrame([{"docid": "fiction", **GOLD}]),
    )
    return {
        "mode": "Synthetic article and candidates. No model inference.",
        "article": ARTICLE,
        "candidate_order": ["Llama", "Qwen", "Mistral"],
        "candidates": CANDIDATES,
        "decisions": decisions,
        "prediction": prediction,
        "gold": GOLD,
        "scores": {k: v for k, v in evaluation.items() if k != "per_field"},
    }


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(demonstrate(), indent=2))
