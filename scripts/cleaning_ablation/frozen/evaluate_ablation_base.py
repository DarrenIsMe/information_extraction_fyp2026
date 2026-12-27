"""Hash-pinned import surface for the unchanged FORCE evaluation implementation."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
IMPLEMENTATION = PROJECT_ROOT / "src/evaluate.py"
EXPECTED_SHA256 = "8d031a1c7350042eb12e81844f0472d7d3807df06aaa4d022e12d5a9bb9c0a23"

actual_sha256 = hashlib.sha256(IMPLEMENTATION.read_bytes()).hexdigest()
if actual_sha256 != EXPECTED_SHA256:
    raise RuntimeError(
        "Pinned evaluation implementation changed. Refusing to run the ablation: "
        f"{IMPLEMENTATION} sha256={actual_sha256}, expected={EXPECTED_SHA256}"
    )

spec = importlib.util.spec_from_file_location("_cleaning_ablation_evaluate_impl", IMPLEMENTATION)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load pinned evaluation implementation: {IMPLEMENTATION}")
implementation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(implementation)

EVAL_FIELDS = implementation.EVAL_FIELDS
evaluate_predictions = implementation.evaluate_predictions
exact_match = implementation.exact_match
jaccard_similarity = implementation.jaccard_similarity
token_f1 = implementation.token_f1
