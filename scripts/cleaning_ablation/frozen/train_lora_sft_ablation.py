"""Hash-pinned entry point for both FORCE cleaning-ablation training jobs."""

from __future__ import annotations

import hashlib
import json
import runpy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
IMPLEMENTATION = PROJECT_ROOT / "scripts/train_lora_sft.py"
EXPECTED_SHA256 = "4d5a2e77f2de13ea8195db2b2b0656062e9399e147d8514561321432086a6371"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify() -> dict[str, str]:
    actual = sha256(IMPLEMENTATION)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            "Pinned training implementation changed. Refusing to run the ablation: "
            f"{IMPLEMENTATION} sha256={actual}, expected={EXPECTED_SHA256}"
        )
    return {"implementation": str(IMPLEMENTATION), "sha256": actual}


if __name__ == "__main__":
    pins = verify()
    if "--verify-only" in sys.argv:
        print(json.dumps(pins, indent=2))
    else:
        runpy.run_path(str(IMPLEMENTATION), run_name="__main__")
