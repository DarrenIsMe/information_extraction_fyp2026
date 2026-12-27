"""Hash-pinned entry point for all four FORCE cleaning-ablation predictions."""

from __future__ import annotations

import hashlib
import json
import runpy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PINS = {
    PROJECT_ROOT / "scripts/predict_lora_sft.py": "1bbabfd13ff3ae566e5fbc4ea5a272f76efe1a131ca62342a03a3fbdcbb6f5af",
    PROJECT_ROOT / "src/evaluate.py": "8d031a1c7350042eb12e81844f0472d7d3807df06aaa4d022e12d5a9bb9c0a23",
    PROJECT_ROOT / "src/data_loader.py": "add70b6e93e083924a99df34604c73b8dfee680b2592ea0aa0e83538d7b72ffa",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify() -> list[dict[str, str]]:
    verified = []
    for path, expected in PINS.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                "Pinned prediction dependency changed. Refusing to run the ablation: "
                f"{path} sha256={actual}, expected={expected}"
            )
        verified.append({"implementation": str(path), "sha256": actual})
    return verified


if __name__ == "__main__":
    pins = verify()
    if "--verify-only" in sys.argv:
        print(json.dumps(pins, indent=2))
    else:
        runpy.run_path(str(PROJECT_ROOT / "scripts/predict_lora_sft.py"), run_name="__main__")
