"""
Merge a trained LoRA adapter into its base model for easier inference.

This is optional and should be run only after training has finished.

Example:
    python scripts/merge_lora_adapter.py ^
        --base_model meta-llama/Llama-3.1-8B-Instruct ^
        --adapter_dir outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter ^
        --output_dir outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/merged_model
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into a base causal LM.")
    parser.add_argument("--base_model", required=True, help="Base Hugging Face model name or local path.")
    parser.add_argument("--adapter_dir", required=True, help="Path to the trained LoRA adapter.")
    parser.add_argument("--output_dir", required=True, help="Where to save the merged model.")
    parser.add_argument("--torch_dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--device_map", default="auto")
    add_model_loading_args(parser)
    return parser.parse_args()


def resolve_dtype(torch_dtype: str, torch):
    if torch_dtype == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if torch_dtype == "float16":
        return torch.float16
    if torch_dtype == "bfloat16":
        return torch.bfloat16
    if torch_dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch_dtype: {torch_dtype}")


def main() -> None:
    args = parse_args()
    adapter_dir = Path(args.adapter_dir)
    output_dir = Path(args.output_dir)

    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install dependencies with: pip install -U transformers peft accelerate") from exc

    dtype = resolve_dtype(args.torch_dtype, torch)
    # The tokenizer is saved with the local adapter and has no Hub revision.
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, **pretrained_options(args.trust_remote_code))
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map=args.device_map,
        **pretrained_options(args.trust_remote_code, args.model_revision),
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model = model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved merged model to: {output_dir}")


if __name__ == "__main__":
    main()
