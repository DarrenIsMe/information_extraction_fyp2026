"""Shared, dependency-free controls for the public Transformers loaders."""

from __future__ import annotations

import argparse


def validate_revision(value: str) -> str:
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError("model_revision must be a non-empty string without whitespace")
    return value


def add_model_loading_args(parser: argparse.ArgumentParser, *, revision: bool = True) -> None:
    # A shortened option such as --trust must never count as consent.
    parser.allow_abbrev = False
    parser.add_argument(
        "--trust_remote_code", "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow repository-supplied Python code to run. Only enable after review.",
    )
    if revision:
        parser.add_argument(
            "--model_revision", "--model-revision",
            type=validate_revision,
            help="Hub revision for the base model and its tokenizer. Prefer a reviewed commit SHA.",
        )


def pretrained_options(
    trust_remote_code: bool = False, model_revision: str | None = None
) -> dict[str, bool | str]:
    """Reject truthy strings and leave the library's revision default intact if unset."""
    if not isinstance(trust_remote_code, bool):
        raise TypeError("trust_remote_code must be a boolean")
    options: dict[str, bool | str] = {"trust_remote_code": trust_remote_code}
    if model_revision is not None:
        options["revision"] = validate_revision(model_revision)
    return options
