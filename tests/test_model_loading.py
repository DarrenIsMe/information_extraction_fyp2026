"""Check the public loading boundary without a model, a network or GPU packages."""

import ast
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from scripts import merge_lora_adapter as merge
from scripts import predict_hf_prompt as prompt
from scripts import predict_lora_sft as predict
from scripts import train_lora_sft as train
from scripts.model_loading import pretrained_options

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def loaders(monkeypatch):
    tokenizer = Mock()
    model = Mock()
    adapter = Mock()
    torch = SimpleNamespace(float16=object(), cuda=SimpleNamespace(is_available=lambda: False))
    transformers = SimpleNamespace(AutoTokenizer=tokenizer, AutoModelForCausalLM=model)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=adapter))
    monkeypatch.setitem(sys.modules, "torch", torch)
    return tokenizer, model, adapter, torch


@pytest.mark.parametrize("flag", ["false", "true", 1, 0, None])
def test_only_booleans_control_trust(flag):
    with pytest.raises(TypeError, match="boolean"):
        pretrained_options(flag)


@pytest.mark.parametrize("value", ["", "  ", "bad ref", 1, False])
def test_invalid_revision_is_rejected(value):
    with pytest.raises(ValueError, match="model_revision"):
        train.TrainConfig(model_revision=value)


@pytest.mark.parametrize("module", [train, predict, prompt])
def test_trust_requires_full_cli_option(monkeypatch, module):
    monkeypatch.setattr(sys, "argv", ["command"])
    assert module.parse_args().trust_remote_code is False
    monkeypatch.setattr(sys, "argv", ["command", "--trust_remote_code"])
    assert module.parse_args().trust_remote_code is True
    monkeypatch.setattr(sys, "argv", ["command", "--no-trust-remote-code"])
    assert module.parse_args().trust_remote_code is False
    monkeypatch.setattr(sys, "argv", ["command", "--trust"])
    with pytest.raises(SystemExit):
        module.parse_args()


@pytest.mark.parametrize("key,value", [
    ("trust_remote_code", True), ("trust_remote_code", "false"), ("trust-remote-code", 1)
])
def test_yaml_cannot_authorise_python_execution(tmp_path, key, value):
    config = tmp_path / "test.yaml"
    config.write_text(yaml.safe_dump({key: value}), encoding="utf-8")
    with pytest.raises(ValueError, match="CLI-only"):
        train.load_yaml_config(config)


def test_no_launcher_or_config_opts_in():
    for file in (ROOT / "configs").rglob("*.yaml"):
        config = yaml.safe_load(file.read_text(encoding="utf-8"))
        assert not {"trust_remote_code", "trust-remote-code"}.intersection(config), file
    for file in (ROOT / "scripts").rglob("*.sh"):
        text = file.read_text(encoding="utf-8")
        assert "--trust_remote_code" not in text and "--trust-remote-code" not in text, file
        assert "trust_remote_code=True" not in text and "adapter_path, True)" not in text, file


def test_active_python_loaders_do_not_hardcode_trust():
    for file in (ROOT / "scripts").rglob("*.py"):
        if file.parent == ROOT / "scripts/cleaning_ablation/pinned":
            continue  # Preserved historical sources, outside the active loading policy.
        for call in ast.walk(ast.parse(file.read_bytes())):
            if not isinstance(call, ast.Call):
                continue
            for kw in call.keywords:
                if kw.arg == "trust_remote_code" and isinstance(kw.value, ast.Constant):
                    assert kw.value.value is False, (file, call.lineno)
            if getattr(call.func, "id", None) in {"load_tokenizer", "load_model"}:
                assert not any(isinstance(arg, ast.Constant) and arg.value is True for arg in call.args), file


def check_hub_calls(loaders, trust, revision):
    for loader in loaders[:2]:
        loader.from_pretrained.assert_called_once()
        call = loader.from_pretrained.call_args
        assert call.args == ("example/model",)
        assert call.kwargs["trust_remote_code"] is trust
        assert call.kwargs.get("revision") == revision


@pytest.mark.parametrize("extra,trust,revision", [
    ([], False, "config-ref"),
    (["--model_revision", "cli-ref"], False, "cli-ref"),
    (["--trust-remote-code", "--model-revision", "cli-ref"], True, "cli-ref"),
])
def test_training_forwards_same_options(monkeypatch, tmp_path, loaders, extra, trust, revision):
    """Stop at the mocked base loader, before any training can begin."""
    tokenizer, model, _, torch = loaders
    data = tmp_path / "empty.jsonl"
    data.touch()
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model_name": "example/model", "model_revision": "config-ref",
        "train_file": str(data), "dev_file": str(data), "output_dir": str(tmp_path / "out"),
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), *extra])
    deps = {
        "AutoTokenizer": tokenizer, "AutoModelForCausalLM": model, "torch": torch,
        "set_seed": Mock(), "BitsAndBytesConfig": Mock(),
        "load_dataset": Mock(return_value={"train": SimpleNamespace(column_names=["messages"])}),
    }
    monkeypatch.setattr(train, "import_training_dependencies", lambda: deps)
    for name in ("validate_dataset_rows", "print_gpu_diagnostics", "preview_and_length_stats",
                 "choose_compute_dtype", "apply_training_chat_template"):
        monkeypatch.setattr(train, name, Mock())
    monkeypatch.setattr(train, "resolve_response_loss_settings", Mock(return_value={
        "use_raw_chat_dataset": True, "use_completion_collator": False,
    }))
    model.from_pretrained.side_effect = RuntimeError("mock base loader reached")
    with pytest.raises(RuntimeError, match="mock base loader reached"):
        train.main()
    check_hub_calls(loaders, trust, revision)


@pytest.mark.parametrize("extra,trust,revision", [
    ([], False, None),
    (["--model-revision", "example-ref"], False, "example-ref"),
    (["--trust_remote_code", "--model-revision", "example-ref"], True, "example-ref"),
])
def test_prediction_forwards_same_options(monkeypatch, tmp_path, loaders, extra, trust, revision):
    monkeypatch.setattr(sys, "argv", ["predict", "--base_model", "example/model", *extra])
    args = predict.parse_args()
    predict.load_tokenizer(args.base_model, tmp_path, args.trust_remote_code, args.model_revision)
    predict.load_model(args.base_model, tmp_path, args.trust_remote_code, args.model_revision)
    check_hub_calls(loaders, trust, revision)
    loaders[2].from_pretrained.assert_called_once_with(loaders[1].from_pretrained.return_value, tmp_path)


@pytest.mark.parametrize("trust", [False, True])
def test_adapter_tokenizer_stays_local(tmp_path, loaders, trust):
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    predict.load_tokenizer("example/model", tmp_path, trust, "base-ref")
    loaders[0].from_pretrained.assert_called_once_with(tmp_path, trust_remote_code=trust)


@pytest.mark.parametrize("trust", [False, True])
def test_merge_hub_revision_does_not_apply_to_local_adapter(monkeypatch, tmp_path, loaders, trust):
    extra = ["--trust-remote-code"] if trust else []
    monkeypatch.setattr(sys, "argv", [
        "merge", "--base_model", "example/model", "--adapter_dir", str(tmp_path),
        "--output_dir", str(tmp_path / "merged"), "--model_revision", "base-ref", *extra,
    ])
    merge.main()
    tokenizer, model, adapter, _ = loaders
    tokenizer.from_pretrained.assert_called_once_with(tmp_path, trust_remote_code=trust)
    assert model.from_pretrained.call_args.kwargs["revision"] == "base-ref"
    assert model.from_pretrained.call_args.kwargs["trust_remote_code"] is trust
    adapter.from_pretrained.assert_called_once_with(model.from_pretrained.return_value, tmp_path)


@pytest.mark.parametrize("trust", [False, True])
def test_hf_prompt_loader_consistency(loaders, trust):
    prompt.load_tokenizer("example/model", trust, "example-ref")
    prompt.load_model("example/model", "auto", trust, "example-ref")
    check_hub_calls(loaders, trust, "example-ref")
