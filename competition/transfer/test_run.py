"""CPU checks for the matched release. No network or original model weights."""

import hashlib
import json
from pathlib import Path

import pytest

from competition.transfer import run


@pytest.mark.parametrize("sharded", [False, True])
def test_download_requires_immutable_revisions_and_checks_local_files(monkeypatch, tmp_path, sharded):
    hub = pytest.importorskip("huggingface_hub")
    calls = []

    def data(name):
        if name == "adapter_config.json":
            model = run.RELEASE["model"]
            return json.dumps({"base_model_name_or_path": model["repo_id"], "revision": model["revision"]}).encode()
        return name.encode()

    def download(repo_id, name, *, repo_type, revision, token, local_dir):
        assert token is False and revision == "a" * 40
        assert repo_type == ("dataset" if local_dir.name == "dataset" else "model")
        assert repo_id == run.RELEASE[local_dir.name]["repo_id"]
        calls.append(name)
        local_dir.mkdir(exist_ok=True)
        (local_dir / name).write_bytes(data(name))
        return str(local_dir / name)

    def snapshot(repo_id, *, revision, token, allow_patterns, ignore_patterns):
        assert token is False and revision == run.RELEASE["model"]["revision"]
        assert repo_id == run.RELEASE["model"]["repo_id"]
        assert "model*.safetensors" in allow_patterns
        assert "original/*" in ignore_patterns and "*/**" in ignore_patterns
        return str(tmp_path)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    for group in ("adapter", "dataset"):
        source = run.RELEASE[group]
        monkeypatch.setitem(source, "revision", "a" * 40)
        monkeypatch.setitem(source, "sha256", {k: hashlib.sha256(data(k)).hexdigest() for k in source["sha256"]})
    monkeypatch.setitem(run.RELEASE["adapter"], "revision", "main")
    with pytest.raises(ValueError, match="immutable"):
        run.fetch_inputs(tmp_path, training=False)
    assert not calls
    shard = "model-00001-of-00001.safetensors" if sharded else "model.safetensors"
    (tmp_path / "original").mkdir()
    (tmp_path / "original" / shard).write_bytes(b"nested")
    if sharded:
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"layer": shard}}))
    with pytest.raises(ValueError, match="Incomplete"):
        run.fetch_inputs(tmp_path, training=True)
    assert set(calls) == {"train.jsonl", "dev.jsonl"}
    monkeypatch.setitem(run.RELEASE["adapter"], "revision", "a" * 40)
    (tmp_path / shard).write_bytes(b"fixture")
    assert run.fetch_inputs(tmp_path, training=False) == tmp_path
    monkeypatch.setitem(run.RELEASE["model"], "revision", "0" * 40)
    with pytest.raises(ValueError, match="pinned base"):
        run.verify_files("adapter", tmp_path / "adapter")
    (tmp_path / "adapter/adapter_model.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Digest mismatch"):
        run.verify_files("adapter", tmp_path / "adapter")


def test_pinned_local_base_keeps_portable_adapter_active(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from spire_halo.evaluation import offline_eval  # noqa: PLC0415
    from spire_halo.policies import hf_chat  # noqa: PLC0415

    def tiny():
        return torch.nn.Sequential(torch.nn.Linear(4, 4))

    model = peft.get_peft_model(tiny(), peft.LoraConfig(r=2, target_modules=["0"]))
    model.peft_config["default"].base_model_name_or_path = run.RELEASE["model"]["repo_id"]
    model.save_pretrained(tmp_path / "adapter")

    def load(path, **kwargs):
        assert path == str(tmp_path)
        return object(), tiny()

    def evaluate(policy, rows, *, batch_size, decisions_out):
        assert batch_size == 1
        assert policy.backend.model_name_or_path == run.RELEASE["model"]["repo_id"]
        return isinstance(policy.backend._model, peft.PeftModel)

    monkeypatch.setattr(hf_chat, "load_hf_chat_model", load)
    monkeypatch.setattr(offline_eval, "evaluate_offline_decisions", evaluate)
    assert run.score(tmp_path, [], tmp_path, "base") is False
    assert run.score(tmp_path, [], tmp_path, "adapter") is True


def test_recipe_keeps_halo_kl_and_singleton_evaluation():
    output = Path("example")
    cmd = run.training_command(Path("snapshot"), output)
    assert "--halo" in cmd and "--constrain-legal-actions" in cmd
    assert cmd[cmd.index("--loss") + 1] == "kl"
    assert cmd[cmd.index("--eval-batch-size") + 1] == "1"
    assert cmd[cmd.index("--lora-targets") + 1] == "q_proj,k_proj,v_proj,o_proj"
    assert cmd[cmd.index("--torch-dtype") + 1] == "bfloat16"
    assert cmd[cmd.index("--train-data") + 1] == str(output / "dataset/train.jsonl")
