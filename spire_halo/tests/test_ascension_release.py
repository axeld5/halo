"""Check the frozen Ascension recipe and the two evaluation modes without loading a model."""

import hashlib
import json
from pathlib import Path

import pytest

from competition.ascension import rewards, run


def test_release_commands(tmp_path, monkeypatch):
    checks = {}
    for key in run.RECIPE["sha256"]:
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(key.encode())
        checks[key] = hashlib.sha256(key.encode()).hexdigest()
    monkeypatch.setitem(run.RECIPE, "sha256", checks)
    base = run.command("base", tmp_path, tmp_path, 7)
    adapter = run.command("adapter", tmp_path, tmp_path, 7)
    assert adapter == [*base, "--adapter", str(tmp_path / "adapter")]
    assert base[base.index("--batch-size") + 1] == "1"
    assert base[base.index("--seed") + 1] == "7"
    train = run.command("train", tmp_path, tmp_path, 42)
    assert "--halo" in train and "--sort-within-update" in train
    assert train[train.index("--loss") + 1] == "kl"
    assert train[train.index("--train-data") + 1] == str(tmp_path / "dataset/train_kl_distill.jsonl")
    (tmp_path / "adapter/adapter_model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="Digest mismatch"):
        run.command("adapter", tmp_path, tmp_path, 7)
    (tmp_path / "dataset/eval_decisions.jsonl").write_bytes(b"other")
    with pytest.raises(ValueError, match="Digest mismatch"):
        run.command("base", tmp_path, tmp_path, 7)


def test_scale_recipe(tmp_path, monkeypatch):
    checks = {}
    for key in run.SCALE["sha256"]:
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(key.encode())
        checks[key] = hashlib.sha256(key.encode()).hexdigest()
    monkeypatch.setitem(run.SCALE, "sha256", checks)
    train = run.command("train", tmp_path, tmp_path, 42, scale=True)
    assert "--resume" not in train
    assert train[train.index("--packed-plan") + 1].endswith("scale_plan.json")
    assert train[train.index("--batch-size") + 1] == "8"
    assert train[train.index("--grad-accum") + 1] == "2"
    adapter = run.command("adapter", tmp_path, tmp_path, 42, scale=True)
    assert adapter[adapter.index("--batch-size") + 1] == "16"
    (tmp_path / "dataset/targets.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Digest mismatch"):
        run.command("train", tmp_path, tmp_path, 42, scale=True)


def test_reward_replay():
    record = json.loads(Path(rewards.__file__).with_name("potion_rewards.json").read_text())
    arms = rewards.replay(record)
    assert sum(a != b for a, b in zip(arms["whitecircle"], arms["conserve"], strict=True)) == 1
    record["groups"][-1]["flags"][0].pop()
    with pytest.raises(ValueError, match="two boolean"):
        rewards.replay(record)


def test_scale_scoring_needs_no_training_data(tmp_path, monkeypatch):
    checks = dict(run.SCALE["sha256"])
    for key in ("dataset/eval_decisions.jsonl", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(key.encode())
        checks[key] = hashlib.sha256(key.encode()).hexdigest()
    monkeypatch.setitem(run.SCALE, "sha256", checks)
    base = run.command("base", tmp_path, tmp_path, 42, scale=True)
    adapter = run.command("adapter", tmp_path, tmp_path, 42, scale=True)
    assert adapter == [*base, "--adapter", str(tmp_path / "adapter")]
    (tmp_path / "dataset/eval_decisions.jsonl").write_bytes(b"edited")
    with pytest.raises(ValueError, match="Digest mismatch"):
        run.command("base", tmp_path, tmp_path, 42, scale=True)
