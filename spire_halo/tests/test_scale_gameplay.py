"""Offline checks for gameplay using private scale results."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from spire_halo.infra import gemma_scale_job
from spire_halo.infra.gemma_scale import DEV_HASH, digest, recipe
from spire_halo.infra.long_plan import _CANONICAL, PINS
from spire_halo.infra.scale_gameplay import adapter_run, base_vs_natural, base_vs_scaled, scale_configs, verified_pair
from spire_halo.tests.test_gemma_scale import sample_plan


@pytest.fixture(params=["v3", "v3-control"])
def pair(request):
    record = sample_plan(request.param)
    calls = ["fc-Natural", "fc-Enriched"]
    return record, calls, export_files(record, calls)


def export_files(record, calls):
    files = {}
    cfg = record["recipe"]
    for (arm, view), call in zip(record["views"].items(), calls, strict=True):
        base = f"scale/{record['version']}/{digest(record)}/{arm}/{call}"
        files[base + "/attempt.json"] = {
            "passed": True,
            "arm": arm,
            "run": "/runs/" + base,
            "plan": digest(record),
            "commit": "a" * 40,
        }
        files[base + "/canary_summary.json"] = {
            "training": {
                "trainer": "halo.trainers.sft.DistributedSFTTrainer",
                "config": {
                    "model_name_or_path": record["recipe"]["model"],
                    "loss_type": "kl",
                    "learning_rate": 0.0002,
                    "seed": 42,
                    "batch_size": cfg["batch_size"],
                    "grad_accum": cfg["grad_accum"],
                    "sort_within_update": cfg.get("sort_within_update", False),
                    "epochs": 1,
                    "max_prompt_length": 4096,
                    "lora_r": 16,
                    "lora_alpha": 32,
                    "action_loss_weight": 1,
                },
                "examples": cfg["rows"],
                "sort_within_update": cfg.get("sort_within_update", False),
                "steps": record["recipe"]["steps"],
                "halo_metrics": {"epoch": 1},
            },
            "prompt_mode": "compact",
            "constrain_legal_actions": True,
            "trained": {"decisions": 3480},
            "sha256": {
                "train": view["files"][view["train"]]["sha256"],
                "validation": DEV_HASH,
                "adapter": {
                    "adapter/adapter_config.json": "a" * 64,
                    "adapter/adapter_model.safetensors": digest(call),
                },
            },
        }
    return files


def test_training_pair(pair):
    record, calls, files = pair
    arms = verified_pair(record, calls, files.__getitem__)
    assert list(arms) == list(record["views"])
    for arm, call in zip(arms, calls, strict=True):
        cfg, expected = arms[arm]
        assert cfg["adapter"].endswith(f"/{arm}/{call}/adapter")
        assert expected["adapter/adapter_model.safetensors"] == digest(call)


@pytest.mark.parametrize("key,value", [("passed", False), ("arm", "other"), ("commit", "b" * 40), ("plan", "c" * 64)])
def test_reject_mismatched_training(pair, key, value):
    record, calls, files = pair
    next(iter(files.values()))[key] = value
    with pytest.raises(ValueError):
        verified_pair(record, calls, files.__getitem__)


def test_reject_missing_adapter(pair):
    record, calls, files = pair
    list(files.values())[1]["sha256"]["adapter"].clear()
    with pytest.raises(ValueError, match="adapter"):
        verified_pair(record, calls, files.__getitem__)


@pytest.mark.parametrize(
    "bad", ["../other", "scale/v3/sha/arm/fc-A", "scale/v3/" + 64 * "a" + "/matched_natural_22437/../../secret"]
)
def test_unsupported_run_path(bad):
    with pytest.raises(ValueError, match="invalid scale run"):
        adapter_run(bad)


@pytest.mark.parametrize(
    "key, value",
    [("loss_type", "ce"), ("batch_size", 8), ("learning_rate", 0.0001), ("seed", 0), ("sort_within_update", True)],
)
def test_reject_actual_recipe_drift(pair, key, value):
    record, calls, files = pair
    list(files.values())[1]["training"]["config"][key] = value
    with pytest.raises(ValueError, match="scale plan"):
        verified_pair(record, calls, files.__getitem__)


def test_natural_system_check_is_separate(pair):
    record, calls, files = pair
    if record["version"] != "v3":
        with pytest.raises(ValueError, match="natural v3"):
            base_vs_natural(record, calls[0], files.__getitem__)
        return
    policies = base_vs_natural(record, calls[0], files.__getitem__)
    assert list(policies) == ["base", "matched_natural_22437"]
    base, hashes = policies["base"]
    assert base["adapter"] is None and not hashes and "scale_run" not in base
    with pytest.raises(KeyError):
        base_vs_natural(record, calls[1], files.__getitem__)


@pytest.mark.parametrize("version", ["nested_180000", "nested_595579"])
def test_nested_single_call_dispatch_and_provenance(version, monkeypatch, tmp_path):
    record = sample_plan("v4")
    cfg = recipe(version, "kl", 1, sort_within_update=True, microbatch=8)
    view = next(iter(record["views"].values()))
    view.pop("manifest_sha256")
    view["files"][view["train"]]["rows"] = view["retained"] = cfg["rows"]
    view["files"]["targets.bin"] = {"sha256": digest("tokens"), "bytes": 1, "rows": cfg["rows"]}
    view["stage_bytes"] += 1
    pin = hashlib.sha256(json.dumps(view, indent=2).encode()).hexdigest()
    monkeypatch.setitem(PINS, version, pin)
    monkeypatch.setitem(_CANONICAL, version, hashlib.sha256(json.dumps(view, sort_keys=True).encode()).hexdigest())
    view["manifest_sha256"] = pin
    record.update(version=version, recipe=cfg, views={version: view})
    call = "fc-Nested"
    files = export_files(record, [call])
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(record, sort_keys=True))
    volume = Mock()
    volume.read_file.side_effect = lambda name: [json.dumps(files[name]).encode()]
    monkeypatch.setattr(gemma_scale_job, "volume", volume)
    policies = scale_configs(path, None, natural_call=call)
    assert list(policies) == ["base", version]
    base, base_hashes = policies["base"]
    assert not base_hashes and base["adapter"] is None and "scale_run" not in base
    policy, hashes = policies[version]
    assert policy["adapter"] == f"/runs/scale/{version}/{digest(record)}/{version}/{call}/adapter"
    assert policy["view"] == version and policy["plan"] == digest(record)
    assert hashes["adapter/adapter_model.safetensors"] == digest(call)
    assert volume.read_file.call_count == 2
    with pytest.raises(ValueError, match="two different"):
        verified_pair(record, [call, "fc-Other"], files.__getitem__)
    with pytest.raises(ValueError, match="natural v3"):
        base_vs_natural(record, call, files.__getitem__)
    with pytest.raises(ValueError, match="single-arm"):
        base_vs_scaled(sample_plan(), call, files.__getitem__)
    with pytest.raises(ValueError, match="invalid scale run"):
        adapter_run(f"scale/{version}/{digest(record)}/matched_early_60000/{call}")
    summary = list(files.values())[1]
    summary["training"]["examples"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        base_vs_scaled(record, call, files.__getitem__)
    view["files"]["targets.bin"]["sha256"] = digest("other")
    with pytest.raises(ValueError, match="Unregistered"):
        base_vs_scaled(record, call, files.__getitem__)
