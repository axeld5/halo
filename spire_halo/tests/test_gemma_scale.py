"""Offline scale checks. Modal calls use test doubles and no model weights are loaded."""

import hashlib
import json
from argparse import Namespace
from unittest.mock import MagicMock

import pytest

from spire_halo.infra import gemma_scale as scale
from spire_halo.infra import gemma_scale_job as job


def sample_plan(version="v3"):
    cfg = scale.recipe(version, "kl", 1)
    roots = 976 if version == "v4" else 300
    train = "train_kl_distill.jsonl"
    view = {
        "train": train,
        "retained": cfg["rows"],
        "stage_bytes": 6,
        "prompt_max": 4096,
        "truncations": 0,
        "roots": roots,
        "roots_sha256": scale.digest([f"RUN_TRAIN_ASC_V1_{i:04d}" for i in range(24, 24 + roots)]),
        "files": {
            train: {"sha256": hashlib.sha256(b"row").hexdigest(), "bytes": 3, "rows": cfg["rows"]},
            scale.DEV: {"sha256": scale.DEV_HASH, "bytes": 3, "rows": 3480},
        },
    }
    return {
        "schema": 1,
        "recipe": cfg,
        "version": version,
        "shared_roots": roots,
        "union_roots": roots,
        "views": {
            arm: view
            | {
                **({"quotas_sha256": scale.CONTROL_QUOTAS} if version == "v3-control" else {}),
                **({"quotas_sha256": scale.V4_QUOTAS, "winning_rows": 41137} if version == "v4" else {}),
                "early_rows": pin["early_rows"],
                "manifest_sha256": pin["manifest"],
                "files": {train: view["files"][train] | {"sha256": pin["kl"]}, scale.DEV: view["files"][scale.DEV]},
            }
            for arm in scale.VIEWS[version]
            for pin in [scale.SCREENED[arm]]
        },
    }


def test_schedule_and_paths():
    record = sample_plan()
    a, b = record["views"]
    base = job.location(record, a)
    assert job.location(record, b) != base
    cfg = record["recipe"]
    assert (cfg["microbatches"], cfg["steps"], cfg["last_batch"], cfg["last_update"]) == (5610, 1403, 1, 5)
    assert scale.recipe("v1", "kl", 1)["steps"] == 256
    record["recipe"] = scale.recipe("v3", "kl", 2)
    assert record["recipe"]["steps"] == 2806
    assert job.location(record, a) != base
    assert job.resume_path(base, "fc-ABC:250") == base / "fc-ABC/checkpoints/checkpoint-250"
    with pytest.raises(ValueError):
        job.resume_path(base, "../escape:250")


@pytest.mark.parametrize(
    "key,value",
    [
        ("prompt_max", 4097),
        ("retained", 22436),
        ("truncations", 1),
        ("roots_sha256", "different"),
        ("train", "../wrong"),
    ],
)
def test_invalid_view(key, value):
    record = sample_plan()
    arm = next(iter(record["views"]))
    record["views"][arm][key] = value
    with pytest.raises(ValueError):
        scale.validate(record, arm)


def test_pins_and_timeout(monkeypatch):
    record = sample_plan()
    arm = next(iter(record["views"]))
    volume = MagicMock()
    monkeypatch.setattr(job, "volume", volume)
    for seconds in (299, 7201):
        with pytest.raises(ValueError, match="Timeout"):
            job.dispatch(Namespace(action="run", timeout=seconds, arm=arm), record)
    volume.read_file.assert_not_called()
    record["recipe"]["revision"] = "main"
    with pytest.raises(ValueError):
        scale.validate(record, arm)


def test_staging_integrity():
    spec = {"bytes": 3, "sha256": hashlib.sha256(b"row").hexdigest()}
    job.verify_stream([b"ro", b"w"], spec)
    for data in (b"ro", b"raw"):
        with pytest.raises(ValueError):
            job.verify_stream([data], spec)


@pytest.mark.parametrize("loss", ["kl", "ce"])
def test_command(loss):
    args = job.command(scale.recipe("v3", loss, 1), "data", "dev", "out", "checkpoint-250")
    assert "--halo" in args and "--constrain-legal-actions" in args
    for flag, value in {
        "--seed": "42",
        "--loss": loss,
        "--batch-size": "4",
        "--grad-accum": "4",
        "--max-prompt-length": "4096",
        "--lr": "0.0002",
        "--epochs": "1",
        "--resume": "checkpoint-250",
    }.items():
        assert args[args.index(flag) + 1] == value


def test_checkpoint_commit_and_resume(tmp_path, monkeypatch):
    cfg = scale.recipe("v2", "kl", 1)
    path = tmp_path / "checkpoints/checkpoint-250"
    path.mkdir(parents=True)
    identity = {"arm": "a", "commit": "sha", "plan": "digest"}
    volume = MagicMock()
    monkeypatch.setattr(job, "volume", volume)
    for name in job.CHECKPOINT_FILES:
        if name != "trainer_state.json":
            (path / name).write_bytes(b"state")
    job.persist(tmp_path, identity, cfg)
    volume.commit.assert_not_called()
    state = {"global_step": 250, "max_steps": 1403, "train_batch_size": 4, "num_train_epochs": 1, "epoch": 1000 / 5609}
    (path / "trainer_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="schedule"):
        job.persist(tmp_path, identity, cfg)
    state["epoch"] = 1000 / 5610
    (path / "trainer_state.json").write_text(json.dumps(state))
    job.persist(tmp_path, identity, cfg)
    job.persist(tmp_path, identity, cfg)
    volume.commit.assert_called_once()
    assert job.verify_resume(path, identity, cfg) == 250
    for key in identity:
        with pytest.raises(ValueError):
            job.verify_resume(path, identity | {key: "changed"}, cfg)
    (path / "optimizer.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        job.verify_resume(path, identity, cfg)
    (path / "rng_state.pth").unlink()
    with pytest.raises(FileNotFoundError):
        job.verify_resume(path, identity, cfg)


def test_volume_gate_and_small_request(monkeypatch, tmp_path):
    record = sample_plan()
    arm = next(iter(record["views"]))
    source = tmp_path / arm
    source.mkdir()
    (source / "dataset_manifest.json").write_bytes(b"manifest")
    view = record["views"][arm]
    view["manifest_sha256"] = scale.sha256_file(source / "dataset_manifest.json")
    view["files"][view["train"]]["sha256"] = hashlib.sha256(b"row").hexdigest()
    monkeypatch.setitem(scale.SCREENED[arm], "kl", view["files"][view["train"]]["sha256"])
    monkeypatch.setitem(scale.SCREENED[arm], "manifest", view["manifest_sha256"])
    monkeypatch.setattr(scale, "DEV_HASH", hashlib.sha256(b"dev").hexdigest())
    view["files"][scale.DEV]["sha256"] = scale.DEV_HASH
    for name in view["files"]:
        path = source / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"dev" if name == scale.DEV else b"row")
    volume, train = MagicMock(), MagicMock()
    monkeypatch.setattr(job, "volume", volume)
    monkeypatch.setattr(job, "train", train)
    monkeypatch.setattr(job, "app", MagicMock())
    monkeypatch.setattr(job.subprocess, "check_output", MagicMock(side_effect=[b"", "sha"]))
    volume.read_file.side_effect = lambda name: [b"dev" if name.endswith(scale.DEV) else b"row"]
    job.dispatch(Namespace(action="stage", root=tmp_path, arm=arm), record)
    assert volume.batch_upload.return_value.__enter__.return_value.put_file.call_count == 2
    train.with_options.assert_not_called()
    train.with_options.return_value.remote.return_value = {"passed": True}
    args = Namespace(action="run", arm=arm, timeout=3600, resume=None)
    job.dispatch(args, record)
    train.with_options.assert_called_once_with(timeout=3600)
    train.with_options.return_value.remote.assert_called_once_with(record, arm, "sha", 3600, None)
    volume.read_file.side_effect = lambda name: [b"bad"]
    with pytest.raises(ValueError, match="verification"):
        job.dispatch(args, record)
    train.with_options.assert_called_once()


def test_completion_requires_last_step_and_adapter(tmp_path):
    cfg = scale.recipe("v2", "kl", 1)
    view = next(iter(sample_plan()["views"].values()))
    view.update(soft=20000, fallback=2437)
    weights = "adapter/adapter_model.safetensors"
    (tmp_path / "adapter").mkdir()
    (tmp_path / weights).write_bytes(b"weights")
    final = tmp_path / "checkpoints/checkpoint-1403"
    final.mkdir(parents=True)
    (final / "trainer_state.json").write_text('{"epoch": 1}')
    for kind in ("baseline", "trained"):
        (tmp_path / f"{kind}_decisions.jsonl").write_text("{}\n" * 3480)
    summary = {
        "training": {
            "trainer": "halo.trainers.sft.DistributedSFTTrainer",
            "examples": 22437,
            "steps": 1403,
            "adapter_delta": 1,
            "halo_metrics": {"epoch": 1},
            "single_token_rows": 20000,
            "fallback_rows": 2437,
        },
        "sha256": {
            "train": view["files"][view["train"]]["sha256"],
            "validation": scale.DEV_HASH,
            "adapter": {weights: scale.sha256_file(tmp_path / weights)},
        },
        "baseline": {"decisions": 3480},
        "trained": {"decisions": 3480},
        "prompt_mode": "compact",
        "constrain_legal_actions": True,
    }
    (tmp_path / "canary_summary.json").write_text(json.dumps(summary))
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"event":"train_step","loss":0.1,"step":1403}\n')
    job.verify_result(tmp_path, cfg, view, 1402)
    with pytest.raises(ValueError, match="coverage"):
        job.verify_result(tmp_path, cfg, view, 1401)
    (tmp_path / weights).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="adapter"):
        job.verify_result(tmp_path, cfg, view, 1402)


def test_sorting_is_opt_in_and_changes_checkpoint_namespace():
    record = sample_plan()
    arm = next(iter(record["views"]))
    baseline = job.location(record, arm)
    assert "--sort-within-update" not in job.command(record["recipe"], "train", "dev", "out", None)
    record["recipe"] = scale.recipe("v3", "kl", 1, sort_within_update=True)
    assert job.location(record, arm) != baseline
    assert "--sort-within-update" in job.command(record["recipe"], "train", "dev", "out", None)


def test_reject_unscreened_sibling_and_forged_counts():
    record = sample_plan()
    natural, early = record["views"]
    view = record["views"][early]
    view["files"][view["train"]]["sha256"] = "7c6b36a11264119a48ed03d3afd9f9d02386a1f4cf92bbdb9ff1c64ba111aa62"
    with pytest.raises(ValueError, match="screened"):
        scale.validate(record, natural)
    record = sample_plan()
    record["shared_roots"] = record["union_roots"] = 1
    for v in record["views"].values():
        v["roots"] = 1
    with pytest.raises(ValueError, match="300"):
        scale.validate(record, natural)


def test_terminal_recovery_preserves_source_and_verifies_adapter(tmp_path, monkeypatch):
    cfg = scale.recipe("v3", "kl", 1)
    source = tmp_path / "fc-prior"
    final = source / "checkpoints/checkpoint-1403"
    final.mkdir(parents=True)
    identity = {"plan": "p", "arm": "a", "commit": "c"}
    (source / "attempt.json").write_text(json.dumps(identity | {"passed": False, "start_step": 1250}))
    (source / "adapter").mkdir()
    for name in job.CHECKPOINT_FILES:
        (final / name).write_bytes(b"state")
        if name.startswith("adapter"):
            (source / "adapter" / name).write_bytes(b"state")
    (final / "trainer_state.json").write_text(
        json.dumps({"global_step": 1403, "max_steps": 1403, "train_batch_size": 4, "num_train_epochs": 1, "epoch": 1})
    )
    for name in ("training_complete.json", "metrics.jsonl", "baseline_decisions.jsonl"):
        (source / name).write_text("{}")
    monkeypatch.setattr(job, "volume", MagicMock())
    job.persist(source, identity, cfg)
    assert job.verify_resume(final, identity, cfg) == 1403
    run = tmp_path / "fc-recover"
    run.mkdir()
    assert job.restore_evaluation(final, run, identity) == 1250
    assert job.verify_resume(run / "checkpoints/checkpoint-1403", identity, cfg) == 1403
    (source / "adapter/adapter_model.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Terminal adapter"):
        job.restore_evaluation(final, run, identity)
    assert (run / "adapter/adapter_model.safetensors").read_bytes() == b"state"


def test_controlled_plan_requires_identical_pinned_root_weights():
    record = sample_plan("v3-control")
    balanced, early = record["views"]
    scale.validate(record, balanced)
    record["views"][early]["quotas_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="root weights"):
        scale.validate(record, balanced)


def test_strict_v4_pair():
    record = sample_plan("v4")
    first, second = record["views"]
    for arm in (first, second):
        assert scale.validate(record, arm)["retained"] == 60000
    cfg = record["recipe"]
    assert (cfg["microbatches"], cfg["steps"], cfg["last_update"]) == (15000, 3750, 16)
    for field in ("quotas_sha256", "winning_rows", "manifest_sha256", "early_rows", "roots_sha256"):
        altered = sample_plan("v4")
        altered["views"][second][field] = None
        with pytest.raises(ValueError):
            scale.validate(altered, first)


@pytest.mark.parametrize("version, batches, tail", [("v3-control", 2805, 5), ("v4", 7500, 8)])
def test_microbatch_plan_isolation(version, batches, tail):
    record = sample_plan(version)
    arm = next(iter(record["views"]))
    default = job.location(record, arm)
    steps = record["recipe"]["steps"]
    cfg = scale.recipe(version, "kl", 1, microbatch=8)
    record["recipe"] = cfg
    assert job.location(record, arm) != default
    assert (cfg["batch_size"], cfg["grad_accum"], cfg["steps"]) == (8, 2, steps)
    assert (cfg["microbatches"], cfg["last_batch"]) == (batches, tail)
    args = job.command(cfg, "data", "dev", "out", None)
    assert args[args.index("--batch-size") + 1] == "8"
    assert args[args.index("--grad-accum") + 1] == "2"
    cfg["grad_accum"] = 4
    with pytest.raises(ValueError):
        scale.validate(record, arm)
    with pytest.raises(ValueError):
        scale.recipe(version, "kl", 1, microbatch=16)


def test_recovery_pair_checks_both_arms():
    record = sample_plan()
    cfg = record["recipe"] = scale.recipe("recovery", "kl", 1)
    record.update(version="recovery", shared_roots=25, union_roots=25)
    views = {}
    for name, v in zip(scale.VIEWS["recovery"], record["views"].values(), strict=True):
        v.update(
            roots=25,
            roots_sha256=scale.digest([f"RUN_TRAIN_ASC_V1_{i:04d}" for i in range(24, 49)]),
            manifest_sha256=scale.RECOVERY[name]["manifest"],
            retained=4096,
        )
        v["files"][v["train"]].update(rows=4096, sha256=scale.RECOVERY[name]["kl"])
        views[name] = v
    record["views"] = views
    assert cfg["steps"] == 256
    assert scale.validate(record, "student_mix")["roots"] == 25
    views["teacher"]["manifest_sha256"] = views["student_mix"]["manifest_sha256"]
    with pytest.raises(ValueError):
        scale.validate(record, "student_mix")


def test_checkpoint_poll_tolerates_partial_json_only_while_training(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "checkpoint-250"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text('{"global_step":')
    job.persist(tmp_path, {}, {}, training=True)
    assert not (checkpoint / "scale.json").exists()
    with pytest.raises(json.JSONDecodeError):
        job.persist(tmp_path, {}, {})
