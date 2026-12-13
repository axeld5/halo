"""Bind a frozen scale plan to verified terminal Halo adapters for paired private gameplay."""

import json
import re
from pathlib import Path

from spire_halo.infra.gemma_scale import DEV_HASH, VIEWS, digest, validate
from spire_halo.infra.long_plan import PINS

PAIRED_VERSIONS = ("v2", "v3", "v3-control", "v4", "recovery")


def adapter_run(name):
    """Allow only volume-relative locations produced by the scale job."""
    parts = name.split("/")
    if len(parts) != 5:
        raise ValueError("invalid scale run")
    base, version, plan, arm, call = parts
    if (
        base != "scale"
        or version not in (*PAIRED_VERSIONS, *PINS)
        or arm not in VIEWS[version]
        or not re.fullmatch("[a-f0-9]{64}", plan)
        or not re.fullmatch(r"fc-[a-zA-Z0-9]+", call)
    ):
        raise ValueError("invalid scale run")
    return name


def check_training_config(training, cfg):
    """Check the trainer's recorded settings against the plan, including changes introduced on resume."""
    actual = training.get("config", {})
    keys = (
        "seed",
        "batch_size",
        "grad_accum",
        "epochs",
        "max_prompt_length",
        "lora_r",
        "lora_alpha",
        "action_loss_weight",
    )
    expected = {key: cfg[key] for key in keys}
    expected.update(model_name_or_path=cfg["model"], loss_type=cfg["loss"], learning_rate=cfg["lr"])
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError("training config differs from scale plan")
    for record in (actual, training):
        if record.get("sort_within_update", False) is not cfg.get("sort_within_update", False):
            raise ValueError("training order differs from scale plan")


def verified_pair(record, calls, read):
    version = record["version"]
    if version not in PAIRED_VERSIONS or not calls or len(calls) != 2 or len(set(calls)) != 2:
        raise ValueError("need a matched scale plan and two different training calls")
    return _verified_exports(record, zip(VIEWS[version], calls, strict=True), read)


def base_vs_natural(record, call, read):
    """Separate systems check. Do not mix the original natural run into the root-matched experiment."""
    if record["version"] != "v3":
        raise ValueError("Expected the original natural v3 plan")
    return _base_vs_export(record, VIEWS["v3"][0], call, read)


def base_vs_scaled(record, call, read):
    """Compare a registered single-arm nested training export with its unadapted base."""
    version = record["version"]
    if version not in PINS:
        raise ValueError("Expected a single-arm nested scale plan")
    return _base_vs_export(record, version, call, read)


def _base_vs_export(record, arm, call, read):
    trained = _verified_exports(record, [(arm, call)], read)
    config, _ = trained[arm]
    base = {
        k: config[k]
        for k in ("model", "revision", "policy", "prompt_mode", "temperature", "seed", "constrain_legal_actions")
    }
    return {"base": (base | {"adapter": None}, {}), **trained}


def _verified_exports(record, exports, read):
    version = record["version"]
    plan = digest(record)
    cfg = record["recipe"]
    result = {}
    commits = set()
    for arm, call in exports:
        view = validate(record, arm)
        run = adapter_run(f"scale/{version}/{plan}/{arm}/{call}")
        root = Path("/runs") / run
        attempt = read(run + "/attempt.json")
        if (
            attempt.get("passed") is not True
            or any(attempt.get(k) != v for k, v in {"run": str(root), "arm": arm, "plan": plan}.items())
            or not re.fullmatch("[0-9a-f]{40}", attempt.get("commit", ""))
        ):
            raise ValueError("failed or mismatched scale attempt")
        commits.add(attempt["commit"])
        summary = read(run + "/canary_summary.json")
        hashes = summary["sha256"]
        training = summary["training"]
        check_training_config(training, cfg)
        if (
            hashes["train"] != view["files"][view["train"]]["sha256"]
            or hashes["validation"] != DEV_HASH
            or training["trainer"] != "halo.trainers.sft.DistributedSFTTrainer"
            or training["steps"] != cfg["steps"]
            or training["examples"] != cfg["rows"]
            or training["halo_metrics"]["epoch"] != cfg["epochs"]
            or summary["prompt_mode"] != "compact"
            or summary["constrain_legal_actions"] is not True
            or summary["trained"]["decisions"] != 3480
        ):
            raise ValueError("unexpected training coverage, data or policy")
        expected = hashes["adapter"]
        if not {"adapter/adapter_config.json", "adapter/adapter_model.safetensors"} <= expected.keys() or not all(
            re.fullmatch("adapter/[a-zA-Z0-9._-]+", name) and re.fullmatch("[a-f0-9]{64}", value)
            for name, value in expected.items()
        ):
            raise ValueError("incomplete adapter hashes")
        policy = {
            "model": cfg["model"],
            "revision": cfg["revision"],
            "policy": "hf",
            "prompt_mode": "compact",
            "adapter": str(root / "adapter"),
            "temperature": 0,
            "seed": 42,
            "constrain_legal_actions": True,
            "scale_run": run,
            "training_commit": attempt["commit"],
            "objective": cfg["loss"],
            "epochs": cfg["epochs"],
            "plan": plan,
            "view": arm,
        }
        result[arm] = (policy, expected)
    if len(commits) != 1:
        raise ValueError("different training commits")
    return result


def scale_configs(plan_path, calls, *, natural_call=None):
    from spire_halo.infra.gemma_scale_job import volume  # noqa: PLC0415

    def read(path):
        return json.loads(b"".join(volume.read_file(path)))

    record = json.loads(plan_path.read_text())
    if natural_call:
        if calls:
            raise ValueError("Choose only one scale comparison")
        if record["version"] in PINS:
            return base_vs_scaled(record, natural_call, read)
        return base_vs_natural(record, natural_call, read)
    return verified_pair(record, calls, read)
