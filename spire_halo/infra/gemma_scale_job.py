"""Private volume staging, checkpoint validation and one bounded Halo invocation."""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

from spire_halo.infra.gemma_pilot import MODEL_FILES, ROOT, image, training_image
from spire_halo.infra.gemma_scale import DEV, digest, validate
from spire_halo.infra.jobs import HALO_BLACKWELL_IMAGE, REMOTE_WORKSPACE
from spire_halo.infra.long_plan import ORDER, PINS
from spire_halo.scripts.stage_modal_dataset import sha256_file

app = modal.App("ascension-gemma-scale")
volume = modal.Volume.from_name("ascension-gemma-private")
MAX_SECONDS = 7200
CHECKPOINT_FILES = (
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "adapter_config.json",
    "adapter_model.safetensors",
)


def verify_stream(chunks, expected):
    size, sha = 0, hashlib.sha256()
    for chunk in chunks:
        size += len(chunk)
        sha.update(chunk)
    if size != expected["bytes"] or sha.hexdigest() != expected["sha256"]:
        raise ValueError("Private staged file failed size or SHA-256 verification")


def checkpoint_record(path, identity, cfg):
    state = json.loads((path / "trainer_state.json").read_text())
    step = state["global_step"]
    # Dropping the singleton leaves the same number of updates but changes the epoch denominator.
    epoch, offset = divmod(step, cfg["steps"] // cfg["epochs"])
    expected_epoch = epoch + offset * cfg["grad_accum"] / cfg["microbatches"]
    if (
        not math.isclose(state["epoch"], expected_epoch, rel_tol=0, abs_tol=1e-10)
        or path.name != f"checkpoint-{step}"
        or not 0 < step <= cfg["steps"]
        or state["max_steps"] != cfg["steps"]
        or state["train_batch_size"] != cfg["batch_size"]
        or state["num_train_epochs"] != cfg["epochs"]
    ):
        raise ValueError("Checkpoint does not match the requested schedule")
    if any(not (path / name).stat().st_size for name in CHECKPOINT_FILES):
        raise ValueError("Empty checkpoint file")
    return {"identity": identity, "step": step, "files": {name: sha256_file(path / name) for name in CHECKPOINT_FILES}}


def verify_resume(path, identity, cfg):
    expected = json.loads((path / "scale.json").read_text())
    if expected != checkpoint_record(path, identity, cfg):
        raise ValueError("Incomplete, changed, or foreign checkpoint")
    return expected["step"]


def restore_evaluation(previous, run, identity):
    """Reuse a completed training export in a new call, leaving the failed call immutable."""
    source = previous.parents[1]
    attempt = json.loads((source / "attempt.json").read_text())
    if attempt["passed"] or any(attempt.get(k) != v for k, v in identity.items()):
        raise ValueError("Expected a matching unfinished evaluation")
    marker = json.loads((previous / "scale.json").read_text())
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if sha256_file(source / "adapter" / name) != marker["files"][name]:
            raise ValueError("Terminal adapter differs from checkpoint")
    for name in ("training_complete.json", "metrics.jsonl", "baseline_decisions.jsonl"):
        shutil.copyfile(source / name, run / name)
    shutil.copytree(source / "adapter", run / "adapter")
    shutil.copytree(previous, run / "checkpoints" / previous.name)
    return attempt["start_step"]


def persist(run, identity, cfg, *, training=False):
    for state in (run / "checkpoints").glob("checkpoint-*/trainer_state.json"):
        marker = state.parent / "scale.json"
        if not marker.exists():
            try:
                record = checkpoint_record(state.parent, identity, cfg)
            except json.JSONDecodeError:
                # The trainer writes its JSON in place. Retry on the next poll,
                # but require every remaining checkpoint to parse at shutdown.
                if training:
                    continue
                raise
            marker.write_text(json.dumps(record))
            volume.commit()


def command(cfg, train, dev, out, resume):
    args = [
        sys.executable,
        "-m",
        "spire_halo.scripts.colab_canary",
        "--halo",
        "--train-data",
        str(train),
        "--eval-data",
        str(dev),
        "--out-dir",
        str(out),
        "--save-decisions",
        "--constrain-legal-actions",
        "--skip-dataset-loss",
    ]
    for key in (
        "model",
        "loss",
        "seed",
        "batch_size",
        "grad_accum",
        "epochs",
        "max_prompt_length",
        "eval_batch_size",
        "lr",
        "lora_r",
        "lora_alpha",
        "action_loss_weight",
    ):
        args.extend(["--" + key.replace("_", "-"), str(cfg[key])])
    if cfg["image"] == HALO_BLACKWELL_IMAGE:
        args.extend(["--packed-plan", str(Path(out) / "plan.json")])
    if cfg.get("sort_within_update"):
        args.append("--sort-within-update")
    if resume:
        args.extend(["--resume", str(resume)])
    return args


def verify_result(run, cfg, view, start):
    summary = json.loads((run / "canary_summary.json").read_text())
    info, hashes = summary["training"], summary["sha256"]
    if cfg["rows"] in ORDER and (
        info.get("collated_rows") != cfg["rows"] - start * 16
        or (not start and info.get("collated_sha256") != ORDER[cfg["rows"]])
    ):
        raise ValueError("Unexpected Halo collator order or row count")
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    steps = [m["step"] for m in metrics if m["event"] == "train_step" and "loss" in m]
    final = run / "checkpoints" / f"checkpoint-{cfg['steps']}" / "trainer_state.json"
    if (
        json.loads(final.read_text())["epoch"] != cfg["epochs"]
        or info.get("sort_within_update", False) is not cfg.get("sort_within_update", False)
        or info["trainer"] != "halo.trainers.sft.DistributedSFTTrainer"
        or not math.isfinite(info["adapter_delta"])
        or any(not math.isfinite(m["loss"]) for m in metrics if m["event"] == "train_step" and "loss" in m)
        or not info["adapter_delta"] > 0
        or info["examples"] != cfg["rows"]
        or info["steps"] != cfg["steps"]
        or info["halo_metrics"]["epoch"] != cfg["epochs"]
        or steps != list(range(start + 1, cfg["steps"] + 1))
        or info["single_token_rows"] != view["soft"]
        or info["fallback_rows"] != view["fallback"]
        or hashes["train"] != view["files"][view["train"]]["sha256"]
        or hashes["validation"] != view["files"][DEV]["sha256"]
        or summary["prompt_mode"] != "compact"
        or not summary["constrain_legal_actions"]
    ):
        raise ValueError("Unexpected Halo coverage, steps, targets or data")
    for mode in ("baseline", "trained"):
        count = len((run / f"{mode}_decisions.jsonl").read_bytes().splitlines())
        if count != summary[mode]["decisions"] or count != 3480:
            raise ValueError("Incomplete dev decisions")
    if "adapter/adapter_model.safetensors" not in hashes["adapter"] or any(
        sha256_file(run / f) != sha for f, sha in hashes["adapter"].items()
    ):
        raise ValueError("Missing or corrupt adapter")


def location(record, arm):
    validate(record, arm)
    return Path("scale") / record["version"] / digest(record) / arm


def resume_path(base, resume):
    if not resume:
        return None
    if not re.fullmatch(r"fc-[a-zA-Z0-9]+:[1-9][0-9]*", resume):
        raise ValueError("Expected fc-CALLID:STEP")
    call, step = resume.split(":")
    return base / call / "checkpoints" / f"checkpoint-{step}"


@app.function(
    image=image,
    gpu="H100",
    cpu=(4, 4),
    memory=(32768, 32768),
    max_containers=1,
    retries=0,
    timeout=MAX_SECONDS,
    volumes={str(ROOT): volume},
)
def train(record, arm, commit, seconds, resume):
    return _run(record, arm, commit, seconds, resume, False)


LONG_SECONDS = 43200


@app.function(
    image=training_image(HALO_BLACKWELL_IMAGE),
    gpu="B200",
    cpu=(4, 4),
    memory=(32768, 32768),
    max_containers=1,
    retries=0,
    timeout=LONG_SECONDS,
    volumes={str(ROOT): volume},
)
def train_long(record, arm, commit, seconds, resume):
    return _run(record, arm, commit, seconds, resume, True)


def _run(record, arm, commit, seconds, resume, long_run):
    if (record["version"] in PINS) != long_run:
        raise ValueError("Wrong GPU for this plan")
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    if not 300 <= seconds <= (LONG_SECONDS if long_run else MAX_SECONDS):
        raise ValueError("Invalid compute budget")
    started = time.monotonic()
    volume.reload()
    base = ROOT / location(record, arm)
    view, cfg = record["views"][arm], record["recipe"]
    identity = {"plan": digest(record), "arm": arm, "commit": commit}
    inputs = base / "inputs"
    for name, spec in view["files"].items():
        with (inputs / name).open("rb") as f:
            verify_stream(iter(lambda: f.read(2**20), b""), spec)
    previous = resume_path(base, resume)
    start = verify_resume(previous, identity, cfg) if previous else 0
    run = base / modal.current_function_call_id()
    run.mkdir()
    if torch.cuda.mem_get_info()[0] < 60 * 2**30 or shutil.disk_usage(ROOT).free < 15 * 2**30:
        raise RuntimeError("Insufficient GPU memory or disk")
    snapshot_download(cfg["model"], revision=cfg["revision"], local_files_only=True, allow_patterns=MODEL_FILES)
    finished = start == cfg["steps"]
    args = command(cfg, inputs / view["train"], inputs / DEV, run, None if finished else previous)
    if finished:
        start = restore_evaluation(previous, run, identity)
        args.append("--evaluate-saved")
    status = {
        **identity,
        "run": str(run),
        "start_step": start,
        "recovered_from": resume,
        "command": args,
        "timeout": seconds,
        "hardware": torch.cuda.get_device_name(),
        "passed": False,
    }
    sys.stdout.write(f"Attempt {run}\n")
    sys.stdout.flush()
    (run / "plan.json").write_text(json.dumps(record))
    (run / "attempt.json").write_text(json.dumps(status))
    volume.commit()
    try:
        with (
            (run / "run.log").open("w") as log,
            subprocess.Popen(
                args,
                cwd=REMOTE_WORKSPACE,
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
            ) as process,
        ):
            try:
                while process.poll() is None:
                    persist(run, identity, cfg, training=True)
                    if time.monotonic() - started > seconds - 90:
                        raise TimeoutError("Stopping before Modal timeout")
                    time.sleep(5)
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                raise RuntimeError(f"Halo failed. Inspect {run}/run.log")
        persist(run, identity, cfg)
        verify_result(run, cfg, view, start)
        status["passed"] = True
    finally:
        status["elapsed_s"] = time.monotonic() - started
        (run / "attempt.json").write_text(json.dumps(status))
        volume.commit()
    return status


def dispatch(args, record):
    base = location(record, args.arm)
    inputs = base / "inputs"
    view = record["views"][args.arm]
    long_run = record["version"] in PINS
    if args.action == "run" and not 300 <= args.timeout <= (LONG_SECONDS if long_run else MAX_SECONDS):
        raise ValueError("Timeout outside permitted plan range")
    if args.action == "stage":
        source = args.root / args.arm
        if (
            shutil.disk_usage(source).free < view["stage_bytes"] + 2**30
            or sha256_file(source / "dataset_manifest.json") != view["manifest_sha256"]
        ):
            raise ValueError("Insufficient disk or changed manifest")
        for name, spec in view["files"].items():
            if sha256_file(source / name) != spec["sha256"]:
                raise ValueError("Source changed since planning")
        with volume.batch_upload() as upload:
            for name in view["files"]:
                upload.put_file(source / name, "/" + str(inputs / name))
    for name, spec in view["files"].items():
        verify_stream(volume.read_file(str(inputs / name)), spec)
    sys.stdout.write(f"Verified {inputs}\n")
    if args.action != "run":
        return
    if subprocess.check_output(["git", "status", "--porcelain", "--", "spire_halo"]):
        raise RuntimeError("Commit the training code first")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    previous = resume_path(base, args.resume)
    if previous:
        marker = json.loads(b"".join(volume.read_file(str(previous / "scale.json"))))
        if marker["identity"] != {"plan": digest(record), "arm": args.arm, "commit": commit}:
            raise ValueError("Foreign checkpoint")
        if marker["step"] > record["recipe"]["steps"] or previous.name != f"checkpoint-{marker['step']}":
            raise ValueError("Invalid resume step")
        if marker["step"] == record["recipe"]["steps"]:
            source = previous.parents[1]
            saved = json.loads(b"".join(volume.read_file(str(source / "training_complete.json"))))
            if saved["weights"] != marker["files"]["adapter_model.safetensors"]:
                raise ValueError("Missing or changed terminal export")
        for name in CHECKPOINT_FILES:
            sha = hashlib.sha256()
            for chunk in volume.read_file(str(previous / name)):
                sha.update(chunk)
            if sha.hexdigest() != marker["files"][name]:
                raise ValueError("Remote checkpoint hash mismatch")
    with app.run():
        result = (
            (train_long if long_run else train)
            .with_options(timeout=args.timeout)
            .remote(record, args.arm, commit, args.timeout, args.resume)
        )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
