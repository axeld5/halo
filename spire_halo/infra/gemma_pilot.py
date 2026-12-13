"""Private matched Gemma E2B pilot. Run with modal run -m spire_halo.infra.gemma_pilot --dataset DIR --stage smoke."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

from spire_halo.infra.jobs import HALO_HOPPER_IMAGE, PACKAGE_IGNORE, REMOTE_PACKAGE_DIR, REMOTE_WORKSPACE
from spire_halo.policies.hf_chat import GEMMA_E2B as MODEL
from spire_halo.policies.hf_chat import GEMMA_REVISION as REVISION
from spire_halo.scripts.stage_modal_dataset import describe_dataset

VALIDATION = "eval_all/eval_decisions.jsonl"
MODEL_FILES = ["*.json", "*.jinja", "*.safetensors", "*.model"]
ROOT = Path("/runs")
app = modal.App("ascension-gemma")
volume = modal.Volume.from_name("ascension-gemma-private", create_if_missing=True)


def training_image(registry):
    return (
        modal.Image.from_registry(registry)
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": str(REMOTE_WORKSPACE),
                "HF_HOME": "/runs/hf",
                "WANDB_MODE": "disabled",
                "HF_HUB_DISABLE_XET": "1",
            }
        )
        .add_local_dir(
            Path(__file__).resolve().parents[1], remote_path=str(REMOTE_PACKAGE_DIR), ignore=list(PACKAGE_IGNORE)
        )
    )


image = training_image(HALO_HOPPER_IMAGE)


def inputs(dataset: Path, stage: str):
    if stage not in ("smoke", "ce", "kl"):
        raise ValueError("choose smoke, ce or kl")
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    observed = describe_dataset(dataset)
    if observed["files"] != manifest["files"]:
        raise ValueError("dataset files do not match frozen hashes")
    ce, kl = [(dataset / f"train_{kind}_distill.jsonl").read_bytes().splitlines() for kind in ("sft", "kl")]
    for left, right in zip(ce, kl, strict=True):
        a, b = json.loads(left), json.loads(right)
        best = b["rewards"].index(max(b["rewards"]))
        if a["messages"] != b["prompt"] + b["completions"][best]:
            raise ValueError("SFT and KL examples do not match")
    dev = (dataset / VALIDATION).read_bytes().splitlines()
    train = kl if stage == "kl" else ce
    if stage == "smoke":
        train, dev = train[:32], dev[:32]
    return [b"\n".join(rows) + b"\n" for rows in (train, dev)]


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=32768,
    volumes={str(ROOT): volume},
    timeout=1800,
    retries=0,
    max_containers=1,
)
def train(stage: str, commit: str, train_data: bytes, dev_data: bytes):
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    started = time.monotonic()
    free, _ = torch.cuda.mem_get_info()
    if free < 60 * 2**30 or shutil.disk_usage(ROOT).free < 15 * 2**30:
        raise RuntimeError("Insufficient GPU memory or disk")
    run = ROOT / f"{stage}-{modal.current_function_call_id()}"
    run.mkdir()
    (run / "train.jsonl").write_bytes(train_data)
    (run / "dev.jsonl").write_bytes(dev_data)
    snapshot_download(MODEL, revision=REVISION, allow_patterns=MODEL_FILES)
    volume.commit()
    args = [
        sys.executable,
        "-m",
        "spire_halo.scripts.colab_canary",
        "--halo",
        "--model",
        MODEL,
        "--loss",
        "kl" if stage == "kl" else "ce",
        "--train-data",
        str(run / "train.jsonl"),
        "--eval-data",
        str(run / "dev.jsonl"),
        "--out-dir",
        str(run),
        "--seed",
        "42",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--grad-accum",
        "4",
        "--eval-batch-size",
        "16",
        "--max-prompt-length",
        "4096",
        "--save-decisions",
        "--skip-dataset-loss",
        "--constrain-legal-actions",
        "--action-loss-weight",
        "1",
    ]
    record = {
        "app_id": app.app_id,
        "run_id": run.name,
        "stage": stage,
        "commit": commit,
        "model": MODEL,
        "revision": REVISION,
        "hardware": torch.cuda.get_device_name(),
        "image": HALO_HOPPER_IMAGE,
        "command": args,
    }
    try:
        with (run / "run.log").open("w") as log:
            proc = subprocess.Popen(
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                args=args,
                cwd=REMOTE_WORKSPACE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in proc.stdout:
                log.write(line)
                if "Traceback" in line or "Error" in line or "train_runtime" in line or "agreement" in line:
                    sys.stdout.write(line[:500])
            if proc.wait():
                raise RuntimeError((run / "run.log").read_text()[-2400:])
        summary = json.loads((run / "canary_summary.json").read_text())
        info = summary["training"]
        if (
            info["trainer"] != "halo.trainers.sft.DistributedSFTTrainer"
            or not info["adapter_delta"] > 0
            or not summary["sha256"]["adapter"]
        ):
            raise RuntimeError("Halo adapter verification failed")
        if summary["trained"]["decisions"] != dev_data.count(b"\n") or info["examples"] != train_data.count(b"\n"):
            raise RuntimeError("unexpected row count")
        record["status"] = "passed"
    finally:
        record["elapsed_s"] = time.monotonic() - started
        (run / "record.json").write_text(json.dumps(record, indent=2))
        volume.commit()
    return {
        **record,
        **summary,
        "files": {
            name: (run / name).read_text()
            for name in ("metrics.jsonl", "baseline_decisions.jsonl", "trained_decisions.jsonl")
        },
    }


@app.local_entrypoint()
def main(dataset: str, stage: str = "smoke", results: str = "../ascension-private/training"):
    data = inputs(Path(dataset), stage)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "spire_halo"]):
        raise RuntimeError("Commit pipeline changes before recording a run")
    result = train.remote(stage, commit, *data)
    out = Path(results) / result["run_id"]
    out.mkdir(parents=True, exist_ok=False)
    for name, content in result.pop("files").items():
        (out / name).write_text(content)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    sys.stdout.write(json.dumps({key: result[key] for key in ("run_id", "elapsed_s", "baseline", "trained")}) + "\n")
