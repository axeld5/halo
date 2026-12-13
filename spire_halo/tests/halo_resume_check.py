"""Explicit CUDA integration test. Run with pytest -q spire_halo/tests/halo_resume_check.py in the Halo image."""

import json
import subprocess
import sys

import torch

from spire_halo.tests.test_colab_canary import (
    TEACHER_PROBS,
    _build_tiny_chat_model,
    _eval_row,
    _grpo_row,
    _write_jsonl,
)


def test_resume_at_250_matches_uninterrupted_adapter(tmp_path):
    """Match the scale recipe's 4 x 4 accumulation and partial final five examples."""
    assert torch.cuda.is_available()
    model = tmp_path / "model"
    model.mkdir()
    _build_tiny_chat_model(model)
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [dict(_grpo_row(i % 7, TEACHER_PROBS[i % 7]), seed=f"T{i}") for i in range(4021)],
    )
    dev = _write_jsonl(tmp_path / "dev.jsonl", [_eval_row(7, TEACHER_PROBS[7])])
    full = tmp_path / "full"
    resumed = tmp_path / "resumed"
    for out, start in ((full, 0), (resumed, 250)):
        args = [
            sys.executable,
            "-m",
            "spire_halo.scripts.colab_canary",
            "--halo",
            "--model",
            str(model),
            "--train-data",
            str(train),
            "--eval-data",
            str(dev),
            "--out-dir",
            str(out),
            "--loss",
            "kl",
            "--batch-size",
            "4",
            "--grad-accum",
            "4",
            "--epochs",
            "1",
            "--seed",
            "42",
            "--sort-within-update",
            "--constrain-legal-actions",
            "--skip-dataset-loss",
        ]
        if start:
            args.extend(["--resume", str(full / "checkpoints" / f"checkpoint-{start}")])
        subprocess.run(args, check=True, timeout=180)
        summary = json.loads((out / "canary_summary.json").read_text())
        info = summary["training"]
        assert info["trainer"] == "halo.trainers.sft.DistributedSFTTrainer"
        assert info["examples"] == 4021 and info["steps"] == 252
        assert info["halo_metrics"]["epoch"] == 1 and info["sort_within_update"]
        assert info["adapter_delta"] > 0 and summary["trained"]["decisions"] == 1
        logs = map(json.loads, (out / "metrics.jsonl").read_text().splitlines())
        steps = [row["step"] for row in logs if row["event"] == "train_step" and "loss" in row]
        assert steps == list(range(start + 1, 253))
    weights = "adapter/adapter_model.safetensors"
    assert (full / weights).read_bytes() == (resumed / weights).read_bytes()
