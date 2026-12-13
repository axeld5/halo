"""Tests for the training telemetry: the JSONL metrics log, its W&B mirror, phase timers, VRAM reads, the merge
retention check, and the metrics the Colab canary and the iterative GRPO loop write, end to end on CPU."""

import functools
import json
import math
import shutil
import sys
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from spire_halo.scripts import colab_canary
from spire_halo.tests.test_colab_canary import TEACHER_PROBS, _build_tiny_chat_model, _eval_row, _prompt, _write_jsonl
from spire_halo.tests.test_spire_env import live_engine
from spire_halo.training import halo_runner, iterative_grpo
from spire_halo.training.checkpoints import (
    compute_lora_update_norm,
    compute_merged_base_delta,
    verify_merge_preserved_update,
    verify_merged_base,
)
from spire_halo.training.distill_loss import batch_loss_sums, bucketed_step_groups, collate_examples
from spire_halo.training.distill_targets import build_ce_targets
from spire_halo.training.halo_runner import REPO_ROOT, run_dry_run_trainer
from spire_halo.training.soft_distill import SoftDistillConfig, run_soft_distill
from spire_halo.training.telemetry import MetricsLogger, PhaseTimer, read_vram_gb, reset_peak_vram, scalar_fields

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

TRAIN_STEP_KEYS = ("loss", "action_kl", "grad_norm", "lr", "step_ms", "tokens_per_s", "padding_frac")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- MetricsLogger, PhaseTimer and VRAM ---


def test_each_log_call_is_one_flushed_line_with_a_timestamp_and_monotonic_elapsed_time(tmp_path):
    path = tmp_path / "nested" / "metrics.jsonl"
    with MetricsLogger(path) as metrics:
        first = metrics.log("train_step", {"loss": 1.25, "note": "warm"}, step=1)
        # Read while the file is still open: a crash after this call keeps the line.
        assert _read_jsonl(path) == [first]
        time.sleep(0.01)
        second = metrics.log("post_eval", {"agreement": 0.5})
        assert _read_jsonl(path) == [first, second]
    assert first["event"] == "train_step" and first["step"] == 1 and first["loss"] == 1.25
    assert "step" not in second and second["elapsed_s"] >= first["elapsed_s"] + 0.0099
    assert datetime.fromisoformat(first["timestamp"]).utcoffset().total_seconds() == 0.0
    # The file is appended to, so a second logger keeps the first run's lines.
    with MetricsLogger(path) as metrics:
        metrics.log("again", {})
    assert [row["event"] for row in _read_jsonl(path)] == ["train_step", "post_eval", "again"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_a_non_finite_number_is_refused_and_nothing_is_written(tmp_path, bad):
    with MetricsLogger(tmp_path / "metrics.jsonl") as metrics:
        metrics.log("train_step", {"loss": 1.0}, step=1)
        with pytest.raises(ValueError, match=r"train_step metrics hold a non-finite number in \['grad_norm'\]"):
            metrics.log("train_step", {"loss": 1.0, "grad_norm": bad}, step=2)
        with pytest.raises(ValueError, match="nested value"):
            metrics.log("eval", {"per_seed": [{"reward": bad}]})
    assert [row["step"] for row in _read_jsonl(tmp_path / "metrics.jsonl")] == [1]


class _FakeWandbRun:
    def __init__(self) -> None:
        self.logged: list[tuple[dict, dict]] = []
        self.exit_codes: list[int] = []

    def log(self, values: dict, **kwargs) -> None:
        self.logged.append((values, kwargs))

    def finish(self, *, exit_code: int) -> None:
        self.exit_codes.append(exit_code)


def test_numbers_are_mirrored_to_wandb_under_their_event(tmp_path, monkeypatch):
    run, inits = _FakeWandbRun(), []
    fake = types.ModuleType("wandb")
    fake.init = lambda **kwargs: inits.append(kwargs) or run
    monkeypatch.setitem(sys.modules, "wandb", fake)
    logger = MetricsLogger(
        tmp_path / "m.jsonl", wandb_project="spire", wandb_run_name="canary", wandb_config={"lr": 0.1}
    )
    logger.log("train_step", {"loss": 0.5, "steps": 3, "stepped": True, "kl": None, "mode": "kl"}, step=7)
    logger.log("post_eval", {"agreement": 1.0})
    logger.close()
    logger.close()
    assert inits == [{"project": "spire", "name": "canary", "config": {"lr": 0.1}}]
    assert run.logged == [
        ({"train_step/loss": 0.5, "train_step/steps": 3}, {"step": 7}),
        ({"post_eval/agreement": 1.0}, {}),
    ]
    assert run.exit_codes == [0]
    # A run that raises inside the logger's block is marked failed in W&B.
    failed = _FakeWandbRun()
    fake.init = lambda **kwargs: failed
    with pytest.raises(KeyError), MetricsLogger(tmp_path / "f.jsonl", wandb_project="spire"):
        raise KeyError("boom")
    assert failed.exit_codes == [1]


def test_a_requested_wandb_project_without_wandb_fails_before_any_file(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(RuntimeError, match="wandb is not installed"):
        MetricsLogger(tmp_path / "metrics.jsonl", wandb_project="spire")
    assert not (tmp_path / "metrics.jsonl").exists()


def test_scalar_fields_keep_what_a_jsonl_row_holds():
    summary = {"win_rate": 0.5, "combats": 4, "mode": "kl", "ok": True, "kl": None, "per_seed": [1], "cfg": {}}
    assert scalar_fields(summary) == {"win_rate": 0.5, "combats": 4, "mode": "kl", "ok": True, "kl": None}


def test_phase_timer_measures_its_block():
    with PhaseTimer() as timer:
        time.sleep(0.02)
    assert 0.02 <= timer.elapsed_s < 1.0


def test_vram_is_read_on_a_gpu_only(monkeypatch):
    calls = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: calls.append("reset"),
        max_memory_allocated=lambda: 3.5e9,
        memory_allocated=lambda: 1.25e9,
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    reset_peak_vram("cuda")
    assert calls == ["reset"]
    assert read_vram_gb("cuda") == {"peak_vram_gb": 3.5, "allocated_vram_gb": 1.25}
    reset_peak_vram("cpu")
    assert read_vram_gb("cpu") == {} and calls == ["reset"]
    cuda.is_available = lambda: False
    assert read_vram_gb("cuda") == {}
    monkeypatch.delitem(sys.modules, "torch")
    assert read_vram_gb("cuda") == {}


# --- The merge retention check ---


def _lora_adapter(path: Path, *, alpha: int = 16, rank: int = 4, rslora: bool = False) -> dict[str, Any]:
    """A saved LoRA adapter on two projections; returns each projection's merged update `s * B @ A`."""
    generator = torch.Generator().manual_seed(0)
    scaling = alpha / (math.sqrt(rank) if rslora else rank)
    state, updates = {}, {}
    for name, (rows, cols) in {"q_proj": (6, 8), "o_proj": (8, 6)}.items():
        prefix = f"base_model.model.layers.0.{name}"
        a, b = torch.randn(rank, cols, generator=generator), torch.randn(rows, rank, generator=generator)
        state |= {f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b}
        updates[f"layers.0.{name}.weight"] = scaling * b.double() @ a.double()
    path.mkdir(parents=True)
    safetensors_torch.save_file(state, str(path / "adapter_model.safetensors"))
    config = {
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": rslora,
        "base_model_name_or_path": str(path.parent / "base"),
    }
    (path / "adapter_config.json").write_text(json.dumps(config))
    return updates


def _norm(tensors: dict[str, Any]) -> float:
    return math.sqrt(sum(float(tensor.double().square().sum()) for tensor in tensors.values()))


@pytest.mark.parametrize("rslora", [False, True])
def test_lora_update_norm_is_the_norm_of_the_merged_update(tmp_path, rslora):
    updates = _lora_adapter(tmp_path / "adapter", rslora=rslora)
    assert compute_lora_update_norm(tmp_path / "adapter") == pytest.approx(_norm(updates), rel=1e-9)


def test_a_merge_that_keeps_the_update_passes_and_a_rounded_one_fails():
    base = {"w": torch.ones(64, 64), "frozen": torch.full((4,), 2.0)}
    update = {"w": torch.full((64, 64), 1e-3)}
    merged = {"w": base["w"] + update["w"], "frozen": base["frozen"].clone(), "extra": torch.zeros(1)}
    kept = verify_merge_preserved_update(base, merged, _norm(update))
    assert kept["retention_ratio"] == pytest.approx(1.0, rel=1e-4) and kept["merge_delta"] > 0.0
    # 1e-3 is below half of bf16's spacing at 1.0 (2^-7), so rounding the merged weights to bf16 drops it entirely.
    rounded = {key: value.to(torch.bfloat16) for key, value in merged.items()}
    bf16_base = {key: value.to(torch.bfloat16) for key, value in base.items()}
    with pytest.raises(RuntimeError, match=r"retention 0\.000 < 0\.5.*rounded most of the update away"):
        verify_merge_preserved_update(bf16_base, rounded, _norm(update))
    assert "retention_ratio" not in verify_merge_preserved_update(base, base, 0.0)
    with pytest.raises(ValueError, match="share no tensor"):
        verify_merge_preserved_update({"a": torch.ones(1)}, {"b": torch.ones(1)}, 1.0)


def _save_checkpoints(root: Path, base: dict[str, Any], updates: dict[str, Any], dtype: Any) -> None:
    merged = {key: value + updates.get(key, 0.0) for key, value in base.items()}
    for directory, weights in (("base", base), ("merged", merged)):
        (root / directory).mkdir()
        tensors = {key: value.to(dtype).contiguous() for key, value in weights.items()}
        safetensors_torch.save_file(tensors, str(root / directory / "model.safetensors"))


def test_a_merged_base_is_checked_against_the_adapters_local_base(tmp_path):
    updates = _lora_adapter(tmp_path / "adapter")
    base = {key: torch.full_like(update, 4.0) for key, update in updates.items()} | {"embed": torch.ones(3, 2)}
    _save_checkpoints(tmp_path, base, updates, torch.float32)
    check = verify_merged_base(tmp_path / "adapter", tmp_path / "merged")
    assert check["retention_ratio"] == pytest.approx(1.0, rel=1e-5)
    assert check["update_norm"] == pytest.approx(_norm(updates), rel=1e-9)
    assert compute_merged_base_delta("thinkingmachines/Inkling-2-Mini", tmp_path / "merged") is None
    assert compute_merged_base_delta(tmp_path, tmp_path / "merged") is None
    with pytest.raises(ValueError, match="share no tensor"):
        compute_merged_base_delta(tmp_path / "adapter", tmp_path / "merged")


def test_a_bf16_merge_that_rounds_the_update_away_fails(tmp_path):
    # bf16 spaces values 8 apart at 1024, and this update stays far inside +-4, so every element rounds back.
    updates = _lora_adapter(tmp_path / "adapter", alpha=1)
    assert max(float(update.abs().max()) for update in updates.values()) < 4.0
    base = {key: torch.full_like(update, 1024.0) for key, update in updates.items()}
    _save_checkpoints(tmp_path, base, updates, torch.bfloat16)
    assert compute_merged_base_delta(tmp_path / "base", tmp_path / "merged") == 0.0
    with pytest.raises(RuntimeError, match=r"retention 0\.000 < 0\.5"):
        verify_merged_base(tmp_path / "adapter", tmp_path / "merged")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_an_iteration_checks_the_merged_base_before_training_on_it(tmp_path, monkeypatch, dtype):
    exact = dtype == torch.float32
    updates = _lora_adapter(tmp_path / "adapter", alpha=16 if exact else 1)
    base = {key: torch.full_like(update, 4.0 if exact else 1024.0) for key, update in updates.items()}
    _save_checkpoints(tmp_path, base, updates, dtype)
    halo_runs = []

    def fake_merge(adapter_dir, merged_dir, *, repo_root):
        shutil.copytree(tmp_path / "merged", merged_dir)
        return merged_dir

    def fake_halo_run(config_path, *, repo_root):
        config = yaml.safe_load(config_path.read_text())
        halo_runs.append(config)
        return run_dry_run_trainer(Path(config["dataset"][0]), Path(config["output_dir"]), iteration=2, seed=0)

    monkeypatch.setattr(halo_runner, "merge_adapter_into_base", fake_merge)
    monkeypatch.setattr(halo_runner, "run_halo_offline_grpo", fake_halo_run)
    completions = [[{"role": "assistant", "content": reply}] for reply in ("0", "1")]
    row = {"prompt": _prompt(0), "completions": completions, "rewards": [1.0, -0.5]}
    grpo = _write_jsonl(tmp_path / "grpo.jsonl", [row])
    config = REPO_ROOT / "spire_halo" / "training" / "grpo_gemma4_e4b.yaml"
    options = {"iteration": 2, "seed": 2, "previous_adapter": tmp_path / "adapter", "dry_run_trainer": False}
    options |= {"config_overrides": {}}
    if not exact:
        with pytest.raises(RuntimeError, match="rounded most of the update away"):
            halo_runner.train_iteration(config, grpo, tmp_path / "iter_2", **options)
        assert halo_runs == []
        return
    trained = halo_runner.train_iteration(config, grpo, tmp_path / "iter_2", **options)
    assert trained.merge_check["retention_ratio"] == pytest.approx(1.0, rel=1e-5)
    assert trained.merge_s > 0.0 and trained.train_s > 0.0 and len(halo_runs) == 1


# --- The Colab canary's metrics, end to end on CPU ---


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tiny-chat-llama")
    _build_tiny_chat_model(path)
    return path


def test_canary_logs_every_step_mid_training_evals_and_both_scores(tiny_model, tmp_path):
    train = _write_jsonl(
        tmp_path / "grpo_distill.jsonl",
        [
            {
                "prompt": _prompt(i),
                "completions": [[{"role": "assistant", "content": str(a)}] for a in range(len(p))],
                "rewards": list(p),
            }
            for i, p in enumerate(TEACHER_PROBS)
        ],
    )
    evals = _write_jsonl(tmp_path / "eval.jsonl", [_eval_row(i, list(p)) for i, p in enumerate(TEACHER_PROBS)])
    out_dir = tmp_path / "canary"
    argv = [
        "--model",
        str(tiny_model),
        "--train-data",
        str(train),
        "--eval-data",
        str(evals),
        "--out-dir",
        str(out_dir),
    ]
    flags = ["--epochs", "3", "--lr", "2e-2", "--batch-size", "4", "--grad-accum", "1", "--eval-every-steps", "2"]
    assert colab_canary.main(["--local-reference", *argv, *flags]) == 0
    rows = _read_jsonl(out_dir / colab_canary.METRICS_FILE)
    assert [row["event"] for row in rows] == [
        "baseline_eval",
        *["train_step", "train_step", "mid_eval"] * 3,
        "post_eval",
    ]
    steps = [row for row in rows if row["event"] == "train_step"]
    assert [row["step"] for row in steps] == list(range(1, 7))
    for row in steps:
        assert all(isinstance(row[key], float) and math.isfinite(row[key]) for key in TRAIN_STEP_KEYS)
        assert row["lr"] > 0.0 and row["tokens_per_s"] > 0.0 and 0.0 < row["padding_frac"] < 1.0
        assert row["optimizer_stepped"] is True and "peak_vram_gb" not in row
    assert [row["epoch"] for row in steps] == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    # The cosine schedule decays from the configured rate, one scheduler step per optimizer step.
    assert steps[0]["lr"] == pytest.approx(2e-2) and [row["lr"] for row in steps] == sorted(
        (row["lr"] for row in steps), reverse=True
    )
    mid = [row for row in rows if row["event"] == "mid_eval"]
    assert [row["step"] for row in mid] == [2, 4, 6]
    assert all({"top1_teacher_agreement", "mean_prob_regret"} <= set(row) for row in mid)
    # The last mid-training eval scores the very weights the saved adapter holds, in memory.
    post = rows[-1]
    assert post["step"] == 6 and rows[0]["step"] == 0
    for key in ("top1_teacher_agreement", "mean_prob_regret", "parse_success_rate"):
        assert mid[-1][key] == post[key]
    summary = json.loads((out_dir / colab_canary.SUMMARY_FILE).read_text())
    assert summary["metrics"] == str(out_dir / colab_canary.METRICS_FILE)
    assert post["top1_teacher_agreement"] == summary["trained"]["top1_teacher_agreement"]


def test_a_steps_loss_is_its_mean_per_token_across_accumulated_batches(tiny_model, tmp_path):
    replies = ["1", "22222", "3", "4444", "55", "6666666", "7", "888"]
    train = _write_jsonl(
        tmp_path / "sft.jsonl",
        [{"messages": [*_prompt(i), {"role": "assistant", "content": reply}]} for i, reply in enumerate(replies)],
    )
    evals = _write_jsonl(tmp_path / "eval.jsonl", [_eval_row(i, list(p)) for i, p in enumerate(TEACHER_PROBS)])
    argv = ["--model", str(tiny_model), "--train-data", str(train), "--eval-data", str(evals), "--loss", "ce"]
    argv += ["--out-dir", str(tmp_path / "out"), "--epochs", "1", "--seed", "3", "--skip-baseline-eval"]
    metrics_out = tmp_path / "elsewhere" / "run.jsonl"
    accumulated = ["--batch-size", "2", "--grad-accum", "2", "--metrics-out", str(metrics_out)]
    assert colab_canary.main(["--local-reference", *argv, *accumulated]) == 0
    steps = [row for row in _read_jsonl(metrics_out) if row["event"] == "train_step"]
    assert len(steps) == 2 and all(row["action_kl"] is None for row in steps)
    # LoRA starts with B = 0, so the first step's loss is the base model's on the first four shuffled rows.
    tokenizer = transformers.AutoTokenizer.from_pretrained(tiny_model)
    examples = build_ce_targets(_read_jsonl(train), tokenizer, max_prompt_length=512).examples
    generator = torch.Generator().manual_seed(3)
    order = torch.randperm(len(examples), generator=generator).tolist()
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model).eval()
    with torch.no_grad():
        chunks = bucketed_step_groups(examples, order, 2, 2, generator)[0]
        sums = [batch_loss_sums(model, collate_examples(chunk, pad_id=0, device="cpu")) for chunk in chunks]
    per_token = sum(float(s["loss_sum"]) for s in sums) / sum(int(s["terms"]) for s in sums)
    mean_of_means = sum(float(s["loss_sum"]) / int(s["terms"]) for s in sums) / 2
    assert abs(per_token - mean_of_means) > 1e-3
    assert steps[0]["loss"] == pytest.approx(per_token, rel=1e-5)
    chunk_lengths = [[len(ex.prompt_ids) + len(ex.reply_ids) for ex in chunk] for chunk in chunks]
    grid = sum(len(lens) * max(lens) for lens in chunk_lengths)
    assert steps[0]["padding_frac"] == pytest.approx(1.0 - sum(map(sum, chunk_lengths)) / grid)
    # The same four rows in one batch give the same gradient: accumulation weights each micro-batch by its tokens.
    whole_out = tmp_path / "whole.jsonl"
    assert (
        colab_canary.main(
            ["--local-reference", *argv, "--batch-size", "4", "--grad-accum", "1", "--metrics-out", str(whole_out)]
        )
        == 0
    )
    first = next(row for row in _read_jsonl(whole_out) if row["event"] == "train_step")
    assert first["loss"] == pytest.approx(steps[0]["loss"], rel=1e-5)
    assert first["grad_norm"] == pytest.approx(steps[0]["grad_norm"], rel=1e-4)


def test_a_float16_step_the_loss_scaler_skips_leaves_the_schedule_where_it_was(tiny_model, tmp_path, monkeypatch):
    # A scale this large overflows every float16 gradient, so the scaler skips each step and halves the scale.
    monkeypatch.setattr(torch.amp, "GradScaler", functools.partial(torch.amp.GradScaler, init_scale=2.0**60))
    train = _write_jsonl(
        tmp_path / "sft.jsonl",
        [{"messages": [*_prompt(i), {"role": "assistant", "content": str(i)}]} for i in range(4)],
    )
    config = SoftDistillConfig(
        model_name_or_path=str(tiny_model), loss_type="ce", torch_dtype="float16", epochs=1, batch_size=1, grad_accum=1
    )
    with MetricsLogger(tmp_path / "metrics.jsonl") as metrics:
        training = run_soft_distill(train, tmp_path / "out", config, halo_training=False, metrics_logger=metrics)
    steps = _read_jsonl(tmp_path / "metrics.jsonl")
    assert training["dtype"] == "float16" and len(steps) == 4 and training["adapter_delta"] == 0.0
    assert all(not row["optimizer_stepped"] and row["grad_norm"] is None for row in steps)
    assert [row["lr"] for row in steps] == [config.learning_rate] * 4


def test_canary_refuses_a_negative_eval_cadence(tiny_model, tmp_path):
    evals = _write_jsonl(tmp_path / "eval.jsonl", [_eval_row(0, [0.5, 0.5])])
    argv = ["--model", str(tiny_model), "--train-data", str(evals), "--eval-data", str(evals)]
    with pytest.raises(SystemExit):
        colab_canary.main(["--local-reference", *argv, "--out-dir", str(tmp_path), "--eval-every-steps", "-1"])


# --- The iterative GRPO loop's metrics, on the live engine ---


@live_engine
def test_iterative_dry_run_logs_evals_and_iterations_and_seeds_each_iteration_apart(tmp_path):
    config = REPO_ROOT / "spire_halo" / "training" / "grpo_inkling2_mini.yaml"
    argv = ["--policy", "mock", "--config", str(config), "--work-dir", str(tmp_path), "--dry-run-trainer"]
    argv += ["--num-states", "4", "--group-size", "3", "--iterations", "2", "--eval-seeds", "1", "--seed", "5"]
    assert iterative_grpo.main([*argv, "--report-to", "wandb"]) == 0
    rows = _read_jsonl(tmp_path / iterative_grpo.METRICS_FILE)
    assert [row["event"] for row in rows] == ["baseline_eval", "iteration", "iteration", "post_update_eval"]
    assert [row["step"] for row in rows] == [0, 1, 2, 2]
    for row in (rows[0], rows[-1]):
        assert row["eval_s"] > 0.0 and row["combats"] == 1 and "per_seed" not in row
    summary = json.loads((tmp_path / iterative_grpo.RUN_SUMMARY_FILE).read_text())
    for iteration, (row, record) in enumerate(zip(rows[1:3], summary["iterations"], strict=True), start=1):
        assert row["rollout_s"] > 0.0 and row["train_s"] > 0.0 and row["merge_s"] == 0.0
        assert row["steps"] == record["global_step"] == row["non_degenerate_groups"] > 0
        assert row["groups"] == 4 and row["final_loss"] == record["losses"][-1]
        assert row["adapter_delta"] == record["adapter_delta"] > 0.0
        assert row["train_seed"] == record["train_seed"] == 5 + iteration
        iteration_config = yaml.safe_load((tmp_path / f"iter_{iteration}" / "iter_config.yaml").read_text())
        assert iteration_config["seed"] == 5 + iteration and iteration_config["report_to"] == "wandb"
        adapter_config = json.loads((Path(record["adapter_dir"]) / "adapter_config.json").read_text())
        assert adapter_config["seed"] == 5 + iteration
    assert summary["settings"]["config_overrides"] == {"report_to": "wandb"}
