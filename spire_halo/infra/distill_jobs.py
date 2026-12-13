"""The Modal distillation and full-run eval jobs' argv (soft-KL LoRA distillation on exported teacher rows, live A10
runs from Neow), the staged dataset layout distillation reads, and the commands that launch it.

Like `jobs.py`'s builders, each validates its settings and returns the arguments after `python`, so a bad setting
fails before any container starts."""

from pathlib import Path, PurePosixPath
from typing import get_args

from spire_halo.infra.jobs import (
    DEFAULT_POLICY_MODEL,
    GPU_ENV,
    GPU_MEMORY_GB,
    MODEL_MIN_TRAIN_MEMORY_GB,
    build_hf_policy_args,
    require_positive_counts,
)
from spire_halo.scripts.export_teacher_data import EVAL_FILE, GRPO_FILE, KL_FILE, SFT_FILE
from spire_halo.scripts.poc1_combat import SUMMARY_FILE
from spire_halo.training.soft_distill import LossType

# An assembled dataset's layout: merged training rows, one directory per eval split and their union, on the runs
# Volume under DATASETS_DIR/<name>/.
TRAIN_FILES = {name: f"train_{name}" for name in (KL_FILE, GRPO_FILE, SFT_FILE)}
COMBINED_EVAL_DIR = "eval_all"
DATASET_MANIFEST_FILE = "dataset_manifest.json"
DATASETS_DIR = "datasets"
DEFAULT_DATASET_NAME = "a10_full_v1"
DEFAULT_DISTILL_TRAIN_DATA = f"{DATASETS_DIR}/{DEFAULT_DATASET_NAME}/{TRAIN_FILES[KL_FILE]}"
DEFAULT_DISTILL_EVAL_DATA = f"{DATASETS_DIR}/{DEFAULT_DATASET_NAME}/{COMBINED_EVAL_DIR}/{EVAL_FILE}"
# Attention and MLP projections: the canary's attention-only default leaves the MLP, where most of a policy shift
# lands, frozen.
DEFAULT_DISTILL_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# The models a staged dataset's printed launch commands distill: Gemma 4 E2B, Inkling-2-Mini and Gemma 4 E4B.
LAUNCH_MODELS = ("google/gemma-4-E2B-it", DEFAULT_POLICY_MODEL, "google/gemma-4-E4B-it")
DEFAULT_FULL_RUN_SEED_PREFIX = "EVAL_RUN_A10"
# Seed prefixes the training splits draw from; a full-run eval on one would score runs the policy trained on.
TRAIN_SEED_PREFIXES = ("TRAIN_", "RUN_TRAIN")
MAX_ASCENSION = 10
# A run stops after this act; None plays through the Act 3 boss.
FULL_RUN_STOP_ACTS = (None, 0, 1, 2)


def build_distill_args(
    *,
    model: str,
    train_data: PurePosixPath | Path,
    eval_data: PurePosixPath | Path,
    out_dir: PurePosixPath | Path,
    resume: str | Path | None = None,
    loss: str = "kl",
    epochs: int = 2,
    learning_rate: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 4,
    eval_batch_size: int = 16,
    lora_r: int = 16,
    lora_alpha: int | None = None,
    lora_targets: tuple[str, ...] = DEFAULT_DISTILL_LORA_TARGETS,
    action_loss_weight: float = 3.0,
    entropy_weight_alpha: float = 0.0,
    eval_every_steps: int = 250,
    skip_dataset_loss: bool = True,
    skip_baseline_eval: bool = False,
    constrain_legal_actions: bool = True,
    pad_token: str | None = None,
    seed: int = 42,
    wandb_project: str | None = None,
    wandb_run_name: str | None = None,
) -> list[str]:
    """The colab canary on the job's GPU: score `model` on `eval_data`, LoRA-distill it on `train_data`, score again.

    `lora_alpha` None leaves the canary's twice `lora_r`; `entropy_weight_alpha` 0 passes no flag, so the argv also
    parses with a canary that predates the flag.
    """
    if not model:
        raise ValueError("distillation needs a model")
    if loss not in get_args(LossType):
        raise ValueError(f"loss must be one of {get_args(LossType)}, got {loss!r}")
    require_positive_counts(
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        eval_batch_size=eval_batch_size,
        lora_r=lora_r,
        lora_alpha=2 * lora_r if lora_alpha is None else lora_alpha,
    )
    targets = [target.strip() for target in lora_targets]
    if not targets or not all(targets) or any("," in target for target in targets):
        raise ValueError(f"lora_targets must name one or more modules without commas, got {lora_targets!r}")
    if not (learning_rate > 0.0 and action_loss_weight > 0.0):
        raise ValueError(
            f"need learning_rate > 0 and action_loss_weight > 0, got {learning_rate} and {action_loss_weight}"
        )
    if entropy_weight_alpha < 0.0 or eval_every_steps < 0:
        raise ValueError(
            f"need entropy_weight_alpha >= 0 and eval_every_steps >= 0, got {entropy_weight_alpha} "
            f"and {eval_every_steps}"
        )
    args = ["-m", "spire_halo.scripts.colab_canary", "--halo", "--model", model]
    args += ["--train-data", str(train_data), "--eval-data", str(eval_data), "--out-dir", str(out_dir)]
    if resume:
        args += ["--resume", str(resume)]
    args += ["--loss", loss, "--epochs", str(epochs), "--lr", repr(learning_rate)]
    args += [
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--eval-batch-size",
        str(eval_batch_size),
    ]
    args += ["--lora-r", str(lora_r), "--lora-targets", ",".join(targets)]
    args += ["--lora-alpha", str(lora_alpha)] if lora_alpha is not None else []
    args += ["--action-loss-weight", repr(action_loss_weight)]
    args += ["--entropy-weight-alpha", repr(entropy_weight_alpha)] if entropy_weight_alpha > 0.0 else []
    args += ["--eval-every-steps", str(eval_every_steps), "--seed", str(seed)]
    args += ["--skip-dataset-loss"] if skip_dataset_loss else []
    args += ["--skip-baseline-eval"] if skip_baseline_eval else []
    args += ["--constrain-legal-actions"] if constrain_legal_actions else []
    args += ["--pad-token", pad_token] if pad_token is not None else []
    args += ["--wandb-project", wandb_project] if wandb_project else []
    return args + (["--wandb-run-name", wandb_run_name] if wandb_run_name else [])


def build_distill_commands(name: str, train_file: str = TRAIN_FILES[KL_FILE]) -> list[str]:
    """The `soft_distill_gpu` launch on `train_file` of the dataset `name` for each of LAUNCH_MODELS, on the smallest
    GPU it fits."""
    data = f"--train-data {DATASETS_DIR}/{name}/{train_file} "
    data += f"--eval-data {DATASETS_DIR}/{name}/{COMBINED_EVAL_DIR}/{EVAL_FILE}"
    commands = []
    for model in LAUNCH_MODELS:
        needed = MODEL_MIN_TRAIN_MEMORY_GB.get(model, 0)
        gpu = min((memory, name) for name, memory in GPU_MEMORY_GB.items() if memory >= needed)[1]
        commands.append(
            f"{GPU_ENV}={gpu} modal run -m spire_halo.infra.modal_app::soft_distill_gpu --model {model} {data}"
        )
    return commands


def build_full_run_eval_args(
    *,
    model: str,
    out_dir: PurePosixPath | Path,
    adapter_path: PurePosixPath | Path | None = None,
    pad_token: str | None = None,
    prompt_mode: str = "compact",
    ascension: int = 10,
    num_runs: int = 16,
    stop_after_act: int | None = None,
    seed_prefix: str = DEFAULT_FULL_RUN_SEED_PREFIX,
    constrain_legal_actions: bool = True,
    batch_size: int = 4,
) -> list[str]:
    """`num_runs` live runs of `model` (with `adapter_path` loaded) from Neow at `ascension`, seeded
    `<seed_prefix>_<index>`, to the Act 3 boss or the end of `stop_after_act`.

    Raises ValueError on a seed prefix a training split draws from.
    """
    require_positive_counts(num_runs=num_runs, batch_size=batch_size)
    if not 0 <= ascension <= MAX_ASCENSION:
        raise ValueError(f"ascension must be in 0..{MAX_ASCENSION}, got {ascension}")
    if stop_after_act not in FULL_RUN_STOP_ACTS:
        raise ValueError(f"stop_after_act must be one of {FULL_RUN_STOP_ACTS}, got {stop_after_act!r}")
    if not seed_prefix or seed_prefix.startswith(TRAIN_SEED_PREFIXES):
        raise ValueError(f"seed_prefix must be a held-out prefix, not empty or one of {TRAIN_SEED_PREFIXES}*")
    args = [
        "-m",
        "spire_halo.evaluation.run_benchmark",
        *build_hf_policy_args(model, prompt_mode, pad_token, constrain_legal_actions),
        "--ascension",
        str(ascension),
        "--num-runs",
        str(num_runs),
        "--seed-prefix",
        seed_prefix,
        "--out",
        str(PurePosixPath(out_dir) / SUMMARY_FILE),
        "--batch-size",
        str(batch_size),
    ]
    args += ["--stop-after-act", str(stop_after_act)] if stop_after_act is not None else []
    return args + (["--adapter", str(adapter_path)] if adapter_path is not None else [])
