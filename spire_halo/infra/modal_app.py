"""The Modal app on Halo 1.3.1's image: a CPU check of the engine bundle, POC 1, POC 2, the held-out eval, soft-KL
distillation on a staged dataset and the live full-run A10 eval.

Stage the game (`stage_modal_game --upload`) and a dataset (`stage_modal_dataset --upload`), then from the repo root:
`SPIRE_MODAL_GPU=H200 modal run -m spire_halo.infra.modal_app::soft_distill_gpu`. Outputs land on the `halo-runs`
Volume under smoke/, poc1/, poc2/, eval/, distill/ and eval_run/, one directory per run."""

import json
import os
import secrets
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal

from spire_halo.env.rewards import DEFAULT_REWARD_PRESET
from spire_halo.infra.bundle import DEFAULT_MODAL_GAME_VOLUME, DEFAULT_REMOTE_STS2_ROOT, verify_bundle
from spire_halo.infra.distill_jobs import (
    DEFAULT_DISTILL_EVAL_DATA,
    DEFAULT_DISTILL_TRAIN_DATA,
    DEFAULT_FULL_RUN_SEED_PREFIX,
    build_distill_args,
    build_full_run_eval_args,
)
from spire_halo.infra.jobs import (
    DEFAULT_GRPO_CONFIG,
    DEFAULT_HF_SECRET,
    DEFAULT_MODAL_RUNS_VOLUME,
    DEFAULT_POLICY_MODEL,
    DOTNET_INSTALL_COMMANDS,
    GPU_ENV,
    GPU_IMAGE_MAP,
    HF_SECRET_ENV,
    PACKAGE_IGNORE,
    REMOTE_PACKAGE_DIR,
    REMOTE_WORKSPACE,
    RUNS_MOUNT,
    RUNS_SUBDIRS,
    build_eval_args,
    build_image_env,
    build_poc1_args,
    build_poc2_args,
    build_smoke_args,
    find_model_pad_token,
    get_config_model,
    reject_undersized_training_gpu,
    resolve_gpu,
)
from spire_halo.scripts.colab_canary import SUMMARY_FILE as CANARY_SUMMARY_FILE
from spire_halo.scripts.poc1_combat import SUMMARY_FILE
from spire_halo.training.iterative_grpo import RUN_SUMMARY_FILE

GPU = resolve_gpu(os.environ.get(GPU_ENV))
# An empty name attaches no secret, for public models.
HF_SECRET = os.environ.get(HF_SECRET_ENV, DEFAULT_HF_SECRET)
LOCAL_PACKAGE_DIR = Path(__file__).resolve().parents[1]
RUNS_ROOT = Path(RUNS_MOUNT)
STS2_ROOT = Path(DEFAULT_REMOTE_STS2_ROOT)
SMOKE_TIMEOUT_S = 20 * 60
POC1_TIMEOUT_S = 60 * 60
POC2_TIMEOUT_S = 8 * 3600
EVAL_TIMEOUT_S = 2 * 3600
FULL_RUN_EVAL_TIMEOUT_S = 8 * 3600
# A GPU job's host reservation: Modal's default leaves too little RAM to load a checkpoint or merge an adapter.
GPU_JOB_CPUS = 8.0
GPU_JOB_MEMORY_MIB = 64 * 1024

app = modal.App("spire-halo")
image = (
    modal.Image.from_registry(GPU_IMAGE_MAP[GPU])
    .entrypoint([])
    .run_commands(*DOTNET_INSTALL_COMMANDS)
    .env(build_image_env(GPU))
    .add_local_dir(LOCAL_PACKAGE_DIR, remote_path=str(REMOTE_PACKAGE_DIR), ignore=list(PACKAGE_IGNORE))
)
runs_volume = modal.Volume.from_name(DEFAULT_MODAL_RUNS_VOLUME, create_if_missing=True, version=2)
# Uploaded by stage_modal_game; never created here, so a missing upload fails at launch.
game_volume = modal.Volume.from_name(DEFAULT_MODAL_GAME_VOLUME, version=2)
VOLUMES = {str(RUNS_MOUNT): runs_volume, DEFAULT_REMOTE_STS2_ROOT: game_volume.read_only()}
SECRETS = [modal.Secret.from_name(HF_SECRET)] if HF_SECRET else []
# A GPU job's parameters are its builder's settings: `locals()` forwards them, with the ones the job resolves replaced.
GPU_JOB = {
    "image": image,
    "gpu": GPU,
    "cpu": GPU_JOB_CPUS,
    "memory": GPU_JOB_MEMORY_MIB,
    "volumes": VOLUMES,
    "secrets": SECRETS,
}
# Distillation reads exported rows only, so it mounts no game.
DISTILL_VOLUMES = {str(RUNS_MOUNT): runs_volume}


def _job_dir(kind: str) -> Path:
    """A new run directory: the UTC start time and a random suffix, so two jobs started in one second never share it."""
    return RUNS_ROOT / kind / f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{secrets.token_hex(3)}"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_on_runs_volume(path: str, what: str, *, directory: bool) -> Path:
    """`path` on the runs Volume (absolute or relative to it); raises FileNotFoundError when nothing is there."""
    found = RUNS_ROOT / path
    if not (found.is_dir() if directory else found.is_file()):
        raise FileNotFoundError(f"no {what} at {found} on the {DEFAULT_MODAL_RUNS_VOLUME} Volume")
    return found


def _run_adapter_eval(kind: str, build: Callable[..., list[str]], settings: dict[str, Any]) -> dict[str, Any]:
    """Run `build`'s eval of the settings' model, with their `adapter_path` on the runs Volume (absolute or relative to
    it) loaded, into a new `kind` directory; returns its summary. An empty pad token takes the training configs'."""
    runs_volume.reload()
    path, out_dir = settings["adapter_path"], _job_dir(kind)
    adapter = _require_on_runs_volume(path, "adapter directory", directory=True) if path else None
    pad_token = settings["pad_token"] or find_model_pad_token(settings["model"])
    _run_job(build(**settings | {"out_dir": out_dir, "adapter_path": adapter, "pad_token": pad_token}))
    return _read_json(out_dir / SUMMARY_FILE)


def _run_job(args: list[str], *, require_game_bundle: bool = True) -> dict[str, Any] | None:
    """Reload the runs Volume, check the game bundle when the job plays, and run `python <args>`; commits the runs
    Volume either way.

    Returns the bundle's manifest (None without the bundle); raises CalledProcessError when the job exits non-zero.
    """
    runs_volume.reload()
    manifest = verify_bundle(STS2_ROOT, expected_arch="x64") if require_game_bundle else None
    for subdir in RUNS_SUBDIRS:
        (RUNS_ROOT / subdir).mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([sys.executable, *args], cwd=REMOTE_WORKSPACE, check=True)
    finally:
        runs_volume.commit()
    return manifest


@app.function(image=image, cpu=2.0, volumes=VOLUMES, timeout=SMOKE_TIMEOUT_S)
def smoke_engine_cpu(num_combats: int = 5) -> dict[str, Any]:
    """POC 0 on Linux x64 with no GPU: random-policy combats with the determinism, snapshot and leak checks."""
    out = _job_dir("smoke") / "trajectories.jsonl"
    manifest = _run_job(build_smoke_args(num_combats=num_combats, out=out))
    return {"game_version": manifest["game_version"], "num_combats": num_combats, "trajectories": str(out)}


@app.function(**GPU_JOB, timeout=POC1_TIMEOUT_S)
def poc1_single_combat(
    model: str = DEFAULT_POLICY_MODEL,
    prompt_mode: str = "compact",
    seed: int = 42,
    encounter: str = "weak",
    num_combats: int = 1,
    constrain_legal_actions: bool = False,
) -> dict[str, Any]:
    """POC 1: the base model plays `num_combats` combats from combat seed `seed`; returns their summary."""
    settings = locals() | {"pad_token": find_model_pad_token(model), "out_dir": _job_dir("poc1")}
    _run_job(build_poc1_args(**settings))
    return _read_json(settings["out_dir"] / SUMMARY_FILE)


@app.function(**GPU_JOB, timeout=POC2_TIMEOUT_S)
def poc2_tiny_grpo(
    config: str = DEFAULT_GRPO_CONFIG,
    prompt_mode: str = "compact",
    num_states: int = 16,
    group_size: int = 4,
    grouping: str = "root",
    branch_points: int = 2,
    iterations: int = 2,
    eval_seeds: int = 8,
    learning_rate: float = 0.0,
    constrain_legal_actions: bool = False,
    batch_size: int = 1,
    reward_preset: str = DEFAULT_REWARD_PRESET,
    fresh_train_seeds: bool = False,
    report_to: str = "",
) -> dict[str, Any]:
    """POC 2: iterative offline GRPO with the config's model; returns its run summary.

    `learning_rate` 0 keeps the config's; a positive value overrides it in every iteration, as a non-empty
    `report_to` (e.g. `wandb`, which needs a W&B key in the job's secrets) overrides the config's. `batch_size` combats
    decode together in rollouts and evals. Raises ValueError, before any download, on a GPU too small to train on.
    """
    settings = locals() | {"learning_rate": learning_rate or None, "report_to": report_to or None}
    reject_undersized_training_gpu(get_config_model(config), GPU)
    work_dir = _job_dir("poc2")
    _run_job(build_poc2_args(work_dir=work_dir, **settings))
    return _read_json(work_dir / RUN_SUMMARY_FILE)


@app.function(**GPU_JOB, timeout=EVAL_TIMEOUT_S)
def eval_checkpoint(
    model: str = DEFAULT_POLICY_MODEL,
    adapter_path: str = "",
    pad_token: str = "",
    prompt_mode: str = "compact",
    split: str = "eval",
    num_seeds: int = 16,
    constrain_legal_actions: bool = False,
    batch_size: int = 1,
    reward_preset: str = DEFAULT_REWARD_PRESET,
) -> dict[str, Any]:
    """The held-out benchmark of `model` with `adapter_path` loaded; returns its summary.

    POC 2 trains iteration k >= 2's adapter on `iter_<k>/merged_base`, kept for the last iteration only, so pass that
    as `model`.
    """
    return _run_adapter_eval("eval", build_eval_args, locals())


@app.function(**GPU_JOB | {"volumes": DISTILL_VOLUMES}, timeout=POC2_TIMEOUT_S)
def soft_distill_gpu(
    model: str = DEFAULT_POLICY_MODEL,
    train_data: str = DEFAULT_DISTILL_TRAIN_DATA,
    loss: str = "kl",
    resume: str = "",
    eval_data: str = DEFAULT_DISTILL_EVAL_DATA,
    pad_token: str = "",
    epochs: int = 2,
    learning_rate: float = 2e-4,
    batch_size: int = 4,
    grad_accum: int = 4,
    lora_r: int = 16,
    action_loss_weight: float = 3.0,
    entropy_weight_alpha: float = 0.0,
    eval_every_steps: int = 250,
    skip_baseline_eval: bool = False,
    constrain_legal_actions: bool = True,
    seed: int = 42,
    wandb_project: str = "",
    wandb_run_name: str = "",
) -> dict[str, Any]:
    """Soft-KL or hard-label CE LoRA distillation of `model` on a staged dataset, scored before and after; returns the canary summary.

    `train_data` and `eval_data` are on the runs Volume (absolute or relative to it); an empty `pad_token` takes the
    training configs' for `model`; the settings it does not take keep `build_distill_args`'s. Mounts no game bundle.
    Raises ValueError, before any download, on a GPU too small to train on.
    """
    settings = dict(locals())
    reject_undersized_training_gpu(model, GPU)
    runs_volume.reload()
    out_dir = _job_dir("distill")
    resolved = {
        "resume": _require_on_runs_volume(resume, "checkpoint", directory=True) if resume else None,
        "train_data": _require_on_runs_volume(train_data, "train_data file", directory=False),
        "eval_data": _require_on_runs_volume(eval_data, "eval_data file", directory=False),
        "out_dir": out_dir,
        "pad_token": pad_token or find_model_pad_token(model),
        "wandb_project": wandb_project or None,
        "wandb_run_name": wandb_run_name or None,
    }
    _run_job(build_distill_args(**settings | resolved), require_game_bundle=False)
    return _read_json(out_dir / CANARY_SUMMARY_FILE)


@app.function(**GPU_JOB, timeout=FULL_RUN_EVAL_TIMEOUT_S)
def eval_full_run_gpu(
    model: str = DEFAULT_POLICY_MODEL,
    adapter_path: str = "",
    pad_token: str = "",
    prompt_mode: str = "compact",
    ascension: int = 10,
    num_runs: int = 16,
    stop_after_act: int = -1,
    seed_prefix: str = DEFAULT_FULL_RUN_SEED_PREFIX,
    constrain_legal_actions: bool = True,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Live full runs of `model` with `adapter_path` loaded (e.g. a distill job's adapter), from Neow at `ascension`;
    returns their summary. A negative `stop_after_act` plays through the Act 3 boss."""
    settings = locals() | {"stop_after_act": None if stop_after_act < 0 else stop_after_act}
    return _run_adapter_eval("eval_run", build_full_run_eval_args, settings)


@app.local_entrypoint()
def main(job: str = "smoke") -> None:
    """Run one job with its defaults (smoke, poc1, poc2, eval, distill or eval_run) and print its result as JSON."""
    jobs = {
        "smoke": smoke_engine_cpu,
        "poc1": poc1_single_combat,
        "poc2": poc2_tiny_grpo,
        "eval": eval_checkpoint,
        "distill": soft_distill_gpu,
        "eval_run": eval_full_run_gpu,
    }
    if job not in jobs:
        raise SystemExit(f"--job must be one of {sorted(jobs)}, got {job!r}")
    if job == "poc2":
        reject_undersized_training_gpu(get_config_model(DEFAULT_GRPO_CONFIG), GPU)
    if job == "distill":
        reject_undersized_training_gpu(DEFAULT_POLICY_MODEL, GPU)
    sys.stdout.write(json.dumps(jobs[job].remote(), indent=2) + "\n")
