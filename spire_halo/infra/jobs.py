"""What a spire_halo Modal job runs: the GPU and its Halo 1.3.1 image, the container's environment and each job's argv.

Each `build_*_args` validates its settings and returns the arguments after `python`, so a bad setting fails before
any container starts and the argv is testable without Modal.
"""

from pathlib import Path, PurePosixPath
from typing import get_args

import yaml

from spire_halo.env.prompts import PromptMode
from spire_halo.env.rewards import DEFAULT_REWARD_PRESET, REWARD_PRESETS
from spire_halo.evaluation.seeds import Split, get_combat_specs
from spire_halo.infra.bundle import DEFAULT_REMOTE_DOTNET_BIN, DEFAULT_REMOTE_STS2_ROOT, remote_sts2_env
from spire_halo.scripts.poc1_combat import SUMMARY_FILE, TRAJECTORIES_FILE
from spire_halo.training.halo_runner import REPO_ROOT
from spire_halo.training.rollout_collector import Grouping, validate_collection_settings

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
# Modal `gpu=` value -> the Halo image built for its architecture, and its memory per GPU (human-docs/modal.md).
GPU_IMAGE_MAP = {"H200": HALO_HOPPER_IMAGE, "H100": HALO_HOPPER_IMAGE, "B200": HALO_BLACKWELL_IMAGE}
GPU_MEMORY_GB = {"H200": 141, "H100": 80, "B200": 180}
GPU_ENV = "SPIRE_MODAL_GPU"
DEFAULT_GPU = "H200"
HF_SECRET_ENV = "SPIRE_MODAL_HF_SECRET"
DEFAULT_HF_SECRET = "huggingface-secret"

DEFAULT_MODAL_RUNS_VOLUME = "halo-runs"
RUNS_MOUNT = PurePosixPath("/mnt/halo")
RUNS_SUBDIRS = ("hf/datasets", "tmp")
# Halo 1.3.1 lives at /workspace in the image; spire_halo is mounted beside it.
REMOTE_WORKSPACE = PurePosixPath("/workspace")
REMOTE_PACKAGE_DIR = REMOTE_WORKSPACE / "spire_halo"
PACKAGE_IGNORE = ("**/__pycache__", "**/*.pyc", "**/.pytest_cache")
# The image builder's steps: the .NET 9 runtime the headless engine runs on, and its ICU (Ubuntu 24.04's libicu74).
DOTNET_INSTALL_COMMANDS = (
    "apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libicu74 "
    "&& rm -rf /var/lib/apt/lists/*",
    "curl -sSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh "
    f"&& bash /tmp/dotnet-install.sh --channel 9.0 --runtime dotnet --install-dir {PurePosixPath(DEFAULT_REMOTE_DOTNET_BIN).parent} "
    "&& rm /tmp/dotnet-install.sh",
    f"{DEFAULT_REMOTE_DOTNET_BIN} --list-runtimes",
)

TRAINING_CONFIG_DIR = Path(__file__).resolve().parents[1] / "training"
# Repo-relative, as the jobs run from REMOTE_WORKSPACE.
DEFAULT_GRPO_CONFIG = "spire_halo/training/grpo_inkling2_mini.yaml"
DEFAULT_POLICY_MODEL = "thinkingmachines/Inkling-2-Mini"
# The GPU memory a model's one-GPU LoRA training config needs; Inkling-2-Mini's BF16 EP1 run outgrows 80 GB.
MODEL_MIN_TRAIN_MEMORY_GB = {DEFAULT_POLICY_MODEL: 96}


def resolve_gpu(value: str | None) -> str:
    """Return the Modal GPU `value` names (default `DEFAULT_GPU`); raises ValueError on one with no Halo image."""
    gpu = value or DEFAULT_GPU
    if gpu not in GPU_IMAGE_MAP:
        raise ValueError(f"{GPU_ENV} must be one of {sorted(GPU_IMAGE_MAP)}, got {gpu!r}")
    return gpu


def get_config_model(config: str) -> str:
    """The `model_name_or_path` of the training config at `config` (repo-relative or absolute)."""
    return yaml.safe_load((REPO_ROOT / config).read_text(encoding="utf-8"))["model_name_or_path"]


def reject_undersized_training_gpu(model: str, gpu: str) -> None:
    """Raise ValueError when `gpu` has less memory than training `model` needs (`MODEL_MIN_TRAIN_MEMORY_GB`)."""
    needed = MODEL_MIN_TRAIN_MEMORY_GB.get(model, 0)
    if GPU_MEMORY_GB[gpu] < needed:
        fitting = sorted(name for name, memory in GPU_MEMORY_GB.items() if memory >= needed)
        raise ValueError(
            f"training {model} needs {needed} GB of GPU memory and {gpu} has {GPU_MEMORY_GB[gpu]} GB; "
            f"set {GPU_ENV} to one of {fitting}"
        )


def build_image_env(gpu: str, *, sts2_mount_root: str = DEFAULT_REMOTE_STS2_ROOT) -> dict[str, str]:
    """The container environment: human-docs/modal.md's Halo settings, the engine's bundle paths and the GPU choice."""
    return {
        "PYTHONPATH": str(REMOTE_WORKSPACE),
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": str(RUNS_MOUNT / "hf"),
        "HF_DATASETS_CACHE": str(RUNS_MOUNT / "hf/datasets"),
        "TMPDIR": str(RUNS_MOUNT / "tmp"),
        "HALO_DATA_ROOT": str(RUNS_MOUNT),
        # The container imports the app again; this keeps its GPU, and so its image, the one the launch chose.
        GPU_ENV: resolve_gpu(gpu),
        **remote_sts2_env(sts2_mount_root),
    }


def find_model_pad_token(model: str, *, config_dir: Path = TRAINING_CONFIG_DIR) -> str | None:
    """The `pad_token` the spire_halo training configs of `model` set, or None when none sets one.

    Raises ValueError when two configs of `model` set different pad tokens.
    """
    tokens = set()
    for path in sorted(config_dir.glob("*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if config.get("model_name_or_path") == model and config.get("pad_token") is not None:
            tokens.add(config["pad_token"])
    if len(tokens) > 1:
        raise ValueError(f"the training configs of {model} set different pad tokens: {sorted(tokens)}")
    return next(iter(tokens), None)


def _require_prompt_mode(prompt_mode: str) -> None:
    if prompt_mode not in get_args(PromptMode):
        raise ValueError(f"prompt_mode must be one of {get_args(PromptMode)}, got {prompt_mode!r}")


def _require_reward_preset(reward_preset: str) -> None:
    if reward_preset not in REWARD_PRESETS:
        raise ValueError(f"reward_preset must be one of {sorted(REWARD_PRESETS)}, got {reward_preset!r}")


def require_positive_counts(**counts: int) -> None:
    """Raise ValueError naming every count below 1."""
    if bad := {name: value for name, value in counts.items() if value < 1}:
        raise ValueError(f"need every count at least 1, got {bad}")


def build_hf_policy_args(
    model: str, prompt_mode: str, pad_token: str | None, constrain_legal_actions: bool
) -> list[str]:
    """The `add_policy_arguments` flags of the hf policy on `model`; raises ValueError on a bad mode or no model."""
    _require_prompt_mode(prompt_mode)
    if not model:
        raise ValueError("the hf policy needs a model")
    args = ["--policy", "hf", "--model", model, "--prompt-mode", prompt_mode]
    args += ["--pad-token", pad_token] if pad_token is not None else []
    return args + (["--constrain-legal-actions"] if constrain_legal_actions else [])


def build_smoke_args(*, num_combats: int, out: PurePosixPath | Path) -> list[str]:
    """POC 0 on the bundle: random-policy combats with the determinism, snapshot and leak checks."""
    require_positive_counts(num_combats=num_combats)
    return ["-m", "spire_halo.scripts.smoke_test", "--num-combats", str(num_combats), "--out", str(out)]


def build_poc1_args(
    *,
    model: str,
    out_dir: PurePosixPath | Path,
    prompt_mode: str = "compact",
    seed: int = 42,
    encounter: str = "weak",
    num_combats: int = 1,
    pad_token: str | None = None,
    constrain_legal_actions: bool = False,
) -> list[str]:
    """POC 1: `model` plays `num_combats` Ironclad combats from combat seed `seed` with per-decision logs."""
    require_positive_counts(num_combats=num_combats)
    return [
        "-m",
        "spire_halo.scripts.poc1_combat",
        *build_hf_policy_args(model, prompt_mode, pad_token, constrain_legal_actions),
        "--combat-seed",
        str(seed),
        "--num-combats",
        str(num_combats),
        "--encounter",
        encounter,
        "--out-dir",
        str(out_dir),
    ]


def build_poc2_args(
    *,
    work_dir: PurePosixPath | Path,
    config: str = DEFAULT_GRPO_CONFIG,
    prompt_mode: str = "compact",
    num_states: int = 16,
    group_size: int = 4,
    grouping: Grouping = "root",
    branch_points: int = 2,
    iterations: int = 2,
    eval_seeds: int = 8,
    seed: int = 0,
    learning_rate: float | None = None,
    constrain_legal_actions: bool = False,
    batch_size: int = 1,
    reward_preset: str = DEFAULT_REWARD_PRESET,
    fresh_train_seeds: bool = False,
    report_to: str | None = None,
) -> list[str]:
    """POC 2: iterative offline GRPO with the hf policy the config trains; `learning_rate` and `report_to` (e.g.
    `wandb`) override the config's."""
    _require_prompt_mode(prompt_mode)
    require_positive_counts(num_states=num_states, iterations=iterations, eval_seeds=eval_seeds)
    validate_collection_settings(grouping, group_size, branch_points, 1, batch_size)
    _require_reward_preset(reward_preset)
    if learning_rate is not None and not learning_rate > 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    args = [
        "-m",
        "spire_halo.training.iterative_grpo",
        "--policy",
        "hf",
        "--config",
        config,
        "--work-dir",
        str(work_dir),
        "--prompt-mode",
        prompt_mode,
        "--num-states",
        str(num_states),
        "--group-size",
        str(group_size),
        "--grouping",
        grouping,
        "--branch-points",
        str(branch_points),
        "--iterations",
        str(iterations),
        "--eval-seeds",
        str(eval_seeds),
        "--seed",
        str(seed),
        "--batch-size",
        str(batch_size),
        "--reward-preset",
        reward_preset,
    ]
    args += ["--learning-rate", repr(learning_rate)] if learning_rate is not None else []
    args += ["--fresh-train-seeds"] if fresh_train_seeds else []
    args += ["--report-to", report_to] if report_to else []
    return args + (["--constrain-legal-actions"] if constrain_legal_actions else [])


def build_eval_args(
    *,
    model: str,
    out_dir: PurePosixPath | Path,
    adapter_path: PurePosixPath | Path | None = None,
    prompt_mode: str = "compact",
    split: Split = "eval",
    num_seeds: int = 16,
    pad_token: str | None = None,
    constrain_legal_actions: bool = False,
    batch_size: int = 1,
    reward_preset: str = DEFAULT_REWARD_PRESET,
) -> list[str]:
    """The held-out benchmark of `model`, with `adapter_path` loaded when given, at temperature 0."""
    count = len(get_combat_specs(split))
    if not 1 <= num_seeds <= count:
        raise ValueError(f"num_seeds must be in 1..{count} for split {split!r}, got {num_seeds}")
    require_positive_counts(batch_size=batch_size)
    _require_reward_preset(reward_preset)
    args = [
        "-m",
        "spire_halo.evaluation.benchmark",
        *build_hf_policy_args(model, prompt_mode, pad_token, constrain_legal_actions),
        "--split",
        split,
        "--num-seeds",
        str(num_seeds),
        "--out",
        str(PurePosixPath(out_dir) / SUMMARY_FILE),
        "--trajectories-out",
        str(PurePosixPath(out_dir) / TRAJECTORIES_FILE),
        "--batch-size",
        str(batch_size),
        "--reward-preset",
        reward_preset,
    ]
    return args + (["--adapter", str(adapter_path)] if adapter_path is not None else [])
