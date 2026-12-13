"""Halo's side of the loop: each iteration's config, the stock offline GRPO run, the adapter merge, and a CPU stand-in.

Halo only runs inside its image; `run_dry_run_trainer` mirrors its row checks and z-norm step on the CPU, writing
the same checkpoint layout, so the loop runs end to end without it.
"""

import hashlib
import json
import logging
import shutil
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from spire_halo.training.checkpoints import (
    DRY_RUN_ADAPTER_FILE,
    TRAINER_STATE_FILE,
    find_latest_checkpoint,
    verify_adapter_checkpoint_delta,
    verify_merged_base,
    verify_trainer_state,
)
from spire_halo.training.grpo_groups import OfflineGRPOGroup
from spire_halo.training.rollout_collector import RolloutBatchSummary
from spire_halo.training.telemetry import PhaseTimer

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFLINE_GRPO_SCRIPT = Path("scripts/training/grpo/offline.py")
MERGE_ADAPTER_SCRIPT = Path("scripts/after_training/merge_peft_adapters.py")
# An iteration's copy of the previous adapter merged into its base, the model it trains on.
MERGED_BASE_DIR = "merged_base"
# Halo's z-norm (halo/trainers/grpo/objective/advantages.py): sample std plus STD_EPS, then clipped to +-10.
Z_NORM_STD_EPS = 1e-4
ADVANTAGE_CLIP = 10.0
# A dataset with no test split gets its first this many rows as one (halo/data/sources/corpus.py), and Halo raises when
# drop_degenerate_groups empties that split.
HALO_PLACEHOLDER_TEST_ROWS = 100
# The stand-in trainer's linear head: its width and its step size.
DRY_RUN_FEATURES = 8
DRY_RUN_LEARNING_RATE = 0.5


@dataclass(frozen=True)
class TrainedIteration:
    """One iteration's training: its config, the run's checked `trainer_state.json`, the adapter and how far it moved,
    the wall time of the merge and of the run, and the merge's retention check (None when nothing was checked)."""

    config: Path
    state: dict[str, Any]
    adapter_dir: Path
    adapter_delta: float
    merge_s: float
    train_s: float
    merge_check: dict[str, float] | None


def materialize_iteration_config(
    base_config_path: Path,
    *,
    dataset_path: Path,
    output_dir: Path,
    seed: int,
    extra_overrides: Mapping[str, Any] | None = None,
) -> Path:
    """Write `<output_dir's parent>/iter_config.yaml`: the base config with this iteration's dataset, output and seed.

    `extra_overrides` is applied last. Raises ValueError when the base config is not a YAML mapping.
    """
    config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{base_config_path} is not a YAML mapping of config keys")
    config |= {"dataset": [str(dataset_path.resolve())], "output_dir": str(output_dir.resolve()), "seed": int(seed)}
    config |= dict(extra_overrides or {})
    path = output_dir.parent / "iter_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def merge_adapter_into_base(adapter_dir: Path, merged_dir: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Fold `adapter_dir` into the base its `adapter_config.json` names with Halo's merge script; returns `merged_dir`.

    The base loads with `--device_map auto`, onto the GPU: on the CPU, Inkling-2-Mini's 53 GB of weights alone fill
    the container's memory.
    """
    command = [
        sys.executable,
        str(MERGE_ADAPTER_SCRIPT),
        "--adapter_dir",
        str(adapter_dir.resolve()),
        "--output_dir",
        str(merged_dir.resolve()),
        "--device_map",
        "auto",
    ]
    logger.info("merging %s into its base: %s", adapter_dir, " ".join(command))
    subprocess.run(command, cwd=repo_root, check=True)
    return merged_dir


def prune_merged_base(iteration_dir: Path, latest_adapter: Path) -> None:
    """Delete `<iteration_dir>/merged_base` unless `latest_adapter`'s `adapter_config.json` names it as its base.

    Each iteration from the second writes a full copy of the model, so only the one the latest adapter needs is kept.
    """
    merged = iteration_dir / MERGED_BASE_DIR
    if not merged.is_dir():
        return
    config = latest_adapter / "adapter_config.json"
    base = json.loads(config.read_text(encoding="utf-8")).get("base_model_name_or_path") if config.is_file() else None
    if base is not None and Path(base).resolve() == merged.resolve():
        return
    logger.info("deleting %s, which the latest adapter %s does not train on", merged, latest_adapter)
    shutil.rmtree(merged)


def run_halo_offline_grpo(config_path: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Run Halo's stock offline GRPO script on `config_path` in a subprocess; returns the config's `output_dir`.

    Raises CalledProcessError when the run fails. Halo only runs inside its image, so neither does this.
    """
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    command = [sys.executable, str(OFFLINE_GRPO_SCRIPT), str(config_path.resolve())]
    logger.info("launching Halo offline GRPO: %s", " ".join(command))
    subprocess.run(command, cwd=repo_root, check=True)
    return Path(config["output_dir"])


def _z_norm(rewards: Sequence[float]) -> list[float]:
    mean, spread = statistics.fmean(rewards), statistics.stdev(rewards) + Z_NORM_STD_EPS
    return [max(-ADVANTAGE_CLIP, min(ADVANTAGE_CLIP, (reward - mean) / spread)) for reward in rewards]


def _text_features(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [digest[index] / 127.5 - 1.0 for index in range(DRY_RUN_FEATURES)]


def _read_halo_rows(grpo_jsonl_path: Path) -> list[OfflineGRPOGroup]:
    groups = []
    for index, line in enumerate(grpo_jsonl_path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        row.pop("metadata", None)
        if set(row) != {"prompt", "completions", "rewards"}:
            raise ValueError(f"{grpo_jsonl_path} row {index} has keys {sorted(row)}, not prompt/completions/rewards")
        group = OfflineGRPOGroup(f"row{index}", "", 0, row["prompt"], row["completions"], row["rewards"])
        group.to_halo_row()
        groups.append(group)
    if not groups:
        raise ValueError(f"{grpo_jsonl_path} holds no row")
    return groups


def run_dry_run_trainer(grpo_jsonl_path: Path, output_dir: Path, *, iteration: int, seed: int) -> Path:
    """A CPU stand-in for Halo's run: checks every row and takes one z-norm policy-gradient step per kept group.

    The weights are a linear head over hashed reply text, initialized as LoRA's B at zero, written with
    `trainer_state.json` to `checkpoint-<steps>/`. Raises ValueError, as Halo does, when every group scored all
    alike (`drop_degenerate_groups`) or `output_dir` is not empty. Returns `output_dir`.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"{output_dir} is not empty; a checkpoint left there would pass for this run's")
    groups = _read_halo_rows(grpo_jsonl_path)
    kept = [group for group in groups if not group.is_degenerate]
    if not kept:
        raise ValueError(f"drop_degenerate_groups removed every one of the {len(groups)} groups in {grpo_jsonl_path}")
    weights = [0.0] * DRY_RUN_FEATURES
    log_history = []
    for step, group in enumerate(kept, start=1):
        advantages = _z_norm(group.rewards)
        features = [_text_features(completion[0]["content"]) for completion in group.completions]
        scores = [sum(w * x for w, x in zip(weights, feature, strict=True)) for feature in features]
        loss = -statistics.fmean(advantage * score for advantage, score in zip(advantages, scores, strict=True))
        gradient = [
            -statistics.fmean(
                advantage * feature[index] for advantage, feature in zip(advantages, features, strict=True)
            )
            for index in range(DRY_RUN_FEATURES)
        ]
        weights = [w - DRY_RUN_LEARNING_RATE * g for w, g in zip(weights, gradient, strict=True)]
        log_history.append(
            {"step": step, "epoch": step / len(kept), "loss": loss, "learning_rate": DRY_RUN_LEARNING_RATE}
        )
    checkpoint = output_dir / f"checkpoint-{len(kept)}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    adapter = {
        "base_model.model.dry_run_head.lora_A.weight": _text_features(f"lora_A/{seed}/{iteration}"),
        "base_model.model.dry_run_head.lora_B.weight": weights,
    }
    (checkpoint / DRY_RUN_ADAPTER_FILE).write_text(json.dumps(adapter), encoding="utf-8")
    (checkpoint / "adapter_config.json").write_text(
        json.dumps({"peft_type": "DRY_RUN", "iteration": iteration, "seed": seed}), encoding="utf-8"
    )
    state = {
        "global_step": len(kept),
        "max_steps": len(kept),
        "num_train_epochs": 1,
        "dropped_degenerate_groups": len(groups) - len(kept),
        "log_history": log_history,
    }
    (checkpoint / TRAINER_STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")
    return output_dir


def verify_trainable_groups(
    groups: Sequence[OfflineGRPOGroup], summary: RolloutBatchSummary, *, iteration: int
) -> None:
    """Raise RuntimeError when Halo's `drop_degenerate_groups` would leave nothing to train or empty the test split."""
    if summary.non_degenerate_groups == 0:
        raise RuntimeError(
            f"iteration {iteration}: all {summary.total_groups} groups scored all-alike rewards "
            f"(win_rate={summary.win_rate:.3f}, std_reward={summary.std_reward:.4f}, "
            f"parse_success_rate={summary.parse_success_rate:.3f}), so drop_degenerate_groups leaves nothing "
            "to train; sample with temperature > 0, raise --group-size or branch with --grouping snapshot_branch"
        )
    placeholder_test = groups[:HALO_PLACEHOLDER_TEST_ROWS]
    if all(group.is_degenerate for group in placeholder_test):
        raise RuntimeError(
            f"iteration {iteration}: the first {len(placeholder_test)} groups, which Halo takes as the test "
            "split, all scored all-alike rewards, so drop_degenerate_groups would empty it and raise"
        )


def train_iteration(
    config_path: Path,
    grpo_path: Path,
    iteration_dir: Path,
    *,
    iteration: int,
    seed: int,
    previous_adapter: Path | None,
    dry_run_trainer: bool,
    config_overrides: Mapping[str, Any],
    repo_root: Path = REPO_ROOT,
) -> TrainedIteration:
    """Train `grpo_path` into `<iteration_dir>/trainer`, on `previous_adapter` merged into its base when given.

    The dry run trains the stand-in and merges nothing. Raises RuntimeError when the run logs no finite loss, writes no
    complete checkpoint, leaves its adapter where PEFT initialized it, or the merge rounded the previous update away.
    """
    overrides = dict(config_overrides)
    merge_timer, merge_check = PhaseTimer(), None
    if previous_adapter is not None and not dry_run_trainer:
        with merge_timer:
            merged = merge_adapter_into_base(previous_adapter, iteration_dir / MERGED_BASE_DIR, repo_root=repo_root)
            merge_check = verify_merged_base(previous_adapter, merged)
        overrides["model_name_or_path"] = str(merged.resolve())
    output_dir = iteration_dir / "trainer"
    config = materialize_iteration_config(
        config_path, dataset_path=grpo_path, output_dir=output_dir, seed=seed, extra_overrides=overrides
    )
    with PhaseTimer() as train_timer:
        if dry_run_trainer:
            run_dry_run_trainer(grpo_path, output_dir, iteration=iteration, seed=seed)
        else:
            output_dir = run_halo_offline_grpo(config, repo_root=repo_root)
    state = verify_trainer_state(output_dir)
    adapter_dir = find_latest_checkpoint(output_dir)
    if adapter_dir is None:
        raise RuntimeError(f"{output_dir} holds no complete checkpoint-<step>/ with the trained adapter")
    delta = verify_adapter_checkpoint_delta(None, adapter_dir)
    return TrainedIteration(
        config, state, adapter_dir, delta, merge_timer.elapsed_s, train_timer.elapsed_s, merge_check
    )
