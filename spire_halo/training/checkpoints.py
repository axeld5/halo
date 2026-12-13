"""Checks on a trainer's output: its latest complete checkpoint, its logged losses, how far its adapter moved, and
whether merging that adapter into its base kept the update.

Halo writes `trainer_state.json` last, so a checkpoint directory without one is incomplete.
"""

import json
import math
import re
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

TRAINER_STATE_FILE = "trainer_state.json"
# The CPU stand-in trainer's adapter file (`halo_runner.run_dry_run_trainer`).
DRY_RUN_ADAPTER_FILE = "adapter_model.json"

# The share of an adapter's weight update a merged checkpoint must keep; below it the dtype rounded the update away.
MIN_MERGE_RETENTION = 0.5

_CHECKPOINT_DIR = re.compile(r"checkpoint-([0-9]+)")


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """The highest `checkpoint-<step>/` holding a `trainer_state.json` (Halo writes it last), or None."""
    complete = [
        (int(match.group(1)), path)
        for path in output_dir.glob("checkpoint-*")
        if (match := _CHECKPOINT_DIR.fullmatch(path.name)) and (path / TRAINER_STATE_FILE).is_file()
    ]
    return max(complete)[1] if complete else None


def logged_losses(state: Mapping[str, Any]) -> list[Any]:
    """The `loss` of every logged step in a `trainer_state.json`, in order."""
    return [entry["loss"] for entry in state.get("log_history", []) if "loss" in entry]


def verify_trainer_state(output_dir: Path) -> dict[str, Any]:
    """Return the run's `trainer_state.json` (the root's, else the latest checkpoint's) after checking its losses.

    Raises RuntimeError when there is no state, no logged `loss`, or a logged loss that is NaN or infinite.
    """
    state_dir = output_dir if (output_dir / TRAINER_STATE_FILE).is_file() else find_latest_checkpoint(output_dir)
    if state_dir is None:
        raise RuntimeError(f"{output_dir} holds no {TRAINER_STATE_FILE}, at its root or in a complete checkpoint")
    state = json.loads((state_dir / TRAINER_STATE_FILE).read_text(encoding="utf-8"))
    losses = logged_losses(state)
    if not losses:
        raise RuntimeError(f"{state_dir / TRAINER_STATE_FILE} logs no step with a loss; set logging_steps: 1")
    if not all(isinstance(loss, int | float) and math.isfinite(loss) for loss in losses):
        raise RuntimeError(f"{state_dir / TRAINER_STATE_FILE} logs a non-finite loss: {losses}")
    return state


def _flatten(value: Any) -> list[float]:
    if isinstance(value, list | tuple):
        return [item for child in value for item in _flatten(child)]
    return [float(value)]


def _squared_distance(key: str, before: Any, after: Any) -> float:
    if hasattr(before, "detach") or hasattr(after, "detach"):
        if not (hasattr(before, "detach") and hasattr(after, "detach")) or before.shape != after.shape:
            raise ValueError(f"adapter tensor {key} changed type or shape between the two states")
        return float((after.detach().double() - before.detach().double()).square().sum())
    before_values, after_values = _flatten(before), _flatten(after)
    if len(before_values) != len(after_values):
        raise ValueError(f"adapter tensor {key} changed size between the two states")
    return sum((new - old) ** 2 for old, new in zip(before_values, after_values, strict=True))


def compute_adapter_delta(before_state: Mapping[str, Any], after_state: Mapping[str, Any]) -> float:
    """The L2 norm of `after_state - before_state` over every tensor (torch tensors or nested number lists).

    Raises ValueError when the two states name different tensors or a tensor changed shape, or the norm is not finite.
    """
    if set(before_state) != set(after_state):
        raise ValueError(
            f"the adapter states hold different tensors: only before {sorted(set(before_state) - set(after_state))}, "
            f"only after {sorted(set(after_state) - set(before_state))}"
        )
    delta = math.sqrt(sum(_squared_distance(key, before_state[key], after_state[key]) for key in sorted(after_state)))
    if not math.isfinite(delta):
        raise ValueError(f"the adapter delta is not finite ({delta}); a tensor holds NaN or inf")
    return delta


def _load_adapter_state(adapter_dir: Path) -> dict[str, Any]:
    if (path := adapter_dir / "adapter_model.safetensors").is_file():
        from safetensors.torch import load_file  # noqa: PLC0415

        return load_file(str(path))
    if (path := adapter_dir / "adapter_model.bin").is_file():
        import torch  # noqa: PLC0415

        return torch.load(path, map_location="cpu", weights_only=True)
    if (path := adapter_dir / DRY_RUN_ADAPTER_FILE).is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"{adapter_dir} holds no adapter_model.safetensors, adapter_model.bin or {DRY_RUN_ADAPTER_FILE}"
    )


def _zeros_like(value: Any) -> Any:
    if hasattr(value, "new_zeros"):
        return value.new_zeros(value.shape)
    return [_zeros_like(child) for child in value] if isinstance(value, list | tuple) else 0.0


def verify_adapter_checkpoint_delta(before_dir: Path | None, after_dir: Path) -> float:
    """Return the L2 distance between two saved adapters, raising RuntimeError when it is zero.

    With no `before_dir` the `lora_B` tensors of `after_dir` are measured from zero, their value when PEFT builds them.
    """
    after = _load_adapter_state(after_dir)
    if before_dir is None:
        after = {key: value for key, value in after.items() if "lora_B" in key}
        if not after:
            raise RuntimeError(f"{after_dir} holds no lora_B tensor to measure from its zero initialization")
        before = {key: _zeros_like(value) for key, value in after.items()}
    else:
        before = _load_adapter_state(before_dir)
    delta = compute_adapter_delta(before, after)
    if delta == 0.0:
        raise RuntimeError(f"the adapter in {after_dir} did not change: no optimizer step moved a weight")
    return delta


def compute_lora_update_norm(adapter_dir: Path) -> float:
    """The Frobenius norm of the weight update a saved LoRA adapter adds when merged, `sqrt(sum ||s * B @ A||^2)` with
    `s = lora_alpha / r` (`/ sqrt(r)` under rsLoRA).

    Raises ValueError on per-module ranks or alphas, DoRA, or a `lora_A` that is not 2-D or has no `lora_B`.
    """
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("rank_pattern") or config.get("alpha_pattern") or config.get("use_dora"):
        raise ValueError(f"{adapter_dir} sets per-module ranks or alphas or DoRA, which this norm does not model")
    scaling = config["lora_alpha"] / (math.sqrt(config["r"]) if config.get("use_rslora") else config["r"])
    state = _load_adapter_state(adapter_dir)
    total = 0.0
    for key_a in sorted(key for key in state if "lora_A" in key):
        key_b = key_a.replace("lora_A", "lora_B")
        if key_b not in state or state[key_a].ndim != 2:
            raise ValueError(f"{adapter_dir}: {key_a} is not a 2-D lora_A with a matching {key_b}")
        a, b = state[key_a].double(), state[key_b].double()
        # ||B A||_F^2 = sum((B^T B) * (A A^T)), from r x r products rather than the out x in update itself.
        total += float(((b.T @ b) * (a @ a.T)).sum())
    return scaling * math.sqrt(total)


def verify_merge_retention(
    merge_delta: float, update_norm: float, *, min_retention: float = MIN_MERGE_RETENTION
) -> dict[str, float]:
    """`merge_delta` (how far a merge moved its base), `update_norm` (how far the adapter meant to move it) and their
    `retention_ratio`, when `update_norm` is positive.

    Raises RuntimeError when the ratio is below `min_retention`: the merged dtype (bf16) rounded the update away.
    """
    metrics = {"merge_delta": merge_delta, "update_norm": update_norm}
    if update_norm <= 0.0:
        return metrics
    retention = merge_delta / update_norm
    if retention < min_retention:
        raise RuntimeError(
            f"the merged base moved {merge_delta:.4g} where the adapter's update is {update_norm:.4g} (retention "
            f"{retention:.3f} < {min_retention}): the merged weights' dtype rounded most of the update away, so the "
            "next iteration would train on a base that kept little of this one; the update is below the spacing of "
            "bf16 weights, so raise the learning rate or train more steps per iteration"
        )
    return metrics | {"retention_ratio": retention}


def verify_merge_preserved_update(
    base_weights: Mapping[str, Any],
    merged_weights: Mapping[str, Any],
    adapter_update_norm: float,
    *,
    min_retention: float = MIN_MERGE_RETENTION,
) -> dict[str, float]:
    """`verify_merge_retention` of the L2 distance over the tensors `base_weights` and `merged_weights` share.

    Raises ValueError when they share no tensor or a shared one changed shape.
    """
    shared = sorted(set(base_weights) & set(merged_weights))
    if not shared:
        raise ValueError("the base and merged weights share no tensor name")
    delta = math.sqrt(sum(_squared_distance(key, base_weights[key], merged_weights[key]) for key in shared))
    return verify_merge_retention(delta, adapter_update_norm, min_retention=min_retention)


def _open_safetensors(stack: ExitStack, directory: Path) -> dict[str, Any]:
    """Each tensor name in `directory`'s safetensors files -> the open file that holds it, nothing read yet."""
    from safetensors import safe_open  # noqa: PLC0415

    handles: dict[str, Any] = {}
    for path in sorted(directory.glob("*.safetensors")):
        handle = stack.enter_context(safe_open(str(path), framework="pt"))
        handles |= dict.fromkeys(handle.keys(), handle)
    return handles


def compute_merged_base_delta(base_dir: Path | str, merged_dir: Path) -> float | None:
    """The L2 distance over the tensors two safetensors checkpoints share, read one tensor pair at a time.

    Returns None when `base_dir` is not a local directory holding safetensors (a Hub id). Raises ValueError when the
    checkpoints share no tensor or a shared one changed shape.
    """
    base_dir = Path(base_dir)
    if not base_dir.is_dir() or not any(base_dir.glob("*.safetensors")):
        return None
    with ExitStack() as stack:
        base, merged = _open_safetensors(stack, base_dir), _open_safetensors(stack, merged_dir)
        if not (shared := sorted(base.keys() & merged.keys())):
            raise ValueError(f"{base_dir} and {merged_dir} share no tensor name")
        total = 0.0
        for key in shared:
            before, after = base[key].get_tensor(key), merged[key].get_tensor(key)
            # Most tensors are untouched by the adapter; comparing them as stored skips a float64 copy of each.
            if before.shape != after.shape or not before.equal(after):
                total += _squared_distance(key, before, after)
    return math.sqrt(total)


def verify_merged_base(adapter_dir: Path, merged_dir: Path) -> dict[str, float] | None:
    """`verify_merge_retention` of merging `adapter_dir` into `merged_dir`, measured against the adapter's base.

    Returns None when that base is not a local safetensors checkpoint (a Hub id); raises as the checks it runs do.
    """
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base = config.get("base_model_name_or_path")
    merge_delta = None if base is None else compute_merged_base_delta(base, merged_dir)
    return None if merge_delta is None else verify_merge_retention(merge_delta, compute_lora_update_norm(adapter_dir))
