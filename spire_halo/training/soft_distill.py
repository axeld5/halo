"""LoRA distillation of a chat model onto teacher decisions, by a soft-target KL on the legal action tokens or by CE.

The soft target fits the teacher's distribution over legal actions and moves all the mass onto them at once
(`distill_loss`). Each optimizer step logs its loss, throughput and padding; the adapter is one `HFPolicyBackend`
loads.
"""

import gc
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, get_args

from spire_halo.policies.hf_chat import load_hf_chat_model
from spire_halo.training.distill_loss import batch_loss_sums, bucketed_step_groups, collate_examples, step_token_counts
from spire_halo.training.distill_targets import (
    DistillExample,
    DistillTargets,
    build_ce_targets,
    build_kl_targets,
    read_jsonl,
)
from spire_halo.training.sampling import validate_entropy_weight_alpha
from spire_halo.training.telemetry import MetricsLogger, read_vram_gb, reset_peak_vram

logger = logging.getLogger(__name__)

LossType = Literal["kl", "ce"]
# Called with the live model (in eval mode), its tokenizer and the optimizer step; returns the metrics to log.
EvalCallback = Callable[[Any, Any, int], Mapping[str, Any]]
ADAPTER_SUBDIR = "adapter"
MAX_GRAD_NORM = 1.0
STEP_LINE_FORMATS = {
    "loss": ".4f",
    "action_kl": ".4f",
    "grad_norm": ".3f",
    "lr": ".3g",
    "tokens_per_s": ".0f",
    "padding_frac": ".3f",
    "step_ms": ".0f",
    "peak_vram_gb": ".2f",
}


@dataclass(frozen=True)
class SoftDistillConfig:
    """One distillation run: the base model, the loss, the LoRA adapter and the optimizer schedule."""

    model_name_or_path: str
    loss_type: LossType = "kl"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    learning_rate: float = 2.0e-4
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 4
    max_prompt_length: int = 1024
    torch_dtype: str = "auto"
    seed: int = 42
    pad_token: str | None = None
    action_loss_weight: float = 1.0
    skip_dataset_loss: bool = False
    sort_within_update: bool = False
    entropy_weight_alpha: float = 0.0
    legal_mass_weight: float = 1.0
    bucket_updates: int = 1
    adaptive_max_rows: int = 0
    compact_labels: bool = False
    retain_activation_slots: int = 0

    def __post_init__(self) -> None:
        if self.loss_type not in get_args(LossType):
            raise ValueError(f"loss_type must be one of {get_args(LossType)}, got {self.loss_type!r}")
        counts = (self.lora_r, self.lora_alpha, self.epochs, self.batch_size, self.grad_accum, self.max_prompt_length)
        if min(counts) < 1 or not self.lora_target_modules:
            raise ValueError("lora_r, lora_alpha, epochs, batch_size, grad_accum and max_prompt_length must be >= 1")
        if not (self.learning_rate > 0.0 and 0.0 <= self.lora_dropout < 1.0 and self.action_loss_weight > 0.0):
            raise ValueError(
                f"need learning_rate > 0, action_loss_weight > 0 and 0 <= lora_dropout < 1, "
                f"got {self.learning_rate}, {self.action_loss_weight}"
            )
        if not 0 <= self.legal_mass_weight <= 1 or (self.legal_mass_weight != 1 and self.loss_type != "kl"):
            raise ValueError("legal_mass_weight must be in [0, 1] and only applies to KL")
        if self.bucket_updates < 1 or (self.bucket_updates > 1 and not self.sort_within_update):
            raise ValueError("bucket_updates requires sorting and a positive window")
        if self.adaptive_max_rows and not (
            self.sort_within_update
            and self.grad_accum == 2
            and self.batch_size < self.adaptive_max_rows < 2 * self.batch_size
        ):
            raise ValueError("adaptive_max_rows requires sorting, two batches and a cap between batch and update size")
        if type(self.retain_activation_slots) is not int or self.retain_activation_slots < 0:
            raise ValueError("retain_activation_slots must be a nonnegative integer")
        if self.compact_labels and self.loss_type != "kl":
            raise ValueError("compact_labels requires KL")
        validate_entropy_weight_alpha(self.entropy_weight_alpha)
        if self.entropy_weight_alpha > 0.0 and self.loss_type != "kl":
            raise ValueError("entropy_weight_alpha weighs the soft KL rows; --loss ce has none, so leave it at 0")


def resolve_device() -> str:
    """`cuda` when a GPU is visible, else `cpu`."""
    import torch  # noqa: PLC0415

    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_dtype(requested: str) -> str:
    """`requested`, or for `auto`: bfloat16 on a GPU that computes it natively (L4, A100), float16 on one that only
    emulates it (T4), float32 on CPU."""
    if requested != "auto":
        return requested
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return "float32"
    return "bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float16"


def resolve_lora_target_names(model: Any, target_modules: Sequence[str]) -> list[str]:
    """The full names of the text decoder's modules whose last name component is in `target_modules`, so LoRA leaves
    a multimodal model's vision and audio towers (Gemma 4's are not plain linears) alone.

    Raises ValueError when no decoder module matches.
    """
    decoder = model.get_decoder()
    prefix = next(name for name, module in model.named_modules() if module is decoder)
    names = sorted(
        ".".join(filter(None, (prefix, name)))
        for name, _ in decoder.named_modules()
        if name.rsplit(".", 1)[-1] in target_modules
    )
    if not names:
        raise ValueError(f"no module of the text decoder is named one of {list(target_modules)}; set --lora-targets")
    return names


def _dataset_loss(
    model: Any,
    examples: Sequence[DistillExample],
    pad_id: int,
    device: str,
    batch_size: int,
    *,
    action_loss_weight: float = 1.0,
    legal_mass_weight: float = 1.0,
) -> tuple[float, float | None]:
    """The mean weighted loss per term and the mean action KL per soft row over `examples`, without gradients."""
    import torch  # noqa: PLC0415

    ordered = sorted(examples, key=lambda example: len(example.prompt_ids) + len(example.reply_ids))
    totals = dict.fromkeys(("loss_sum", "terms", "kl_sum", "soft_rows"), 0.0)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ordered), batch_size):
            batch = collate_examples(ordered[start : start + batch_size], pad_id, device)
            sums = batch_loss_sums(
                model, batch, action_loss_weight=action_loss_weight, legal_mass_weight=legal_mass_weight
            )
            for key in totals:
                totals[key] += float(sums[key])
    kl = totals["kl_sum"] / totals["soft_rows"] if totals["soft_rows"] else None
    return totals["loss_sum"] / totals["terms"], kl


def _format_step(metrics: Mapping[str, Any]) -> str:
    """The console line of a step's metrics, in `STEP_LINE_FORMATS` order; `-` for a None."""
    return " ".join(
        f"{key}={'-' if metrics[key] is None else format(metrics[key], spec)}"
        for key, spec in STEP_LINE_FORMATS.items()
        if key in metrics
    )


def initialize_lora(model, adapter: Path):
    """Import an existing LoRA into an identically configured fresh optimizer run."""
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    from spire_halo.scripts.stage_modal_dataset import sha256_file  # noqa: PLC0415

    current = model.peft_config["default"]
    parent = LoraConfig.from_pretrained(str(adapter), local_files_only=True)
    for field in (
        "base_model_name_or_path",
        "r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "bias",
        "use_rslora",
        "use_dora",
        "rank_pattern",
        "alpha_pattern",
        "task_type",
    ):
        if getattr(current, field) != getattr(parent, field):
            raise ValueError(f"Incompatible parent LoRA {field}")
    weights = adapter / "adapter_model.safetensors"
    source = load_file(str(weights), device="cpu")
    if not source or set(source) != set(get_peft_model_state_dict(model)):
        raise ValueError("Incompatible parent LoRA keys")
    set_peft_model_state_dict(model, source)
    for key, value in get_peft_model_state_dict(model).items():
        if not value.detach().cpu().equal(source[key]):
            raise ValueError("Parent LoRA did not transfer exactly")
    return {
        "initial_adapter_sha256": sha256_file(weights),
        "initial_config_sha256": sha256_file(adapter / "adapter_config.json"),
    }


def run_soft_distill(
    train_jsonl: Path,
    out_dir: Path,
    config: SoftDistillConfig,
    *,
    halo_training: bool = True,
    packed_targets: DistillTargets | None = None,
    initial_adapter: Path | None = None,
    resume: Path | None = None,
    metrics_logger: MetricsLogger | None = None,
    eval_callback: EvalCallback | None = None,
    eval_every_steps: int = 0,
) -> dict[str, Any]:
    """Train a LoRA adapter on `train_jsonl`, save it to `out_dir / "adapter"` and free the model; return the metrics.

    Each optimizer step is logged as `train_step`, and every `eval_every_steps` steps `eval_callback`'s metrics as
    `mid_eval`. Raises ValueError on rows the loss cannot read or an eval cadence with no callback, RuntimeError on a
    non-finite loss, or a non-finite gradient norm outside float16 loss scaling.
    """
    if config.retain_activation_slots and (not halo_training or packed_targets is not None):
        raise ValueError("Activation control requires an unpacked Halo schedule")
    if config.compact_labels and (not halo_training or packed_targets is not None):
        raise ValueError("Compact labels require unpacked Halo rows")
    if not halo_training and (config.legal_mass_weight != 1 or config.bucket_updates != 1 or config.adaptive_max_rows):
        raise ValueError("Adaptive batching and legal mass options require Halo")
    if eval_every_steps < 0 or (eval_every_steps > 0 and eval_callback is None):
        raise ValueError(f"eval_every_steps must be >= 0 and needs an eval_callback, got {eval_every_steps}")
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import get_cosine_schedule_with_warmup  # noqa: PLC0415

    dtype, device = resolve_torch_dtype(config.torch_dtype), resolve_device()
    torch.manual_seed(config.seed)
    tokenizer, model = load_hf_chat_model(
        config.model_name_or_path, torch_dtype=dtype, device_map=device, pad_token=config.pad_token
    )
    alpha = config.entropy_weight_alpha
    build_targets = (
        partial(build_kl_targets, entropy_weight_alpha=alpha) if config.loss_type == "kl" else build_ce_targets
    )
    if config.compact_labels:
        from spire_halo.policies.compact_labels import build_label_targets  # noqa: PLC0415

        build_targets = partial(build_label_targets, entropy_weight_alpha=alpha)
    targets = packed_targets or build_targets(
        read_jsonl(train_jsonl), tokenizer, max_prompt_length=config.max_prompt_length
    )
    examples, size = targets.examples, config.batch_size
    # The pad id is never attended to, so any id the vocabulary holds serves.
    pad_id = next((token for token in (tokenizer.pad_token_id, tokenizer.eos_token_id) if token is not None), 0)
    if device == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=resolve_lora_target_names(model, config.lora_target_modules),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    if initial_adapter and (resume or not halo_training):
        raise ValueError("Parent initialization requires a new Halo schedule")
    provenance = initialize_lora(model, initial_adapter) if initial_adapter else {}
    trainable = [param for param in model.parameters() if param.requires_grad]
    start_weights = [param.detach().to(device="cpu", dtype=torch.float32, copy=True) for param in trainable]
    action_weight = config.action_loss_weight
    initial_loss, initial_kl = (
        (None, None)
        if config.skip_dataset_loss
        else _dataset_loss(
            model,
            examples,
            pad_id,
            device,
            size,
            action_loss_weight=action_weight,
            legal_mass_weight=config.legal_mass_weight,
        )
    )

    if halo_training:
        from spire_halo.training.halo_distill import train_halo  # noqa: PLC0415

        training_info = train_halo(
            model,
            tokenizer,
            examples,
            pad_id,
            config,
            out_dir,
            dtype,
            device,
            metrics_logger,
            eval_callback,
            eval_every_steps,
            resume,
        )
    else:
        if resume:
            raise ValueError("Resuming requires Halo")
        chunks_per_epoch = math.ceil(len(examples) / size)
        total_steps = config.epochs * math.ceil(chunks_per_epoch / config.grad_accum)
        optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
        # float16 (a T4) underflows small gradients without loss scaling; bfloat16 and float32 need none.
        scaler = torch.amp.GradScaler(device, enabled=dtype == "float16")
        generator = torch.Generator().manual_seed(config.seed)
        steps_per_epoch, step = total_steps // config.epochs, 0
        model.train()
        for epoch in range(config.epochs):
            order = torch.randperm(len(examples), generator=generator).tolist()
            for group in bucketed_step_groups(examples, order, size, config.grad_accum, generator):
                counts, step = step_token_counts(group, action_loss_weight=action_weight), step + 1
                reset_peak_vram(device)
                started = time.perf_counter()
                loss_sum = kl_sum = torch.zeros((), device=device)
                for chunk in group:
                    batch = collate_examples(chunk, pad_id, device)
                    sums = batch_loss_sums(model, batch, action_loss_weight=action_weight)
                    # Dividing by the whole step's terms makes the summed gradients those of its mean loss per term.
                    scaler.scale(sums["loss_sum"] / counts["terms"]).backward()
                    loss_sum, kl_sum = loss_sum + sums["loss_sum"].detach(), kl_sum + sums["kl_sum"].detach()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
                # The step's numbers reach the host in one copy, before the optimizer could apply a non-finite update.
                loss, kl, norm = torch.stack([loss_sum, kl_sum, grad_norm.float()]).tolist()
                loss /= counts["terms"]
                if not math.isfinite(loss) or not (scaler.is_enabled() or math.isfinite(norm)):
                    raise RuntimeError(
                        f"non-finite loss {loss} or grad norm {norm} at epoch {epoch} step {step}; lower --lr"
                    )
                lr, scale = optimizer.param_groups[0]["lr"], scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # float16 loss scaling skips a step whose gradients overflowed and lowers the scale; the schedule waits.
                stepped = scaler.get_scale() >= scale
                if stepped:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                seconds = time.perf_counter() - started
                metrics = {
                    "epoch": round(step / steps_per_epoch, 4),
                    "loss": loss,
                    "action_kl": kl / counts["soft_rows"] if counts["soft_rows"] else None,
                    "grad_norm": norm if math.isfinite(norm) else None,
                    "lr": lr,
                    "optimizer_stepped": stepped,
                    "step_ms": round(seconds * 1000.0, 3),
                    "tokens_per_s": counts["real"] / seconds,
                    "padding_frac": 1.0 - counts["real"] / counts["grid"],
                    **read_vram_gb(device),
                }
                logger.info("step %d/%d %s", step, total_steps, _format_step(metrics))
                if metrics_logger is not None:
                    metrics_logger.log("train_step", metrics, step=step)
                if eval_every_steps and step % eval_every_steps == 0:
                    model.eval()
                    eval_metrics = eval_callback(model, tokenizer, step)
                    model.train()
                    logger.info("mid-eval step %d %s", step, " ".join(f"{k}={v}" for k, v in eval_metrics.items()))
                    if metrics_logger is not None:
                        metrics_logger.log("mid_eval", eval_metrics, step=step)

        training_info = {"trainer": "local_reference", "steps": step}
        del optimizer, scheduler
    final_loss, final_kl = (
        (None, None)
        if config.skip_dataset_loss
        else _dataset_loss(
            model,
            examples,
            pad_id,
            device,
            size,
            action_loss_weight=action_weight,
            legal_mass_weight=config.legal_mass_weight,
        )
    )
    moved = zip(trainable, start_weights, strict=True)
    delta = math.sqrt(sum(float((param.detach().cpu().float() - start).pow(2).sum()) for param, start in moved))
    adapter_dir = out_dir / ADAPTER_SUBDIR
    if not halo_training:
        model.save_pretrained(adapter_dir)
    del model, trainable, start_weights
    # A PEFT wrapper and its base hold reference cycles, so their CUDA tensors are freed only by a collection.
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "config": asdict(config),
        "examples": len(examples),
        "single_token_rows": targets.single_token_rows,
        "fallback_rows": targets.fallback_rows,
        **training_info,
        **provenance,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "initial_action_kl": initial_kl,
        "final_action_kl": final_kl,
        "adapter_delta": delta,
        "adapter_dir": str(adapter_dir),
        "dtype": dtype,
        "device": device,
    }
