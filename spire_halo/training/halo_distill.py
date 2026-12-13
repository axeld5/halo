"""Single-device AlphaDefect distillation on Halo's SFT training loop."""

import hashlib
import json
import os
import random
import struct
from itertools import islice
from pathlib import Path
from typing import Any

from spire_halo.training.distill_loss import batch_loss_sums, collate_examples, gemma_training_batch


class WindowSampler:
    """Group similar lengths within each Halo optimizer update, including the final partial update."""

    def __init__(self, sampler, lengths, window, bucket_updates=1):
        if not callable(getattr(sampler, "set_epoch", None)):
            raise ValueError("Window sorting requires Halo's epoch-aware sampler")
        self.sampler = sampler
        self.lengths = lengths
        self.window = window
        self.bucket_updates = bucket_updates

    def __len__(self):
        return len(self.sampler)

    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)

    def __iter__(self):
        indices = iter(self.sampler)
        while group := list(islice(indices, self.window * self.bucket_updates)):
            seed = group[0]
            group.sort(key=self.lengths.__getitem__)
            if self.bucket_updates == 1:
                yield from group
                continue
            # Mix whole updates so sequence length does not create a repeating curriculum.
            end = len(group) - len(group) % self.window
            starts = list(range(0, end, self.window))
            random.Random(seed).shuffle(starts)
            for start in starts:
                yield from group[start : start + self.window]
            yield from group[end:]


def adaptive_split(lengths, size, cap):
    """Minimize padded slots for two sorted batches within the original peak input grid."""
    n = len(lengths)
    peak = size * lengths[-1]
    return min(
        (k * lengths[k - 1] + (n - k) * lengths[-1], abs(size - k), k)
        for k in range(max(1, n - size), min(n - 1, cap) + 1)
        if k * lengths[k - 1] <= peak
    )[2]


def rebatch(batches, lengths, size, cap):
    indices = [index for batch in batches for index in batch["indices"]]
    if len(batches) == 1:
        return [indices]
    if len(batches) != 2:
        raise ValueError("Adaptive splitting requires two microbatches")
    split = adaptive_split([lengths[i] for i in indices], size, cap)
    return [indices[:split], indices[split:]]


def checkpoint_options(config):
    return {
        key: getattr(config, key)
        for key in (
            "compact_labels",
            "retain_activation_slots",
            "legal_mass_weight",
            "bucket_updates",
            "adaptive_max_rows",
            "batch_size",
            "grad_accum",
            "sort_within_update",
            "seed",
        )
    }


def check_resume_options(resume, config):
    marker = resume / "distill_options.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        saved.setdefault("retain_activation_slots", 0)
        if saved != checkpoint_options(config):
            raise ValueError("Checkpoint distillation options differ")
    elif (
        config.compact_labels
        or config.retain_activation_slots
        or config.legal_mass_weight != 1
        or config.bucket_updates != 1
        or config.adaptive_max_rows
    ):
        raise ValueError("New distillation options require a fresh run or a matching checkpoint")


def select_activation_mode(model, slots, limit):
    """Choose recomputation for large padded microbatches. Called before each forward and backward pair."""
    if not limit:
        return
    if slots > limit:
        if not model.is_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif model.is_gradient_checkpointing:
        model.gradient_checkpointing_disable()


def window_terms(batches, weight):
    """Denominator for the entire optimizer update, including a partial final window."""
    return sum(
        (batch["labels"] != -100).sum()
        - batch["is_soft"].sum()
        + weight * (batch["sample_weight"] * batch["is_soft"]).sum()
        for batch in batches
    )


def halo_classes():
    """Load the image's actual trainer before downloading a model. Never fall back to a local trainer."""
    try:
        from trl import SFTConfig  # noqa: PLC0415

        from halo.distributed.parallelism_config import ParallelismConfig  # noqa: PLC0415
        from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415
    except (ImportError, AttributeError) as error:
        raise RuntimeError("Halo SFT unavailable. Run in the repository's Halo 1.3.1 image.") from error
    return DistributedSFTTrainer, ParallelismConfig, SFTConfig


def train_halo(
    model,
    tokenizer,
    examples,
    pad_id,
    config,
    out_dir: Path,
    dtype,
    device,
    metrics_logger,
    eval_callback,
    eval_every_steps,
    resume: Path | None,
) -> dict[str, Any]:
    import torch  # noqa: PLC0415
    from transformers import TrainerCallback  # noqa: PLC0415

    base, parallelism, settings = halo_classes()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("AlphaDefect loss normalization currently requires one process")
    if config.retain_activation_slots and (device != "cuda" or model.config.model_type != "gemma4"):
        raise ValueError("Selective checkpointing has only been tested on CUDA Gemma 4")
    weight = config.action_loss_weight
    if resume:
        check_resume_options(resume, config)
    lengths = getattr(examples, "lengths", None)
    if config.sort_within_update and lengths is None:
        lengths = [len(e.prompt_ids) + len(e.reply_ids) for e in examples]

    class Rows(torch.utils.data.Dataset):
        def __len__(self):
            return len(examples)

        def __getitem__(self, index):
            return {"input_ids": examples[index].prompt_ids, "index": index}

    order = hashlib.sha256()
    collated = 0

    def collate(rows):
        indices = [row["index"] for row in rows]
        return {"indices": indices} if config.adaptive_max_rows else materialize(indices)

    def materialize(indices):
        nonlocal collated
        order.update(struct.pack(f"<{len(indices)}I", *indices))
        collated += len(indices)
        selected = [examples[i] for i in indices]
        if model.config.model_type in {"gemma4", "llama"}:
            return gemma_training_batch(selected, pad_id)
        return collate_examples(selected, pad_id, "cpu")

    class ActionTrainer(base):
        RECORDS_LOSS_METRICS = False

        def _get_train_sampler(self, *args, **kwargs):
            sampler = super()._get_train_sampler(*args, **kwargs)
            if not config.sort_within_update:
                return sampler
            return WindowSampler(sampler, lengths, config.batch_size * config.grad_accum, config.bucket_updates)

        def get_batch_samples(self, epoch_iterator, *args, **kwargs):
            batches, _ = super().get_batch_samples(epoch_iterator, *args, **kwargs)
            if batches and config.adaptive_max_rows:
                parts = rebatch(batches, lengths, config.batch_size, config.adaptive_max_rows)
                batches = [self._prepare_inputs(materialize(indices)) for indices in parts]
            return batches, window_terms(batches, weight) if batches else None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if return_outputs:
                raise ValueError("Use the held-out policy evaluator for distillation predictions")
            if config.retain_activation_slots:
                select_activation_mode(self.model, inputs["input_ids"].numel(), config.retain_activation_slots)
            sums = batch_loss_sums(
                model, inputs, action_loss_weight=weight, legal_mass_weight=config.legal_mass_weight
            )
            terms = sums["terms"] if num_items_in_batch is None else num_items_in_batch
            return sums["loss_sum"] / terms

    class Progress(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}" / "distill_options.json"
            path.write_text(json.dumps(checkpoint_options(config)))

        def on_log(self, args, state, control, logs=None, **kwargs):
            if metrics_logger and logs:
                metrics_logger.log("train_step", logs, step=state.global_step)

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if eval_every_steps and state.global_step % eval_every_steps == 0:
                model.eval()
                try:
                    scores = eval_callback(model, tokenizer, state.global_step)
                    if metrics_logger:
                        metrics_logger.log("mid_eval", scores, step=state.global_step)
                finally:
                    model.train()

    args = settings(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.grad_accum,
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        seed=config.seed,
        bf16=dtype == "bfloat16",
        fp16=dtype == "float16",
        gradient_checkpointing=device == "cuda",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        packing=False,
        loss_type="nll",
        logging_steps=1,
        save_steps=250,
        save_total_limit=2,
        report_to="none",
    )
    trainer = ActionTrainer(
        model=model,
        processing_class=tokenizer,
        args=args,
        train_dataset=Rows(),
        data_collator=collate,
        parallelism_config=parallelism(),
        callbacks=[Progress()],
    )
    # Trainer must not divide again by gradient_accumulation_steps after our window normalization.
    trainer.model_accepts_loss_kwargs = True
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if result.global_step < 1:
        raise RuntimeError("Halo completed without an optimizer step")
    trainer.save_model(str(out_dir / "adapter"))
    return {
        "trainer": f"{base.__module__}.{base.__name__}",
        "steps": result.global_step,
        "collated_rows": collated,
        "collated_sha256": order.hexdigest(),
        "sort_within_update": config.sort_within_update,
        "halo_metrics": result.metrics,
    }
