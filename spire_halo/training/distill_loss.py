"""The distillation batch and its loss: left-padded examples, and the summed soft-target and cross-entropy terms.

At a soft row's first reply token the loss is `-sum_a p_teacher(a) * log_softmax(logits)[token_a]` over the whole
vocabulary, scaled by `action_loss_weight` and the row's `sample_weight`; every other reply token trains on plain
cross-entropy, so a soft row contributes `len(reply_ids) - 1 + action_loss_weight * sample_weight` terms and any other
row `len(reply_ids)`.
"""

import math
from collections.abc import Sequence
from typing import Any

from spire_halo.training.distill_targets import DistillExample

IGNORE_INDEX = -100
MEGA_BATCH_MULTIPLIER = 50


def bucketed_step_groups(
    examples: Sequence[DistillExample], order: Sequence[int], batch_size: int, grad_accum: int, generator: Any
) -> list[list[list[DistillExample]]]:
    """Group shuffled indices into length-sorted mega-batches, slice step groups, shuffle them, and split into
    micro-batches of `batch_size` so any `(batch_size, grad_accum)` with the same product sees identical steps."""
    import torch  # noqa: PLC0415

    step_size = batch_size * grad_accum
    mega = MEGA_BATCH_MULTIPLIER * step_size
    groups: list[list[list[DistillExample]]] = []
    for start in range(0, len(order), mega):
        window = sorted(
            order[start : start + mega], key=lambda i: len(examples[i].prompt_ids) + len(examples[i].reply_ids)
        )
        for pos in range(0, len(window), step_size):
            step_rows = [examples[i] for i in window[pos : pos + step_size]]
            groups.append([step_rows[off : off + batch_size] for off in range(0, len(step_rows), batch_size)])
    group_order = torch.randperm(len(groups), generator=generator).tolist()
    return [groups[i] for i in group_order]


def step_token_counts(
    group: Sequence[Sequence[DistillExample]], *, action_loss_weight: float = 1.0
) -> dict[str, float]:
    """A step's weighted loss `terms`, its soft rows, and its `real` tokens and padded `grid` tokens."""
    rows = [example for chunk in group for example in chunk]
    lengths = [[len(example.prompt_ids) + len(example.reply_ids) for example in chunk] for chunk in group]
    soft_rows = sum(example.is_soft for example in rows)
    soft_weight = sum(example.sample_weight for example in rows if example.is_soft)
    hard_terms = sum(len(example.reply_ids) - int(example.is_soft) for example in rows)
    return {
        "terms": hard_terms + action_loss_weight * soft_weight,
        "soft_rows": soft_rows,
        "real": sum(map(sum, lengths)),
        "grid": sum(len(chunk) * max(chunk) for chunk in lengths),
    }


def collate_examples(examples: Sequence[DistillExample], pad_id: int, device: str) -> dict[str, Any]:
    """Left-pad the examples into one batch; `labels` holds each reply right-aligned in a window as wide as the
    longest, and `first` the window index of each reply's first token."""
    import torch  # noqa: PLC0415

    width = max(len(example.prompt_ids) + len(example.reply_ids) for example in examples)
    window = max(len(example.reply_ids) for example in examples)
    actions = max(len(example.action_token_ids) for example in examples) or 1
    rows: dict[str, list[Any]] = {key: [] for key in ("input_ids", "mask", "labels", "first", "tokens", "probs")}
    for example in examples:
        sequence = [*example.prompt_ids, *example.reply_ids]
        pad, extra = width - len(sequence), actions - len(example.action_token_ids)
        rows["input_ids"].append([pad_id] * pad + sequence)
        rows["mask"].append([0] * pad + [1] * len(sequence))
        rows["labels"].append([IGNORE_INDEX] * (window - len(example.reply_ids)) + list(example.reply_ids))
        rows["first"].append(window - len(example.reply_ids))
        rows["tokens"].append([*example.action_token_ids, *[0] * extra])
        rows["probs"].append([*example.teacher_probs, *[0.0] * extra])
    mask = torch.tensor(rows["mask"], device=device)
    entropy = [-math.fsum(p * math.log(p) for p in example.teacher_probs if p > 0.0) for example in examples]
    return {
        "input_ids": torch.tensor(rows["input_ids"], device=device),
        "attention_mask": mask,
        # As `generate` places a left-padded row: positions count only the row's own tokens.
        "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
        "labels": torch.tensor(rows["labels"], device=device),
        "first": torch.tensor(rows["first"], device=device),
        "action_counts": torch.tensor([len(e.action_token_ids) for e in examples], device=device),
        "action_tokens": torch.tensor(rows["tokens"], device=device),
        "teacher_probs": torch.tensor(rows["probs"], dtype=torch.float32, device=device),
        "teacher_entropy": torch.tensor(entropy, dtype=torch.float32, device=device),
        "is_soft": torch.tensor([example.is_soft for example in examples], device=device),
        "sample_weight": torch.tensor([example.sample_weight for example in examples], device=device),
    }


def soft_target_loss_sums(
    reply_logits: Any, batch: dict[str, Any], *, action_loss_weight: float = 1.0, legal_mass_weight: float = 1.0
) -> dict[str, Any]:
    """The summed loss terms of a batch from the logits predicting each window token (`[B, W, V]`).

    Returns `loss_sum` over `terms` (hard reply tokens, plus soft action tokens weighted by `action_loss_weight` and
    each row's `sample_weight`), and the unweighted action KL `kl_sum` (`-sum p log q - H(p)`, over the full
    vocabulary) over `soft_rows`. The metric remains full-vocabulary even when training discounts illegal mass.
    """
    import torch  # noqa: PLC0415

    if action_loss_weight <= 0.0:
        raise ValueError(f"action_loss_weight must be > 0, got {action_loss_weight}")
    if not 0 <= legal_mass_weight <= 1:
        raise ValueError("legal_mass_weight must be in [0, 1]")
    log_probs = torch.log_softmax(reply_logits.float(), dim=-1)
    labels, first, is_soft = batch["labels"], batch["first"], batch["is_soft"]
    rows = torch.arange(labels.shape[0], device=labels.device)
    hard = labels != IGNORE_INDEX
    hard[rows, first] = hard[rows, first] & ~is_soft
    token_log_probs = log_probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    action_log_probs = log_probs[rows[:, None], first[:, None], batch["action_tokens"]]
    soft_ce = torch.where(is_soft, -(batch["teacher_probs"] * action_log_probs).sum(-1), 0.0)
    full_ce = soft_ce
    if legal_mass_weight != 1:
        # Keep zero-probability legal actions in the normalizer. Hard rows get a finite dummy slot.
        tokens = batch["action_tokens"]
        actions = reply_logits[rows[:, None], first[:, None], tokens].float()
        slots = torch.arange(tokens.shape[1], device=tokens.device)
        valid = slots < batch["action_counts"].clamp_min(1)[:, None]
        legal_log_probs = actions.masked_fill(~valid, -torch.inf).log_softmax(-1)
        legal_ce = -(batch["teacher_probs"] * legal_log_probs.masked_fill(~valid, 0)).sum(-1)
        soft_ce = torch.lerp(legal_ce, full_ce, legal_mass_weight)
    weight = torch.where(is_soft, batch["sample_weight"], 0.0)
    return {
        "loss_sum": -torch.where(hard, token_log_probs, 0.0).sum() + action_loss_weight * (soft_ce * weight).sum(),
        "terms": hard.sum().float() + action_loss_weight * weight.sum(),
        "kl_sum": torch.where(is_soft, full_ce - batch["teacher_entropy"], 0.0).sum(),
        "soft_rows": is_soft.sum(),
    }


def gemma_training_batch(examples: Sequence[DistillExample], pad_id: int) -> dict[str, Any]:
    """Right-pad causal inputs and project only the positions that predict a reply.

    Left padding can leave attention queries without any visible keys. Trailing padding cannot affect
    a causal prediction. The label window remains right aligned, including its ignored positions.
    """
    import torch  # noqa: PLC0415

    batch = collate_examples(examples, pad_id, "cpu")
    width = batch["input_ids"].shape[1]
    window = batch["labels"].shape[1]
    offsets = torch.arange(width).expand(len(examples), -1)
    lengths = batch["attention_mask"].sum(dim=1, keepdim=True)
    indices = (offsets + width - lengths) % width
    batch["input_ids"] = batch["input_ids"].gather(1, indices)
    batch["attention_mask"] = (offsets < lengths).long()
    batch["position_ids"] = offsets.contiguous()
    predictions = (lengths - window - 1 + torch.arange(window)).clamp_min(0)
    batch["project"], batch["select"] = torch.unique(predictions, sorted=True, return_inverse=True)
    return batch


def batch_loss_sums(
    model: Any, batch: dict[str, Any], *, action_loss_weight: float = 1.0, legal_mass_weight: float = 1.0
) -> dict[str, Any]:
    """`soft_target_loss_sums` of a collated batch, on the logits `model` computes for its reply window alone."""
    window = batch["labels"].shape[1]
    project = batch.get("project")
    output = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"] if project is None else None,
        position_ids=batch["position_ids"],
        logits_to_keep=window + 1 if project is None else project,
        use_cache=False,
    )
    logits = output.logits
    if project is None:
        logits = logits[:, :-1]
    else:
        import torch  # noqa: PLC0415

        logits = logits[torch.arange(logits.shape[0], device=logits.device)[:, None], batch["select"]]
    return soft_target_loss_sums(
        logits, batch, action_loss_weight=action_loss_weight, legal_mass_weight=legal_mass_weight
    )
