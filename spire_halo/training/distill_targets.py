"""Distillation targets: each training row's prompt tokens, the reply tokens it trains on, and the teacher's soft target.

A `kl_distill.jsonl` (or `grpo_distill.jsonl`) row whose legal replies are each one token right after the prompt trains that first reply
token on the teacher's whole distribution; any other row falls back to its top reply alone. An `sft_distill.jsonl` row
trains its assistant reply.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spire_halo.policies.backends import Messages
from spire_halo.policies.hf_chat import encode_prompts, resolve_continuation_ids
from spire_halo.training.sampling import compute_sample_weight, validate_entropy_weight_alpha

GRPO_ROW_KEYS = frozenset({"prompt", "completions", "rewards"})
# How far a row's probabilities (or exponentiated log-probabilities) may sum from 1.
DISTRIBUTION_TOLERANCE = 1e-4


@dataclass(frozen=True)
class DistillExample:
    """One row's tokens: the prompt the model reads and the reply turn it trains on. A soft row also holds each legal
    reply's one token and the teacher's probability of it; the turn starts with the top action's token, and
    `sample_weight` scales its soft action term in the loss and in the step's term count."""

    prompt_ids: tuple[int, ...]
    reply_ids: tuple[int, ...]
    action_token_ids: tuple[int, ...] = ()
    teacher_probs: tuple[float, ...] = ()
    sample_weight: float = 1.0

    @property
    def is_soft(self) -> bool:
        """Whether the first reply token trains on the teacher's distribution rather than the top action alone."""
        return bool(self.action_token_ids)


@dataclass(frozen=True)
class DistillTargets:
    """A file's examples, and how many GRPO rows train soft (`single_token_rows`) or fell back to their top reply."""

    examples: Sequence[DistillExample]
    single_token_rows: int = 0
    fallback_rows: int = 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every JSON line of `path`; raises ValueError when it holds none."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} holds no row to train on")
    return rows


def teacher_probs_from_rewards(rewards: Sequence[float]) -> list[float]:
    """The teacher distribution a GRPO row's rewards hold, read as probabilities or else as log-probabilities
    (`export_teacher_data --reward-space logprob`), renormalized to sum to exactly 1.

    Raises ValueError when the rewards are neither.
    """
    values = [float(reward) for reward in rewards]
    if values and all(math.isfinite(value) for value in values):
        if all(value >= 0.0 for value in values) and abs(math.fsum(values) - 1.0) <= DISTRIBUTION_TOLERANCE:
            probs = values
        elif all(value <= 0.0 for value in values):
            probs = [math.exp(value) for value in values]
        else:
            probs = []
        total = math.fsum(probs)
        if probs and abs(total - 1.0) <= DISTRIBUTION_TOLERANCE:
            return [p / total for p in probs]
    raise ValueError(
        f"rewards {list(rewards)} are not a teacher distribution; --loss kl reads the kl_distill.jsonl that "
        "export_teacher_data writes with --reward-space prob or logprob"
    )


@dataclass(frozen=True)
class _TrainingTurn:
    prompt: Messages
    messages: Messages
    actions: list[str]
    probs: list[float]


def _training_turn(row: Mapping[str, Any], where: str, *, kl: bool) -> _TrainingTurn:
    if kl:
        if not set(row) >= GRPO_ROW_KEYS:
            raise ValueError(f"{where} has keys {sorted(row)}; --loss kl reads grpo_distill.jsonl rows")
        probs = teacher_probs_from_rewards(row["rewards"])
        if len(probs) != len(row["completions"]):
            raise ValueError(f"{where}: {len(row['completions'])} completions but {len(probs)} rewards")
        best = probs.index(max(probs))
        texts = [completion[0]["content"] for completion in row["completions"]]
        return _TrainingTurn(row["prompt"], [*row["prompt"], *row["completions"][best]], texts, probs)
    messages = row.get("messages")
    if not messages or len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError(f"{where}: --loss ce reads sft_distill.jsonl rows whose messages end in an assistant reply")
    return _TrainingTurn(messages[:-1], messages, [], [])


def _encoded_turns(rows, tokenizer, max_prompt_length, *, kl):
    """Bound intermediate storage and reuse tokenized chat tails within a block of training rows."""
    block = 128
    for start in range(0, len(rows), block):
        turns = [
            _training_turn(row, f"train row {i}", kl=kl) for i, row in enumerate(rows[start : start + block], start)
        ]
        prompts = encode_prompts(tokenizer, [t.prompt for t in turns], action_reply=True)
        continuations = []
        for i, (prompt, data) in enumerate(zip(prompts, turns, strict=True), start):
            if len(prompt.input_ids) > max_prompt_length:
                raise ValueError(
                    f"train row {i}: the prompt is {len(prompt.input_ids)} tokens, over max_prompt_length {max_prompt_length}; "
                    "raise --max-prompt-length"
                )
            full = tokenizer.apply_chat_template(list(data.messages), tokenize=False)
            if not full.startswith(prompt.text):
                raise ValueError(
                    f"train row {i}: the chat template renders the prompt differently once a reply follows it, so the reply's "
                    "tokens cannot be told apart from the prompt's"
                )
            # Resolve the full assistant turn (including the end marker) alongside each bare action.
            continuations.append([full[len(prompt.text) :], *data.actions])
        resolved = resolve_continuation_ids(tokenizer, prompts, continuations)
        for i, (prompt, data, ids) in enumerate(zip(prompts, turns, resolved, strict=True), start):
            turn, *actions = ids
            if not turn:
                raise ValueError(f"train row {i}: the reply turn is empty or merges into the prompt's last token")
            yield prompt.input_ids, tuple(turn), actions, data.probs


def build_kl_targets(
    rows: Sequence[Mapping[str, Any]], tokenizer: Any, *, max_prompt_length: int, entropy_weight_alpha: float = 0.0
) -> DistillTargets:
    """The examples of `kl_distill.jsonl` or `grpo_distill.jsonl` rows: soft where every legal reply is one distinct
    token that the top reply's turn starts with, else the top reply alone. A soft row weighs
    `compute_sample_weight(probs, entropy_weight_alpha=...)`, exactly 1.0 at alpha 0.

    Raises ValueError on a row without the GRPO keys or a teacher distribution, an over-long prompt, or when no row
    can train soft (then `--loss ce` is the honest objective).
    """
    validate_entropy_weight_alpha(entropy_weight_alpha)
    examples, fallback_rows = [], 0
    for prompt_ids, turn, actions, probs in _encoded_turns(rows, tokenizer, max_prompt_length, kl=True):
        best = probs.index(max(probs))
        tokens = [ids[0] if ids is not None and len(ids) == 1 else None for ids in actions]
        if None in tokens or len(set(tokens)) != len(tokens) or turn[0] != tokens[best]:
            fallback_rows += 1
            examples.append(DistillExample(prompt_ids, turn))
        else:
            weight = compute_sample_weight(probs, entropy_weight_alpha=entropy_weight_alpha)
            examples.append(DistillExample(prompt_ids, turn, tuple(tokens), tuple(probs), weight))
    if fallback_rows == len(examples):
        raise ValueError(
            f"none of the {len(examples)} rows has single-token legal replies at the start of its reply turn, so "
            "the soft KL target applies to none; export compact prompts or train with --loss ce"
        )
    return DistillTargets(examples, single_token_rows=len(examples) - fallback_rows, fallback_rows=fallback_rows)


def build_ce_targets(rows: Sequence[Mapping[str, Any]], tokenizer: Any, *, max_prompt_length: int) -> DistillTargets:
    """The examples of `sft_distill.jsonl` rows, each training its last (assistant) message's turn.

    Raises ValueError on a row whose `messages` do not end in an assistant reply, or an over-long prompt.
    """
    examples = [
        DistillExample(prompt_ids, turn)
        for prompt_ids, turn, _, _ in _encoded_turns(rows, tokenizer, max_prompt_length, kl=False)
    ]
    return DistillTargets(examples)
