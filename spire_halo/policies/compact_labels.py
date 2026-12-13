"""Opt-in compact labels v1 for full-run prompts. IDs remain numeric outside the model."""

import string
from dataclasses import replace

from spire_halo.env.prompts import RUN_SYSTEM_PROMPTS
from spire_halo.policies.backends import resolve_legal_ids_batch
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.hf_chat import resolve_continuation_ids
from spire_halo.training.distill_targets import build_kl_targets, teacher_probs_from_rewards

VERSION = "compact-labels-v1"
ALPHABET = string.digits + string.ascii_uppercase


def labels(ids):
    if not ids or any(type(i) is not int or i != n for n, i in enumerate(ids)):
        raise ValueError("Expected contiguous zero-based legal ids")
    return tuple(ALPHABET[: len(ids)]) if len(ids) <= len(ALPHABET) else tuple(map(str, ids))


def decode_label(text, ids):
    """Match one exact label ignoring only surrounding whitespace."""
    try:
        return labels(ids).index(text.strip())
    except ValueError as exc:
        raise ValueError("Illegal compact label or invalid menu") from exc


def _symbols(ids, reverse):
    decimal, encoded = tuple(map(str, ids)), labels(ids)
    return (encoded, decimal) if reverse else (decimal, encoded)


def prompt_v1(prompt, ids, *, reverse=False):
    """Relabel a full-run menu in its original order, retaining every byte of the visible state and descriptions."""
    if ids is None:
        raise ValueError("Missing legal ids")
    before, after = _symbols(ids, reverse)
    decimal = RUN_SYSTEM_PROMPTS["compact"]
    labelled = decimal.replace("action number", "action label")
    if (
        len(prompt) != 2
        or prompt[0] != {"role": "system", "content": labelled if reverse and before != after else decimal}
        or prompt[1]["role"] != "user"
    ):
        raise ValueError("Expected a compact full-run prompt in the source format")
    state, sep, menu = prompt[1]["content"].rpartition("\nactions:\n")
    lines = menu.split("\n")
    if not sep or not state or len(lines) != len(ids):
        raise ValueError("Missing or incomplete menu")
    changed = []
    for line, old, new in zip(lines, before, after, strict=True):
        index, _, body = line.partition(" ")
        if index != old or not body.strip():
            raise ValueError("Menu order differs from legal ids")
        changed.append(f"{new} {body}")
    if before == after:
        return list(prompt)
    return [
        dict(prompt[0], content=decimal if reverse else labelled),
        dict(prompt[1], content=state + sep + "\n".join(changed)),
    ]


def _answer(name):
    return {"role": "assistant", "content": name}


def training_row_v1(row, *, reverse=False):
    """Return a converted KL/GRPO or SFT row, preserving all numeric metadata and teacher scores."""
    if row.get("prompt_mode", "compact") != "compact" or ("prompt" in row) == ("messages" in row):
        raise ValueError("Expected one compact training prompt")
    if "messages" in row:
        if "completions" in row or "rewards" in row:
            raise ValueError("Mixed SFT and KL fields")
        system, user, answer = row["messages"]
        prompt = [system, user]
        count = len(user["content"].rsplit("\nactions:\n", 1)[-1].splitlines())
        before, after = _symbols(range(count), reverse)
        best = before.index(answer["content"])
        if answer != _answer(before[best]):
            raise ValueError("Expected a bare assistant action")
        converted = dict(row, messages=[*prompt_v1(prompt, range(count), reverse=reverse), _answer(after[best])])
    else:
        if not {"rewards", "completions"} <= row.keys():
            raise ValueError("Expected a KL training row. Keep evaluation prompts numeric")
        probs = teacher_probs_from_rewards(row["rewards"])
        count = len(probs)
        before, after = _symbols(range(count), reverse)
        if row["completions"] != [[_answer(n)] for n in before]:
            raise ValueError("Expected ordered completions aligned with rewards")
        best = probs.index(max(probs))
        converted = dict(
            row,
            prompt=prompt_v1(row["prompt"], range(count), reverse=reverse),
            completions=[[_answer(n)] for n in after],
        )
    meta = row.get("metadata", {})
    for fields in (row, meta):
        ids = fields.get("legal_action_ids", range(count))
        if len(labels(ids)) != count:
            raise ValueError("Legal ids disagree with menu width")
        chosen = fields.get("best_action_id", best)
        if type(chosen) is not int or chosen != best:
            raise ValueError("Teacher action disagrees with replies")
    if any(row[k] != meta[k] for k in ("id", "seed") if k in row and k in meta):
        raise ValueError("Mismatched training metadata")
    return converted


def training_pair_v1(kl, sft):
    """Validate matching teacher views before converting both."""
    soft, hard = training_row_v1(kl), training_row_v1(sft)
    best = kl["rewards"].index(max(kl["rewards"]))
    if any(kl[k] != sft[k] for k in ("id", "seed") if k in kl and k in sft):
        raise ValueError("Training IDs differ")
    if kl.get("metadata") != sft.get("metadata") or hard["messages"] != soft["prompt"] + soft["completions"][best]:
        raise ValueError("Training pair mismatch")
    return soft, hard


def build_label_targets(rows, tokenizer, **kwargs):
    """Convert decimal KL rows in memory. Reject tokenization fallback on supported menus."""
    targets = build_kl_targets([training_row_v1(row) for row in rows], tokenizer, **kwargs)
    for i, (row, example) in enumerate(zip(rows, targets.examples, strict=True)):
        if len(row["completions"]) <= len(ALPHABET) and not example.is_soft:
            raise ValueError(f"Row {i}: tokenizer failed single-token label check")
    return targets


class CompactLabelBackend(HFPolicyBackend):
    """Use only with v1 adapters. Accept decimal prompts and return decimal text to the engine.

    Token IDs and probabilities describe the actual labels. Keep the version with each replay.
    """

    def generate_batch(self, messages_batch, *, legal_action_ids_batch=None, **kwargs):
        if self.mode != "compact" or not self.constrain_legal_actions:
            raise ValueError("Compact labels require constrained compact inference")
        menus = resolve_legal_ids_batch(messages_batch, legal_action_ids_batch)
        prompts = [prompt_v1(p, ids) for p, ids in zip(messages_batch, menus, strict=True)]
        replies = super().generate_batch(prompts, legal_action_ids_batch=menus, **kwargs)
        return [
            replace(reply, text=str(decode_label(reply.text, ids))) for reply, ids in zip(replies, menus, strict=True)
        ]

    def _legal_reply_ids(self, prompts, legal_batch, eos_token_ids):
        if not eos_token_ids:
            raise ValueError("Expected a legal EOS token")
        names = [labels(ids) for ids in legal_batch]
        resolved = resolve_continuation_ids(self._tokenizer, prompts, names)
        for replies, ids in zip(resolved, legal_batch, strict=True):
            if any(not seq or eos_token_ids.intersection(seq) for seq in replies):
                raise ValueError("Empty action, merged boundary or embedded EOS")
            if (
                len(replies) != len(ids)
                or len(set(map(tuple, replies))) != len(ids)
                or (len(ids) <= len(ALPHABET) and any(len(seq) != 1 for seq in replies))
            ):
                raise ValueError("Incompatible tokenizer for compact labels")
        return resolved
