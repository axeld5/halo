"""Decoding a left-padded batch: one `generate` call that reads no option from the checkpoint's generation config, or,
when every legal reply is one token, one forward that scores them all and picks as masked `generate` would.
"""

import inspect
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

# Every logits processor a checkpoint's generation config could switch on besides sampling's, at its neutral value.
_NEUTRAL_LOGITS_PROCESSING = {
    "repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "min_new_tokens": 0,
    "num_beams": 1,
    "num_return_sequences": 1,
}


@dataclass(frozen=True)
class DecodedReply:
    """A row's reply tokens through its first EOS and their log-probs under the distribution sampled from, and, when
    every legal reply was scored, each legal action id's log-prob renormalized over them at temperature 1."""

    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    action_logprobs: dict[int, float] | None = None


def _trim_after_eos(token_ids: Sequence[int], eos_token_ids: Collection[int]) -> int:
    """The length of a row's reply: through its first EOS, else all of it (an unfinished row is never padded)."""
    return next((index + 1 for index, token in enumerate(token_ids) if token in eos_token_ids), len(token_ids))


def generate_replies(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    eos_token_ids: Collection[int],
    pad_token_id: int | None,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    score_tokens: dict[int, dict[int, int]] | None = None,
    prefix_allowed_tokens_fn: Callable[[int, Any], list[int]] | None = None,
) -> list[DecodedReply]:
    """Decode the batch in one `generate` call, greedy at temperature 0, from a fresh generation config: no option of
    the checkpoint's (its top_k, min_p, repetition penalty) reaches the decode."""
    import torch  # noqa: PLC0415
    from transformers import GenerationConfig, GenerationMixin  # noqa: PLC0415

    options: dict[str, Any] = {"prefix_allowed_tokens_fn": prefix_allowed_tokens_fn}
    # transformers 4 fills each field left at its global default from the checkpoint's unless told not to.
    if "use_model_defaults" in inspect.signature(GenerationMixin.generate).parameters:
        options["use_model_defaults"] = False
    # Greedy names only the sampling values its validation accepts without a warning.
    sampling = (
        {"temperature": temperature, "top_p": top_p, "top_k": 0, "min_p": 0.0}
        if temperature > 0.0
        else {"temperature": 1.0, "top_p": 1.0}
    )
    config = GenerationConfig(
        do_sample=temperature > 0.0,
        max_new_tokens=max_new_tokens,
        eos_token_id=sorted(eos_token_ids) or None,
        pad_token_id=pad_token_id,
        return_dict_in_generate=True,
        output_scores=True,
        **_NEUTRAL_LOGITS_PROCESSING,
        **sampling,
    )
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids, attention_mask=attention_mask, generation_config=config, **options
        )
        generated = output.sequences[:, input_ids.shape[1] :]
        chosen_logprobs = torch.stack(
            [
                torch.log_softmax(step_scores.float(), dim=-1).gather(1, generated[:, step : step + 1]).squeeze(1)
                for step, step_scores in enumerate(output.scores)
            ],
            dim=1,
        ).tolist()
        # For eligible rows all legal replies are distinct first tokens. Reuse the
        # masked greedy scores without changing batch shape or making a second forward.
        action_scores = {}
        if score_tokens:
            if temperature != 0 or prefix_allowed_tokens_fn is None:
                raise ValueError("Mixed scoring requires constrained greedy decoding")
            width = max(len(mapping) for mapping in score_tokens.values())
            ids = [list(mapping.values()) for mapping in score_tokens.values()]
            device = output.scores[0].device
            rows = torch.tensor(list(score_tokens), device=device)[:, None]
            cols = torch.tensor([v + [0] * (width - len(v)) for v in ids], device=device)
            mask = torch.arange(width, device=device) >= torch.tensor([len(v) for v in ids], device=device)[:, None]
            logits = output.scores[0][rows, cols].float().masked_fill(mask, float("-inf"))
            for (index, mapping), scores in zip(score_tokens.items(), logits.log_softmax(-1).tolist(), strict=True):
                action_scores[index] = dict(zip(mapping, scores[: len(mapping)], strict=True))
    replies = []
    for i, (row, row_logprobs) in enumerate(zip(generated.tolist(), chosen_logprobs, strict=True)):
        length = _trim_after_eos(row, eos_token_ids)
        replies.append(DecodedReply(tuple(row[:length]), tuple(row_logprobs[:length]), action_scores.get(i)))
    return replies


def find_single_token_replies(replies_batch: Sequence[Sequence[Sequence[int]]]) -> list[tuple[int, ...]] | None:
    """Each row's reply tokens when every reply is one token and no two of a row's replies share it, else None."""
    if any(len(reply) != 1 for replies in replies_batch for reply in replies):
        return None
    tokens_batch = [tuple(reply[0] for reply in replies) for replies in replies_batch]
    return tokens_batch if all(len(set(tokens)) == len(tokens) for tokens in tokens_batch) else None


def decode_single_token_replies(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    tokens_batch: Sequence[Sequence[int]],
    legal_action_ids_batch: Sequence[Sequence[int]],
    *,
    eos_token_id: int,
    temperature: float,
    top_p: float,
) -> list[DecodedReply]:
    """Pick each row's reply token (`tokens_batch[i][j]` writes `legal_action_ids_batch[i][j]`) from one forward, as
    `generate` masked to those tokens picks, then write `eos_token_id`, forced, at log-prob 0.

    Greedy at temperature 0 takes the highest logit, the lowest token id among ties as `generate`'s argmax over the
    vocabulary does; above it, samples the tempered logits after transformers' top-p filter through torch's RNG.
    """
    import torch  # noqa: PLC0415
    from transformers import TopPLogitsWarper  # noqa: PLC0415

    # Ascending token ids, so the first of tied logits is the lowest token id.
    pairs_batch = [
        sorted(zip(tokens, actions, strict=True))
        for tokens, actions in zip(tokens_batch, legal_action_ids_batch, strict=True)
    ]
    width = max(len(pairs) for pairs in pairs_batch)
    index = [[token for token, _ in pairs] + [0] * (width - len(pairs)) for pairs in pairs_batch]
    padded = [[False] * len(pairs) + [True] * (width - len(pairs)) for pairs in pairs_batch]
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            logits_to_keep=1,
            use_cache=False,
        )
        logits = output.logits[:, -1].float()
        legal = logits.gather(1, torch.tensor(index, device=logits.device))
        legal = legal.masked_fill(torch.tensor(padded, device=logits.device), float("-inf"))
        if temperature > 0.0:
            scores = legal / temperature
            if top_p < 1.0:
                scores = TopPLogitsWarper(top_p)(input_ids, scores)
            chosen = torch.multinomial(scores.softmax(-1), 1).squeeze(1)
        else:
            scores, chosen = legal, legal.argmax(-1)
        chosen_logprobs = scores.log_softmax(-1).gather(1, chosen[:, None]).squeeze(1).tolist()
        action_logprobs = legal.log_softmax(-1).tolist()
    return [
        DecodedReply(
            token_ids=(pairs[column][0], eos_token_id),
            logprobs=(logprob, 0.0),
            action_logprobs={action: row[slot] for slot, (_, action) in enumerate(pairs)},
        )
        for pairs, column, logprob, row in zip(
            pairs_batch, chosen.tolist(), chosen_logprobs, action_logprobs, strict=True
        )
    ]
