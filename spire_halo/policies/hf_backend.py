"""`HFPolicyBackend`: a local transformers chat model as a policy backend, batched and with optional legal-reply masking.

By default a batch is left-padded to its longest prompt and decoded in one `generate` call, or one forward when every legal
reply is one token, so every row's reply starts at the same index; a PEFT LoRA adapter can be swapped in place.
"""

import gc
import json
import time
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Self, get_args

from spire_halo.env.prompts import PromptMode, validate_prompt_mode
from spire_halo.policies.backends import GenerationResult, Messages, resolve_legal_ids_batch
from spire_halo.policies.batch_decoding import (
    DecodedReply,
    decode_single_token_replies,
    find_single_token_replies,
    generate_replies,
)
from spire_halo.policies.hf_chat import EncodedPrompt, encode_prompts, load_hf_chat_model, resolve_continuation_ids
from spire_halo.policies.parsing import render_action_reply


class _LegalReplyPrefixes:
    """A `prefix_allowed_tokens_fn` that lets batch row `i` write only one of `replies_batch[i]`, then EOS.

    Every row is left-padded to `prompt_length`, so each reply starts there. A row that has written EOS is
    finished (generate pads it) and is offered EOS again, since transformers refuses an empty allowed list.
    transformers applies the mask before temperature, top-k and top-p, so sampling never sees a masked-out row.
    """

    def __init__(
        self, prompt_length: int, replies_batch: Sequence[Sequence[Sequence[int]]], eos_token_ids: Collection[int]
    ) -> None:
        self._prompt_length = prompt_length
        self._replies_batch = [[tuple(reply) for reply in replies] for replies in replies_batch]
        self._eos_token_ids = set(eos_token_ids)

    def __call__(self, batch_id: int, input_ids: Any) -> list[int]:
        written = tuple(input_ids.tolist()[self._prompt_length :])
        replies = self._replies_batch[batch_id]
        if self._eos_token_ids.intersection(written):
            return sorted(self._eos_token_ids)
        allowed = {
            reply[len(written)] for reply in replies if len(reply) > len(written) and reply[: len(written)] == written
        }
        if written in replies:
            allowed |= self._eos_token_ids
        return sorted(allowed)


def _token_ids(value: Any) -> set[int]:
    values = [value] if isinstance(value, int) else value if isinstance(value, list | tuple) else []
    return {token for token in values if isinstance(token, int)}


class HFPolicyBackend:
    """A transformers backend for any chat model, with an optional PEFT LoRA adapter swapped in place.

    The model loads on the first `generate` (or `load`), as `AutoModelForImageTextToText` when transformers maps the
    checkpoint's `model_type` to it, else `AutoModelForCausalLM`; `seed` seeds torch at the first load only, so a
    reload after `unload` replays no draw. `constrain_legal_actions` lets decoding write only
    `render_action_reply(id, mode=mode)` for a legal id, then EOS, so it needs `mode`.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        adapter_path: Path | str | None = None,
        pad_token: str | None = None,
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
        chat_template_kwargs: Mapping[str, Any] | None = None,
        constrain_legal_actions: bool = False,
        score_mixed_batches: bool = False,
        mode: PromptMode | None = None,
        seed: int | None = None,
    ) -> None:
        if mode is not None:
            validate_prompt_mode(mode)
        if constrain_legal_actions and mode is None:
            raise ValueError(
                f"constrain_legal_actions needs the reply format to force; pass mode={get_args(PromptMode)}"
            )
        self.model_name_or_path = model_name_or_path
        self.adapter_path = None if adapter_path is None else str(adapter_path)
        self.pad_token = pad_token
        self.torch_dtype = torch_dtype
        self.device_map = device_map
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        if score_mixed_batches and not constrain_legal_actions:
            raise ValueError("score_mixed_batches requires constrain_legal_actions")
        self.score_mixed_batches = score_mixed_batches
        self.constrain_legal_actions = constrain_legal_actions
        self.mode = mode
        self.seed = seed
        self._model: Any = None
        self._tokenizer: Any = None
        self._adapter_count = 0
        self._adapter_name: str | None = None
        self._seeded = False

    @classmethod
    def from_loaded(cls, model: Any, tokenizer: Any, *, model_name_or_path: str, **options: Any) -> Self:
        """A backend that decodes with `model` and `tokenizer` already in memory, such as a model mid-training.

        It loads nothing and seeds nothing; `unload` only drops its references. `options` are the constructor's.
        """
        backend = cls(model_name_or_path, **options)
        backend._tokenizer, backend._model = tokenizer, model
        return backend

    def load(self) -> None:
        """Load the tokenizer, the base model and `adapter_path` once; later calls do nothing."""
        if self._model is not None:
            return
        import torch  # noqa: PLC0415

        if self.seed is not None and not self._seeded:
            torch.manual_seed(self.seed)
            self._seeded = True
        tokenizer, model = load_hf_chat_model(
            self.model_name_or_path, torch_dtype=self.torch_dtype, device_map=self.device_map, pad_token=self.pad_token
        )
        model.eval()
        self._tokenizer, self._model = tokenizer, model
        if self.adapter_path is not None:
            self.load_adapter(self.adapter_path)

    def load_adapter(self, adapter_path: Path | str) -> None:
        """Swap in the LoRA adapter at `adapter_path` and drop the previous one; the base weights stay shared.

        An adapter whose `adapter_config.json` names another base (one trained on a merged earlier adapter) drops
        the loaded model, so the next `load` reads that base and then the adapter.
        """
        config_file = Path(adapter_path) / "adapter_config.json"
        if config_file.is_file():
            base = json.loads(config_file.read_text(encoding="utf-8")).get("base_model_name_or_path")
            if base and base != self.model_name_or_path:
                self.model_name_or_path = base
                self.unload()
        self.adapter_path = str(adapter_path)
        if self._model is None:
            return
        from peft import PeftModel  # noqa: PLC0415

        self._adapter_count += 1
        name = f"adapter_{self._adapter_count}"
        if isinstance(self._model, PeftModel):
            self._model.load_adapter(self.adapter_path, adapter_name=name, is_trainable=False)
            self._model.set_adapter(name, inference_mode=True)
            self._model.delete_adapter(self._adapter_name)
        else:
            self._model = PeftModel.from_pretrained(
                self._model, self.adapter_path, adapter_name=name, is_trainable=False
            )
        self._model.eval()
        self._adapter_name = name

    def unload(self) -> None:
        """Free the model and its GPU memory (another process may train there); the next `generate` loads it again."""
        if self._model is None:
            return
        import torch  # noqa: PLC0415

        self._model = self._tokenizer = self._adapter_name = None
        # A PEFT wrapper and its base hold reference cycles, so their CUDA tensors are freed only by a collection.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(
        self,
        messages: Messages,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids: Sequence[int] | None = None,
    ) -> GenerationResult:
        """`generate_batch` of the one prompt; a batch of one is never padded."""
        options = {"max_new_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p}
        return self.generate_batch([messages], legal_action_ids_batch=[legal_action_ids], **options)[0]

    def generate_batch(
        self,
        messages_batch: Sequence[Messages],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids_batch: Sequence[Sequence[int] | None] | None = None,
    ) -> list[GenerationResult]:
        """Decode every prompt left-padded in one batch, greedy at temperature 0; replies in input order.

        Under `constrain_legal_actions`, a batch whose legal replies are each one token is decided by one forward: a
        reply is that token then the tokenizer's EOS (else the smallest EOS id; with several, `generate` may end on
        another, of the same text) and carries `action_logprobs`. Any other batch takes one `generate` call that reads
        no option from the checkpoint's generation config. Log-probs are those of the distribution sampled from (0 for
        a forced EOS); each reply's `latency_s` is the batch's time over its size.

        With score_mixed_batches, greedy constrained decoding reuses the first generation scores for rows
        with distinct single-token options. The original batch stays intact.

        Raises ValueError on `max_new_tokens` below 1, under `constrain_legal_actions` without a prompt's legal ids, or
        when a reply's tokens are not a continuation of its prompt's (the tokenizer merges across the boundary, so no
        mask is exact). A prompt gets the BOS the tokenizer emits when its template renders none, as Halo's trainer
        adds it.
        """
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be at least 1, got {max_new_tokens}")
        legal_batch = resolve_legal_ids_batch(messages_batch, legal_action_ids_batch)
        if not messages_batch:
            return []
        self.load()
        tokenizer = self._tokenizer
        start = time.perf_counter()
        encoded = encode_prompts(tokenizer, messages_batch, self.chat_template_kwargs)
        eos_token_ids = self._eos_token_ids()
        replies_batch = self._legal_reply_ids(encoded, legal_batch, eos_token_ids)
        replies = self._decode_batch(
            encoded,
            legal_batch,
            replies_batch,
            eos_token_ids,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )
        latency_s = (time.perf_counter() - start) / len(messages_batch)
        return [
            GenerationResult(
                text=tokenizer.decode(reply.token_ids, skip_special_tokens=True),
                prompt_tokens=len(prompt.input_ids),
                completion_tokens=len(reply.token_ids),
                latency_s=latency_s,
                token_ids=reply.token_ids,
                logprobs=reply.logprobs,
                action_logprobs=reply.action_logprobs,
            )
            for prompt, reply in zip(encoded, replies, strict=True)
        ]

    def _decode_batch(
        self,
        encoded: Sequence[EncodedPrompt],
        legal_batch: Sequence[Sequence[int] | None],
        replies_batch: list[list[list[int]]] | None,
        eos_token_ids: set[int],
        *,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ) -> list[DecodedReply]:
        tokenizer = self._tokenizer
        input_ids, attention_mask, pad_token_id = self._left_pad(encoded, eos_token_ids)
        options = {"temperature": temperature, "top_p": top_p}
        if replies_batch is not None and (tokens_batch := find_single_token_replies(replies_batch)) is not None:
            eos = tokenizer.eos_token_id if tokenizer.eos_token_id in eos_token_ids else min(eos_token_ids)
            replies = decode_single_token_replies(
                self._model, input_ids, attention_mask, tokens_batch, legal_batch, eos_token_id=eos, **options
            )
        else:
            if replies_batch is not None:
                if self.score_mixed_batches and temperature == 0:
                    scores = {}
                    for i, (choices, legal_ids) in enumerate(zip(replies_batch, legal_batch, strict=True)):
                        tokens = find_single_token_replies([choices])
                        if tokens is not None and legal_ids is not None:
                            scores[i] = dict(zip(legal_ids, tokens[0], strict=True))
                    options["score_tokens"] = scores
                options["prefix_allowed_tokens_fn"] = _LegalReplyPrefixes(
                    input_ids.shape[1], replies_batch, eos_token_ids
                )
                max_new_tokens = max(len(reply) for replies in replies_batch for reply in replies) + 1
            options |= {"eos_token_ids": eos_token_ids, "pad_token_id": pad_token_id, "max_new_tokens": max_new_tokens}
            replies = generate_replies(self._model, input_ids, attention_mask, **options)
        return replies

    def _eos_token_ids(self) -> set[int]:
        """Halo's `resolve_eos_token_ids` minus its text-config fallback, whose unset class default (Inkling's 2, `#`)
        would end replies: the tokenizer's and config's eos, and the generation config's but a pad only it lists."""
        tokenizer, model = self._tokenizer, self._model
        declared = _token_ids(tokenizer.eos_token_id) | _token_ids(getattr(model.config, "eos_token_id", None))
        served = _token_ids(getattr(model.generation_config, "eos_token_id", None)) - declared
        served.discard(tokenizer.pad_token_id)
        return declared | served

    def _legal_reply_ids(
        self, prompts: Sequence[EncodedPrompt], legal_batch: Sequence[Sequence[int] | None], eos_token_ids: set[int]
    ) -> list[list[list[int]]] | None:
        """Each prompt's legal replies as tokens under `constrain_legal_actions`, else None."""
        if not self.constrain_legal_actions:
            return None
        if not eos_token_ids:
            raise ValueError(f"{self.model_name_or_path} names no EOS token to end a constrained reply")
        if not all(legal_batch):
            raise ValueError("constrain_legal_actions needs the legal action ids; pass legal_action_ids")
        replies_batch = [
            [render_action_reply(action_id, mode=self.mode) for action_id in legal] for legal in legal_batch
        ]
        resolved = resolve_continuation_ids(self._tokenizer, prompts, replies_batch)
        for replies, reply_ids in zip(replies_batch, resolved, strict=True):
            for reply, ids in zip(replies, reply_ids, strict=True):
                if ids is None:
                    raise ValueError(
                        f"the tokenizer of {self.model_name_or_path} merges reply {reply!r} into the prompt's last "
                        "token, so legal-action masking cannot be exact; set constrain_legal_actions=False"
                    )
        return resolved

    def _left_pad(self, prompts: Sequence[EncodedPrompt], eos_token_ids: set[int]) -> tuple[Any, Any, int | None]:
        """The prompts left-padded to the longest as (input_ids, attention_mask) on the model's device, and the pad id."""
        import torch  # noqa: PLC0415

        tokenizer, rows = self._tokenizer, [list(prompt.input_ids) for prompt in prompts]
        width = max(len(row) for row in rows)
        fallbacks = (tokenizer.pad_token_id, tokenizer.eos_token_id)
        pad_token_id = next((token for token in fallbacks if token is not None), min(eos_token_ids, default=None))
        if pad_token_id is None and width != min(len(row) for row in rows):
            raise ValueError(f"{self.model_name_or_path} has no pad or EOS token to left-pad with; set pad_token")
        padding = [width - len(row) for row in rows]
        input_ids = [[pad_token_id] * pad + row for pad, row in zip(padding, rows, strict=True)]
        attention_mask = [[0] * pad + [1] * (width - pad) for pad in padding]
        device = self._model.device
        return torch.tensor(input_ids, device=device), torch.tensor(attention_mask, device=device), pad_token_id
