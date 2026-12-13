"""The `PolicyBackend` protocol a language-model policy decodes through, its `GenerationResult`, and a seeded mock.

`generate_batch` answers several chat prompts at once, in input order. `hf_backend.py` implements the protocol on a
local transformers model and `openai_backend.py` on an OpenAI-compatible server.
"""

import json
import math
import random
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from spire_halo.env.prompts import PromptMode, validate_prompt_mode
from spire_halo.policies.parsing import render_action_reply

# A reply the mock backend sends for an injected parse error: prose, in neither reply format.
MOCK_PARSE_ERROR_TEXT = "I will play my best card."

_COMPACT_ACTION_LINE = re.compile(r"([0-9]+) ")

Messages = Sequence[Mapping[str, str]]


class PolicyBackendError(RuntimeError):
    """A backend could not produce a reply (server error, refused request, malformed response)."""


@dataclass(frozen=True)
class GenerationResult:
    """One backend reply; the counts, token ids and log-probs are None where the backend does not report them.

    `latency_s` is the reply's share of its batch's time. `action_logprobs` maps each legal action id to the model's
    log-probability of its reply, renormalized over the legal replies at temperature 1, when the backend scored them all.
    """

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    token_ids: tuple[int, ...] | None = None
    logprobs: tuple[float, ...] | None = None
    action_logprobs: dict[int, float] | None = None


class PolicyBackend(Protocol):
    """Turns chat messages into replies; legal action ids let a backend constrain its decoding."""

    def generate(
        self,
        messages: Messages,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids: Sequence[int] | None = None,
    ) -> GenerationResult: ...

    def generate_batch(
        self,
        messages_batch: Sequence[Messages],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids_batch: Sequence[Sequence[int] | None] | None = None,
    ) -> list[GenerationResult]: ...

    def load_adapter(self, adapter_path: Path | str) -> None: ...

    def unload(self) -> None: ...


def resolve_legal_ids_batch(
    messages_batch: Sequence[Messages], legal_action_ids_batch: Sequence[Sequence[int] | None] | None
) -> list[Sequence[int] | None]:
    """One entry of legal ids (or None) per prompt; raises ValueError when the two batches differ in length."""
    if legal_action_ids_batch is None:
        return [None] * len(messages_batch)
    if len(legal_action_ids_batch) != len(messages_batch):
        raise ValueError(
            f"got {len(legal_action_ids_batch)} legal id lists for {len(messages_batch)} prompts; pass one per prompt"
        )
    return list(legal_action_ids_batch)


def _prompt_action_ids(messages: Messages) -> list[int]:
    content = messages[-1]["content"]
    try:
        return [action["id"] for action in json.loads(content)["actions"]]
    except (ValueError, TypeError, KeyError):
        pass
    lines = content.splitlines()
    if "actions:" not in lines:
        raise ValueError("the last message lists no actions; pass legal_action_ids")
    start = len(lines) - lines[::-1].index("actions:")
    return [int(match.group(1)) for line in lines[start:] if (match := _COMPACT_ACTION_LINE.match(line))]


class MockPolicyBackend:
    """A seeded CPU backend: replays `scripted_outputs` in order, then sends seeded replies in `mode`.

    Each seeded reply is a parse error with probability `parse_error_rate`, an id one past the largest
    legal id with probability `illegal_id_rate`, and otherwise a uniformly drawn legal id. The legal ids
    come from `legal_action_ids`, or else from the action list in the last message.
    """

    def __init__(
        self,
        *,
        mode: PromptMode = "json",
        seed: int = 0,
        scripted_outputs: Sequence[str] | None = None,
        parse_error_rate: float = 0.0,
        illegal_id_rate: float = 0.0,
    ) -> None:
        validate_prompt_mode(mode)
        rates = (parse_error_rate, illegal_id_rate)
        if not all(math.isfinite(rate) and rate >= 0.0 for rate in rates) or sum(rates) > 1.0:
            raise ValueError(
                f"error rates must be finite, non-negative and sum to at most 1, got parse_error_rate={parse_error_rate} "
                f"and illegal_id_rate={illegal_id_rate}"
            )
        self.mode = mode
        self.parse_error_rate = parse_error_rate
        self.illegal_id_rate = illegal_id_rate
        self.loaded_adapters: list[str] = []
        self.unloads = 0
        self._scripted = list(scripted_outputs or [])
        self._rng = random.Random(seed)

    def generate(
        self,
        messages: Messages,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids: Sequence[int] | None = None,
    ) -> GenerationResult:
        """Return the next scripted reply, else a seeded one; raises ValueError when no legal id is known."""
        start = time.perf_counter()
        if self._scripted:
            text = self._scripted.pop(0)
        else:
            legal = list(legal_action_ids) if legal_action_ids is not None else _prompt_action_ids(messages)
            if not legal:
                raise ValueError("no legal action id to reply with")
            draw = self._rng.random()
            if draw < self.parse_error_rate:
                text = MOCK_PARSE_ERROR_TEXT
            elif draw < self.parse_error_rate + self.illegal_id_rate:
                text = render_action_reply(max(legal) + 1, mode=self.mode)
            else:
                text = render_action_reply(self._rng.choice(legal), mode=self.mode)
        return GenerationResult(text=text, latency_s=time.perf_counter() - start)

    def generate_batch(
        self,
        messages_batch: Sequence[Messages],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids_batch: Sequence[Sequence[int] | None] | None = None,
    ) -> list[GenerationResult]:
        """Answer the prompts in order, exactly as that many `generate` calls would."""
        legal_batch = resolve_legal_ids_batch(messages_batch, legal_action_ids_batch)
        return [
            self.generate(messages, legal_action_ids=legal)
            for messages, legal in zip(messages_batch, legal_batch, strict=True)
        ]

    def load_adapter(self, adapter_path: Path | str) -> None:
        """Record `adapter_path` in `loaded_adapters`; the replies do not change."""
        self.loaded_adapters.append(str(adapter_path))

    def unload(self) -> None:
        """Count the call in `unloads`; the mock holds no weights."""
        self.unloads += 1
