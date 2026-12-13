"""`LLMActionPolicy`: prompts a generation backend with rendered observations and parses its replies strictly.

A reply that does not parse, or names an id outside the legal list, is marked for the runner to charge
through `record_invalid_action`; no legal action is ever taken in its place.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spire_halo.env.health import validate_health
from spire_halo.env.prompts import PromptMode, render_observation_prompt, validate_prompt_mode
from spire_halo.policies.backends import GenerationResult, PolicyBackend
from spire_halo.policies.parsing import ParsedAction, parse_action


@dataclass(frozen=True)
class DecisionRecord:
    """One decision: the prompt sent, the reply and its parse; `invalid_recorded` marks a reply the runner charges."""

    step_index: int
    prompt: list[dict[str, str]]
    raw_text: str
    parsed: ParsedAction
    generation: GenerationResult
    legal_action_ids: tuple[int, ...]
    invalid_recorded: bool


class LLMActionPolicy:
    """Prompts a backend with the rendered observation and parses its reply strictly in `prompt_mode`."""

    def __init__(
        self,
        backend: PolicyBackend,
        *,
        prompt_mode: PromptMode = "json",
        health_summary: str | None = None,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> None:
        validate_prompt_mode(prompt_mode)
        # A backend that writes a fixed reply format (the mock, a constrained HF model) exposes it as `mode`.
        backend_mode = getattr(backend, "mode", None)
        if backend_mode not in (None, prompt_mode):
            raise ValueError(f"the backend writes {backend_mode!r} replies but the policy parses {prompt_mode!r}")
        if max_new_tokens < 1 or temperature < 0.0 or not 0.0 < top_p <= 1.0:
            raise ValueError(
                f"need max_new_tokens >= 1, temperature >= 0 and 0 < top_p <= 1, got {max_new_tokens}, "
                f"{temperature} and {top_p}"
            )
        validate_health(health_summary, prompt_mode)
        self.health_summary = health_summary
        self.backend = backend
        self.prompt_mode = prompt_mode
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def decide(
        self, observation: Mapping[str, Any], legal_actions: Sequence[Mapping[str, Any]], *, step_index: int = 0
    ) -> DecisionRecord:
        """Ask the backend for an action and parse it; raises ValueError when there is no legal action."""
        return self.decide_batch([observation], [legal_actions], step_indices=[step_index])[0]

    def decide_batch(
        self,
        observations: Sequence[Mapping[str, Any]],
        legal_actions_batch: Sequence[Sequence[Mapping[str, Any]]],
        *,
        step_indices: Sequence[int] | None = None,
    ) -> list[DecisionRecord]:
        """`decide` on several combats with one `generate_batch` call; records in input order.

        `step_indices` defaults to 0 for every combat. Raises ValueError when the three lists differ in length or a
        combat has no legal action.
        """
        if len(observations) != len(legal_actions_batch):
            raise ValueError(
                f"got {len(observations)} observations and {len(legal_actions_batch)} legal action lists; "
                "pass one of each per combat"
            )
        prompts = [
            render_observation_prompt(observation, mode=self.prompt_mode, health_summary=self.health_summary)
            for observation in observations
        ]
        legal_ids_batch = [tuple(action["id"] for action in legal_actions) for legal_actions in legal_actions_batch]
        return self.decide_prompts(prompts, legal_ids_batch, step_indices=step_indices)

    def decide_prompts(
        self,
        prompts: Sequence[list[dict[str, str]]],
        legal_ids_batch: Sequence[Sequence[int]],
        *,
        step_indices: Sequence[int] | None = None,
    ) -> list[DecisionRecord]:
        """`decide_batch` on prompts already rendered in `prompt_mode`, each with its legal action ids.

        Raises ValueError when the lists differ in length or a prompt has no legal action.
        """
        step_indices = [0] * len(prompts) if step_indices is None else list(step_indices)
        if not len(prompts) == len(legal_ids_batch) == len(step_indices):
            raise ValueError(
                f"got {len(prompts)} prompts, {len(legal_ids_batch)} legal id lists and {len(step_indices)} step "
                "indices; pass one of each per combat"
            )
        legal_ids_batch = [tuple(legal_ids) for legal_ids in legal_ids_batch]
        if not all(legal_ids_batch):
            raise ValueError("no legal action to choose from; the combat is over")
        generations = self.backend.generate_batch(
            prompts,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            legal_action_ids_batch=legal_ids_batch,
        )
        records = []
        for step_index, prompt, generation, legal_ids in zip(
            step_indices, prompts, generations, legal_ids_batch, strict=True
        ):
            parsed = parse_action(generation.text, legal_ids, mode=self.prompt_mode)
            records.append(
                DecisionRecord(
                    step_index=step_index,
                    prompt=prompt,
                    raw_text=generation.text,
                    parsed=parsed,
                    generation=generation,
                    legal_action_ids=legal_ids,
                    invalid_recorded=parsed.status != "valid",
                )
            )
        return records

    def load_adapter(self, adapter_path: Path | str) -> None:
        """Load `adapter_path` into the backend."""
        self.backend.load_adapter(adapter_path)
