"""The reply format of a language-model policy: rendering an action id as a reply, and parsing a reply strictly.

An id outside the legal list is reported as `illegal_action_id`, never remapped to a legal one.
"""

import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal

from spire_halo.env.prompts import PromptMode, validate_prompt_mode

_FENCED = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_CANONICAL_INT = re.compile(r"0|[1-9][0-9]*")

ParseStatus = Literal["valid", "parse_error", "illegal_action_id"]


@dataclass(frozen=True)
class ParsedAction:
    """A parsed reply: `action_id` is set only when `status` is `valid`; `parsed_value` keeps an illegal id."""

    action_id: int | None
    status: ParseStatus
    raw_text: str
    parsed_value: int | None
    error: str | None


def render_action_reply(action_id: int, *, mode: PromptMode = "json") -> str:
    """Return the exact reply `parse_action` reads as `action_id` in `mode`; raises ValueError on an unknown mode."""
    validate_prompt_mode(mode)
    return json.dumps({"action": action_id}) if mode == "json" else str(action_id)


def _parse_error(text: str, error: str) -> ParsedAction:
    return ParsedAction(action_id=None, status="parse_error", raw_text=text, parsed_value=None, error=error)


def _unique_key_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate keys in {keys}")
    return dict(pairs)


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not a JSON number")


def _json_action(text: str) -> int | str:
    """Return the int of a `{"action": <int>}` reply, or the reason the reply is malformed."""
    body = text.strip()
    if fenced := _FENCED.fullmatch(body):
        body = fenced.group(1)
    try:
        value = json.loads(body, object_pairs_hook=_unique_key_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        return f"not one JSON object: {error}"
    if not isinstance(value, dict) or list(value) != ["action"]:
        return 'expected exactly {"action": <int>}'
    action = value["action"]
    if type(action) is not int:
        return f"`action` must be a JSON integer, got {action!r}"
    return action


def _compact_action(text: str) -> int | str:
    """Return the int of a bare non-negative decimal reply, or the reason the reply is malformed."""
    body = text.strip()
    if not _CANONICAL_INT.fullmatch(body):
        return "expected one non-negative integer with no sign, leading zero or other text"
    try:
        return int(body)
    except ValueError as error:
        return str(error)


def parse_action(text: str, legal_ids: Collection[int], *, mode: PromptMode = "json") -> ParsedAction:
    """Parse a model reply strictly; an id outside `legal_ids` is `illegal_action_id`, never remapped.

    `json` takes exactly `{"action": <int>}`, bare or in one ``` fence; `compact` takes one canonical
    non-negative decimal. Surrounding whitespace is ignored. Raises ValueError on an unknown mode.
    """
    validate_prompt_mode(mode)
    value = _json_action(text) if mode == "json" else _compact_action(text)
    if isinstance(value, str):
        return _parse_error(text, value)
    if value not in legal_ids:
        return ParsedAction(
            action_id=None,
            status="illegal_action_id",
            raw_text=text,
            parsed_value=value,
            error=f"action {value} is not one of the legal ids {sorted(legal_ids)}",
        )
    return ParsedAction(action_id=value, status="valid", raw_text=text, parsed_value=value, error=None)
