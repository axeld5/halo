"""Chat prompts for a combat or full-run observation: the system prompt and the user message of each prompt mode.

`json` sends the observation as compact JSON and asks for `{"action": <id>}`; `compact` sends short
key-value lines and asks for the bare action number. A full-run observation (one carrying `act`) takes the run's
system prompt.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal, get_args

from spire_halo.env.health import health_text, validate_health

PromptMode = Literal["json", "compact"]

SYSTEM_PROMPTS: dict[PromptMode, str] = {
    "json": (
        "You are playing a Slay the Spire 2 combat. The user message is the current observation as JSON; "
        '`actions` lists every legal action by `id`. Reply with exactly {"action": <id>} and nothing else.'
    ),
    "compact": "Slay the Spire 2 combat. Reply with one action number from the actions list, nothing else.",
}
RUN_SYSTEM_PROMPTS: dict[PromptMode, str] = {
    "json": (
        "You are playing a full Slay the Spire 2 run. The user message is the current observation as JSON; "
        '`actions` lists every legal action by `id`. Reply with exactly {"action": <id>} and nothing else.'
    ),
    "compact": "Slay the Spire 2 run. Reply with one action number from the actions list, nothing else.",
}


def validate_prompt_mode(mode: str) -> None:
    """Raise ValueError when `mode` is not one of `PromptMode`'s values."""
    if mode not in get_args(PromptMode):
        raise ValueError(f"prompt mode must be one of {get_args(PromptMode)}, got {mode!r}")


def _compact_card(card: Mapping[str, Any]) -> str:
    text = f"{card['name']}({card.get('cost', '?')})"
    if "enchantment" in card:
        text += f"[{card['enchantment']}]"
    if "replay" in card:
        text += f"*{card['replay']}"
    return text


def _compact_powers(powers: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join(f"{power['name']} {power['amount']}" for power in powers) or "-"


def _compact_multiset(cards: Sequence[Mapping[str, Any]]) -> str:
    listed = ", ".join(_compact_card(card) + (f" x{card['count']}" if card["count"] > 1 else "") for card in cards)
    return listed or "-"


def _compact_pile(observation: Mapping[str, Any], pile: str) -> str:
    return f"{pile} {observation[f'{pile}_pile_count']}: {_compact_multiset(observation[f'{pile}_pile_cards'])}"


def _compact_intents(intents: Sequence[Mapping[str, Any]]) -> str:
    rendered = [
        f"{intent['type']} {intent['damage']}x{intent['hits']}" if "hits" in intent else intent["type"]
        for intent in intents
    ]
    return ", ".join(rendered) or "-"


def _compact_run_screen(obs: Mapping[str, Any]) -> list[str]:
    potions = ", ".join(f"{potion['slot']} {potion['name']}" for potion in obs["potions"])
    return [
        f"hp {obs['hp']}/{obs['max_hp']} gold {obs['gold']} over {int(obs['over'])} won {int(obs['won'])}",
        f"relics: {', '.join(relic['name'] for relic in obs['relics']) or '-'}",
        f"potions {len(obs['potions'])}/{obs['potion_slots']}: {potions or '-'}",
        f"deck {obs['deck_count']}: {_compact_multiset(obs['deck_cards'])}",
    ]


def _compact_text(obs: Mapping[str, Any]) -> str:
    lines = [f"{obs['character']} {obs['decision']}"]
    if "act" in obs:
        lines[0] += f" act {obs['act']} floor {obs['floor']}" + (f" room {obs['room']}" if obs.get("room") else "")
    if obs["in_combat"]:
        stars = f" stars {obs['stars']}" if "stars" in obs else ""
        lines[0] += f" round {obs['round']} turn {obs['turn']}"
        lines += [
            f"hp {obs['hp']}/{obs['max_hp']} block {obs['block']} energy {obs['energy']}/{obs['max_energy']}{stars}",
            f"powers: {_compact_powers(obs['powers'])}",
            f"relics: {', '.join(relic['name'] for relic in obs['relics']) or '-'}",
            f"potions: {', '.join(f'{potion["slot"]} {potion["name"]}' for potion in obs['potions']) or '-'}",
        ]
        if "orbs" in obs:
            orbs = ", ".join(f"{orb['id']} {orb['passive']}/{orb['evoke']}" for orb in obs["orbs"])
            lines.append(f"orbs {len(obs['orbs'])}/{obs['orb_slots']}: {orbs or '-'}")
        if "pets" in obs:
            pets = ", ".join(
                f"{pet['id']} hp {pet['hp']}/{pet['max_hp']} block {pet['block']} alive {int(pet['alive'])}"
                for pet in obs["pets"]
            )
            lines.append(f"pets: {pets or '-'}")
        lines.append("hand: " + (", ".join(f"{card['index']} {_compact_card(card)}" for card in obs["hand"]) or "-"))
        lines += [
            f"enemy {enemy['index']} {enemy['name']} hp {enemy['hp']}/{enemy['max_hp']} block {enemy['block']} "
            f"intent {_compact_intents(enemy['intents'])} powers: {_compact_powers(enemy['powers'])}"
            for enemy in obs["enemies"]
        ]
        lines += [_compact_pile(obs, pile) for pile in ("draw", "discard", "exhaust")]
    elif "deck_cards" in obs:
        lines += _compact_run_screen(obs)
    else:
        lines.append(f"hp {obs['hp']}/{obs['max_hp']} over {int(obs['over'])} won {int(obs['won'])}")
    lines.append("actions:")
    lines += [f"{action['id']} {action['action']}" for action in obs["actions"]]
    return "\n".join(lines)


def render_observation_prompt(
    observation: Mapping[str, Any], *, mode: PromptMode = "json", health_summary: str | None = None
) -> list[dict[str, str]]:
    """Return system and user chat messages for a combat or run observation; raises ValueError on an unknown mode."""
    validate_prompt_mode(mode)
    if mode == "json":
        user = json.dumps(observation, ensure_ascii=False, separators=(",", ":"))
    else:
        user = _compact_text(observation)
    validate_health(health_summary, mode)
    if health_summary:
        user = health_text(user, health_summary)
    system = (RUN_SYSTEM_PROMPTS if "act" in observation else SYSTEM_PROMPTS)[mode]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
