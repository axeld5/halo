"""Player-visible combat observations and deduplicated legal actions, from the engine's `state` JSON.

Hidden state stops here: the RNG counters and the enemies' next-move IDs are dropped, and the draw,
discard and exhaust piles become order-free multisets, so the draw order never reaches a policy.
"""

import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from spire_halo.env.localization import LocalizationCatalog

# Engine state keys that carry information the player cannot see; none may appear in an observation.
HIDDEN_KEYS = frozenset({"rng_counters", "draw", "move"})
X_COST = -1

_IF_UPGRADED = re.compile(r"\{IfUpgraded:show:([^|}]*)\|([^}]*)\}")
_EMPTY_CATALOG = LocalizationCatalog()


@dataclass(frozen=True)
class LegalAction:
    """One distinct action: `id` indexes the deduplicated list, `engine_action_id` the engine candidate it takes.

    `engine_action_ids` holds every engine candidate merged into it, `engine_action_id` first.
    """

    id: int
    action: str
    engine_action_id: int
    engine_action_ids: tuple[int, ...]
    raw_choice: tuple[Any, ...]


def find_hidden_keys(value: Any) -> list[str]:
    """Return every key in HIDDEN_KEYS found at any depth of nested mappings and sequences in `value`."""
    if isinstance(value, Mapping):
        found = [key for key in value if key in HIDDEN_KEYS]
        return found + [key for child in value.values() for key in find_hidden_keys(child)]
    if isinstance(value, list | tuple):
        return [key for child in value for key in find_hidden_keys(child)]
    return []


def entry_title(lookup: Callable[[str], str | None], entry_id: str | None) -> str | None:
    """The catalog's text for `entry_id`, else the ID itself."""
    return (lookup(entry_id) if entry_id is not None else None) or entry_id


def _card_key(card: Mapping[str, Any]) -> tuple[str, int, str]:
    # The whole `StateProbe.Card()` dict takes part, so cards differing in any probed attribute stay apart.
    return card["id"], card.get("up", 0), json.dumps(card, sort_keys=True)


def card_name(card: Mapping[str, Any], catalog: LocalizationCatalog) -> str:
    """The card's title with `+` (or `+N`) per upgrade."""
    title = entry_title(catalog.card_title, card["id"])
    upgrades = card.get("up", 0)
    return title if upgrades == 0 else f"{title}+" if upgrades == 1 else f"{title}+{upgrades}"


def _card_fields(card: Mapping[str, Any], catalog: LocalizationCatalog) -> dict[str, Any]:
    fields: dict[str, Any] = {"id": card["id"], "name": card_name(card, catalog), "upgraded": card.get("up", 0) > 0}
    if "cost" in card:
        fields["cost"] = "X" if card["cost"] == X_COST else card["cost"]
    if "ench" in card:
        fields["enchantment"] = card["ench"]
    if "replay" in card:
        fields["replay"] = card["replay"]
    return fields


def _card_description(card: Mapping[str, Any], catalog: LocalizationCatalog) -> str | None:
    text = catalog.card_description(card["id"])
    if text is None:
        return None
    branch = 1 if card.get("up", 0) > 0 else 2
    return " ".join(_IF_UPGRADED.sub(lambda match: match.group(branch), text).split())


def card_multiset(cards: Sequence[Mapping[str, Any]], catalog: LocalizationCatalog) -> list[dict[str, Any]]:
    """The cards as an order-free multiset: one entry per distinct probed card, sorted, with its `count`."""
    counts = Counter(_card_key(card) for card in cards)
    return [{**_card_fields(json.loads(key[2]), catalog), "count": counts[key]} for key in sorted(counts)]


def _powers(raw_powers: Sequence[Sequence[Any]], catalog: LocalizationCatalog) -> list[dict[str, Any]]:
    powers = []
    for power_id, amount in raw_powers:
        power: dict[str, Any] = {"id": power_id, "name": entry_title(catalog.power_title, power_id), "amount": amount}
        if (text := catalog.power_description(power_id)) is not None:
            power["description"] = " ".join(text.replace("{Amount}", str(amount)).split())
        powers.append(power)
    return powers


def _intent(intent_type: str, damage: int, hits: int) -> dict[str, Any]:
    return {"type": intent_type, "damage": damage, "hits": hits} if hits > 0 else {"type": intent_type}


def _enemy(index: int, enemy: Mapping[str, Any], catalog: LocalizationCatalog) -> dict[str, Any]:
    return {
        "index": index,
        "id": enemy["id"],
        "name": entry_title(catalog.monster_title, enemy["id"]),
        "hp": enemy["hp"],
        "max_hp": enemy["max_hp"],
        "block": enemy["block"],
        "alive": enemy["alive"],
        "powers": _powers(enemy["powers"], catalog),
        "intents": [_intent(*intent) for intent in enemy.get("intents", [])],
    }


def _combat_fields(raw_state: Mapping[str, Any], catalog: LocalizationCatalog) -> dict[str, Any]:
    player = raw_state["player"]
    fields: dict[str, Any] = {
        "hp": player["hp"],
        "max_hp": player["max_hp"],
        "block": player["block"],
        "energy": player["energy"],
        "max_energy": player["max_energy"],
    }
    if player.get("stars"):
        fields["stars"] = player["stars"]
    fields["gold"] = player["gold"]
    fields["powers"] = _powers(player["powers"], catalog)
    fields["relics"] = [{"id": relic, "name": entry_title(catalog.relic_title, relic)} for relic in player["relics"]]
    fields["potions"] = [
        {"slot": slot, "id": potion, "name": entry_title(catalog.potion_title, potion)}
        for slot, potion in enumerate(player["potions"])
        if potion is not None
    ]
    if player.get("orb_slots"):
        fields["orb_slots"] = player["orb_slots"]
        fields["orbs"] = [{"id": orb, "passive": passive, "evoke": evoke} for orb, passive, evoke in player["orbs"]]
    hand = []
    for index, card in enumerate(raw_state["hand"]):
        entry = {"index": index, **_card_fields(card, catalog)}
        if (description := _card_description(card, catalog)) is not None:
            entry["description"] = description
        hand.append(entry)
    fields["hand"] = hand
    for pile in ("draw", "discard", "exhaust"):
        fields[f"{pile}_pile_count"] = len(raw_state[pile])
        fields[f"{pile}_pile_cards"] = card_multiset(raw_state[pile], catalog)
    if "pets" in raw_state:
        fields["pets"] = [
            {key: pet[key] for key in ("id", "hp", "max_hp", "block", "alive")} for pet in raw_state["pets"]
        ]
    fields["enemies"] = [
        _enemy(index, enemy, catalog) for index, enemy in enumerate(raw_state["enemies"]) if enemy["alive"]
    ]
    return fields


def serialize_observation(
    raw_state: Mapping[str, Any], catalog: LocalizationCatalog | None = None, *, character: str = "IRONCLAD"
) -> dict[str, Any]:
    """Return the player-visible observation of an engine `state()` reply, deterministic in its JSON form.

    Enemies keep the engine's indices, which the actions' targets use; dead enemies are left out.
    Raises ValueError on a state in combat with no player record.
    """
    catalog = _EMPTY_CATALOG if catalog is None else catalog
    in_combat = bool(raw_state.get("in_combat"))
    observation: dict[str, Any] = {"character": character, "decision": raw_state.get("decision")}
    if in_combat:
        if "player" not in raw_state:
            raise ValueError("an in-combat engine state has no `player` record; the engine reply is malformed")
        observation["round"] = raw_state.get("round")
        observation["turn"] = raw_state.get("player_turn")
    observation |= {"over": bool(raw_state.get("over")), "won": bool(raw_state.get("won")), "in_combat": in_combat}
    if in_combat:
        observation |= _combat_fields(raw_state, catalog)
    else:
        run = raw_state["run"]
        observation |= {"hp": run["hp"], "max_hp": run["max_hp"], "gold": run["gold"]}
    observation["actions"] = [
        {"id": action.id, "action": action.action} for action in build_legal_actions(raw_state, catalog)
    ]
    return observation


def _checked_index(kind: str, index: int, items: Sequence[Any]) -> int:
    if not 0 <= index < len(items):
        raise ValueError(f"engine choice {kind!r} names position {index} of a list of {len(items)}")
    return index


def _target_text(raw_state: Mapping[str, Any], target: int | None, catalog: LocalizationCatalog) -> str:
    if target is None:
        return ""
    enemy = raw_state["enemies"][_checked_index("target", target, raw_state["enemies"])]
    return f" on {entry_title(catalog.monster_title, enemy['id'])} [{target}]"


def _potion_at(raw_state: Mapping[str, Any], kind: str, slot: int) -> str:
    potions = raw_state["player"]["potions"]
    return potions[_checked_index(kind, slot, potions)]


def _describe_choice(
    raw_state: Mapping[str, Any], engine_action_id: int, choice: Sequence[Any], catalog: LocalizationCatalog
) -> tuple[tuple[Any, ...] | None, str, str]:
    """Return (merge key or None to never merge, action text, detail that tells same-text actions apart)."""
    match choice[0]:
        case "play":
            _, hand_index, target = choice
            card = raw_state["hand"][_checked_index("play", hand_index, raw_state["hand"])]
            text = f"Play {card_name(card, catalog)}{_target_text(raw_state, target, catalog)}"
            return ("play", _card_key(card), target), text, f"hand {hand_index}"
        case "potion":
            _, slot, target = choice
            potion = _potion_at(raw_state, "potion", slot)
            text = f"Use {entry_title(catalog.potion_title, potion)}{_target_text(raw_state, target, catalog)}"
            return ("potion", potion, target), text, f"slot {slot}"
        case "discard_potion":
            _, slot = choice
            potion = _potion_at(raw_state, "discard_potion", slot)
            return ("discard_potion", potion), f"Discard {entry_title(catalog.potion_title, potion)}", f"slot {slot}"
        case "end_turn":
            return ("end_turn",), "End turn", ""
        case "select":
            # A select candidate carries no cost or enchantment, so equal-looking copies are never merged.
            _, card_id, upgrades, nth = choice
            return None, f"Select {card_name({'id': card_id, 'up': upgrades}, catalog)}", f"copy {nth + 1}"
        case "confirm":
            return ("confirm",), "Confirm selection", ""
        case "cancel":
            return ("cancel",), "Cancel selection", ""
        case kind:
            return None, str(kind), f"candidate {engine_action_id}"


# Describes engine candidate `i`, `choice`: (merge key or None to never merge, action text, detail that tells
# same-text actions apart).
ChoiceDescriber = Callable[[int, Sequence[Any]], tuple[tuple[Any, ...] | None, str, str]]


def merge_legal_actions(choices: Sequence[Sequence[Any]], describe: ChoiceDescriber) -> list[LegalAction]:
    """Return the distinct actions of `choices`, ids 0..M-1: candidates whose `describe` keys are equal merge, first
    taken, and same-text actions read their details. Candidates the probe prints alike are never merged."""
    kept: list[tuple[str, str, list[int], tuple[Any, ...]]] = []
    merged: dict[tuple[Any, ...], list[int]] = {}
    seen_choices: set[str] = set()
    for engine_action_id, choice in enumerate(choices):
        key, text, detail = describe(engine_action_id, choice)
        raw_key = json.dumps(choice)
        if raw_key in seen_choices:
            # The probe prints these candidates alike (a target that is not an enemy reads as null): keep both.
            key, detail = None, f"candidate {engine_action_id}"
        seen_choices.add(raw_key)
        if key in merged:
            merged[key].append(engine_action_id)
            continue
        engine_action_ids = [engine_action_id]
        if key is not None:
            merged[key] = engine_action_ids
        kept.append((text, detail, engine_action_ids, tuple(choice)))
    text_counts = Counter(text for text, *_ in kept)
    return [
        LegalAction(
            id=index,
            action=f"{text} ({detail})" if text_counts[text] > 1 else text,
            engine_action_id=engine_action_ids[0],
            engine_action_ids=tuple(engine_action_ids),
            raw_choice=choice,
        )
        for index, (text, detail, engine_action_ids, choice) in enumerate(kept)
    ]


def build_legal_actions(raw_state: Mapping[str, Any], catalog: LocalizationCatalog | None = None) -> list[LegalAction]:
    """Return the state's distinct legal actions, ids 0..M-1, each with the engine candidates it merges, first taken.

    Plays merge only for the same target and an identical `StateProbe.Card()` dict, potions for the same
    potion and target. A finished combat has none, whatever choices the screen after it leaves. Raises ValueError
    on a choice naming an absent card, slot or enemy.
    """
    catalog = _EMPTY_CATALOG if catalog is None else catalog
    if raw_state.get("over") or not raw_state.get("in_combat"):
        return []
    return merge_legal_actions(
        raw_state.get("choices") or [], lambda index, choice: _describe_choice(raw_state, index, choice, catalog)
    )
