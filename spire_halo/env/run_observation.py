"""Player-visible full-run observations and the legal actions of every screen of a run.

A combat reads as `serialize_observation` builds it, plus the act (1-based) and floor; a screen outside combat (map,
event, rewards, shop, rest site, card select) shows the deck as an order-free multiset, the relics, potions and its
distinct actions. The RNG counters, the pre-drawn encounters and other acts' maps never reach a policy.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from spire_halo.env.localization import LocalizationCatalog
from spire_halo.env.observation import (
    LegalAction,
    build_legal_actions,
    card_multiset,
    card_name,
    entry_title,
    merge_legal_actions,
    serialize_observation,
)
from spire_halo.env.protocol import FrameHeader

_EMPTY_CATALOG = LocalizationCatalog()
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z])(?=[A-Z])")


def extract_visible_map_rooms(run_info: Mapping[str, Any]) -> dict[tuple[int, int], str]:
    """The current act's map as `(row, col) -> room type` from a `runinfo` reply; the act room lists are not read.

    Raises ValueError on a map entry that is not `[row, col, type, children]`.
    """
    rooms = {}
    for entry in run_info.get("map") or ():
        if not isinstance(entry, Sequence) or len(entry) < 3 or not isinstance(entry[2], str):
            raise ValueError(f"runinfo map entry {entry!r} is not [row, col, type, children]")
        rooms[(int(entry[0]), int(entry[1]))] = entry[2]
    return rooms


def _room_text(kind: str) -> str:
    return _CAMEL_BOUNDARY.sub(" ", kind)


def _offered_card(card_id: str, catalog: LocalizationCatalog) -> str:
    # Rewards and shop stock name an upgraded card as `ID+`.
    return card_name({"id": card_id.removesuffix("+"), "up": int(card_id.endswith("+"))}, catalog)


def _event_text(label: str, catalog: LocalizationCatalog) -> str:
    option = label.rsplit(".", 1)[-1]
    # Neow's options are relics: `NEOW.pages.INITIAL.options.<RELIC_ID>`.
    title = catalog.event_option_title(label) or catalog.relic_title(option) or option.replace("_", " ").title()
    description = catalog.event_option_description(label) or catalog.relic_description(option)
    return f"Choose {title}: {' '.join(description.split())}" if description else f"Choose {title}"


def _reward_text(kind: str, value: Any, catalog: LocalizationCatalog) -> str:
    match kind:
        case "GOLD":
            return f"Take {value} gold"
        case "POTION":
            return f"Take potion {entry_title(catalog.potion_title, value)}"
        case "RELIC":
            return f"Take relic {entry_title(catalog.relic_title, value)}"
        case "CARDS":
            return f"Open card reward ({', '.join(_offered_card(card, catalog) for card in value or ())})"
    return f"Take {kind} reward"


def _buy_text(kind: str, entry_id: str | None, price: int, catalog: LocalizationCatalog) -> str:
    match kind:
        case "CARD":
            item = f"card {_offered_card(entry_id, catalog)}"
        case "RELIC":
            item = f"relic {entry_title(catalog.relic_title, entry_id)}"
        case "POTION":
            item = f"potion {entry_title(catalog.potion_title, entry_id)}"
        case _:
            item = "a card removal"
    return f"Buy {item} for {price} gold"


def _describe_run_choice(
    index: int,
    choice: Sequence[Any],
    catalog: LocalizationCatalog,
    map_rooms: Mapping[tuple[int, int], str] | None,
) -> tuple[None, str, str]:
    """(no merge key, action text, detail) of a candidate outside combat; no two such candidates merge."""
    detail = f"option {index}"
    match choice[0]:
        case "map":
            _, row, col = choice
            room = (map_rooms or {}).get((row, col))
            text = f"Go to {_room_text(room)} (row {row}, col {col})" if room else f"Go to row {row}, col {col}"
        case "event":
            text = _event_text(choice[1], catalog)
        case "reward":
            text = _reward_text(choice[1], choice[2], catalog)
        case "leave":
            text = "Leave / proceed"
        case "cancel":
            text = "Cancel selection"
        case "potion":
            text = f"Use {entry_title(catalog.potion_title, choice[1])}"
        case "discard_potion":
            text = f"Discard {entry_title(catalog.potion_title, choice[1])}"
        case "card_reward":
            text = f"Take card {card_name({'id': choice[1], 'up': choice[2]}, catalog)}"
        case "card_alt":
            key = str(choice[1]).removeprefix("ALT:")
            text = "Skip card reward" if key == "SKIP" else f"Card reward option {key.replace('_', ' ').title()}"
        case "bundle":
            text = f"Take bundle {choice[1] + 1}"
        case "rest":
            text = f"Rest site: {catalog.rest_option_title(choice[1]) or str(choice[1]).title()}"
        case "buy":
            text = _buy_text(choice[1], choice[2], choice[3], catalog)
        case "relic":
            text = f"Take relic {entry_title(catalog.relic_title, choice[1])}"
        case "skip_relic":
            text = "Skip relic"
        case "cell":
            text = f"Pick cell ({choice[1]}, {choice[2]}) with tool {choice[3]}"
        case "select":
            # As in combat, a select candidate carries no cost or enchantment, so equal-looking copies stay apart.
            _, card_id, upgrades, nth = choice
            text, detail = f"Select {card_name({'id': card_id, 'up': upgrades}, catalog)}", f"copy {nth + 1}"
        case "confirm":
            text = "Confirm selection"
        case kind:
            text = str(kind)
    return None, text, detail


def build_run_legal_actions(
    raw_state: Mapping[str, Any],
    catalog: LocalizationCatalog | None = None,
    map_rooms: Mapping[tuple[int, int], str] | None = None,
) -> list[LegalAction]:
    """The distinct legal actions of any run position: `build_legal_actions` in combat, one per candidate outside it,
    map moves labelled with their room type from `map_rooms`. A finished run has none."""
    catalog = _EMPTY_CATALOG if catalog is None else catalog
    if raw_state.get("over"):
        return []
    if raw_state.get("in_combat"):
        return build_legal_actions(raw_state, catalog)
    return merge_legal_actions(
        raw_state.get("choices") or [],
        lambda index, choice: _describe_run_choice(index, choice, catalog, map_rooms),
    )


def build_run_observation(
    raw_state: Mapping[str, Any],
    *,
    catalog: LocalizationCatalog | None,
    spec: Mapping[str, Any],
    header: FrameHeader,
    map_rooms: Mapping[tuple[int, int], str] | None = None,
) -> dict[str, Any]:
    """The player-visible observation of a run position, deterministic in its JSON form.

    `spec` names the run's `character`; `header` is the position's frame header, whose act (0-based) and floor the
    observation carries as `act` (1-based) and `floor`. Raises ValueError on a state outside combat with no `run`.
    """
    catalog = _EMPTY_CATALOG if catalog is None else catalog
    head = {"character": spec["character"], "decision": raw_state.get("decision"), "act": header.act + 1}
    head["floor"] = header.floor
    if raw_state.get("in_combat"):
        return head | serialize_observation(raw_state, catalog, character=spec["character"])
    if "run" not in raw_state:
        raise ValueError("an engine state outside combat has no `run` record; the engine reply is malformed")
    run = raw_state["run"]
    return head | {
        "in_combat": False,
        "over": bool(raw_state.get("over")),
        "won": bool(raw_state.get("won")),
        "room": run.get("room"),
        "hp": run["hp"],
        "max_hp": run["max_hp"],
        "gold": run["gold"],
        "deck_count": len(run["deck"]),
        "deck_cards": card_multiset(run["deck"], catalog),
        "relics": [{"id": relic, "name": entry_title(catalog.relic_title, relic)} for relic in run["relics"]],
        "potions": [
            {"slot": slot, "id": potion, "name": entry_title(catalog.potion_title, potion)}
            for slot, potion in enumerate(run["potions"])
            if potion is not None
        ],
        "potion_slots": run["potion_slots"],
        "actions": [
            {"id": action.id, "action": action.action}
            for action in build_run_legal_actions(raw_state, catalog, map_rooms)
        ],
    }
