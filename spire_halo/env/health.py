"""Versioned, player-visible arithmetic for compact prompts, including archived trajectories."""

import re

from spire_halo.env.previous_choice import strip_choice

SCOPES = ("rest_v1", "health_v1")


MARKER = "\nhealth summary: "
MENU = "\nactions:\n"
_PASSIVE = frozenset(
    {
        "Buff",
        "Debuff",
        "Defend",
        "StatusCard",
        "Summon",
        "Sleep",
        "Stun",
        "CardDebuff",
        "Heal",
        "DebuffStrong",
        "Escape",
    }
)


def add_health_argument(parser):
    parser.add_argument(
        "--health-summary",
        choices=SCOPES,
        help="Summarize visible health at rest sites (rest_v1) or all decisions including combat (health_v1)",
    )


def validate_health(scope, mode):
    if scope is not None and (scope not in SCOPES or mode != "compact"):
        raise ValueError("health summary requires compact mode and a known scope")


def _incoming(lines: list[str]) -> int | None:
    """Sum displayed hit values only. Suppress the estimate if any enemy has an unknown intent."""
    total = 0
    enemies = [line for line in lines if line.startswith("enemy ")]
    if not enemies:
        return None
    for enemy in enemies:
        match = re.fullmatch(r"enemy \d+ .+ hp \d+/\d+ block \d+ intent (.+) powers: .*", enemy)
        if not match:
            return None
        for intent in match[1].split(", "):
            if intent in _PASSIVE:
                continue
            attack = re.fullmatch(r"(?:Attack|DeathBlow) (\d+)x([1-9]\d*)", intent)
            if not attack:
                return None
            total += int(attack[1]) * int(attack[2])
    return total


def health_text(text: str, scope: str = "health_v1") -> str:
    """Add one line before the legal menu without changing prompt mode or any original bytes."""
    state, sep, actions = text.rpartition(MENU)
    lines = state.splitlines()
    if not sep or MARKER in state or len(lines) < 2:
        raise ValueError("expected an unmodified compact prompt")
    if scope not in SCOPES:
        raise ValueError("unknown health scope")
    if scope == "rest_v1" and lines[0].split()[1:2] != ["RestSite"]:
        return text
    match = re.match(r"hp (\d+)/([1-9]\d*) (?:block (\d+) energy |gold |over )", lines[1])
    if not match:
        raise ValueError("missing compact player health")
    hp, maximum = int(match[1]), int(match[2])
    band = "critical" if 4 * hp <= maximum else "low" if 2 * hp <= maximum else "above half"
    summary = f"{hp * 100 // maximum}% HP ({band}), missing {max(0, maximum - hp)}"
    if match[3] is not None and (incoming := _incoming(lines)) is not None:
        exposed = max(0, incoming - int(match[3]))
        summary += f" | shown attacks {incoming}, unblocked {exposed}, HP after block only {max(0, hp - exposed)}"
    return state + MARKER + summary + MENU + actions


def original_text(text: str) -> str:
    """Normalize derived features out of leakage keys, verifying the arithmetic before stripping it."""
    text = strip_choice(text)
    state, sep, menu = text.rpartition(MENU)
    if MARKER not in state:
        return text
    raw = state.rsplit(MARKER, 1)[0] + sep + menu
    if health_text(raw) != text:
        raise ValueError("invalid health summary")
    return raw


def health_prompt(prompt, scope="health_v1"):
    system, user = prompt
    if system["role"] != "system" or user["role"] != "user":
        raise ValueError("expected system and user messages")
    return [system, user | {"content": health_text(user["content"], scope)}]
