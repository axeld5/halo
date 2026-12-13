"""One previous player-visible action for compact Ironclad CardSelect prompts. No shared mutable history."""

import re

MENU = "\nactions:\n"
MARKER = "\nprevious choice: "
_HEADER = re.compile(r"IRONCLAD (\w+) act (\d+) floor (\d+)(.*)")
_PREFIXES = ("Play ", "Use ", "Select ", "Rest site: ", "Remove ", "Buy ", "Choose ")


def _allowed(description: str) -> bool:
    return (
        len(description) <= 88
        and description.startswith(_PREFIXES)
        and len(description.splitlines()) == 1
        and not re.search(r"RUN_TRAIN_|DEV_VAL_|EVAL_FINAL_|#student_", description)
    )


def strip_choice(text: str) -> str:
    """Drop the annotation before comparing states. Reject malformed or repeated annotations."""
    if MARKER not in text:
        return text
    state, sep, menu = text.rpartition(MENU)
    original, _, description = state.rpartition(MARKER)
    if (
        not sep
        or text.count(MARKER) != 1
        or not original.startswith("IRONCLAD CardSelect ")
        or not _allowed(description)
    ):
        raise ValueError("invalid previous choice annotation")
    return original + sep + menu


def previous_choice_prompt(prompt, previous=None, action_id=None):
    """Use only the last *executed* action in this episode. Pass None on reset, gap or invalid reply.

    Inputs are compact chat prompts. A prior prompt can itself be annotated. Neither input is mutated.
    """
    system, user = prompt
    text = user["content"]
    if user["role"] != "user" or system["role"] != "system" or MARKER in text:
        raise ValueError("expected an unannotated compact prompt")
    if previous is None or action_id is None or not text.startswith("IRONCLAD CardSelect "):
        return prompt
    prior = previous[-1]["content"]
    current = _HEADER.fullmatch(text.partition("\n")[0])
    before = _HEADER.fullmatch(prior.partition("\n")[0])
    if not current or not before or current.group(2, 3) != before.group(2, 3):
        return prompt
    if current[4].startswith(" round") and current[4] != before[4]:
        return prompt
    state, sep, menu = text.rpartition(MENU)
    _, previous_sep, choices = prior.rpartition(MENU)
    lines = choices.splitlines()
    if not sep or not previous_sep or type(action_id) is not int or not 0 <= action_id < len(lines):
        raise ValueError("missing compact menu or invalid previous action")
    index, _, description = lines[action_id].partition(" ")
    if index != str(action_id):
        raise ValueError("previous menu does not match action id")
    if not _allowed(description):
        return prompt
    return [system, user | {"content": state + MARKER + description + sep + menu}]
