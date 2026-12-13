"""A uniform random choice among the legal actions, seeded and independent of the global `random` state."""

import random
from collections.abc import Mapping, Sequence
from typing import Any


class RandomLegalPolicy:
    """Picks a legal action id uniformly with its own `random.Random(seed)`."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_action(self, observation: Mapping[str, Any], legal_actions: Sequence[Mapping[str, Any]]) -> int:
        """Return the `id` of a uniformly drawn legal action; raises ValueError when there is none."""
        if not legal_actions:
            raise ValueError("no legal action to choose from; the combat is over")
        return legal_actions[self._rng.randrange(len(legal_actions))]["id"]
