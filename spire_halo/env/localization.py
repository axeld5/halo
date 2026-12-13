"""English names and descriptions for StS2 entry IDs, read at runtime from the game's localization tables.

Nothing is vendored: each table is `$STS2_GAME_DIR/res/localization/eng/<table>.json`, a flat map from
`<ENTRY_ID>.<field>` (`STRIKE_IRONCLAD.title`, `SLUDGE_SPINNER.name`) to text in Godot BBCode and SmartFormat.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from spire_halo.env.engine import resolve_game_dir

LOCALIZATION_SUBDIR = Path("res/localization/eng")
TABLES = ("cards", "powers", "relics", "potions", "monsters", "encounters", "intents", "events", "rest_site_ui")

_MARKUP_TAG = re.compile(r"\[/?[a-z_]+(?:=[^\]]*)?\]")
_FORMATTER_CALL = re.compile(r"\{(\w+):\w+\(\w*\)\}")


def strip_markup(text: str) -> str:
    """Drop BBCode tags (`[gold]`, `[/blue]`, `[font_size=18]`) and reduce `{Name:formatter()}` fields to `{Name}`.

    Fields with arguments (`{Amount:plural:time|times}`, `{X:cond:...}`) stay as written.
    """
    return _FORMATTER_CALL.sub(r"{\1}", _MARKUP_TAG.sub("", text))


@dataclass(frozen=True)
class LocalizationCatalog:
    """The game's English text tables, keyed by table name; lookups return None for an absent entry."""

    tables: Mapping[str, Mapping[str, str]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_game_dir(cls, game_dir: Path | None = None) -> Self:
        """Load every table present under `game_dir` (default `resolve_game_dir()`); a missing table loads empty."""
        directory = (game_dir or resolve_game_dir()) / LOCALIZATION_SUBDIR
        tables = {}
        for name in TABLES:
            path = directory / f"{name}.json"
            if path.is_file():
                tables[name] = json.loads(path.read_text(encoding="utf-8"))
        return cls(tables)

    def card_title(self, card_id: str) -> str | None:
        return self._text("cards", card_id, "title")

    def card_description(self, card_id: str) -> str | None:
        return self._text("cards", card_id, "description")

    def power_title(self, power_id: str) -> str | None:
        return self._text("powers", power_id, "title")

    def power_description(self, power_id: str) -> str | None:
        """The power's text with its stack count as `{Amount}` where the game has one, else its generic text."""
        return self._text("powers", power_id, "smartDescription") or self._text("powers", power_id, "description")

    def relic_title(self, relic_id: str) -> str | None:
        return self._text("relics", relic_id, "title")

    def relic_description(self, relic_id: str) -> str | None:
        return self._text("relics", relic_id, "description")

    def potion_title(self, potion_id: str) -> str | None:
        return self._text("potions", potion_id, "title")

    def potion_description(self, potion_id: str) -> str | None:
        return self._text("potions", potion_id, "description")

    def monster_title(self, monster_id: str) -> str | None:
        return self._text("monsters", monster_id, "name")

    def encounter_title(self, encounter_id: str) -> str | None:
        return self._text("encounters", encounter_id, "title")

    def event_option_title(self, label: str) -> str | None:
        """An event option's title, by its engine label (`THIS_OR_THAT.pages.INITIAL.options.PLAIN`)."""
        return self._text("events", label, "title")

    def event_option_description(self, label: str) -> str | None:
        return self._text("events", label, "description")

    def rest_option_title(self, label: str) -> str | None:
        """A rest site option's name, by its engine label (`HEAL`, `SMITH`)."""
        return self._text("rest_site_ui", f"OPTION_{label}", "name")

    def _text(self, table: str, entry_id: str, text_field: str) -> str | None:
        raw = self.tables.get(table, {}).get(f"{entry_id}.{text_field}")
        return None if raw is None else strip_markup(raw)
