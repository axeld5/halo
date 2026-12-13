"""Recompute the paired Gemma development comparison from anonymized action codes."""

import csv
import json
import sys
from pathlib import Path

ARMS = ("parent", "engine", "conserve", "whitecircle")
PANEL = Path(__file__).with_suffix(".csv")


def summarize(rows):
    """Count exact actions, including targets, and White Circle gains over each arm."""
    if [int(r["decision"]) for r in rows] != list(range(1, 857)):
        raise ValueError("Expected 856 unique ordered decisions")
    combat = [r for r in rows if r["kind"] == "combat"]
    camp = [r for r in rows if r["kind"] == "camp"]
    games = sorted({int(r["game"]) for r in combat})
    if len(combat) != 829 or len(camp) != 27 or games != list(range(1, 9)):
        raise ValueError("Incomplete development panel")
    for row in rows:
        labels = {}
        for arm in ("teacher", *ARMS):
            code = row[arm]
            if not code or len(code) != 2 or code[0] not in "AP" or code[1] not in "01234":
                raise ValueError("Invalid action code")
            if labels.setdefault(code[1], code) != code:
                raise ValueError("Conflicting action types")

    results = {}
    for arm in ARMS:
        delta = {game: 0 for game in games}
        for row in combat:
            delta[int(row["game"])] += (row["whitecircle"] == row["teacher"]) - (row[arm] == row["teacher"])
        results[arm] = {
            "matches": sum(r[arm] == r["teacher"] for r in combat),
            "uses": sum(r[arm].startswith("P") for r in combat),
            "exact_uses": sum(r[arm] == r["teacher"] and r[arm].startswith("P") for r in combat),
            "rests": sum(r[arm].startswith("P") for r in camp),
            "changes": sum(r[arm] != r["whitecircle"] for r in combat),
            "gains": sum(r[arm] != r["teacher"] == r["whitecircle"] for r in combat),
            "losses": sum(r[arm] == r["teacher"] != r["whitecircle"] for r in combat),
            "net_by_game": list(delta.values()),
        }
    return results


if __name__ == "__main__":
    with PANEL.open(encoding="utf-8") as stream:
        json.dump(summarize(list(csv.DictReader(stream))), sys.stdout, indent=2)
