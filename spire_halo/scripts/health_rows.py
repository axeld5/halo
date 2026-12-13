"""Write a new compact JSONL view while preserving action order, targets, metadata and row order."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from spire_halo.env.health import SCOPES, health_prompt


def transform(row, scope):
    if row.get("prompt_mode", "compact") != "compact" or ("prompt" in row) == ("messages" in row):
        raise ValueError("expected exactly one compact prompt or SFT messages field")
    if "prompt" in row:
        return row | {"prompt": health_prompt(row["prompt"], scope)}
    system, user, answer = row["messages"]
    if answer["role"] != "assistant":
        raise ValueError("expected one assistant reply")
    return row | {"messages": [*health_prompt([system, user], scope), answer]}


def convert_jsonl(source: Path, destination: Path, transform_row):
    """Publish only a complete file. Never replace an existing dataset, even on concurrent launches."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "rows"
        with source.open(encoding="utf-8") as src, staged.open("x", encoding="utf-8") as out:
            for i, line in enumerate(src, 1):
                try:
                    result = transform_row(json.loads(line))
                except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as error:
                    raise ValueError(f"invalid compact row {i}") from error
                out.write(json.dumps(result, separators=(",", ":")) + "\n")
            if not out.tell():
                raise ValueError("empty dataset")
        os.link(staged, destination)


def convert(source: Path, destination: Path, scope: str):
    convert_jsonl(source, destination, lambda row: transform(row, scope))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--health-summary", choices=SCOPES, required=True)
    args = parser.parse_args()
    convert(args.source, args.destination, args.health_summary)
