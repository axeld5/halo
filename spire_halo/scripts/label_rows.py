"""Convert compact full-run training archives between decimal and compact-labels-v1 replies."""

import argparse
from pathlib import Path

from spire_halo.policies.compact_labels import training_row_v1
from spire_halo.scripts.health_rows import convert_jsonl


def convert(source: Path, destination: Path, *, reverse: bool = False):
    convert_jsonl(source, destination, lambda row: training_row_v1(row, reverse=reverse))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--reverse", action="store_true", help="Restore decimal menus and replies")
    args = parser.parse_args()
    convert(args.source, args.destination, reverse=args.reverse)
