"""Reproduce the compact run's filtered numeric export from the original ordered teacher pool."""
import argparse
import hashlib
import json
from pathlib import Path


def rebuild(source, output):
    screening = json.loads(Path(__file__).with_name("compact_screen.json").read_text())
    skip = {int(i): key for i, key in screening["skip"].items()}
    digest = hashlib.sha256()
    selected = hashlib.sha256()
    count = 0
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != screening["source"]:
            raise ValueError("Unexpected parent pool")
        stream.seek(0)
        with output.open("xb") as dest:
            for i, line in enumerate(stream, 1):
                digest.update(line)
                if i in skip:
                    if json.loads(line)["id"] != skip[i]:
                        raise ValueError("Incorrect screening index")
                    continue
                dest.write(line)
                selected.update(line)
                count += 1
    if count != 595505 or selected.hexdigest() != screening["train"] or digest.hexdigest() != screening["source"]:
        raise ValueError("Unexpected compact training split")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebuild(args.source, args.output)
