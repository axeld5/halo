"""Reconstruct the ordered KL file from the released selection and authorized teacher exports."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path


def rebuild(selection, sources, output):
    spec = json.loads(Path(__file__).with_name("scale_plan.json").read_text())["views"]["nested_180000"]
    if hashlib.sha256(selection.read_bytes()).hexdigest() != spec["ordered_ids"]:
        raise ValueError("Selection digest mismatch")
    ordered = selection.read_text().splitlines()
    keep = set(ordered)
    locations = {}
    if len(keep) != len(ordered):
        raise ValueError("Duplicate selection")
    with tempfile.TemporaryFile() as spool:
        for path in sources:
            with path.open("rb") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row["id"]
                    if key not in keep:
                        continue
                    legal = row["legal_action_ids"]
                    if key in locations or legal != list(range(len(row["teacher_probs"]))):
                        raise ValueError(f"Duplicate or invalid teacher export for {key}")
                    record = {
                        "id": key,
                        "seed": row["seed"],
                        "prompt": row["prompt"],
                        "rewards": row["teacher_probs"],
                        "completions": [[{"role": "assistant", "content": str(i)}] for i in legal],
                    }
                    locations[key] = spool.tell()
                    spool.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
        if locations.keys() != keep:
            raise ValueError(f"Missing {len(keep - locations.keys())} selected decisions")
        digest = hashlib.sha256()
        with tempfile.TemporaryFile() as result:
            for key in ordered:
                spool.seek(locations[key])
                line = spool.readline()
                digest.update(line)
                result.write(line)
            if digest.hexdigest() != spec["files"][spec["train"]]["sha256"]:
                raise ValueError("Reconstructed training digest mismatch")
            result.seek(0)
            with output.open("xb") as dest:
                while data := result.read(1024 * 1024):
                    dest.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    rebuild(args.selection, args.sources, args.output)
