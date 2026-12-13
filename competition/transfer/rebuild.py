"""Reassemble the 16k subset from pinned demonstrations and the released student subset."""

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

from huggingface_hub import hf_hub_download


def require(test, reason):
    if not test:
        raise ValueError(reason)


def norm(r):
    return re.sub(r"\d+", "#", " ".join(r["prompt"][1]["content"].lower().split()))


def encode(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def fetch(name, rev, file):
    return Path(hf_hub_download("axel-darmouni/" + name, file, repo_type="dataset", revision=rev, token=False))


def build(out, local):
    root = Path(__file__).resolve().parent
    demos = (
        local / "train_kl_distill.jsonl"
        if local
        else fetch("ascension-ironclad-180k", "cbd1ae235b0f56dfcec80571cea4e71c7d8b8b5d", "train_kl_distill.jsonl")
    )
    dev = (
        local / "dev.jsonl"
        if local
        else fetch("ascension-transfer-512", "9fbe65a430a7e19e81749c3421e8fce65c8fe526", "dev.jsonl")
    )
    expected = json.loads((root / "release.json").read_text())["dataset"]["sha256"]
    ids = json.loads(
        (
            fetch("ascension-transfer-60k", "89a1646079654e5ead9134ad3dd818af759d1070", "source/demo-positions.json")
        ).read_text()
    )
    require(len(ids) == len(set(ids)) == 15000, "Unexpected demonstration indices")
    wanted = set(ids)
    selected = {}
    digest = hashlib.sha256()
    with demos.open("rb") as f:
        for i, line in enumerate(f):
            digest.update(line)
            if i in wanted:
                selected[i] = json.loads(line)
    require(
        digest.hexdigest() == "7c46abf208c7959a3f2f42c10aad5529d229f3e74bb54138dc581edb395470d6",
        "Wrong demonstration source",
    )
    rows = [selected[i] for i in ids]
    with gzip.open(
        fetch("ascension-transfer-60k", "89a1646079654e5ead9134ad3dd818af759d1070", "source/students.jsonl.gz"), "rb"
    ) as f:
        rows.extend(map(json.loads, f))
    require(len(rows) == 60000 == len({r["id"] for r in rows}), "Incorrect count or repeated ID")
    random.Random(42).shuffle(rows)
    held = list(map(json.loads, dev.read_bytes().splitlines()))
    require(not {r["seed"] for r in held}.intersection(r["seed"] for r in rows), "Game overlap")
    require(not set(map(norm, held)).intersection(map(norm, rows)), "Normalized observation overlap")
    # Recover the two strata after the exact shuffle of the parent mixture.
    order = list(range(60000))
    random.Random(42).shuffle(order)
    keep = set(
        random.Random(16001).sample(range(15000), 4000) + random.Random(16002).sample(range(15000, 60000), 12000)
    )
    rows = [row for i, row in zip(order, rows, strict=True) if i in keep]
    require(len(rows) == 16000, "Incorrect subset size")
    data = {"train.jsonl": b"".join(map(encode, rows)), "dev.jsonl": dev.read_bytes()}
    for key, value in data.items():
        require(hashlib.sha256(value).hexdigest() == expected[key], key + " changed")
    out.mkdir(exist_ok=True, parents=True)
    for k, v in data.items():
        (out / k).write_bytes(v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--local", type=Path)
    args = parser.parse_args()
    build(args.out, args.local)
