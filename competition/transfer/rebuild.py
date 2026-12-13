"""Reconstruct the matched Halo transfer splits from the 180k release and a screened student sample."""

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

TRAIN = "7c46abf208c7959a3f2f42c10aad5529d229f3e74bb54138dc581edb395470d6"
DEV = "91198b419e6923f6277059b9c3f99e9538fa101b02cfb7709cce4c5b4c0824db"
SCREENED = "f7b81e66038ebbc67168099024ed6b4a170b46d70f07cc49dfdbbd1d98d15d45"
STUDENTS = "05956b0ab0577333d51f35784dab7bdf9864823b5c257e0c751da769208a4eae"
OUTPUTS = {
    "train": "76fb4730dc06b882b521e0320747ef55ff11a542564322a197ebe847b743ce99",
    "dev": "a7e8006605f2ee598376560f7efcff0c3d9888712d0ff8aa4b63b7bd17e06579",
}
TOKENIZERS = (
    ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"),
    ("thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"),
)


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Expected SHA-256 {digest}")
    return data


def encode(rows):
    return b"".join(json.dumps(r, separators=(",", ":"), allow_nan=False).encode() + b"\n" for r in rows)


def sample(path, digest, population, seed, count):
    """Shuffle line indices and stream only the chosen records into memory."""
    order = list(range(population))
    random.Random(seed).shuffle(order)
    keep = set(order[:count])
    hasher = hashlib.sha256()
    rows = {}
    with path.open("rb") as stream:
        for i, line in enumerate(stream):
            hasher.update(line)
            if i in keep:
                rows[i] = json.loads(line)
    if hasher.hexdigest() != digest:
        raise ValueError(f"Unexpected source digest for {path.name}")
    return [rows[i] for i in order[:count]]


def kl_row(row):
    if "rewards" in row:
        return row
    ids = row["legal_action_ids"]
    if ids != list(range(len(row["teacher_probs"]))):
        raise ValueError(f"Misaligned actions in {row['id']}")
    return {
        "prompt": row["prompt"],
        "rewards": row["teacher_probs"],
        "completions": [[{"role": "assistant", "content": str(i)}] for i in ids],
    }


def verify_tokenizers(rows, expected):
    """Repeat the original joint KL and length filter with locally cached tokenizers."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    from spire_halo.training.distill_targets import build_kl_targets  # noqa: PLC0415

    eligible = set(range(len(rows)))
    for model, revision in TOKENIZERS:
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
        if model.startswith("thinkingmachines/"):
            tokenizer.pad_token = "<|endoftext|>"
        targets = build_kl_targets(rows, tokenizer, max_prompt_length=4096)
        for i, target in enumerate(targets.examples):
            if not target.is_soft or len(target.prompt_ids) + len(target.reply_ids) > 1024:
                eligible.discard(i)
    if sorted(eligible) != expected:
        raise ValueError("Joint tokenizer eligibility changed")


def select(rows, split, count, verify):
    candidates = [kl_row(row) for row in rows]
    # Only for these hash-pinned candidates, the two-tokenizer filter is exactly this width test.
    eligible = [i for i, row in enumerate(candidates) if len(row["rewards"]) <= 10]
    if verify:
        verify_tokenizers(candidates, eligible)
    chosen = [rows[i] for i in eligible[:count]]
    checked(encode(chosen), OUTPUTS[split])
    return chosen


def rebuild(release, source, out, *, screened=False, verify=False):
    anchors = sample(release / "train_kl_distill.jsonl", TRAIN, 180000, 4371, 192)
    data = encode(sample(source, SCREENED, 176091, 42, 576)) if screened else gzip.decompress(source.read_bytes())
    students = iter(map(json.loads, checked(data, STUDENTS).splitlines()))
    mixed = [row for anchor in anchors for row in (anchor, next(students), next(students), next(students))]
    dev = checked((release / "eval_decisions.jsonl").read_bytes(), DEV)
    ranked = sorted(map(json.loads, dev.splitlines()), key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    train = select(mixed, "train", 512, verify)
    development = select(ranked[:512], "dev", 256, verify)

    def keys(rows):
        seeds = {row["seed"] for row in rows}
        prompts = {re.sub(r"\d+", "#", " ".join(row["prompt"][1]["content"].lower().split())) for row in rows}
        return seeds, prompts

    if any(a & b for a, b in zip(keys(mixed), keys(ranked), strict=True)):
        raise ValueError("Shared seeds or normalized prompts across splits")
    out.mkdir(parents=True, exist_ok=False)
    if screened:
        (out / "source").mkdir()
        (out / "source" / "students.jsonl.gz").write_bytes(gzip.compress(data, mtime=0))
    for split, rows in [("train", train), ("dev", development)]:
        (out / f"{split}.jsonl").write_bytes(encode(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="directory with the pinned 180k training and validation files")
    parser.add_argument("source", type=Path, help="source/students.jsonl.gz or the complete screened KL file")
    parser.add_argument("out", type=Path, help="new output directory")
    parser.add_argument("--screened", action="store_true", help="sample the authorized complete screened KL file")
    parser.add_argument("--verify-tokenizers", action="store_true", help="recheck joint eligibility offline")
    args = parser.parse_args()
    rebuild(args.release, args.source, args.out, screened=args.screened, verify=args.verify_tokenizers)
