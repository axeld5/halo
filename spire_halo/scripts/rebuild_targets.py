"""Reproduce the registered targets.bin from the corresponding ordered raw KL file."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from spire_halo.infra.gemma_scale import validate
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION
from spire_halo.scripts.stage_modal_dataset import sha256_file
from spire_halo.training.distill_targets import build_kl_targets
from spire_halo.training.packed_targets import encode_block


def blocks(lines, count, tokenizer):
    start = 0
    for boundary in (60000, 180000, 595579):
        while start < min(count, boundary):
            size = min(4096, min(count, boundary) - start)
            rows = [json.loads(line) for line in islice(lines, size)]
            targets = build_kl_targets(rows, tokenizer, max_prompt_length=4096)
            if len(targets.examples) != size:
                raise ValueError("Incomplete source or dropped rows")
            yield encode_block(targets.examples)
            start += size
    if next(lines, None) is not None or start != count:
        raise ValueError("Unexpected source size")


def main():
    from transformers import AutoTokenizer  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    view = validate(plan, plan["version"])
    train = args.directory / view["train"]
    if sha256_file(train) != view["files"][view["train"]]["sha256"]:
        raise ValueError("Unexpected raw KL file")
    tokenizer = AutoTokenizer.from_pretrained(GEMMA_E2B, revision=GEMMA_REVISION, local_files_only=True)
    checksum = hashlib.sha256()
    target = args.directory / "targets.bin"
    with train.open("rb") as lines, target.with_suffix(".partial").open("xb") as out:
        for block in blocks(lines, view["retained"], tokenizer):
            out.write(block)
            checksum.update(block)
    if checksum.hexdigest() != view["files"]["targets.bin"]["sha256"]:
        raise ValueError("Different token cache")
    target.hardlink_to(out.name)
    Path(out.name).unlink()


if __name__ == "__main__":
    main()
