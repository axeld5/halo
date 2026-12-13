"""Annotate a sampled compact KL training file from an ordered, replay-verified training screen.

The screen pairs kl.jsonl with diagnostics.json (one id and record per line). Only retained consecutive student
decisions can supply context. Sample order, teacher targets and untagged anchor rows remain unchanged.
"""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from spire_halo.env.previous_choice import MARKER, previous_choice_prompt
from spire_halo.env.prompts import RUN_SYSTEM_PROMPTS
from spire_halo.infra.game_transport import digest
from spire_halo.training.sampling import source_seeds


def _check_row(row):
    seed = row["seed"]
    if not re.fullmatch(r"RUN_TRAIN_ASC_V1_[0-9]{4}", seed) or any(
        name.split("#", 1)[0].split(":", 1)[0] != seed for name in source_seeds(row)
    ):
        raise ValueError("expected single-source training row")
    system, user = row["prompt"]
    if (
        system != {"role": "system", "content": RUN_SYSTEM_PROMPTS["compact"]}
        or user.get("role") != "user"
        or not user["content"].startswith("IRONCLAD ")
        or MARKER in user["content"]
    ):
        raise ValueError("expected plain compact Ironclad prompt")


def _diagnostics(stream):
    for line in stream:
        if line.strip() in ("{", "}"):
            continue
        ((key, data),) = json.loads("{" + line.strip().rstrip(",") + "}").items()
        if data["kept"] is True:
            yield key, data["seed"], data["step"], data["student_id"]


def _selected(path):
    ids = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            _check_row(row)
            rid = row["id"]
            if rid in ids:
                raise ValueError("duplicate training id")
            ids.add(rid)
    selected = {rid for rid in ids if "#student_" in rid}
    if not selected:
        raise ValueError("missing student rows")
    return selected


def _fingerprint(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).digest()


def _annotations(screen, manifest, selected):
    annotations = {}
    prior = None
    last = {}
    with (screen / "kl.jsonl").open() as rows, (screen / "diagnostics.json").open() as diag:
        for line, (rid, seed, step, aid) in zip(rows, _diagnostics(diag), strict=True):
            row = json.loads(line)
            _check_row(row)
            if (
                rid != row["id"]
                or seed != row["seed"]
                or rid != f"{seed}#student_{manifest['arm']}:{step}"
                or type(step) is not int
                or not last.get(seed, -1) < step < manifest["verified"][seed]["decisions"]
                or type(aid) is not int
                or not 0 <= aid < len(row["completions"])
            ):
                raise ValueError("misaligned student trajectory")
            prompt = row["prompt"]
            if rid in selected:
                selected.remove(rid)
                enriched = prompt
                if prior and prior[:2] == (seed, step - 1):
                    enriched = previous_choice_prompt(prompt, prior[2], prior[3])
                annotations[rid] = (_fingerprint(row), enriched if enriched is not prompt else None)
            last[seed] = step
            prior = (seed, step, prompt, aid)
    if selected:
        raise ValueError("training id absent from retained screen")
    return annotations


def annotate(screen: Path, train: Path, out: Path, *, manifest_sha256: str):
    """Write a new file, pinned to a trusted training-only screen. Never replace an input or prior result."""
    if out.exists():
        raise FileExistsError(out)
    data = (screen / "manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest_sha256:
        raise ValueError("unexpected screen manifest")
    manifest = json.loads(data)
    for name in ("kl.jsonl", "diagnostics.json"):
        if digest(screen / name) != manifest["sha"][name]:
            raise ValueError("screen file changed")
    source_hash = digest(train)
    annotations = _annotations(screen, manifest, _selected(train))
    total = changed = 0
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / "annotated.jsonl"
        with train.open() as stream, target.open("x") as writer:
            for line in stream:
                row = json.loads(line)
                if row["id"] in annotations:
                    expected, prompt = annotations[row["id"]]
                    if _fingerprint(row) != expected:
                        raise ValueError("sample differs from screened source")
                    if prompt is not None:
                        row["prompt"] = prompt
                        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                        changed += 1
                writer.write(line)
                total += 1
        if digest(train) != source_hash:
            raise ValueError("sample changed during annotation")
        os.link(target, out)
    return {
        "rows": total,
        "changed": changed,
        "input_sha256": source_hash,
        "sha256": digest(out),
        "manifest": manifest_sha256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(annotate(**vars(parser.parse_args()))))  # noqa: T201


if __name__ == "__main__":
    main()
