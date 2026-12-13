"""Verify the frozen Ascension files and launch Halo training or development evaluation."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

RECIPE = json.loads(Path(__file__).with_name("recipe.json").read_text())
SCALE = json.loads(Path(__file__).with_name("scale_recipe.json").read_text())
MODEL = "google/gemma-4-E2B-it"


def verify(root, group, recipe, *, evaluation=False):
    for name, expected in recipe["sha256"].items():
        if evaluation and group == "dataset" and name != "dataset/eval_decisions.jsonl":
            continue
        if name.startswith(group + "/"):
            with (root / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Digest mismatch for {name}")


def command(mode, root, output, seed, *, scale=False):
    recipe = SCALE if scale else RECIPE
    verify(root, "dataset", recipe, evaluation=scale and mode in ("base", "adapter"))
    if mode in ("adapter", "verify"):
        verify(root, "adapter", recipe)
    if mode == "verify":
        return []
    dataset = root / "dataset"
    if mode == "train":
        args = list(recipe["arguments"])
        for flag in ("--train-data", "--eval-data"):
            idx = args.index(flag) + 1
            args[idx] = str(dataset / args[idx])
        args[args.index("--out-dir") + 1] = str(output)
        if scale:
            args[args.index("--packed-plan") + 1] = str(Path(__file__).with_name("scale_plan.json").resolve())
        return [sys.executable, "-m", "spire_halo.scripts.colab_canary", *args]
    args = [
        sys.executable,
        "-m",
        "spire_halo.evaluation.offline_eval",
        "--policy",
        "hf",
        "--model",
        MODEL,
        "--eval-data",
        str(dataset / "eval_decisions.jsonl"),
        "--constrain-legal-actions",
        "--batch-size",
        "16" if scale else "1",
        "--temperature",
        "0",
        "--seed",
        str(seed),
        "--out",
        str(output / "score.json"),
        "--decisions-out",
        str(output / "predictions.jsonl"),
    ]
    if mode == "adapter":
        args.extend(["--adapter", str(root / "adapter")])
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "train", "base", "adapter"))
    parser.add_argument("bundle", type=Path, help="Directory containing dataset/ and adapter/")
    parser.add_argument("--scale", action="store_true", help="Use the separate 180k B200 development recipe")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.seed is not None and args.mode not in ("base", "adapter"):
        parser.error("Only evaluation takes --seed. Training uses the measured recipe.")
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Choose scratch outside the checkout")
    output = (
        scratch / "example-output"
        if args.dry_run or args.mode == "verify"
        else Path(tempfile.mkdtemp(prefix="ascension-", dir=scratch))
    )
    cmd = command(args.mode, args.bundle.resolve(), output, 42 if args.seed is None else args.seed, scale=args.scale)
    if cmd:
        sys.stdout.write(json.dumps(cmd) + "\n")
        sys.stdout.flush()
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    else:
        sys.stdout.write("Verified the dataset and adapter against the selected recipe\n")


if __name__ == "__main__":
    main()
