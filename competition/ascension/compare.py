"""Score the frozen Gemma base and 180k adapter on the same development decisions."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

RELEASE = {
    "dataset": ("axel-darmouni/ascension-ironclad-180k", "cbd1ae235b0f56dfcec80571cea4e71c7d8b8b5d"),
    "adapter": ("axel-darmouni/ascension-gemma-e2b-180k", "45808a8f8c8a7ad5a8b368e8413e21400c708a5d"),
}


def fetch(bundle, training=False):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    recipe = json.loads(Path(__file__).with_name("scale_recipe.json").read_text())
    for name, expected in recipe["sha256"].items():
        folder, filename = name.split("/")
        if filename == "targets.bin" or (folder == "dataset" and filename != "eval_decisions.jsonl" and not training):
            continue
        repo, revision = RELEASE[folder]
        path = hf_hub_download(
            repo,
            filename,
            repo_type="dataset" if folder == "dataset" else "model",
            revision=revision,
            token=False,
            local_dir=bundle / folder,
        )
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Digest mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-training", type=Path, help="Download inputs and rebuild the token cache, then stop")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    bundle = args.prepare_training or Path(tempfile.mkdtemp(prefix="ascension-score-"))
    bundle = bundle.resolve()
    if bundle.is_relative_to(root):
        parser.error("Choose storage outside the checkout")
    fetch(bundle, training=args.prepare_training is not None)
    if args.prepare_training:
        from transformers import AutoTokenizer  # noqa: PLC0415

        plan = Path(__file__).with_name("scale_plan.json")
        recipe = json.loads(plan.read_text())["recipe"]
        AutoTokenizer.from_pretrained(recipe["model"], revision=recipe["revision"], token=False)
        if not (bundle / "dataset/targets.bin").exists():
            subprocess.run(
                [sys.executable, "-m", "spire_halo.scripts.rebuild_targets", plan, bundle / "dataset"],
                check=True,
                cwd=root,
            )
        subprocess.run(
            [sys.executable, "competition/ascension/run.py", "verify", bundle, "--scale"], check=True, cwd=root
        )
        return
    results = {}
    for mode in ("base", "adapter"):
        subprocess.run(
            [sys.executable, "competition/ascension/run.py", mode, bundle, "--scale", "--scratch", bundle],
            check=True,
            cwd=root,
        )
        scores = list(bundle.glob("ascension-*/score.json"))
        if len(scores) != 1:
            raise ValueError("Expected one new score file")
        score = (
            scores[0].parent.rename(bundle / mode) if mode == "base" else scores[0].parent.rename(bundle / "trained")
        )
        results[mode] = json.loads((score / "score.json").read_text())["top1_teacher_agreement"]
    sys.stdout.write(json.dumps({"directory": str(bundle), "agreement": results}) + "\n")


if __name__ == "__main__":
    main()
