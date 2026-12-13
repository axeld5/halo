"""Score the frozen Gemma base and compact adapter on the same development decisions."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RELEASE = {
    "dataset": ["axel-darmouni/ascension-ironclad-compact595", "5ffd8f41c8b192cc5d1c1add779921b16839fcd3"],
    "adapter": ["axel-darmouni/ascension-gemma-e2b-compact595", "59ba567e5c6b16710c4f6d4ebc8cda9dfc130704"],
}

MODEL = "google/gemma-4-E2B-it"
REV = "4adf15748de9e1a0097b6274cee9c15836c41c37"


def main():
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.scratch.resolve().is_relative_to(root):
        parser.error("Use scratch outside the checkout")
    work = Path(tempfile.mkdtemp(prefix="compact-gemma-", dir=args.scratch)).resolve()
    sys.stdout.write(f"Output directory {work}\n")
    spec = json.loads(Path(__file__).with_name("compact_recipe.json").read_text())
    for name, digest in spec["sha256"].items():
        group, file = name.split("/")
        if (group == "adapter" and args.train) or (file == "train_kl_distill.jsonl" and not args.train):
            continue
        repo, revision = RELEASE[group]
        path = hf_hub_download(
            repo,
            file,
            revision=revision,
            token=False,
            repo_type="dataset" if group == "dataset" else "model",
            local_dir=work / group,
        )
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Digest mismatch for {name}")
    snap = Path(
        snapshot_download(
            MODEL,
            revision=REV,
            token=False,
            allow_patterns=["*.json", "*.jinja", "*.safetensors"],
            ignore_patterns=["*/**"],
        )
    )
    cache = work / "hub"
    store = cache / ("models--" + MODEL.replace("/", "--"))
    dest = store / "snapshots" / REV
    dest.mkdir(parents=True)
    for f in snap.iterdir():
        if f.is_file() and f.suffix in {".json", ".jinja", ".safetensors"}:
            shutil.copyfile(f, dest / f.name)
    (store / "refs").mkdir()
    (store / "refs/main").write_text(REV)
    env = dict(
        os.environ,
        HF_HOME=str(work),
        HF_HUB_CACHE=str(cache),
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
        PYTHONPATH=str(root),
        TOKENIZERS_PARALLELISM="false",
    )
    cmd = spec["arguments"]
    for k in ("--train-data", "--eval-data"):
        i = cmd.index(k) + 1
        cmd[i] = str(work / "dataset" / cmd[i])
    cmd[cmd.index("--out-dir") + 1] = str(work / "result")
    if args.train:
        subprocess.run([sys.executable, "-m", "spire_halo.scripts.colab_canary", *cmd], env=env, cwd=root, check=True)
    else:
        subprocess.run(
            [sys.executable, "-B", "-m", "competition.ascension.score_compact", str(work)],
            env=env,
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
