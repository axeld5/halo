"""Score or train the matched KL adapter on the frozen decision split."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

RELEASE = json.loads(Path(__file__).with_name("release.json").read_text())
ROOT = Path(__file__).resolve().parents[2]


def verify_files(group, folder):
    """Check original bytes before parsing the rows or loading PEFT."""
    for name, digest in RELEASE[group]["sha256"].items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Digest mismatch for {group}/{name}")

    if group == "adapter":
        config = json.loads((folder / "adapter_config.json").read_text())
        model = RELEASE["model"]
        if config["base_model_name_or_path"] != model["repo_id"] or config["revision"] != model["revision"]:
            raise ValueError("Adapter does not match the pinned base")


def fetch_inputs(output, training):
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415

    groups = ("dataset",) if training else ("dataset", "adapter")
    for group in (*groups, "model"):
        if not re.fullmatch("[0-9a-f]{40}", RELEASE[group]["revision"] or ""):
            raise ValueError(f"Missing immutable Hub revision for {group}")
    for group in groups:
        if any(not re.fullmatch("[0-9a-f]{64}", digest or "") for digest in RELEASE[group]["sha256"].values()):
            raise ValueError(f"Missing SHA-256 for {group}")
    for group in groups:
        source = RELEASE[group]
        for name in source["sha256"]:
            hf_hub_download(
                source["repo_id"],
                name,
                repo_type="dataset" if group == "dataset" else "model",
                revision=source["revision"],
                local_dir=output / group,
                token=False,
            )
        verify_files(group, output / group)

    model = RELEASE["model"]
    # Reuse the Hub snapshot cache. A file in a cached snapshot may link to a content-addressed blob.
    snapshot = Path(
        snapshot_download(
            model["repo_id"],
            revision=model["revision"],
            token=False,
            allow_patterns=["*.json", "*.jinja", "*.txt", "model*.safetensors"],
            ignore_patterns=["original/*", "onnx/*", "*/**"],
        )
    )
    index = snapshot / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or any(
        not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", shard) or not (snapshot / shard).is_file()
        for shard in shards
    ):
        raise ValueError("Incomplete or unexpected weight snapshot")
    return snapshot


def training_command(snapshot, output):
    return [
        sys.executable,
        "-u",
        "-m",
        "spire_halo.scripts.colab_canary",
        "--model",
        str(snapshot),
        "--train-data",
        str(output / "dataset/train.jsonl"),
        "--eval-data",
        str(output / "dataset/dev.jsonl"),
        "--out-dir",
        str(output / "training"),
        *RELEASE["train_args"],
    ]


def score(snapshot, rows, output, arm):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415

    from spire_halo.evaluation.offline_eval import evaluate_offline_decisions  # noqa: PLC0415
    from spire_halo.policies.hf_backend import HFPolicyBackend  # noqa: PLC0415
    from spire_halo.policies.hf_chat import load_hf_chat_model  # noqa: PLC0415
    from spire_halo.policies.llm_policy import LLMActionPolicy  # noqa: PLC0415

    torch.manual_seed(42)
    tokenizer, model = load_hf_chat_model(str(snapshot), device_map="cuda", torch_dtype="bfloat16")
    # The portable adapter names its Hub base. Giving the backend a differing cache path as
    # the model name would cause load_adapter to discard the pinned base and reload by ID.
    backend = HFPolicyBackend.from_loaded(
        model=model.eval(),
        tokenizer=tokenizer,
        model_name_or_path=RELEASE["model"]["repo_id"],
        device_map="cuda",
        mode="compact",
        constrain_legal_actions=True,
    )
    del model
    try:
        if arm == "adapter":
            backend.load_adapter(output / "adapter")
            if not isinstance(backend._model, PeftModel) or not backend._model.active_adapters:
                raise RuntimeError("The matched adapter did not activate")
        policy = LLMActionPolicy(backend, prompt_mode="compact", max_new_tokens=32)
        return evaluate_offline_decisions(policy, rows, batch_size=1, decisions_out=output / f"{arm}.jsonl")
    finally:
        backend.unload()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    verify = modes.add_parser("verify", help="Check locally staged inputs offline, without a GPU")
    verify.add_argument("dataset", type=Path)
    verify.add_argument("adapter", type=Path)
    for name in ("eval", "train"):
        modes.add_parser(name).add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    args = parser.parse_args()
    if args.mode == "verify":
        verify_files("dataset", args.dataset)
        verify_files("adapter", args.adapter)
        sys.stdout.write("Verified both splits and the matched portable adapter\n")
        return

    scratch = args.scratch.resolve()
    if scratch.is_relative_to(ROOT):
        parser.error("Choose scratch outside the checkout")
    output = Path(tempfile.mkdtemp(prefix="transfer-kl-", dir=scratch))
    sys.stdout.write(f"Output directory {output}\n")
    sys.stdout.flush()
    training = args.mode == "train"
    snapshot = fetch_inputs(output, training)
    if training:
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="4",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            WANDB_MODE="disabled",
        )
        subprocess.run(training_command(snapshot, output), cwd=ROOT, env=env, check=True)
        return

    from spire_halo.evaluation.offline_eval import read_eval_rows  # noqa: PLC0415

    rows = read_eval_rows(output / "dataset/dev.jsonl")
    results = {arm: score(snapshot, rows, output, arm) for arm in ("base", "adapter")}
    text = json.dumps(results, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
