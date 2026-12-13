"""Plan matched Gemma runs offline, then explicitly stage or launch a reviewed plan."""

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

from spire_halo.infra.jobs import HALO_BLACKWELL_IMAGE, HALO_HOPPER_IMAGE
from spire_halo.infra.long_plan import PINS, check_manifest
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION
from spire_halo.scripts.stage_modal_dataset import describe_dataset, row_seeds, sha256_file
from spire_halo.training.distill_targets import build_ce_targets, build_kl_targets, read_jsonl

DEV = "eval_all/eval_decisions.jsonl"
DEV_HASH = "91198b419e6923f6277059b9c3f99e9538fa101b02cfb7709cce4c5b4c0824db"
VIEWS = {
    **{k: (k,) for k in PINS},
    "recovery": ("teacher", "student_mix"),
    "v4": ("matched_balanced_60000", "matched_early_60000"),
    "v1": ("ascension_pilot_4096_v1",),
    "v2": ("matched_wins_only", "matched_all_outcomes"),
    "v3": ("matched_natural_22437", "matched_early_f1_8_22437"),
    "v3-control": ("matched_balanced_natural_22437", "matched_early_f1_8_22437"),
}
# Reviewed against all 5,040 live development decisions. A self-consistent
# manifest alone also accepts the pre-screening version of the early view.
CONTROL_QUOTAS = "aabcfb2a6d4c6644fc0799a68bf90c7f50dec22a03a882d73bd25522d5be3b22"
V4_QUOTAS = "cd4e6aaaf400a9d1fca8fe590b0951d7a43cddd374d2929fd4521fc58562af2e"
RECOVERY = {
    "teacher": {
        "manifest": "6c731ee092340488ad3dc7a7067e81a34290ead0bed18bf3a29c62ea6e83e242",
        "kl": "307aecbedd04d8c79c9b9f47a6aa6fa839d00fd0c1fd88b6808010dd15da14f2",
        "ce": "2cd51da6f790fd42637f60f2dc31eb7d14076fa4e0d55cdbe7e11e041afddffa",
    },
    "student_mix": {
        "manifest": "2aecf6963c8a0d9051093b6964756947c2f3db5031e2e19ecfa32342ed6c25b3",
        "kl": "c0e8418f727e72fefdea33c085d4b02336d33d9786756d5d82eff8098c0f9cd9",
        "ce": "f1616c95f739e359081259c3b5cdc6ef9297dc782276ddfcaf3f1ea9c5fc729e",
    },
}
SCREENED = {
    "matched_balanced_60000": {
        "early_rows": 7555,
        "manifest": "87844777030c8a3b203f86faab5e56351513776c3da02f5713b089a3d445659d",
        "kl": "478b4da37b46a962ae0e6f441d943f324b49fa9a62675b4481c83b07ed3d1d03",
        "ce": "81ed7427d6bd58b497d0451890f7a0751a1c840a1fc7021df6ba1354b19f5621",
    },
    "matched_early_60000": {
        "early_rows": 24000,
        "manifest": "667980fa99e5fca671f9c124cf6c4fdfbcec978f483ee3a6e5e4f6053134d8db",
        "kl": "b3c1934dbfb30ff32adf9b2c69738d682f0da2f568400c66ef065be31bc08c42",
        "ce": "4da14d7c47cb75c2cff24eb58365d146f54679db609cc5b82b3aa45079636e56",
    },
    "matched_balanced_natural_22437": {
        "early_rows": 2954,
        "manifest": "a96b3084e1b39f8f5e34bae980890faf3a25387c83f09dbce98f11bfe74e29b3",
        "kl": "e570ac69ecfe0a667891a9f3cbb2f545821f5bf4f4b31a56c9cbae5576f801ab",
        "ce": "0c69fed45f46cb76b970ee6bc735d120607c64142312bff7b660e6180576a61a",
    },
    "matched_natural_22437": {
        "early_rows": 2544,
        "manifest": "686938efd7e387970c5a24c8fca5c01679791f39115169a7d31239afc34d9dc8",
        "kl": "7210a078a86ce2b469871685db0d15e05abc8308427c9328c4f9204b3f2d0811",
        "ce": "50283e78d23cae7419013739ce243864c6ef67a629ce97233081f2af9ef2fa67",
    },
    "matched_early_f1_8_22437": {
        "early_rows": 8975,
        "manifest": "0cd0dad2f8b6035e5b08136fd5c3d4ad6b94ac90bd87572d9d2e9d2cbb1cdbe8",
        "kl": "05900df3c3c72d2337b2cd4d4bbab0ddfc926eb6253e27b48fa40abbcc136bac",
        "ce": "4b0b075f15d4db1e6d3bce2cb519273f4e045f817d272ada1a280452acd1694d",
    },
}
LIMIT = 4096
MAX_BYTES = 256 * 2**20


def digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def recipe(version, loss, epochs, *, sort_within_update=False, microbatch=4):
    if version not in VIEWS or loss not in ("kl", "ce") or epochs not in (1, 2):
        raise ValueError("Unsupported dataset, loss or epoch budget")
    if type(microbatch) is not int or microbatch not in (4, 8):
        raise ValueError("Expected microbatch 4 or 8")
    count = {"recovery": 4096, "v1": 4096, "v4": 60000}.get(version, 22437)
    if version in PINS:
        count = int(version.split("_")[1])
        if (loss, epochs, microbatch, sort_within_update) != ("kl", 1, 8, True):
            raise ValueError("Long plans require sorted 8x2 KL for one epoch")
    return {
        **({"sort_within_update": True} if sort_within_update is True else {}),
        "model": GEMMA_E2B,
        "revision": GEMMA_REVISION,
        "image": HALO_BLACKWELL_IMAGE if version in PINS else HALO_HOPPER_IMAGE,
        "loss": loss,
        "seed": 42,
        "batch_size": microbatch,
        "grad_accum": 16 // microbatch,
        "epochs": epochs,
        "max_prompt_length": LIMIT,
        "eval_batch_size": 16,
        "constrain_legal_actions": True,
        "lr": 0.0002,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "lora_r": 16,
        "lora_alpha": 32,
        "action_loss_weight": 1,
        "rows": count,
        "microbatches": math.ceil(count / microbatch),
        "steps": math.ceil(count / 16) * epochs,
        "last_batch": count % microbatch or microbatch,
        "last_update": count % 16 or 16,
    }


def inspect_view(path, version, settings, tokenizer):
    manifest = path / "dataset_manifest.json"
    frozen = json.loads(manifest.read_text())
    if version in PINS:
        check_manifest(version, frozen)
        for file, spec in frozen["files"].items():
            if sha256_file(path / file) != spec["sha256"]:
                raise ValueError("Changed long training file")
        return frozen | {"manifest_sha256": sha256_file(manifest)}, {
            f"RUN_TRAIN_ASC_V1_{i:04d}" for i in range(24, 1000)
        }
    dataset_version = "v3" if version == "v3-control" else version
    root_count = {"v2": 50, "v4": 976}.get(version, 300)
    name = path.name if version == "v1" else f"ascension_{dataset_version}_{root_count}roots_{path.name}"
    if version == "v4":
        name = f"ascension_v4_976roots_strict_{path.name}"
    if version == "recovery":
        name = f"ascension_matched_students_v3_{path.name}"
    if frozen["name"] != name or frozen["seed"] != 42 or describe_dataset(path)["files"] != frozen["files"]:
        raise ValueError(f"{path}: dataset manifest mismatch")
    if version != "v1":
        checks = dict(line.split("  ", 1)[::-1] for line in (path / "SHA256SUMS.txt").read_text().splitlines())
        extra = () if version == "recovery" else ("view_provenance.json",)
        for file in (*frozen["files"], "dataset_manifest.json", *extra):
            if checks[file] != sha256_file(path / file):
                raise ValueError(f"Bad checksum for {file}")
    kl, ce = (read_jsonl(path / f"train_{kind}_distill.jsonl") for kind in ("kl", "sft"))
    roots = set()
    for row, hard in zip(kl, ce, strict=True):
        best = row["rewards"].index(max(row["rewards"]))
        if hard["messages"] != row["prompt"] + row["completions"][best]:
            raise ValueError("Mismatched KL and SFT rows")
        if version in ("v3", "v3-control", "v4") and (
            row["metadata"] != hard["metadata"]
            or row["id"] != hard["metadata"]["id"]
            or set(row_seeds(row)) != {hard["metadata"]["seed"]}
        ):
            raise ValueError("Mismatched source identity")
        roots.update(row_seeds(row))
    if len(kl) != settings["rows"] or frozen["files"][DEV] != {"rows": 3480, "sha256": DEV_HASH}:
        raise ValueError("Unexpected train count or dev split")
    soft = settings["loss"] == "kl"
    train = "train_kl_distill.jsonl" if soft else "train_sft_distill.jsonl"
    files = {f: {**frozen["files"][f], "bytes": (path / f).stat().st_size} for f in (train, DEV)}
    size = sum(f["bytes"] for f in files.values())
    if size > MAX_BYTES or shutil.disk_usage(path).free < size + 2**30:
        raise ValueError("Staging size or local free space outside budget")
    build = build_kl_targets if soft else build_ce_targets
    targets = build(kl if soft else ce, tokenizer, max_prompt_length=LIMIT)
    if len(targets.examples) != len(kl):
        raise ValueError("Target builder dropped rows")
    lengths = sorted(len(e.prompt_ids) for e in targets.examples)
    tokens = [len(e.prompt_ids) + len(e.reply_ids) for e in targets.examples]
    composition = {}
    if version in ("v3", "v3-control", "v4"):
        provenance = json.loads((path / "view_provenance.json").read_text())
        early = sum(1 <= row["metadata"]["decision_floor"] <= 8 for row in kl)
        if (
            provenance["view"] != path.name
            or provenance["unique_roots"] != len(roots)
            or provenance["floor_buckets"]["floors_1_8_rows"] != early
        ):
            raise ValueError("Inconsistent view provenance")
        composition = {"early_rows": early, "winning_rows": sum(bool(r["metadata"]["win"]) for r in kl)}
    return {
        **composition,
        "manifest_sha256": sha256_file(manifest),
        "train": train,
        "files": files,
        "stage_bytes": size,
        "roots": len(roots),
        "roots_sha256": digest(sorted(roots)),
        "retained": len(tokens),
        "soft": targets.single_token_rows,
        "fallback": targets.fallback_rows,
        "truncations": 0,
        "prompt_max": max(lengths),
        "prompt_p95": lengths[int(len(lengths) * 0.95)],
        "sequence_max": max(tokens),
        "tokens": sum(tokens),
    }, roots


def plan(root, version, loss, epochs, *, sort_within_update=False, microbatch=4):
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = (
        None
        if version in PINS
        else AutoTokenizer.from_pretrained(GEMMA_E2B, revision=GEMMA_REVISION, local_files_only=True)
    )
    settings = recipe(version, loss, epochs, sort_within_update=sort_within_update, microbatch=microbatch)
    views, sources = {}, []
    quotas = None
    for arm in VIEWS[version]:
        view, roots = inspect_view(root / arm, version, settings, tokenizer)
        if version in ("v3-control", "v4"):
            counts = Counter(r["seed"] for r in read_jsonl(root / arm / "train_kl_distill.jsonl"))
            if quotas is not None and counts != quotas:
                raise ValueError("Different per-root quotas in controlled comparison")
            quotas = counts
            view["quotas_sha256"] = digest(counts)
        views[arm] = view
        sources.append(roots)
    record = {
        "schema": 1,
        "version": version,
        "recipe": settings,
        "views": views,
        "shared_roots": len(set.intersection(*sources)),
        "union_roots": len(set.union(*sources)),
    }

    for arm in views:
        validate(record, arm)
    return record


def check_screened(record, loss):
    version = record["version"]
    count = 976 if version == "v4" else 300
    roots = digest([f"RUN_TRAIN_ASC_V1_{i:04d}" for i in range(24, 24 + count)])
    if record["shared_roots"] != count or record["union_roots"] != count:
        raise ValueError(f"Expected the {count} approved {version} roots")
    train = "train_kl_distill.jsonl" if loss == "kl" else "train_sft_distill.jsonl"
    for name, view in record["views"].items():
        approved = SCREENED[name]
        if version == "v4" and (view.get("quotas_sha256") != V4_QUOTAS or view.get("winning_rows") != 41137):
            raise ValueError("Unexpected v4 root weights or outcome mix")
        if version == "v3-control" and view.get("quotas_sha256") != CONTROL_QUOTAS:
            raise ValueError("Unexpected root weights in controlled comparison")
        if (
            view.get("roots") != count
            or view.get("roots_sha256") != roots
            or view.get("early_rows") != approved["early_rows"]
            or view.get("manifest_sha256") != approved["manifest"]
            or view["files"].get(train, {}).get("sha256") != approved[loss]
        ):
            raise ValueError(f"{name} differs from screened {version} data")


def validate(record, arm):
    version, cfg = record["version"], record["recipe"]
    if (
        record["schema"] != 1
        or cfg
        != recipe(
            version,
            cfg["loss"],
            cfg["epochs"],
            sort_within_update=cfg.get("sort_within_update", False),
            microbatch=cfg["batch_size"],
        )
        or set(record["views"]) != set(VIEWS[version])
        or arm not in VIEWS[version]
    ):
        raise ValueError("Invalid scale plan")
    if version in ("v3", "v3-control", "v4"):
        check_screened(record, cfg["loss"])
    if version == "recovery":
        expected = digest([f"RUN_TRAIN_ASC_V1_{i:04d}" for i in range(24, 49)])
        if record["shared_roots"] != 25 or record["union_roots"] != 25:
            raise ValueError("Unexpected recovery roots")
        for name, candidate in record["views"].items():
            file = "train_kl_distill.jsonl" if cfg["loss"] == "kl" else "train_sft_distill.jsonl"
            if (
                candidate.get("roots") != 25
                or candidate.get("roots_sha256") != expected
                or candidate.get("manifest_sha256") != RECOVERY[name]["manifest"]
                or candidate["files"].get(file, {}).get("sha256") != RECOVERY[name][cfg["loss"]]
            ):
                raise ValueError("Unexpected recovery training data")
    view = record["views"][arm]
    train = "train_kl_distill.jsonl" if cfg["loss"] == "kl" else "train_sft_distill.jsonl"
    files = view["files"]
    names = {train, DEV}
    limit = MAX_BYTES
    if version in PINS:
        check_manifest(version, {k: v for k, v in view.items() if k != "manifest_sha256"})
        if view["manifest_sha256"] != PINS[version] or record["shared_roots"] != 976 or record["union_roots"] != 976:
            raise ValueError("Changed long plan identity")
        names.add("targets.bin")
        limit = 2**31
    if (
        view["train"] != train
        or set(files) != names
        or files[DEV]["sha256"] != DEV_HASH
        or files[DEV]["rows"] != 3480
        or files[train]["rows"] != cfg["rows"]
        or view["retained"] != cfg["rows"]
        or view["truncations"]
        or view["prompt_max"] > LIMIT
        or not 0 < sum(f["bytes"] for f in files.values()) == view["stage_bytes"] <= limit
    ):
        raise ValueError("Invalid scale inputs")
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    dry = commands.add_parser("plan")
    dry.add_argument("version", choices=VIEWS)
    dry.add_argument("root", type=Path)
    dry.add_argument("--sort-within-update", action="store_true")
    dry.add_argument("--microbatch", type=int, choices=(4, 8), default=4)
    dry.add_argument("--loss", choices=("kl", "ce"), default="kl")
    dry.add_argument("--epochs", type=int, choices=(1, 2), default=1)
    for action in ("stage", "check", "run"):
        cmd = commands.add_parser(action)
        cmd.add_argument("plan", type=Path)
        cmd.add_argument("arm")
        if action == "stage":
            cmd.add_argument("root", type=Path)
        if action == "run":
            cmd.add_argument("--timeout", type=int, required=True)
            cmd.add_argument("--resume", help="previous Modal call ID and step, e.g. fc-ABC:250")
    args = parser.parse_args()
    if args.action == "plan":
        sys.stdout.write(
            json.dumps(
                plan(
                    args.root,
                    args.version,
                    args.loss,
                    args.epochs,
                    sort_within_update=args.sort_within_update,
                    microbatch=args.microbatch,
                ),
                indent=2,
            )
            + "\n"
        )
        return
    from spire_halo.infra.gemma_scale_job import dispatch  # noqa: PLC0415

    dispatch(args, json.loads(args.plan.read_text()))


if __name__ == "__main__":
    main()
