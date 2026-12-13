"""Check an assembled distillation dataset and, with `--upload`, put it on the Modal runs Volume.

Run `python3 -m spire_halo.scripts.stage_modal_dataset --dataset-dir <dir>` for a dry run: it streams every JSONL file,
refuses a base run seed shared by a training and an eval row, and checks or creates `dataset_manifest.json` with each file's rows,
SHA-256 and decision kinds. Nothing leaves this machine without `--upload`."""

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spire_halo.env.health import original_text
from spire_halo.env.protocol import DecisionKind
from spire_halo.infra.distill_jobs import DATASET_MANIFEST_FILE, DATASETS_DIR, TRAIN_FILES, build_distill_commands
from spire_halo.infra.jobs import DEFAULT_MODAL_RUNS_VOLUME
from spire_halo.scripts.export_teacher_data import EVAL_FILE, GRPO_FILE, KL_FILE
from spire_halo.training.sampling import source_seeds

# The row keys (top level or under `metadata`) that name the run a row's state comes from.
SEED_KEYS = ("seed", "id", "group_id")
COMBAT = DecisionKind.COMBAT.name
UNKNOWN_KIND = "UNKNOWN"


def base_seed(identifier: str) -> str:
    """The run seed an id names, without its `#` augmentation tag or `:step`: `SEED_1#c0_shuf2` and `SEED_1:12` are
    both `SEED_1`."""
    return identifier.split("#", 1)[0].split(":", 1)[0]


def row_seeds(row: Mapping[str, Any]) -> set[str]:
    """The base seeds `row` names through SEED_KEYS, at its top level or under its `metadata`."""
    return {base_seed(seed) for seed in source_seeds(row) if base_seed(seed)}


def _prompt(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return row.get("prompt") or [message for message in row.get("messages", []) if message.get("role") != "assistant"]


def prompt_digest(row: Mapping[str, Any]) -> str:
    """Compare visible states independent of action numbering and order."""
    messages = []
    for message in _prompt(row):
        content = message.get("content", "")
        if message.get("role") != "user" or not isinstance(content, str):
            continue
        if "\nactions:\n" in content:
            state, actions = original_text(content).rsplit("\nactions:\n", 1)
            content = [state, sorted(line.partition(" ")[2] for line in actions.splitlines())]
        elif content.startswith("{"):
            try:
                obs = json.loads(content)
            except ValueError:
                obs = None
            if isinstance(obs, dict) and isinstance(obs.get("actions"), list):
                obs["actions"] = sorted(
                    json.dumps({k: v for k, v in action.items() if k != "id"}, sort_keys=True)
                    for action in obs["actions"]
                )
                content = obs
        messages.append(content)
    return hashlib.sha256(json.dumps(messages or _prompt(row), sort_keys=True).encode()).hexdigest()


KIND_NAMES = {name.replace("_", ""): name for name in DecisionKind.__members__}


def decision_kind(row: Mapping[str, Any]) -> str:
    """The `DecisionKind` name of `row`'s state: its (metadata's) `decision`, else its JSON or compact user prompt's
    (`IRONCLAD MAP ...`); UNKNOWN_KIND when none names a known kind."""
    metadata = row.get("metadata") or {}
    kind = row.get("decision") or metadata.get("decision") or metadata.get("decision_kind")
    if kind is None:
        user = next((message["content"] for message in _prompt(row) if message.get("role") == "user"), "")
        try:
            kind = json.loads(user).get("decision") if user.startswith("{") else user.split("\n", 1)[0].split()[1]
        except (ValueError, IndexError, AttributeError):
            kind = None
    return KIND_NAMES.get(str(kind).upper().replace("_", ""), UNKNOWN_KIND)


def iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Stream the JSON object lines of `path`; raises ValueError naming the first line that is not one."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number} is not JSON: {error}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number} is not a JSON object")
            yield row


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass
class RowAudit:
    """What the leak check and the manifest need of a split's rows: their base seeds, prompt digests and kinds."""

    seeds: set[str] = field(default_factory=set)
    prompts: set[str] = field(default_factory=set)
    kinds: Counter[str] = field(default_factory=Counter)
    rows_without_seed: int = 0

    def add(self, rows: Iterable[Mapping[str, Any]]) -> int:
        """Audit `rows`; returns how many there were."""
        count = 0
        for row in rows:
            count += 1
            seeds = row_seeds(row)
            self.seeds |= seeds
            self.rows_without_seed += not seeds
            self.prompts.add(prompt_digest(row))
            self.kinds[decision_kind(row)] += 1
        return count

    def breakdown(self) -> dict[str, Any]:
        total = sum(self.kinds.values())
        return {"kinds": dict(sorted(self.kinds.items())), "combat_fraction": self.kinds[COMBAT] / max(total, 1)}


def reject_leaks(train: RowAudit, held_out: RowAudit, *, allow_unseeded: bool = False) -> dict[str, int]:
    """Raise ValueError when a training and a held-out row share a base run seed, or when a training row names no seed
    and `allow_unseeded` is off. Always reject shared normalized prompts or missing evaluation lineage."""
    if held_out.rows_without_seed:
        raise ValueError(f"{held_out.rows_without_seed} evaluation rows lack a seed")
    if train.rows_without_seed and not allow_unseeded:
        raise ValueError(
            f"{train.rows_without_seed} training rows name no seed, so the leak gate cannot check them: export rows "
            "with a `seed`, `id`, `group_id` or `metadata.seed`, or allow unseeded training rows (checked by prompt only)"
        )
    if shared := sorted(train.seeds & held_out.seeds):
        raise ValueError(
            f"train and eval rows share {len(shared)} base seeds ({shared[:5]}); a shuffled or pivoted state of an "
            "eval run must never be trained on"
        )
    if overlap := train.prompts & held_out.prompts:
        raise ValueError(f"train and eval share {len(overlap)} identical prompts")
    return {
        "train_seeds": len(train.seeds),
        "eval_seeds": len(held_out.seeds),
        "train_rows_without_seed": train.rows_without_seed,
        "shared_prompts": len(train.prompts & held_out.prompts),
    }


def describe_dataset(dataset_dir: Path, *, allow_unseeded: bool = False) -> dict[str, Any]:
    """Hash every JSONL file and audit training lineage across formats.

    Report the primary format (KL, otherwise GRPO) separately to avoid counting
    alternate encodings and excluded ties as additional training decisions.
    """
    paths = sorted(dataset_dir.rglob("*.jsonl"))
    if not any((dataset_dir / TRAIN_FILES[name]).is_file() for name in (KL_FILE, GRPO_FILE)):
        raise ValueError(f"{dataset_dir} holds no {TRAIN_FILES[KL_FILE]} or {TRAIN_FILES[GRPO_FILE]}")
    if not any(path.name == EVAL_FILE for path in paths):
        raise ValueError(f"{dataset_dir} holds no {EVAL_FILE}, top-level or in an eval directory")
    train, held_out, files, evals = RowAudit(), RowAudit(), {}, {}
    formats = {}
    for path in paths:
        relative = path.relative_to(dataset_dir).as_posix()
        if path.name == EVAL_FILE:
            split = RowAudit()
            rows = split.add(iter_rows(path))
            held_out.rows_without_seed += split.rows_without_seed
            held_out.seeds |= split.seeds
            held_out.prompts |= split.prompts
            evals[relative] = split.breakdown()
        else:
            split = RowAudit()
            rows = split.add(iter_rows(path))
            if relative != "grpo_tie_exclusions.jsonl":
                train.seeds |= split.seeds
                train.prompts |= split.prompts
                train.rows_without_seed += split.rows_without_seed
                train.kinds.update(split.kinds)
                formats[relative] = split.breakdown()
        files[relative] = {"rows": rows, "sha256": sha256_file(path)}
    leak_audit = reject_leaks(train, held_out, allow_unseeded=allow_unseeded)
    primary = TRAIN_FILES[KL_FILE] if TRAIN_FILES[KL_FILE] in formats else TRAIN_FILES[GRPO_FILE]
    return {
        "files": files,
        "train": formats[primary],
        "train_by_file": formats,
        "eval": evals,
        "leak_audit": leak_audit,
    }


def format_manifest(manifest: Mapping[str, Any]) -> str:
    """The lines a manifest prints as: each file's rows and SHA-256, the training rows' kinds and the leak audit."""
    lines = [f"{rel} rows={entry['rows']} sha256={entry['sha256']}" for rel, entry in manifest["files"].items()]
    kinds = " ".join(f"{kind}={count}" for kind, count in manifest["train"]["kinds"].items())
    lines.append(f"train kinds: {kinds} combat_fraction={manifest['train']['combat_fraction']:.3f}")
    return "\n".join([*lines, f"leak_audit={json.dumps(manifest['leak_audit'])}"])


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, required=True, help="a `full_a10_pipeline assemble` output")
    parser.add_argument("--name", help=f"the dataset's name under /{DATASETS_DIR}/ (default: the directory's)")
    parser.add_argument("--volume", default=DEFAULT_MODAL_RUNS_VOLUME)
    parser.add_argument("--upload", action="store_true", help="put the dataset on the Modal Volume --volume")
    parser.add_argument("--allow-unseeded-train-rows", action="store_true", help="check them by prompt only")
    args = parser.parse_args(argv)
    args.name = args.name or args.dataset_dir.resolve().name
    if "/" in args.name or not args.name.strip("."):
        parser.error(f"--name must be one path component, got {args.name!r}")
    return args


def build_upload_commands(volume: str, dataset_dir: Path, name: str) -> tuple[list[str], list[str], list[str]]:
    """The `modal` CLI calls that create the Volume (v2), remove an earlier upload of `name`, and put the dataset's
    contents at `/DATASETS_DIR/<name>/` (both paths end in "/", so not under the local directory's basename)."""
    create = ["modal", "volume", "create", "--version=2", volume]
    remove = ["modal", "volume", "rm", "-r", volume, f"/{DATASETS_DIR}/{name}"]
    put = ["modal", "volume", "put", "--force", volume, f"{dataset_dir}/", f"/{DATASETS_DIR}/{name}/"]
    return create, remove, put


def _run(command: list[str], *, check: bool) -> None:
    sys.stdout.write(f"$ {shlex.join(command)}\n")
    subprocess.run(command, check=check)


def _upload(volume: str, dataset_dir: Path, name: str) -> None:
    if shutil.which("modal") is None:
        raise SystemExit("--upload needs the modal CLI: `pip install -U modal && modal setup`")
    create, remove, put = build_upload_commands(volume, dataset_dir, name)
    if subprocess.run(["modal", "volume", "ls", volume, "/"], capture_output=True, check=False).returncode == 0:
        # A first upload of `name` has nothing to remove, harmlessly.
        _run(remove, check=False)
    else:
        _run(create, check=True)
    _run(put, check=True)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = args.dataset_dir / DATASET_MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    observed = describe_dataset(args.dataset_dir, allow_unseeded=args.allow_unseeded_train_rows)
    if manifest_path.exists():
        if manifest.get("files") != observed["files"]:
            raise ValueError("Existing manifest does not match dataset files")
        manifest |= observed
    else:
        manifest = observed | {"name": args.name}
        with manifest_path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(manifest, indent=2) + "\n")
    summary = f"dataset={args.dataset_dir} name={args.name}\n{format_manifest(manifest)}"
    sys.stdout.write(f"{summary}\nmanifest_sha256={sha256_file(manifest_path)}\n")
    if args.upload:
        _upload(args.volume, args.dataset_dir, args.name)
    stage = f"--dataset-dir {args.dataset_dir} --name {args.name} --volume {args.volume} --upload"
    stage += " --allow-unseeded-train-rows" if args.allow_unseeded_train_rows else ""
    steps = [] if args.upload else [f"python3 -m spire_halo.scripts.stage_modal_dataset {stage}"]
    train = TRAIN_FILES[KL_FILE] if (args.dataset_dir / TRAIN_FILES[KL_FILE]).is_file() else TRAIN_FILES[GRPO_FILE]
    steps += build_distill_commands(args.name, train)
    sys.stdout.write("".join(f"next: {step}\n" for step in steps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
