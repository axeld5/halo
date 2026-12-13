"""Assemble a Floor 1 to Act 3 A10 distillation dataset, mix a DAgger round into it, and report its models' scores.

`assemble` merges exported train and held-out eval directories into the layout `stage_modal_dataset` uploads and
`soft_distill_gpu` reads; `mix-dagger` builds a round's training rows from a replay buffer and student-visited states;
`report` tabulates canary, offline-eval and live full-run summaries. None needs a GPU or the engine.
"""

import argparse
import json
import math
import random
import shutil
import sys
import tarfile
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from spire_halo.infra.distill_jobs import COMBINED_EVAL_DIR, DATASET_MANIFEST_FILE, TRAIN_FILES
from spire_halo.scripts.export_teacher_data import EVAL_FILE, KL_FILE
from spire_halo.scripts.stage_modal_dataset import (
    COMBAT,
    RowAudit,
    decision_kind,
    describe_dataset,
    format_manifest,
    iter_rows,
    reject_leaks,
    sha256_file,
)

MIX_SUMMARY_FILE = "mix_summary.json"
REPORT_FILE = "a10_report.json"
OFFLINE_METRICS = ("top1_teacher_agreement", "mean_prob_regret", "mean_policy_kl")
LIVE_METRICS = ("act1_clear_rate", "full_win_rate", "mean_floor_reached", "mean_hp_lost")


def write_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _require_empty(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; assemble into a new directory")


def _most_rows_within_share(others: int, share: float) -> int:
    """The most rows that make at most `share` (< 1) of themselves and `others` rows; rounded first, so that float
    error never drops an exact count (6 * 0.6 / 0.4 is 8.999...)."""
    return math.floor(round(share * others / (1.0 - share), 9))


def cap_combat_fraction(rows: Sequence[Mapping[str, Any]], max_ratio: float, rng: random.Random) -> list[Any]:
    """`rows` with their combat rows sampled down to at most `max_ratio` of the result; every other row is kept."""
    combat = [row for row in rows if decision_kind(row) == COMBAT]
    macro = [row for row in rows if decision_kind(row) != COMBAT]
    keep = len(combat) if max_ratio >= 1.0 else min(len(combat), _most_rows_within_share(len(macro), max_ratio))
    return macro + rng.sample(combat, keep)


def assemble(
    train_dirs: Sequence[Path],
    eval_dirs: Sequence[Path],
    out_dir: Path,
    *,
    seed: int = 42,
    max_combat_ratio: float | None = None,
    archive: Path | None = None,
    allow_unseeded: bool = False,
) -> dict[str, Any]:
    """Merge and shuffle the train directories' row files into `TRAIN_FILES`, copy each eval directory's EVAL_FILE to
    `<out_dir>/<its name>/` and all of them to COMBINED_EVAL_DIR, and write the manifest; returns it.

    Raises ValueError, before writing anything, as `reject_leaks` does or on a ratio outside (0, 1].
    """
    if max_combat_ratio is not None and not 0.0 < max_combat_ratio <= 1.0:
        raise ValueError(f"max_combat_ratio must be in (0, 1], got {max_combat_ratio}")
    names = [path.name for path in eval_dirs]
    if len(set(names)) != len(names) or COMBINED_EVAL_DIR in names:
        raise ValueError(f"eval directories need distinct names other than {COMBINED_EVAL_DIR!r}, got {names}")
    _require_empty(out_dir)
    rng = random.Random(seed)
    if not eval_dirs:
        raise ValueError(f"need {EVAL_FILE} rows in every eval directory")
    train_audit, eval_audit = RowAudit(), RowAudit()
    for path in eval_dirs:
        if not eval_audit.add(iter_rows(path / EVAL_FILE)):
            raise ValueError(f"need {EVAL_FILE} rows in every eval directory")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as temp:
        staging = Path(temp)
        for source, target in TRAIN_FILES.items():
            rows = [row for path in train_dirs if (path / source).is_file() for row in iter_rows(path / source)]
            train_audit.add(rows)
            if max_combat_ratio is not None:
                rows = cap_combat_fraction(rows, max_combat_ratio, rng)
            if source == KL_FILE and not rows:
                raise ValueError(f"need {KL_FILE} rows (with a macro row beside a capped combat one)")
            rng.shuffle(rows)
            write_rows(staging / target, rows)
            del rows
        reject_leaks(train_audit, eval_audit, allow_unseeded=allow_unseeded)
        (staging / COMBINED_EVAL_DIR).mkdir()
        with (staging / COMBINED_EVAL_DIR / EVAL_FILE).open("wb") as combined:
            for path in eval_dirs:
                (staging / path.name).mkdir()
                copied = staging / path.name / EVAL_FILE
                shutil.copyfile(path / EVAL_FILE, copied)
                with copied.open("rb") as stream:
                    for line in stream:
                        combined.write(line.rstrip(b"\n") + b"\n")
        if out_dir.exists():
            out_dir.rmdir()
        staging.rename(out_dir)
    sources = {"train_dirs": [str(path) for path in train_dirs], "eval_dirs": [str(path) for path in eval_dirs]}
    settings = {"seed": seed, "max_combat_ratio": max_combat_ratio, "allow_unseeded_train_rows": allow_unseeded}
    manifest = describe_dataset(out_dir, allow_unseeded=allow_unseeded) | sources | settings
    _write_json(out_dir / DATASET_MANIFEST_FILE, manifest)
    if archive is not None:
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(out_dir, arcname=out_dir.name)
    return manifest


def mix_dagger(
    base_train: Path,
    dagger_train: Path,
    eval_data: Sequence[Path],
    out_dir: Path,
    *,
    seed: int = 42,
    dagger_weight: int = 1,
    dagger_fraction: float | None = None,
    allow_unseeded: bool = False,
) -> dict[str, Any]:
    """The next round's training rows: `dagger_train`'s rows `dagger_weight` times each and the replay buffer
    `base_train`'s, sampled down so DAgger rows make at least `dagger_fraction` of them, shuffled; writes them and the
    mix summary to `out_dir` and returns the summary. Raises ValueError as `reject_leaks` does against `eval_data`."""
    if dagger_weight < 1 or not (dagger_fraction is None or 0.0 < dagger_fraction < 1.0):
        raise ValueError(
            f"need dagger_weight >= 1 and 0 < dagger_fraction < 1, got {dagger_weight}, {dagger_fraction}"
        )
    out_path = out_dir / TRAIN_FILES[KL_FILE]
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; mix each round into a new directory")
    rng = random.Random(seed)
    base, dagger = list(iter_rows(base_train)), list(iter_rows(dagger_train)) * dagger_weight
    if not dagger:
        raise ValueError(f"{dagger_train} holds no row")
    if dagger_fraction is not None:
        base = rng.sample(base, min(len(base), _most_rows_within_share(len(dagger), 1.0 - dagger_fraction)))
    train_audit, eval_audit = RowAudit(), RowAudit()
    train_audit.add([*base, *dagger])
    for path in eval_data:
        eval_audit.add(iter_rows(path))
    leak_audit = reject_leaks(train_audit, eval_audit, allow_unseeded=allow_unseeded)
    rows = [*base, *dagger]
    rng.shuffle(rows)
    write_rows(out_path, rows)
    summary = {
        "base_train": str(base_train),
        "dagger_train": str(dagger_train),
        "eval_data": [str(path) for path in eval_data],
        "seed": seed,
        "dagger_weight": dagger_weight,
        "dagger_fraction_target": dagger_fraction,
        "base_rows_kept": len(base),
        "dagger_rows": len(dagger),
        "rows": len(rows),
        "dagger_fraction": len(dagger) / len(rows),
        "sha256": sha256_file(out_path),
        "leak_audit": leak_audit,
    } | train_audit.breakdown()
    _write_json(out_dir / MIX_SUMMARY_FILE, summary)
    return summary


def _metrics(record: Mapping[str, Any]) -> dict[str, Any]:
    aliases = {"full_win_rate": "full_victory_rate", "mean_floor_reached": "mean_floor"}
    values = {name: record.get(name, record.get(aliases.get(name))) for name in (*OFFLINE_METRICS, *LIVE_METRICS)}
    return {name: value for name, value in values.items() if value is not None}


def build_report(inputs: Sequence[tuple[str, Path]]) -> dict[str, dict[str, Any]]:
    """Each label's metrics from its files: a canary summary's trained scores (its baseline goes to `base`), the
    last metrics.jsonl record holding one, or an offline-eval or live full-run summary's top-level ones."""
    report: dict[str, dict[str, Any]] = {}
    for label, path in inputs:
        if path.suffix == ".jsonl":
            records = [_metrics(row) for row in iter_rows(path)]
            found = next((metrics for metrics in reversed(records) if metrics), {})
        else:
            summary = json.loads(path.read_text(encoding="utf-8"))
            found = _metrics(summary.get("trained") or summary)
            if summary.get("baseline"):
                report["base"] = _metrics(summary["baseline"]) | report.get("base", {})
        if not found:
            raise ValueError(f"{path} holds none of the reported metrics {(*OFFLINE_METRICS, *LIVE_METRICS)}")
        report[label] = report.get(label, {}) | found
    return report


def format_report(report: Mapping[str, Mapping[str, Any]]) -> str:
    """One row per label, one column per reported metric; `-` where a label has none."""
    names = (*OFFLINE_METRICS, *LIVE_METRICS)
    lines = [f"{'model':<14}" + "".join(f"{name:>24}" for name in names)]
    for label, metrics in report.items():
        cells = ("-" if metrics.get(name) is None else f"{metrics[name]:.4f}" for name in names)
        lines.append(f"{label:<14}" + "".join(f"{cell:>24}" for cell in cells))
    return "\n".join(lines)


def _label_path(value: str) -> tuple[str, Path]:
    label, sep, path = value.partition("=")
    if not (sep and label and path):
        raise argparse.ArgumentTypeError(f"expected LABEL=PATH, got {value!r}")
    return label, Path(path)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("assemble", help="merge exported directories into one dataset")
    build.add_argument("--train-dirs", type=Path, nargs="+", required=True)
    build.add_argument("--eval-dirs", type=Path, nargs="+", required=True)
    build.add_argument("--out-dir", type=Path, required=True)
    build.add_argument("--archive", type=Path, help="also write the dataset as this .tar.gz")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--max-combat-ratio", type=float, help="sample combat rows down to this fraction, in (0, 1]")
    mix = commands.add_parser("mix-dagger", help="mix student-visited states into a replay buffer")
    mix.add_argument("--base-train", type=Path, required=True)
    mix.add_argument("--dagger-train", type=Path, required=True)
    mix.add_argument("--eval-data", type=Path, nargs="+", required=True)
    mix.add_argument("--out-dir", type=Path, required=True)
    mix.add_argument("--dagger-weight", type=int, default=1, help="repeat each DAgger row this many times")
    mix.add_argument("--dagger-fraction", type=float, help="sample the replay buffer down to this DAgger share")
    mix.add_argument("--seed", type=int, default=42)
    for command in (build, mix):
        command.add_argument("--allow-unseeded-train-rows", action="store_true", help="check them by prompt only")
    report = commands.add_parser("report", help="compare models' offline and live scores")
    report.add_argument("--inputs", type=_label_path, nargs="+", required=True, metavar="LABEL=PATH")
    report.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "assemble":
        manifest = assemble(
            args.train_dirs,
            args.eval_dirs,
            args.out_dir,
            seed=args.seed,
            max_combat_ratio=args.max_combat_ratio,
            archive=args.archive,
            allow_unseeded=args.allow_unseeded_train_rows,
        )
        sys.stdout.write(f"{format_manifest(manifest)}\nout_dir={args.out_dir}\n")
    elif args.command == "mix-dagger":
        summary = mix_dagger(
            args.base_train,
            args.dagger_train,
            args.eval_data,
            args.out_dir,
            seed=args.seed,
            dagger_weight=args.dagger_weight,
            dagger_fraction=args.dagger_fraction,
            allow_unseeded=args.allow_unseeded_train_rows,
        )
        sys.stdout.write(
            f"rows={summary['rows']} base_rows_kept={summary['base_rows_kept']} dagger_rows={summary['dagger_rows']} "
            f"dagger_fraction={summary['dagger_fraction']:.3f}\nout_dir={args.out_dir}\n"
        )
    else:
        report = build_report(args.inputs)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(args.out_dir / REPORT_FILE, report)
        sys.stdout.write(format_report(report) + f"\nreport: {args.out_dir / REPORT_FILE}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
