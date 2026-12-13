"""Deterministic combat seed splits; no seed string is shared between the train split and an eval split."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

Split = Literal["train", "eval", "a10_eval"]

# Specs alternate between these encounter pools, so every split holds the same weak/regular mix.
ENCOUNTERS = ("weak", "regular")


@dataclass(frozen=True)
class CombatSeedSpec:
    """The `SpireEnv.reset` arguments of one benchmark combat; `seed` is passed to the engine verbatim."""

    seed: str
    character: str = "IRONCLAD"
    ascension: int = 0
    act: int = 0
    encounter: str = "weak"


def _ironclad_specs(prefix: str, count: int, *, ascension: int) -> tuple[CombatSeedSpec, ...]:
    return tuple(
        CombatSeedSpec(
            seed=f"{prefix}_{index:03d}", ascension=ascension, encounter=ENCOUNTERS[index % len(ENCOUNTERS)]
        )
        for index in range(count)
    )


TRAIN_COMBAT_SPECS = _ironclad_specs("TRAIN_IC_A0", 32, ascension=0)
EVAL_COMBAT_SPECS = _ironclad_specs("EVAL_IC_A0", 16, ascension=0)
A10_EVAL_COMBAT_SPECS = _ironclad_specs("EVAL_IC_A10", 16, ascension=10)
SPLITS: dict[Split, tuple[CombatSeedSpec, ...]] = {
    "train": TRAIN_COMBAT_SPECS,
    "eval": EVAL_COMBAT_SPECS,
    "a10_eval": A10_EVAL_COMBAT_SPECS,
}


def assert_disjoint_splits(train_specs: Iterable[CombatSeedSpec], eval_specs: Iterable[CombatSeedSpec]) -> None:
    """Raise ValueError when a seed string appears in both splits, whatever the encounter or ascension."""
    if shared := sorted({spec.seed for spec in train_specs} & {spec.seed for spec in eval_specs}):
        raise ValueError(f"train and eval share seeds {shared}; an eval combat must never be trained on")


# Checked at import: an edit that puts a train seed in an eval split fails before any run.
assert_disjoint_splits(TRAIN_COMBAT_SPECS, EVAL_COMBAT_SPECS + A10_EVAL_COMBAT_SPECS)


def build_train_combat_specs(
    count: int,
    *,
    iteration: int,
    seed_salt: int = 0,
    character: str = "IRONCLAD",
    ascension: int = 0,
    act: int = 0,
    encounters: Sequence[str] = ENCOUNTERS,
) -> tuple[CombatSeedSpec, ...]:
    """Return `count` train specs of their own for `iteration`, the same for the same arguments.

    The seeds name the iteration and `seed_salt`, so each iteration of a run trains on combats no other iteration
    saw; encounters cycle through `encounters`. Raises ValueError on a bad count or iteration, no encounter, or a
    seed shared with an eval split.
    """
    if count < 1 or iteration < 0 or not encounters:
        raise ValueError(f"need count >= 1, iteration >= 0 and an encounter, got {count}, {iteration}, {encounters}")
    prefix = f"TRAIN_{character}_A{ascension}_ACT{act}_S{seed_salt}_IT{iteration:03d}"
    specs = tuple(
        CombatSeedSpec(
            seed=f"{prefix}_{index:03d}",
            character=character,
            ascension=ascension,
            act=act,
            encounter=encounters[index % len(encounters)],
        )
        for index in range(count)
    )
    assert_disjoint_splits(specs, EVAL_COMBAT_SPECS + A10_EVAL_COMBAT_SPECS)
    return specs


def get_combat_specs(split: Split) -> tuple[CombatSeedSpec, ...]:
    """Return the specs of `split`; raises ValueError on an unknown split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got {split!r}")
    return SPLITS[split]


# Full-run seeds are `<prefix>_<index:04d>`. Only eval run seeds start with EVAL_RUN_SEED_MARK, so no train run is
# ever benchmarked; `build_run_seeds` refuses a prefix on the wrong side of it.
RUN_TRAIN_PREFIX = "RUN_TRAIN"
RUN_EVAL_PREFIX = "EVAL_RUN_A10"
EVAL_RUN_SEED_MARK = "EVAL"
RunSplit = Literal["train", "eval"]


def build_run_seeds(prefix: str, count: int, *, split: RunSplit, start: int = 0) -> tuple[str, ...]:
    """`count` full-run seeds `<prefix>_<index:04d>` from `start`; raises ValueError on a bad count or start, or on a
    train prefix whose seeds would start with EVAL_RUN_SEED_MARK or an eval prefix whose seeds would not."""
    if count < 1 or start < 0 or not prefix:
        raise ValueError(f"need a prefix, count >= 1 and start >= 0, got {prefix!r}, {count}, {start}")
    seeds = tuple(f"{prefix}_{index:04d}" for index in range(start, start + count))
    if (split == "eval") != seeds[0].startswith(EVAL_RUN_SEED_MARK):
        raise ValueError(
            f"{split} run seeds {seeds[0]!r}...: only eval seeds may start with {EVAL_RUN_SEED_MARK!r} "
            f"(train {RUN_TRAIN_PREFIX!r}, eval {RUN_EVAL_PREFIX!r}), so no train run is ever evaluated"
        )
    return seeds
