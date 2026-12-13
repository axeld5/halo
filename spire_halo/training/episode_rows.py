"""Distillation rows of a finished lockstep episode (a run or a combat): a KL row carrying `in_combat` and an eval row
per multi-action decision in scope, and the GRPO and SFT rows a KL row implies."""

import random
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from spire_halo.policies.expert_teacher import TeacherDistribution
from spire_halo.training.distill_dataset import DistillOptions, build_decision_rows

# Which decisions export: every one, those in combat, or the macro ones outside it (map, rewards, shop, events, rest).
Scope = Literal["all", "combat_only", "macro_only"]


def in_scope(scope: Scope, observation: Mapping[str, Any]) -> bool:
    """Whether a decision at `observation` exports under `scope`."""
    return scope == "all" or (scope == "combat_only") == bool(observation.get("in_combat"))


def decision_label(observation: Mapping[str, Any], reset_kwargs: Mapping[str, Any]) -> str:
    """The eval row's `encounter`: `run_act<N>_<decision>` in a run, the combat's encounter pool otherwise."""
    if "act" in observation:
        return f"run_act{observation['act']}_{observation['decision']}"
    return str(reset_kwargs.get("encounter", "combat"))


def build_episode_rows(
    decisions: Sequence[tuple[int, Mapping[str, Any], TeacherDistribution]],
    reset_kwargs: Mapping[str, Any],
    options: DistillOptions,
    *,
    index: int,
    scope: Scope = "all",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The KL rows (with `in_combat`) and eval rows of an episode's `(step, observation, distribution)` decisions.

    One-action decisions and those out of `scope` make no row. Shuffling draws from the episode's own
    `random.Random(f"{options.seed}:{index}")`, so its rows do not depend on the batch.
    """
    rng, seed = random.Random(f"{options.seed}:{index}"), str(reset_kwargs["seed"])
    eval_fields = {key: reset_kwargs[key] for key in ("character", "ascension")}
    kl_rows, eval_rows = [], []
    for step, observation, distribution in decisions:
        if len(distribution.action_probs) < 2 or not in_scope(scope, observation):
            continue
        rows = build_decision_rows(
            observation,
            distribution,
            options,
            rng,
            row_id=f"{seed}:{step}",
            seed=seed,
            step=step,
            eval_fields=eval_fields | {"encounter": decision_label(observation, reset_kwargs)},
        )
        kl_rows.append(rows.kl | {"in_combat": bool(observation.get("in_combat")), "seed": seed})
        eval_rows.append(rows.eval)
    return kl_rows, eval_rows


def iter_training_rows(
    kl_rows: Sequence[Mapping[str, Any]], kind: Literal["grpo", "sft"], *, provenance: bool = True
) -> Iterator[dict[str, Any]]:
    """Stream derived targets. Keep source runs on exported files for split validation."""
    for row in kl_rows:
        if kind == "grpo":
            if len(set(row["rewards"])) <= 1:
                continue
            output = {key: row[key] for key in ("prompt", "completions", "rewards")}
        else:
            best = max(range(len(row["rewards"])), key=row["rewards"].__getitem__)
            output = {"messages": [*row["prompt"], *row["completions"][best]]}
        if provenance:
            output["metadata"] = {key: row[key] for key in ("seed", "source_seeds", "in_combat") if key in row}
        yield output


def grpo_and_sft_rows(kl_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return only the fields used for training by stock offline GRPO and SFT."""
    return list(iter_training_rows(kl_rows, "grpo", provenance=False)), list(
        iter_training_rows(kl_rows, "sft", provenance=False)
    )
