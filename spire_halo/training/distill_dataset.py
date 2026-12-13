"""Teacher-distillation rows: the teacher plays combats, and each decision becomes training and eval rows.

A multi-action decision's GRPO-format row rewards every legal reply with the teacher's probability (or log-probability)
of it: the KL rows keep every such state, the GRPO rows drop exact ties for Halo's offline GRPO. The SFT row takes the
teacher's top action. A combat's rows reach the sinks together, when it ends.
"""

import json
import random
import tempfile
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, get_args

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.health import validate_health
from spire_halo.env.pool import SpireEnvPool
from spire_halo.env.prompts import PromptMode, render_observation_prompt
from spire_halo.evaluation.seeds import CombatSeedSpec
from spire_halo.policies.expert_teacher import TeacherDistribution, TeacherScorer, sample_teacher_action
from spire_halo.policies.parsing import render_action_reply
from spire_halo.training.grpo_groups import OfflineGRPOGroup

RewardSpace = Literal["prob", "logprob"]
RowKind = Literal["grpo", "sft", "kl", "eval"]
# Takes one finished combat's rows of one kind.
RowSink = Callable[[Sequence[dict[str, Any]]], None]


def write_jsonl_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write `rows` to `path`, one compact JSON object per line, replacing the file."""
    count = 0
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / path.name
        with target.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
        target.replace(path)
    return count


@dataclass(frozen=True)
class DistillOptions:
    """How the teacher plays and what its decisions export; `__post_init__` raises ValueError on a batch size below
    1, a negative temperature or an unknown reward space."""

    prompt_mode: PromptMode = "compact"
    reward_space: RewardSpace = "prob"
    shuffle_actions: bool = False
    include_forced: bool = False
    min_teacher_prob: float = 0.0
    teacher_temperature: float = 0.0
    seed: int = 0
    batch_size: int = 1
    health_summary: str | None = None

    def __post_init__(self) -> None:
        validate_health(self.health_summary, self.prompt_mode)
        if self.batch_size < 1 or self.teacher_temperature < 0.0 or self.reward_space not in get_args(RewardSpace):
            raise ValueError(
                f"need a batch size >= 1, a temperature >= 0 and reward space prob or logprob, got {self.batch_size}, "
                f"{self.teacher_temperature} and {self.reward_space!r}"
            )


@dataclass
class DistillTally:
    """Running counts of an export, and the sums behind its summary's means over the eval rows."""

    combats: int = 0
    teacher_wins: int = 0
    teacher_truncations: int = 0
    decisions: int = 0
    forced_decisions: int = 0
    tied_groups_skipped: int = 0
    low_confidence_sft_skipped: int = 0
    rows: dict[RowKind, int] = field(default_factory=lambda: dict.fromkeys(get_args(RowKind), 0))
    teacher_entropy_sum: float = 0.0
    top1_prob_sum: float = 0.0
    legal_actions_sum: int = 0

    def summary(self) -> dict[str, Any]:
        """The teacher's results and the exported row counts, with entropy, top-1 and action-count means."""
        rows = self.rows["eval"]
        return {
            "combats": self.combats,
            "teacher_wins": self.teacher_wins,
            "teacher_win_rate": self.teacher_wins / self.combats,
            "teacher_truncations": self.teacher_truncations,
            "decisions": self.decisions,
            "forced_decisions": self.forced_decisions,
            **{f"{kind}_rows": count for kind, count in self.rows.items()},
            "tied_groups_skipped": self.tied_groups_skipped,
            "low_confidence_sft_skipped": self.low_confidence_sft_skipped,
            "mean_teacher_entropy": self.teacher_entropy_sum / rows if rows else None,
            "mean_top1_prob": self.top1_prob_sum / rows if rows else None,
            "mean_legal_actions": self.legal_actions_sum / rows if rows else None,
        }


@dataclass
class _Combat:
    env: SpireEnv
    spec: CombatSeedSpec
    rng: random.Random
    observation: dict[str, Any]
    step: int = 0
    rows: dict[RowKind, list[dict[str, Any]]] = field(default_factory=lambda: {kind: [] for kind in get_args(RowKind)})


def shuffle_observation_actions(
    observation: Mapping[str, Any], distribution: TeacherDistribution, rng: random.Random
) -> tuple[dict[str, Any], TeacherDistribution]:
    """Permute the observation's actions (ids renumbered 0..M-1) and the distribution alike.

    Each action text keeps its probability, so a policy cannot learn the teacher's favourite slot. Raises
    ValueError when the action ids are not 0..M-1 or the distribution scores a different number of actions.
    """
    actions = observation["actions"]
    if [action["id"] for action in actions] != list(range(len(distribution.action_probs))):
        raise ValueError(
            f"cannot shuffle {len(actions)} actions against {len(distribution.action_probs)} probabilities"
        )
    order = list(range(len(actions)))
    rng.shuffle(order)
    shuffled = {**observation, "actions": [{**actions[old], "id": new} for new, old in enumerate(order)]}
    return shuffled, replace(
        distribution,
        action_probs=tuple(distribution.action_probs[old] for old in order),
        action_logprobs=tuple(distribution.action_logprobs[old] for old in order),
        best_action_id=order.index(distribution.best_action_id),
    )


def _start_combat(env: SpireEnv, index: int, spec: CombatSeedSpec, seed: int) -> _Combat:
    # A combat's own RNG keeps its rows independent of which combats share its batch.
    return _Combat(env, spec, random.Random(f"{seed}:{index}"), env.reset(**asdict(spec)))


def _start_combats(
    pool: SpireEnvPool, free_envs: Sequence[SpireEnv], pending: deque[tuple[int, CombatSeedSpec]], seed: int
) -> list[_Combat]:
    envs = free_envs[: len(pending)]
    indices, specs = zip(*[pending.popleft() for _ in envs], strict=True) if envs else ((), ())
    return pool.map(lambda env, index, spec: _start_combat(env, index, spec, seed), envs, indices, specs)


@dataclass(frozen=True)
class DecisionRows:
    """One decision's rows, ids as any shuffle left them: the KL row (None for a one-action state, which no soft target
    trains), whether its probabilities tie exactly (Halo's offline GRPO drops such a row), the SFT row of the top
    action and the eval row."""

    kl: dict[str, Any] | None
    tied: bool
    sft: dict[str, Any]
    eval: dict[str, Any]


def build_decision_rows(
    observation: Mapping[str, Any],
    distribution: TeacherDistribution,
    options: DistillOptions,
    rng: random.Random,
    *,
    row_id: str,
    seed: str,
    step: int,
    eval_fields: Mapping[str, Any],
) -> DecisionRows:
    """The rows of the teacher's `distribution` at `observation`, shuffled with `rng` under `options.shuffle_actions`;
    `eval_fields` are the eval row's `character`, `ascension` and `encounter`."""
    if options.shuffle_actions:
        observation, distribution = shuffle_observation_actions(observation, distribution, rng)
    prompt = render_observation_prompt(observation, mode=options.prompt_mode, health_summary=options.health_summary)
    count = len(distribution.action_probs)
    kl, tied = None, False
    if count > 1:
        group = OfflineGRPOGroup(
            group_id=row_id,
            seed=seed,
            step_index=step,
            prompt=prompt,
            completions=[
                [{"role": "assistant", "content": render_action_reply(i, mode=options.prompt_mode)}]
                for i in range(count)
            ],
            rewards=list(
                distribution.action_probs if options.reward_space == "prob" else distribution.action_logprobs
            ),
        )
        kl, tied = group.to_halo_row(), group.is_degenerate
    reply = render_action_reply(distribution.best_action_id, mode=options.prompt_mode)
    eval_row = {"id": row_id, "seed": seed, **eval_fields, "step": step, "prompt": prompt}
    eval_row |= {
        "prompt_mode": options.prompt_mode,
        "legal_action_ids": list(range(count)),
        "teacher_probs": list(distribution.action_probs),
        "best_action_id": distribution.best_action_id,
        "teacher_value": distribution.value,
        "teacher_entropy": distribution.entropy,
    }
    return DecisionRows(kl, tied, {"messages": [*prompt, {"role": "assistant", "content": reply}]}, eval_row)


def _record_decision(
    combat: _Combat, distribution: TeacherDistribution, options: DistillOptions, tally: DistillTally
) -> None:
    count = len(distribution.action_probs)
    tally.decisions += 1
    tally.forced_decisions += count == 1
    if count == 1 and not options.include_forced:
        return
    spec, rows = combat.spec, combat.rows
    decision = build_decision_rows(
        combat.observation,
        distribution,
        options,
        combat.rng,
        row_id=f"{spec.seed}:{combat.step}",
        seed=spec.seed,
        step=combat.step,
        eval_fields={"character": spec.character, "ascension": spec.ascension, "encounter": spec.encounter},
    )
    if decision.kl is not None:
        rows["kl"].append(decision.kl)
        if decision.tied:
            tally.tied_groups_skipped += 1
        else:
            rows["grpo"].append(decision.kl)
    if max(distribution.action_probs) >= options.min_teacher_prob:
        rows["sft"].append(decision.sft)
    else:
        tally.low_confidence_sft_skipped += 1
    rows["eval"].append(decision.eval)
    tally.teacher_entropy_sum += distribution.entropy
    tally.top1_prob_sum += max(distribution.action_probs)
    tally.legal_actions_sum += count


def _finish_combat(
    combat: _Combat, info: Mapping[str, Any], sinks: Mapping[RowKind, RowSink], tally: DistillTally
) -> None:
    for kind, rows in combat.rows.items():
        sinks[kind](rows)
        tally.rows[kind] += len(rows)
    tally.combats += 1
    tally.teacher_wins += info["victory"]
    tally.teacher_truncations += info["truncated"]


def write_distill_rows(
    env: SpireEnv,
    teacher: TeacherScorer,
    specs: Sequence[CombatSeedSpec],
    sinks: Mapping[RowKind, RowSink],
    options: DistillOptions,
) -> dict[str, Any]:
    """Play each spec's combat with `teacher`, hand each finished combat's rows to `sinks[kind]` (one per `RowKind`)
    and return the export's summary (`DistillTally.summary`).

    `options.batch_size` combats play in lockstep on a `SpireEnvPool` of `env`: one `score_batch` a round, then every
    env steps at once, and a finished slot takes the next spec. The teacher takes its top action at temperature 0,
    else samples its probabilities sharpened by it. A one-action state is left out unless `include_forced` and makes
    no GRPO or KL row; an all-tied state makes a KL row but no GRPO row. Each combat shuffles and samples from its own
    RNG, seeded by `options.seed` and its spec index, so the rows do not depend on the batch size; above 1 they come
    in finishing order. Raises ValueError on no spec or sinks other than one per row kind.
    """
    if not specs or set(sinks) != set(get_args(RowKind)):
        raise ValueError(f"need a spec and one sink per row kind {get_args(RowKind)}, got {sorted(sinks)}")
    tally, pending = DistillTally(), deque(enumerate(specs))
    with SpireEnvPool(env, min(options.batch_size, len(specs))) as pool:
        live = _start_combats(pool, pool.envs, pending, options.seed)
        while live:
            frames = [combat.env.last_frame for combat in live]
            distributions = teacher.score_batch(frames, [combat.env.legal_actions() for combat in live])
            actions = []
            for combat, distribution in zip(live, distributions, strict=True):
                actions.append(sample_teacher_action(distribution, options.teacher_temperature, combat.rng))
                _record_decision(combat, distribution, options, tally)
            results = pool.map(lambda combat, action: combat.env.step(action), live, actions)
            running, freed = [], []
            for combat, (observation, _, done, info) in zip(live, results, strict=True):
                if done:
                    _finish_combat(combat, info, sinks, tally)
                    freed.append(combat.env)
                else:
                    combat.observation, combat.step = observation, combat.step + 1
                    running.append(combat)
            live = running + _start_combats(pool, freed, pending, options.seed)
    return tally.summary()
