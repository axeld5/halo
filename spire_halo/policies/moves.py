"""Lockstep moves of a round (`play_lockstep`): a student policy's replies, or a teacher's picks from its frames."""

import random
from collections.abc import Sequence

from spire_halo.env.lockstep import LiveEpisode, Move
from spire_halo.policies.expert_teacher import TeacherDistribution, TeacherScorer, sample_teacher_action
from spire_halo.policies.llm_policy import DecisionRecord
from spire_halo.policies.runner import Policy, decide_records


def record_move(record: DecisionRecord) -> Move:
    """The move of a decision record: its parsed id, or the invalid reply's status charged; the record rides along."""
    if record.invalid_recorded:
        return Move(None, invalid_reason=record.parsed.status, record=record)
    return Move(record.parsed.action_id, record=record)


def student_records(policy: Policy, live: Sequence[LiveEpisode]) -> list[DecisionRecord]:
    """One `DecisionRecord` per live episode from one batched decision of `policy`, numbered by the episode's step."""
    return decide_records(
        policy,
        [episode.observation for episode in live],
        [episode.env.legal_actions() for episode in live],
        [len(episode.records) for episode in live],
    )


def score_live(teacher: TeacherScorer, live: Sequence[LiveEpisode]) -> list[TeacherDistribution]:
    """The teacher's distribution at each live episode's current frame, from one `score_batch`."""
    return teacher.score_batch([episode.env.last_frame for episode in live], [e.env.legal_actions() for e in live])


def _episode_rng_key(seed: int, episode: LiveEpisode) -> str:
    """Stable RNG seed key for `episode`: its immutable run seed when present, else its local index."""
    run_seed = episode.reset_kwargs.get("seed")
    identity = episode.index if run_seed is None else run_seed
    return f"{seed}:{identity}"


class TeacherPolicy:
    """A teacher playing on its own: its top action at temperature 0, else a draw from its sharpened probabilities with
    each episode's own `random.Random` seeded from `(seed, run_seed)` so draws depend on immutable run identity rather
    than batch or shard index."""

    def __init__(self, teacher: TeacherScorer, *, temperature: float = 0.0, seed: int = 0) -> None:
        if temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        self.teacher, self.temperature, self.seed = teacher, temperature, seed
        self._rngs: dict[int, random.Random] = {}

    def moves(self, live: Sequence[LiveEpisode]) -> list[Move]:
        """One move per live episode; each move's record is the teacher's distribution at that state."""
        distributions = score_live(self.teacher, live)
        moves = []
        for episode, distribution in zip(live, distributions, strict=True):
            if not episode.records:
                self._rngs[episode.index] = random.Random(_episode_rng_key(self.seed, episode))
            action = sample_teacher_action(distribution, self.temperature, self._rngs[episode.index])
            moves.append(Move(action, record=distribution))
        return moves
