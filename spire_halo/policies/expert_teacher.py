"""Teacher action distributions over `SpireEnv`'s deduplicated legal actions, and the AlphaDefect network behind them.

A teacher scores every engine candidate of a binary observation frame; `merge_engine_action_probs` sums the
candidates each deduplicated action merges, so no probability is lost to duplicate cards (AlphaDefect DR #205).
"""

import contextlib
import hashlib
import itertools
import json
import logging
import math
import os
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

logger = logging.getLogger(__name__)

EXPERT_CKPT_ENV = "STS2_EXPERT_CKPT"
ALPHADEFECT_PYTHON_ENV = "STS2_ALPHADEFECT_PYTHON"
DEFAULT_EXPERT_CKPT = Path.home() / ".local/share/sls2/weights/ironclad_ema_v24782.pt"
DEFAULT_ALPHADEFECT_PYTHON = Path.home() / "Desktop/projects/AlphaDefect-Public/game-v0.114.0/python"
# How far the merged probabilities may sum from 1 before it is an error rather than float drift.
PROB_SUM_TOLERANCE = 1e-3
# `sts2rl.actor`'s MODE_COMBAT and MODE_RUN, for a checkout whose actor module does not import.
FALLBACK_MODE_IDS = {"combat": 0, "run": 1}

# How the net reads a frame: a single-combat curriculum frame, or any position of a full run.
TeacherMode = Literal["combat", "run"]


@dataclass(frozen=True)
class TeacherDistribution:
    """A teacher's policy over the legal actions, in their `id` order, with its value estimate."""

    action_probs: tuple[float, ...]
    action_logprobs: tuple[float, ...]
    best_action_id: int
    value: float
    entropy: float


def resolve_expert_ckpt() -> Path:
    """Return `$STS2_EXPERT_CKPT`, else the default Ironclad checkpoint path."""
    configured = os.environ.get(EXPERT_CKPT_ENV)
    return Path(configured).expanduser() if configured else DEFAULT_EXPERT_CKPT


def resolve_alphadefect_python() -> Path:
    """Return `$STS2_ALPHADEFECT_PYTHON`, else the default AlphaDefect `game-v0.114.0/python` directory."""
    configured = os.environ.get(ALPHADEFECT_PYTHON_ENV)
    return Path(configured).expanduser() if configured else DEFAULT_ALPHADEFECT_PYTHON


def merge_engine_action_probs(
    raw_probs: Sequence[float], legal_actions: Sequence[Mapping[str, Any]], *, min_prob: float = 1e-6
) -> TeacherDistribution:
    """Sum `raw_probs` (one per engine candidate) over each legal action's `engine_action_ids`; value is 0.

    The merged total is renormalized when within PROB_SUM_TOLERANCE of 1; log-probs floor each probability at
    `min_prob`. Raises ValueError on legal ids other than 0..M-1, a candidate named twice or out of range, or a
    negative, non-finite or unnormalized probability.
    """
    if [action["id"] for action in legal_actions] != list(range(len(legal_actions))) or not legal_actions:
        raise ValueError(f"legal action ids must be 0..M-1 in order, got {[a['id'] for a in legal_actions]}")
    if not all(math.isfinite(p) and p >= 0.0 for p in raw_probs):
        raise ValueError(f"teacher probabilities must be finite and non-negative, got {list(raw_probs)}")
    candidates = [index for action in legal_actions for index in action["engine_action_ids"]]
    if len(set(candidates)) != len(candidates) or not all(0 <= index < len(raw_probs) for index in candidates):
        raise ValueError(f"engine candidates {candidates} must be distinct and index the {len(raw_probs)} scored")
    merged = [math.fsum(raw_probs[index] for index in action["engine_action_ids"]) for action in legal_actions]
    total = math.fsum(merged)
    if abs(total - 1.0) > PROB_SUM_TOLERANCE:
        raise ValueError(f"the legal actions hold probability {total:.6f}, not 1; the scorer and the actions disagree")
    probs = tuple(p / total for p in merged)
    best = max(range(len(probs)), key=probs.__getitem__)
    return TeacherDistribution(
        action_probs=probs,
        action_logprobs=tuple(math.log(max(p, min_prob)) for p in probs),
        best_action_id=best,
        value=0.0,
        entropy=-math.fsum(p * math.log(p) for p in probs if p > 0.0),
    )


def sample_teacher_action(distribution: TeacherDistribution, temperature: float, rng: random.Random) -> int:
    """The teacher's top action at temperature 0, else one drawn from its probabilities sharpened by `temperature`."""
    if temperature == 0.0:
        return distribution.best_action_id
    top = max(distribution.action_probs)
    weights = [(p / top) ** (1.0 / temperature) for p in distribution.action_probs]
    return rng.choices(range(len(weights)), weights=weights)[0]


class TeacherScorer(Protocol):
    """Scores the current position: `obs_format` is the frame format the env must be built with and `character` the
    one it plays (None: any)."""

    obs_format: int | None
    character: str | None

    def score(self, frame: bytes, legal_actions: Sequence[Mapping[str, Any]]) -> TeacherDistribution: ...

    def score_batch(
        self, frames: Sequence[bytes], legal_actions_batch: Sequence[Sequence[Mapping[str, Any]]]
    ) -> list[TeacherDistribution]:
        """`score` of each (frame, legal actions) pair, in order."""
        ...


class MockTeacherScorer:
    """A seeded CPU teacher: the same legal actions always get the same distribution; `uniform` ties every action.

    The engine candidates' logits are drawn with standard deviation `sharpness`: the larger, the sharper the policy.
    """

    obs_format = None
    character = None

    def __init__(self, *, seed: int = 0, sharpness: float = 3.0, uniform: bool = False) -> None:
        if not math.isfinite(sharpness) or sharpness < 0.0:
            raise ValueError(f"sharpness must be finite and non-negative, got {sharpness}")
        self.seed, self.sharpness, self.uniform = seed, sharpness, uniform

    def score(self, frame: bytes, legal_actions: Sequence[Mapping[str, Any]]) -> TeacherDistribution:
        """Return the seeded distribution of `legal_actions`, ignoring `frame`."""
        count = 1 + max(index for action in legal_actions for index in action["engine_action_ids"])
        if self.uniform:
            # All of an action's mass on its first candidate, so every merged probability is the same float.
            raw = [0.0] * count
            for action in legal_actions:
                raw[action["engine_action_ids"][0]] = 1.0 / len(legal_actions)
            return merge_engine_action_probs(raw, legal_actions)
        state = json.dumps([self.seed, [action["action"] for action in legal_actions]])
        rng = random.Random(hashlib.sha256(state.encode("utf-8")).hexdigest())
        logits = [rng.gauss(0.0, self.sharpness) for _ in range(count)]
        weights = [math.exp(logit - max(logits)) for logit in logits]
        return merge_engine_action_probs([weight / math.fsum(weights) for weight in weights], legal_actions)

    def score_batch(
        self, frames: Sequence[bytes], legal_actions_batch: Sequence[Sequence[Mapping[str, Any]]]
    ) -> list[TeacherDistribution]:
        """`score` of each pair; raises ValueError when the two sequences differ in length."""
        return [self.score(frame, actions) for frame, actions in zip(frames, legal_actions_batch, strict=True)]


class AlphaDefectTeacher:
    """AlphaDefect's `PolicyValueNet` loaded as its `tools/ability_test.py` does, scoring combat or full-run frames.

    A frame must be in the checkpoint's own `obs_format` (an env built with `obs_format=teacher.obs_format`). In
    `mode` combat the net reads it as a combat-curriculum frame (`MODE_COMBAT`) and refuses one outside combat; in
    run, as a run frame (`MODE_RUN`), map, shop and event screens included. `value` is the value head without
    privileged inputs.
    """

    def __init__(
        self,
        ckpt: Path | None = None,
        *,
        alphadefect_python: Path | None = None,
        device: str = "cpu",
        mode: TeacherMode = "combat",
    ) -> None:
        if mode not in get_args(TeacherMode):
            raise ValueError(f"mode must be one of {get_args(TeacherMode)}, got {mode!r}")
        ckpt = ckpt or resolve_expert_ckpt()
        python_dir = alphadefect_python or resolve_alphadefect_python()
        if not ckpt.is_file():
            raise FileNotFoundError(f"no teacher checkpoint at {ckpt}; download it or set {EXPERT_CKPT_ENV}")
        if not (python_dir / "sts2rl" / "model.py").is_file():
            raise FileNotFoundError(f"no AlphaDefect sts2rl package under {python_dir}; set {ALPHADEFECT_PYTHON_ENV}")
        if str(python_dir) not in sys.path:
            sys.path.append(str(python_dir))
        import torch  # noqa: PLC0415
        from sts2env.protocol import parse  # noqa: PLC0415
        from sts2rl.catalog import Catalog  # noqa: PLC0415
        from sts2rl.features import Ragged, collate_ragged  # noqa: PLC0415
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state, zero_new_vocab  # noqa: PLC0415

        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
        # load_state reports its content-prior remap on stdout; keep stdout for the caller's own output.
        with contextlib.redirect_stdout(sys.stderr), torch.no_grad():
            load_state(net, blob["state"], blob.get("content_names"))
            # Rows of vocabulary IDs the game added after the checkpoint start as untrained noise.
            if (trained_vocab := blob["vocab_n"]) < (vocab := Catalog().vocab_size):
                zero_new_vocab(net, trained_vocab, vocab)
        self.obs_format: int | None = int(blob["obs_format"])
        self.character: str | None = blob["character"]
        self.version: int = int(blob["version"])
        self.mode: TeacherMode = mode
        try:
            from sts2rl.actor import MODE_COMBAT, MODE_RUN  # noqa: PLC0415

            self._mode_ids = {"combat": MODE_COMBAT, "run": MODE_RUN}
        except ImportError as error:
            logger.warning("sts2rl.actor does not import (%s); using mode ids %s", error, FALLBACK_MODE_IDS)
            self._mode_ids = dict(FALLBACK_MODE_IDS)
        self._torch, self._parse = torch, parse
        self._ragged, self._collate = Ragged, collate_ragged
        self._device = device
        self._net = net.to(device)

    def score(
        self, frame: bytes, legal_actions: Sequence[Mapping[str, Any]], *, mode: TeacherMode | None = None
    ) -> TeacherDistribution:
        """The net's merged distribution and value at `frame`: `score_batch` of one frame."""
        return self.score_batch([frame], [legal_actions], mode=mode)[0]

    def score_batch(
        self,
        frames: Sequence[bytes],
        legal_actions_batch: Sequence[Sequence[Mapping[str, Any]]],
        *,
        mode: TeacherMode | None = None,
    ) -> list[TeacherDistribution]:
        """The net's merged distribution and value at each frame, from one forward and one device-to-host copy.

        `mode` overrides the teacher's own for this call. Raises ValueError when the sequences differ in length, or
        on a frame in another format, outside combat in combat mode, or with a candidate count its legal actions do
        not cover.
        """
        mode = self.mode if mode is None else mode
        if mode not in get_args(TeacherMode):
            raise ValueError(f"mode must be one of {get_args(TeacherMode)}, got {mode!r}")
        observations = [
            self._parse_frame(frame, actions, mode) for frame, actions in zip(frames, legal_actions_batch, strict=True)
        ]
        if not observations:
            return []
        counts = [observation.num_actions for observation in observations]
        modes = [self._mode_ids[mode]] * len(observations)
        batch = self._collate(self._ragged.from_obs(observations, modes)).to(self._device)
        with self._torch.inference_mode():
            logits, value = self._net(batch)
            # Logits past a row's own candidates pad it to the batch's widest row; its softmax must not see them.
            probs = [self._torch.softmax(logits[row, :count].float(), -1) for row, count in enumerate(counts)]
            flat = self._torch.cat([*probs, value.float()]).tolist()
        starts = list(itertools.accumulate(counts, initial=0))
        return [
            replace(merge_engine_action_probs(flat[start:end], actions), value=flat[starts[-1] + row])
            for row, ((start, end), actions) in enumerate(
                zip(itertools.pairwise(starts), legal_actions_batch, strict=True)
            )
        ]

    def _parse_frame(self, frame: bytes, legal_actions: Sequence[Mapping[str, Any]], mode: TeacherMode) -> Any:
        version = int.from_bytes(frame[:4], "little", signed=True) if len(frame) >= 4 else None
        if version != self.obs_format:
            raise ValueError(
                f"frame format {version}, but the checkpoint was trained on {self.obs_format}; "
                "build the SpireEnv with obs_format=teacher.obs_format"
            )
        observation = self._parse(frame)
        candidates = sum(len(action["engine_action_ids"]) for action in legal_actions)
        if (mode == "combat" and not observation.in_combat) or observation.num_actions != candidates:
            raise ValueError(
                f"the frame offers {observation.num_actions} candidates (in combat: {observation.in_combat}, mode "
                f"{mode}) but the legal actions merge {candidates}; the frame and the state are of different "
                "positions, or a run frame reached a combat-mode teacher"
            )
        return observation


TeacherKind = Literal["alphadefect", "mock"]


def build_teacher(
    kind: TeacherKind, *, ckpt: Path | None = None, device: str = "cpu", mode: TeacherMode = "combat", seed: int = 0
) -> TeacherScorer:
    """The AlphaDefect teacher (`ckpt`, `device`, `mode`) or a `MockTeacherScorer(seed=seed)`; raises ValueError on an
    unknown kind."""
    if kind == "alphadefect":
        return AlphaDefectTeacher(ckpt, device=device, mode=mode)
    if kind == "mock":
        return MockTeacherScorer(seed=seed)
    raise ValueError(f"teacher must be one of {get_args(TeacherKind)}, got {kind!r}")
