"""The terminal reward of one combat: the outcome, the net HP change, the turns taken and the invalid model outputs.

`RewardConfig` holds the weights. No preset but `legacy_shaped` charges turns, as in AlphaDefect's combat practice,
so a policy that stalls for Pen Nib, Happy Flower or a heal is never charged for it; `minimal` is its win +1, loss -1.
"""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RewardConfig:
    """The weights of `compute_combat_reward`; every weight is a finite, non-negative magnitude.

    With `clamp_healing` False the HP term is the net change, so HP healed in combat earns a bonus that
    `end_hp <= max_hp` bounds; with it True, healing earns nothing.
    """

    outcome_reward: float = 2.0
    hp_loss_weight: float = 1.0
    turn_penalty: float = 0.0
    invalid_action_penalty: float = 0.5
    clamp_healing: bool = False

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if name != "clamp_healing" and not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"RewardConfig.{name} must be a finite non-negative number, got {value!r}")


MINIMAL_REWARD_CONFIG = RewardConfig(outcome_reward=1.0, hp_loss_weight=0.0)
COMBAT_HP_REWARD_CONFIG = RewardConfig()
LEGACY_SHAPED_REWARD_CONFIG = RewardConfig(turn_penalty=0.01, clamp_healing=True)
DEFAULT_REWARD_PRESET = "combat_hp"
REWARD_PRESETS: dict[str, RewardConfig] = {
    "combat_hp": COMBAT_HP_REWARD_CONFIG,
    "minimal": MINIMAL_REWARD_CONFIG,
    "legacy_shaped": LEGACY_SHAPED_REWARD_CONFIG,
}


@dataclass(frozen=True)
class RewardBreakdown:
    """A combat's reward and its terms; the penalties are subtracted from the outcome term.

    `hp_loss_penalty` is negative when the combat healed more than it cost and the config does not clamp healing.
    """

    total: float
    victory: bool
    defeat: bool
    hp_loss_penalty: float
    turn_penalty: float
    invalid_action_penalty: float
    truncated: bool
    invalid_terminated: bool
    start_hp: int
    end_hp: int
    max_hp: int
    turns_taken: int
    invalid_actions: int


def compute_combat_reward(
    *,
    victory: bool,
    defeat: bool,
    start_hp: int,
    end_hp: int,
    max_hp: int,
    turns_taken: int,
    invalid_actions: int,
    truncated: bool = False,
    invalid_terminated: bool = False,
    config: RewardConfig = COMBAT_HP_REWARD_CONFIG,
) -> RewardBreakdown:
    """Return `R*(victory - defeat) - w_hp*(start_hp - end_hp)/max_hp - w_turn*turns - w_invalid*invalid`.

    A truncated combat, or one ended by too many invalid replies, scores as a defeat that lost every HP it started
    with, so stalling to a cap or quitting on bad replies never beats losing. Raises ValueError on a won combat that
    was also lost, truncated or invalid-terminated, or a negative HP or count.
    """
    if victory and (defeat or truncated or invalid_terminated):
        raise ValueError(
            "a won combat cannot also be lost, truncated or invalid-terminated "
            f"(defeat={defeat}, truncated={truncated}, invalid_terminated={invalid_terminated})"
        )
    for name, value in (
        ("start_hp", start_hp),
        ("end_hp", end_hp),
        ("max_hp", max_hp),
        ("turns_taken", turns_taken),
        ("invalid_actions", invalid_actions),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    forfeited = truncated or invalid_terminated
    defeat = defeat or forfeited
    hp_change = start_hp - (0 if forfeited else end_hp)
    if config.clamp_healing:
        hp_change = max(0, hp_change)
    hp_loss_penalty = config.hp_loss_weight * hp_change / max(1, max_hp)
    turn_penalty = config.turn_penalty * turns_taken
    invalid_action_penalty = config.invalid_action_penalty * invalid_actions
    total = (
        config.outcome_reward * (float(victory) - float(defeat))
        - hp_loss_penalty
        - turn_penalty
        - invalid_action_penalty
    )
    return RewardBreakdown(
        total=total,
        victory=victory,
        defeat=defeat,
        hp_loss_penalty=hp_loss_penalty,
        turn_penalty=turn_penalty,
        invalid_action_penalty=invalid_action_penalty,
        truncated=truncated,
        invalid_terminated=invalid_terminated,
        start_hp=start_hp,
        end_hp=end_hp,
        max_hp=max_hp,
        turns_taken=turns_taken,
        invalid_actions=invalid_actions,
    )
