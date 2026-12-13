"""CPU game worker. One JSON line per lockstep round, with no inference credentials."""

import json
import sys
import time
from pathlib import Path

from spire_halo.env.lockstep import play_lockstep
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.policies.backends import GenerationResult
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.policies.moves import record_move, student_records

WIDTHS = (1, 4, 8)
SEEDS = [f"DEV_VAL_ASC_V1_{i:04d}" for i in range(8, 33)]
RULES = {"character": "IRONCLAD", "ascension": 10, "stop_after_act": None}


def difficulty_rules(ascension, *, act1_only=False):
    if type(ascension) is not int or ascension not in (0, 5, 10):
        raise ValueError("unexpected development difficulty")
    if type(act1_only) is not bool:
        raise ValueError("invalid act restriction")
    return RULES | {"ascension": ascension, "stop_after_act": 0 if act1_only else None}


def emit(**event):
    print("\nGAME " + json.dumps(event), flush=True)  # noqa: T201


class Bridge:
    def __init__(self):
        self.counter = 0
        self.positions = []

    def generate_batch(self, messages_batch, *, legal_action_ids_batch, **kwargs):
        self.counter += 1
        emit(positions=self.positions, request=self.counter, prompts=messages_batch, legal=legal_action_ids_batch)
        reply = json.loads(input())
        if reply["request"] != self.counter or len(reply["texts"]) != len(messages_batch):
            raise ValueError("unmatched policy response")
        return [GenerationResult(text=text) for text in reply["texts"]]


def smoke(env):
    initial = env.reset(seed=SEEDS[0], **RULES)
    actions = env.legal_actions()
    env.snapshot()
    first = env.step(actions[0]["id"])
    if env.restore() != initial or env.legal_actions() != actions or env.step(actions[0]["id"]) != first:
        raise RuntimeError("snapshot replay mismatch")
    emit(replay=True, choices=len(actions))


def play(seeds, batch, health_summary=None, ascension=10, act1_only=False):
    rules = difficulty_rules(ascension, act1_only=act1_only)
    if not seeds or not set(seeds) <= set(SEEDS) or batch not in WIDTHS:
        raise ValueError("unexpected gameplay protocol")
    bridge = Bridge()
    policy = LLMActionPolicy(bridge, prompt_mode="compact", health_summary=health_summary)
    starts = {}
    latency = {}

    def decide(live):
        now = time.monotonic()
        for e in live:
            starts.setdefault(e.index, now)
        bridge.positions = [[seeds[e.index], len(e.records)] for e in live]
        records = student_records(policy, live)
        for e in live:
            latency[e.index] = latency.get(e.index, 0) + time.monotonic() - now
        if any(r.invalid_recorded for r in records):
            raise ValueError("invalid constrained action")
        return [record_move(r) for r in records]

    def finish(e, reward, info):
        emit(
            result=info
            | {
                "reward": reward,
                "latency_s": latency[e.index],
                "decisions": len(e.records),
                "elapsed_s": time.monotonic() - starts[e.index],
            }
        )

    with SpireRunEnv(auto_single=True) as env:
        play_lockstep(env, [dict(seed=s, **rules) for s in seeds], decide, finish, batch_size=batch)
    emit(done=True)


def main():
    if len(sys.argv) > 1:
        from spire_halo.infra.bundle import verify_bundle  # noqa: PLC0415

        manifest = verify_bundle(Path(sys.argv[1]), expected_arch="x64")
        if manifest["game_version"] != "v0.114.0":
            raise ValueError("unexpected game version")
    with SpireRunEnv(auto_single=True) as env:
        smoke(env)
    while True:
        job = json.loads(input())
        if not job:
            return
        play(**job)


if __name__ == "__main__":
    main()
