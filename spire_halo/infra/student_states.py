"""Collect on-policy A10 training states with local teacher targets and private singleton GPU actions."""

import argparse
import os
import signal
from pathlib import Path

from spire_halo.env.lockstep import Move, play_lockstep
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.infra.game_transport import digest
from spire_halo.infra.gameplay import configs, timeout, write
from spire_halo.infra.recovery import CHECKPOINT
from spire_halo.policies.expert_teacher import build_teacher
from spire_halo.policies.moves import score_live
from spire_halo.policies.parsing import parse_action
from spire_halo.scripts.collect_dagger_data import teacher_regret
from spire_halo.training.distill_dataset import DistillOptions
from spire_halo.training.episode_rows import build_episode_rows

TRAIN_ROOTS = tuple(f"RUN_TRAIN_ASC_V1_{i:04d}" for i in range(24, 49))


def moves(live, teacher, choose, request):
    prompts = [render_observation_prompt(e.observation, mode="compact") for e in live]
    legal = [[a["id"] for a in e.env.legal_actions()] for e in live]
    reply = choose({"request": request, "prompts": prompts, "legal": legal})
    if reply["request"] != request:
        raise ValueError("unmatched response")
    result = []
    for e, ids, text, dist in zip(live, legal, reply["texts"], score_live(teacher, live), strict=True):
        parsed = parse_action(text, ids, mode="compact")
        if parsed.status != "valid" or ids != list(range(len(dist.action_probs))) or len(ids) < 2:
            raise ValueError("invalid action or menu")
        result.append(Move(parsed.action_id, record=(e.observation, dist, parsed.action_id)))
    return result


def collect(env, teacher, choose, arm, folder):
    request = 0

    def decide(live):
        nonlocal request
        request += 1
        return moves(live, teacher, choose, request)

    def finish(ep, reward, info):
        seed = ep.reset_kwargs["seed"]
        if info["seed"] != seed or info["truncated"] or info["invalid_actions"] or info["stuck"]:
            raise ValueError("incomplete student game")
        records = [(i, o, d) for i, (o, d, _) in enumerate(ep.records)]
        kl, labels = build_episode_rows(records, ep.reset_kwargs, DistillOptions(seed=42), index=ep.index)
        for step, (row, label, (_, dist, action)) in enumerate(zip(kl, labels, ep.records, strict=True)):
            rid = f"{seed}#student_{arm}:{step}"
            label.update(id=rid, student_action=action, probability_gap=teacher_regret(dist, action))
            row.update(id=rid, source_seeds=[seed])
        write(folder / f"{seed}.json", {"arm": arm, "info": info, "kl": kl, "labels": labels})

    resets = [{"seed": s, "character": "IRONCLAD", "ascension": 10, "stop_after_act": 0} for s in TRAIN_ROOTS]
    play_lockstep(env, resets, decide, finish, batch_size=4)


def main():
    from spire_halo.infra.game_inference import Inference, app  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=Path("../ascension-private"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.ckpt) != CHECKPOINT:
        raise ValueError("unexpected checkpoint")
    policies = configs(args.private / "training")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    teacher = build_teacher("alphadefect", ckpt=args.ckpt, device="cpu", mode="run")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(1100)
    with SpireRunEnv(obs_format=teacher.obs_format, auto_single=True) as env, app.run():
        model = Inference()
        write(
            args.out / "manifest.json",
            {
                "app": app.app_id,
                "teacher": CHECKPOINT,
                "roots": TRAIN_ROOTS,
                "policies": {a: policies[a] for a in ("sft", "kl")},
                "status": "raw candidates only",
            },
        )
        for arm in ("sft", "kl"):
            folder = args.out / arm
            folder.mkdir()

            def choose(event, a=arm):
                return model.choose.remote(a, policies[a][1], event)

            collect(env, teacher, choose, arm, folder)
    signal.alarm(0)
    write(args.out / "complete.json", {"games": 2 * len(TRAIN_ROOTS)})


if __name__ == "__main__":
    main()
