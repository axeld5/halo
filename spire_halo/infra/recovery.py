"""Private training-only A10 pilot. Compare teacher continuations after one student deviation."""

import argparse
import os
import signal
from pathlib import Path

from spire_halo.env.prompts import render_observation_prompt
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.infra.game_transport import digest
from spire_halo.infra.gameplay import configs, timeout, write
from spire_halo.policies.expert_teacher import build_teacher
from spire_halo.policies.parsing import parse_action
from spire_halo.scripts.collect_dagger_data import teacher_regret
from spire_halo.scripts.stage_modal_dataset import prompt_digest
from spire_halo.training.distill_dataset import DistillOptions
from spire_halo.training.episode_rows import build_episode_rows

ROOTS = tuple(f"RUN_TRAIN_ASC_V1_{i:04d}" for i in range(24, 28))
CHECKPOINT = "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"


def rollout(env, teacher, seed, choose, *, prefix=None):
    if seed not in ROOTS:
        raise ValueError("outside recovery training allocation")
    spec = {"character": "IRONCLAD", "seed": seed, "ascension": 10, "stop_after_act": 0}
    obs = env.reset(**spec)
    records = []
    trace = []
    pivot = None
    while True:
        step = len(trace)
        legal = env.legal_actions()
        dist = teacher.score(env.last_frame, legal)
        action = dist.best_action_id
        actor = "teacher"
        if pivot is None:
            prompt = render_observation_prompt(obs, mode="compact")
            ids = [a["id"] for a in legal]
            if prefix is None:
                student = choose(prompt, ids)
            else:
                saved = prefix[step]
                if (prompt, ids, action) != (saved["prompt"], saved["legal"], saved["teacher"]):
                    raise ValueError("prefix replay mismatch")
                student = saved["student"]
            if student not in ids:
                raise ValueError("illegal student action")
            gap = teacher_regret(dist, student)
            if obs.get("in_combat") and gap >= 0.5:
                pivot = step
            if prefix is None or pivot is None:
                action = student
                actor = "student"
            trace.append(
                {
                    "step": step,
                    "prompt": prompt,
                    "legal": ids,
                    "teacher": dist.best_action_id,
                    "student": student,
                    "gap": gap,
                    "actor": actor,
                    "action": action,
                }
            )
        else:
            trace.append({"step": step, "actor": actor, "action": action})
        records.append((step, obs, dist))
        obs, _, done, info = env.step(action)
        if done:
            break
    if info["stuck"] or info["truncated"] or info["invalid_actions"]:
        raise RuntimeError("invalid run")
    if prefix is not None and pivot != len(prefix) - 1:
        raise ValueError("pivot mismatch")
    kl, labels = build_episode_rows(records, spec, DistillOptions(seed=42), index=0)
    return {"pivot": pivot, "info": info, "trace": trace, "kl": kl, "labels": labels}


def compare_branches(recovery, control):
    """Report differences in visible menus after a verified shared student prefix."""
    pivot = recovery["pivot"]
    if pivot is None or control["pivot"] != pivot:
        raise ValueError("unmatched pivots")
    left, right = recovery["trace"], control["trace"]
    if left[:pivot] != right[:pivot] or any(
        left[pivot][key] != right[pivot][key] for key in ("prompt", "legal", "student", "teacher")
    ):
        raise ValueError("different student prefixes")
    if (
        left[pivot]["action"] != left[pivot]["student"]
        or right[pivot]["action"] != left[pivot]["teacher"]
        or left[pivot]["action"] == right[pivot]["action"]
    ):
        raise ValueError("invalid branch actions")
    for run in (recovery, control):
        labels = {row["step"]: row["best_action_id"] for row in run["labels"]}
        for t in run["trace"][pivot + 1 :]:
            if t["actor"] != "teacher" or labels[t["step"]] != t["action"]:
                raise ValueError("non-teacher continuation")
    existing = {prompt_digest(row) for row in control["labels"]}
    novel = [row["step"] for row in recovery["labels"] if row["step"] > pivot and prompt_digest(row) not in existing]
    return {
        "pivot": pivot,
        "gap": left[pivot]["gap"],
        "recovery": recovery["info"],
        "control": control["info"],
        "steps_absent_from_control": novel,
    }


def main():
    from spire_halo.infra.game_inference import Inference, app  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=Path("../ascension-private"))
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.ckpt) != CHECKPOINT:
        raise ValueError("unexpected teacher")
    policy, expected = configs(args.private / "training")["sft"]
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(300)
    teacher = build_teacher("alphadefect", ckpt=args.ckpt, device="cpu", mode="run")
    with SpireRunEnv(obs_format=teacher.obs_format, auto_single=True) as env, app.run():
        model = Inference()
        write(
            args.out / "manifest.json",
            {
                "policy": policy,
                "sha256": expected,
                "roots": ROOTS,
                "teacher": CHECKPOINT,
                "app": app.app_id,
                "min_gap": 0.5,
                "status": "raw training candidates only",
            },
        )
        counter = 0

        def choose(prompt, ids):
            nonlocal counter
            counter += 1
            reply = model.choose.remote("sft", expected, {"request": counter, "prompts": [prompt], "legal": [ids]})
            if reply["request"] != counter:
                raise ValueError("stale reply")
            (text,) = reply["texts"]
            return parse_action(text, ids, mode="compact").action_id

        summary = {}
        for seed in ROOTS:
            result = rollout(env, teacher, seed, choose)
            write(args.out / f"{seed}_recovery.json", result)
            if result["pivot"] is not None:
                prefix = result["trace"][: result["pivot"] + 1]
                control = rollout(env, teacher, seed, None, prefix=prefix)
                write(args.out / f"{seed}_control.json", control)
                summary[seed] = compare_branches(result, control)
            else:
                summary[seed] = {"pivot": None, "student": result["info"]}
    signal.alarm(0)
    write(args.out / "pairs.json", summary)


if __name__ == "__main__":
    main()
