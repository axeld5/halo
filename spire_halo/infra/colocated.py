"""Private A10 training-root gameplay with one local Gemma backend and independent engine processes."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

from spire_halo.env.lockstep import Move, play_lockstep
from spire_halo.env.previous_choice import previous_choice_prompt
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.env.run_adapter import SpireRunEnv
from spire_halo.policies.compact_labels import CompactLabelBackend
from spire_halo.policies.parsing import parse_action

DECODERS = ("reference", "prefix", "selective", "joint")


class LocalChooser:
    """Direct callback for the student collector. The caller owns the backend and its adapter lifetime."""

    def __init__(self, backend, *, decoder="reference"):
        if decoder not in DECODERS:
            raise ValueError("unsupported gameplay decoder")
        if backend.mode != "compact" or not backend.constrain_legal_actions:
            raise ValueError("expected compact constrained backend")
        if decoder != "reference" and isinstance(backend, CompactLabelBackend):
            raise ValueError("Compact labels require the reference decoder")
        self.backend = backend
        self.decoder = decoder

    def __call__(self, event):
        prompts, menus = event["prompts"], event["legal"]
        if len(prompts) != len(menus) or not 1 <= len(prompts) <= 8:
            raise ValueError("invalid gameplay round")
        if self.decoder == "joint":
            replies = self.backend.generate_batch(prompts, legal_action_ids_batch=menus, temperature=0)
            texts = [reply.text for reply in replies]
            if len(texts) != len(prompts):
                raise ValueError("expected one reply per live game")
        elif self.decoder == "selective":
            from spire_halo.infra.game_greedy import greedy_actions  # noqa: PLC0415

            texts = []
            for start in range(0, len(prompts), 4):
                texts.extend(
                    greedy_actions(
                        self.backend, prompts[start : start + 4], menus[start : start + 4], variant="selective"
                    )
                )
        elif self.decoder == "prefix":
            from spire_halo.infra.game_greedy import prefix_round  # noqa: PLC0415

            texts = prefix_round(self.backend, prompts, menus)
        else:
            texts = []
            for prompt, menu in zip(prompts, menus, strict=True):
                (reply,) = self.backend.generate_batch([prompt], legal_action_ids_batch=[menu], temperature=0)
                texts.append(reply.text)
        return {"request": event["request"], "texts": texts}


def play(env, backend, seeds, *, width=1, decoder="reference", health_summary=None, previous_choice=False):
    """Run distinct training games and return terminal info and action sequences in seed order."""
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not all(re.fullmatch(r"RUN_TRAIN_ASC_V1_\d{4}", s) for s in seeds)
    ):
        raise ValueError("expected distinct training seeds")
    if not 1 <= width <= 8:
        raise ValueError("expected width from 1 through 8")
    choose = LocalChooser(backend, decoder=decoder)
    games = {}
    # Episode indices are unique across slot refills. Keep only the most recent prompt per live game.
    history = {}
    rounds = 0
    policy_s = 0.0

    def decide(live):
        nonlocal rounds, policy_s
        rounds += 1
        prompts = [
            render_observation_prompt(e.observation, mode="compact", health_summary=health_summary) for e in live
        ]
        if previous_choice:
            for i, episode in enumerate(live):
                if episode.records:
                    prompts[i] = previous_choice_prompt(prompts[i], history[episode.index], episode.records[-1])
                history[episode.index] = prompts[i]
        menus = [[a["id"] for a in e.env.legal_actions()] for e in live]
        start = perf_counter()
        reply = choose({"request": rounds, "prompts": prompts, "legal": menus})
        policy_s += perf_counter() - start
        moves = []
        for menu, text in zip(menus, reply["texts"], strict=True):
            action = parse_action(text, menu, mode="compact")
            if action.status != "valid":
                raise ValueError(f"invalid constrained action: {action.status}")
            moves.append(Move(action.action_id, record=action.action_id))
        return moves

    def finish(episode, reward, info):
        history.pop(episode.index, None)
        seed = episode.reset_kwargs["seed"]
        if info["seed"] != seed or info["truncated"] or info["invalid_actions"] or info["stuck"]:
            raise ValueError("incomplete student game")
        games[seed] = {"info": info, "actions": episode.records, "reward": reward}

    resets = [{"seed": s, "character": "IRONCLAD", "ascension": 10, "stop_after_act": 0} for s in seeds]
    start = perf_counter()
    play_lockstep(env, resets, decide, finish, batch_size=width)
    return {
        "elapsed_s": perf_counter() - start,
        "policy_s": policy_s,
        "rounds": rounds,
        "decoder": decoder,
        "width": width,
        "games": [games[s] for s in seeds],
        **({"previous_choice": True} if previous_choice else {}),
    }


def main():
    from spire_halo.policies.hf_backend import HFPolicyBackend  # noqa: PLC0415
    from spire_halo.policies.hf_chat import GEMMA_E2B  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="+")
    parser.add_argument("--compact-labels", action="store_true")
    parser.add_argument(
        "--previous-choice", action="store_true", help="Include the previous visible choice on CardSelect"
    )
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--decoder", choices=DECODERS, default="reference")
    parser.add_argument("--width", type=int, default=1)
    args = parser.parse_args()
    backend_type = CompactLabelBackend if args.compact_labels else HFPolicyBackend
    backend = backend_type(
        GEMMA_E2B,
        adapter_path=args.adapter,
        device_map=args.device,
        mode="compact",
        constrain_legal_actions=True,
        seed=42,
    )
    try:
        with SpireRunEnv(auto_single=True) as env:
            report = play(
                env, backend, args.seeds, width=args.width, decoder=args.decoder, previous_choice=args.previous_choice
            )
        print(json.dumps(report))  # noqa: T201
    finally:
        backend.unload()


if __name__ == "__main__":
    main()
