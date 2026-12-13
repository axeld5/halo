"""Private development gameplay. Default runs a real local game with a diagnostic policy."""

import argparse
import gzip
import json
import os
import signal
import time
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

from spire_halo.env.health import add_health_argument
from spire_halo.evaluation.development_pairs import CONTRASTS, RECOVERY_PAIR, V4_PAIR, family, validate_terminal_row
from spire_halo.evaluation.paired_runs import compare
from spire_halo.evaluation.run_benchmark import summarize_run_benchmark
from spire_halo.infra.game_transport import daytona, digest, docker, local
from spire_halo.infra.game_worker import RULES, SEEDS, WIDTHS, difficulty_rules
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION
from spire_halo.policies.parsing import parse_action, render_action_reply


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def seeds(path):
    if (
        digest(path) != "d8fffe8cf344990ed69a4c6e12693d748097305603f08b13baa75402e05e4275"
        or path.read_text().splitlines() != SEEDS
    ):
        raise ValueError("unapproved development roots")
    return SEEDS.copy()


def configs(training):
    from spire_halo.infra.game_inference import ADAPTERS, hashes  # noqa: PLC0415

    result = {}
    for arm, run in ADAPTERS.items():
        expected = {}
        if run:
            expected = json.loads((training / run / "result.json").read_text())["sha256"]["adapter"]
            if not expected or hashes(training / run) != expected:
                raise ValueError("local adapter mismatch")
        offline = json.loads((training / "comparison" / arm / "offline.json").read_text())["config"]
        config = {
            "model": GEMMA_E2B,
            "revision": GEMMA_REVISION,
            "adapter": f"/runs/{run}/adapter" if run else None,
            "policy": "hf",
            "seed": 42,
            "temperature": 0,
            "prompt_mode": "compact",
            "constrain_legal_actions": True,
        }
        if any(offline[k] != v for k, v in config.items()):
            raise ValueError("offline config mismatch")
        result[arm] = (config, expected)
    return result


def exchange(channel, choose, missing, batch, trace, save, *, health_summary=None, ascension=10, act1_only=False):
    stream, send = channel
    job = {"seeds": missing, "batch": batch}
    difficulty_rules(ascension, act1_only=act1_only)
    if ascension != 10:
        job["ascension"] = ascension
    if act1_only:
        job["act1_only"] = True
    if health_summary:
        job["health_summary"] = health_summary
    send(json.dumps(job) + "\n")
    pending = set(missing)
    counts = dict.fromkeys(missing, 0)
    counter = 0
    while True:
        event = next(stream)
        if event.get("done"):
            if pending:
                raise ValueError("missing results")
            return
        if "result" in event:
            row = event["result"]
            if "decisions" in row and counts[row["seed"]] != row["decisions"]:
                raise ValueError("trace length mismatch")
            pending.remove(row["seed"])
            save(row)
            continue
        counter += 1
        if (
            event["request"] != counter
            or not 1 <= len(event["legal"]) <= batch
            or len(event["legal"]) != len(event["prompts"])
        ):
            raise ValueError("invalid round")
        positions = event.pop("positions", None)
        if positions is None and len(missing) == 1:
            positions = [[missing[0], counter - 1]]
        if not positions or len(positions) != len(event["legal"]) or len({p[0] for p in positions}) != len(positions):
            raise ValueError("missing or duplicate game positions")
        for seed, step in positions:
            if seed not in pending or step != counts[seed]:
                raise ValueError("unexpected game position")
            counts[seed] += 1
        start = time.monotonic()
        reply = choose(event)
        seconds = time.monotonic() - start
        worker = reply.pop("worker", None)
        trace.write(
            json.dumps(
                {
                    "positions": positions,
                    "event": event,
                    "reply": reply,
                    "seconds": seconds,
                    **({"worker": worker} if worker else {}),
                }
            )
            + "\n"
        )
        if reply["request"] != counter:
            raise ValueError("stale policy reply")
        for text, ids in zip(reply["texts"], event["legal"], strict=True):
            if parse_action(text, ids, mode="compact").status != "valid":
                raise ValueError("invalid policy reply")
        send(json.dumps(reply) + "\n")


def diagnostic(event):
    return {
        "request": event["request"],
        "texts": [render_action_reply(ids[0], mode="compact") for ids in event["legal"]],
    }


def scale_arguments(parser):
    add_health_argument(parser)
    parser.add_argument(
        "--prefix-decoding",
        action="store_true",
        help="Use the experimental singleton prefix decoder for gameplay. Replay always checks against reference generation.",
    )
    parser.add_argument("--scale-plan", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--natural-call", "--base-call", help="Compare one registered adapter with the base")
    options.add_argument("--calls", nargs=2, metavar=("REFERENCE_CALL", "CANDIDATE_CALL"))


def policies(args, training):
    arms = _policy_configs(args, training)
    if getattr(args, "health_summary", None):
        arms = {
            name: (config | {"health_summary": args.health_summary}, hashes) for name, (config, hashes) in arms.items()
        }
    if getattr(args, "prefix_decoding", False):
        return {name: (config | {"decoder": "prefix"}, hashes) for name, (config, hashes) in arms.items()}
    return arms


def _policy_configs(args, training):
    if args.scale_plan is None and args.calls is None and not args.natural_call:
        return configs(training)
    if not args.scale_plan or not (args.calls or args.natural_call):
        raise ValueError("supply --scale-plan with --calls or --natural-call")
    from spire_halo.infra.scale_gameplay import scale_configs  # noqa: PLC0415

    return scale_configs(args.scale_plan, args.calls, natural_call=args.natural_call)


def manifest(out):
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != out / "SHA256SUMS")
    return "".join(f"{digest(p)}  {p.relative_to(out)}\n" for p in files)


def check_manifest(out):
    path = out / "SHA256SUMS"
    if not path.is_file() or sorted(path.read_text().splitlines()) != sorted(manifest(out).splitlines()):
        raise ValueError("gameplay checksums changed or missing")


def score_panel(summaries):
    """Apply the registered contrast for scale exports, preserving explicit base comparisons."""
    pairs = {}
    base = []
    registered = {views: name for name, views in CONTRASTS.items()}
    registered[V4_PAIR] = "sampling60k"
    registered[RECOVERY_PAIR] = "recovery"
    for a, b in combinations(summaries, 2):
        name = registered.get((a, b), f"{b}_minus_{a}")
        pairs[name] = (summaries[a], summaries[b])
        if a == "base":
            base.append(name)
    return family(pairs, base_pairs=base)


def prepare(args, out):
    if any(out.iterdir()):
        check_manifest(out)
    roots = seeds(args.private / "neon/expansion_v2/dev_val_25_seeds.txt")[: args.count]
    arms = policies(args, args.private / "training") if args.modal else {"diagnostic": ({"policy": "first_legal"}, {})}
    if args.modal and args.count == 25 and any(not (out / arm / f"{roots[0]}.json").exists() for arm in arms):
        raise ValueError("complete the one-seed pilot for all policies first")
    if any(folder.name not in arms for folder in out.iterdir() if folder.is_dir()):
        raise ValueError("policy set changed")
    for attempt in out.glob("[0-9]*.json"):
        if json.loads(attempt.read_text())["count"] > args.count:
            raise ValueError("cannot shrink gameplay evaluation")
    protocols = {}
    for arm, (config, expected) in arms.items():
        folder = out / arm
        protocol = (
            config
            | RULES
            | {
                "batch_size": args.batch,
                "auto_single": True,
                "engine": "daytona" if args.daytona else "docker" if args.docker else "local",
                "adapter_hashes": expected,
            }
        )
        path = folder / "protocol.json"
        if folder.exists() and (not path.is_file() or json.loads(path.read_text()) != protocol):
            raise ValueError("protocol changed")
        for cached in folder.glob("DEV_VAL_*.json"):
            row = json.loads(cached.read_text())
            if cached.stem not in roots:
                raise ValueError("cached game protocol mismatch")
            validate_terminal_row(row, expected_seed=cached.stem)
        protocols[arm] = protocol
    return roots, arms, protocols


def run(args, out, status, prepared):
    roots, arms, protocols = prepared
    (out / "paired.json").unlink(missing_ok=True)
    (out / "selection.json").unlink(missing_ok=True)
    for arm in arms:
        (out / arm / "runs.json").unlink(missing_ok=True)
    summaries = {}
    with ExitStack() as stack:
        channel = None
        inference = None
        for arm, (config, expected) in arms.items():
            folder = out / arm
            folder.mkdir(exist_ok=True)
            protocol = protocols[arm]
            write(folder / "protocol.json", protocol)
            missing = [s for s in roots if not (folder / f"{s}.json").exists()]
            if missing:
                if channel is None:
                    channel = stack.enter_context(
                        daytona(status, args.game, args.key)
                        if args.daytona
                        else docker(args.game)
                        if args.docker
                        else local()
                    )
                    status["smoke"] = next(channel[0])
                    if not status["smoke"].get("replay"):
                        raise ValueError("engine smoke failed")
                    if args.modal:
                        from spire_halo.infra.game_inference import Inference, app  # noqa: PLC0415

                        stack.enter_context(app.run())
                        status["app"] = app.app_id
                        inference = Inference()
                status["arm"] = arm

                selector = config.get("scale_run", arm)
                decoder = config.get("decoder", "reference")

                def choose(
                    event,
                    arm=selector,
                    expected=expected,
                    inference=inference,
                    decoder=decoder,
                ):
                    return (
                        inference.choose.remote(arm, expected, event, decoder=decoder, profile=True)
                        if inference
                        else diagnostic(event)
                    )

                def save(row, folder=folder):
                    validate_terminal_row(row, expected_seed=row["seed"])
                    write(folder / (row["seed"] + ".json"), row)

                with gzip.open(folder / f"{status['attempt']}.jsonl.gz", "xt") as trace:
                    exchange(
                        channel, choose, missing, args.batch, trace, save, health_summary=config.get("health_summary")
                    )
            rows = [json.loads((folder / f"{s}.json").read_text()) for s in roots]
            for seed, row in zip(roots, rows, strict=True):
                validate_terminal_row(row, expected_seed=seed)
            summary = summarize_run_benchmark([(row, range(row["decisions"])) for row in rows])
            summary.update(config=protocol | {"seeds": roots}, per_run=rows)
            summaries[arm] = summary
    for arm, summary in summaries.items():
        write(out / arm / "runs.json", summary)
    if args.modal:
        if roots == SEEDS:
            write(out / "selection.json", score_panel(summaries))
        write(
            out / "paired.json",
            {f"{b}_minus_{a}": compare(summaries[a], summaries[b]) for a, b in combinations(arms, 2)},
        )


def timeout(*_):
    raise TimeoutError("pilot time limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, default=Path("../ascension-private"))
    parser.add_argument("--key", type=Path, default=Path.home() / ".config/ascension/daytona.key")
    parser.add_argument("--game", type=Path, default=Path("/tmp/sts2_colab_bundle_x64/game"))
    parser.add_argument("--count", type=int, choices=(1, 25), default=1)
    parser.add_argument("--batch", type=int, choices=WIDTHS, default=1)
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--daytona", action="store_true")
    engine.add_argument("--docker", action="store_true")
    parser.add_argument("--modal", action="store_true")
    parser.add_argument("--minutes", type=int, choices=range(1, 51), default=15)
    scale_arguments(parser)
    parser.add_argument("name")
    args = parser.parse_args()
    if args.health_summary and not args.modal:
        parser.error("--health-summary requires --modal")
    if args.prefix_decoding and not args.modal:
        parser.error("--prefix-decoding requires --modal")
    if (args.scale_plan or args.calls or args.natural_call) and not args.modal:
        parser.error("scale adapters require --modal")
    if not args.name.isidentifier():
        parser.error("use an identifier for the experiment name")
    os.umask(0o077)
    out = args.private / "gameplay" / args.name
    out.mkdir(parents=True, exist_ok=True)
    # Hold the directory lock through checksum publication, including error cleanup.
    import fcntl  # noqa: PLC0415

    fd = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt(args, out)
    finally:
        os.close(fd)


def attempt(args, out):
    prepared = prepare(args, out)
    start = time.monotonic()
    status = {
        "attempt": time.time_ns(),
        "count": args.count,
        "modal": args.modal,
        "daytona": args.daytona,
        "docker": args.docker,
        "batch": args.batch,
        "game_version": "v0.114.0",
        "cost_usd": None if args.modal or args.daytona else 0,
        "complete": False,
    }
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(args.minutes * 60)
    try:
        run(args, out, status, prepared)
        status["complete"] = True
    except BaseException as exc:
        status["failure"] = type(exc).__name__
        raise
    finally:
        signal.alarm(0)
        status["elapsed_s"] = time.monotonic() - start
        write(out / f"{status['attempt']}.json", status)
        state = "completed" if status["complete"] else "failed"
        with (out / "STATUS.md").open("a") as log:
            log.write(f"\n## Attempt {status['attempt']} {state}\n\n")
            log.write(f"See {status['attempt']}.json and each policy directory for outcomes and traces.\n")
            if not args.modal:
                log.write("Diagnostic only. Exclude from student results.\n")
            if args.modal or args.daytona:
                log.write("Reconcile provider charges and shutdown before scaling.\n")
        tmp = out / "SHA256SUMS.tmp"
        tmp.write_text(manifest(out))
        tmp.replace(out / "SHA256SUMS")
        print(json.dumps(status))  # noqa: T201


if __name__ == "__main__":
    main()
