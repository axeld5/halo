"""Replay a completed singleton pilot at the requested worker width before expanding live evaluation."""

import argparse
import gzip
import json
import signal
from pathlib import Path

from spire_halo.infra.game_worker import SEEDS, WIDTHS
from spire_halo.infra.gameplay import check_manifest, policies, scale_arguments, timeout, write
from spire_halo.policies.parsing import parse_action


def replay(rows, choose, width=4):
    if width not in WIDTHS:
        raise ValueError("unsupported worker width")
    differences = []
    for start in range(0, len(rows), width):
        group = rows[start : start + width]
        event = {"request": start + 1, "prompts": [], "legal": []}
        for i, row in enumerate(group, start + 1):
            original = row["event"]
            if original["request"] != i or row["reply"]["request"] != i:
                raise ValueError("out of order trace")
            for key in ("prompts", "legal"):
                (item,) = original[key]
                event[key].append(item)
        reply = choose(event)
        if reply["request"] != event["request"]:
            raise ValueError("stale replay response")
        for row, text, ids in zip(group, reply["texts"], event["legal"], strict=True):
            (old,) = row["reply"]["texts"]
            a, b = [parse_action(x, ids, mode="compact") for x in (old, text)]
            if a.status != "valid" or b.status != "valid":
                raise ValueError("invalid action")
            if a.action_id != b.action_id:
                differences.append(
                    {"request": row["event"]["request"], "singleton": a.action_id, "batch": b.action_id}
                )
    return {"decisions": len(rows), "differences": differences}


def main():
    from spire_halo.infra.game_inference import Inference, app  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    scale_arguments(parser)
    args = parser.parse_args()
    root = args.pilot
    check_manifest(root)
    config = policies(args, root.parent.parent / "training")
    traces = {}
    widths = set()
    for arm, (policy, expected) in config.items():
        folder = root / arm
        runs = json.loads((folder / "runs.json").read_text())
        widths.add(runs["config"]["batch_size"])
        required = policy | {"seeds": SEEDS[:1], "adapter_hashes": expected}
        # Match the recorded decoder, but leave choose() on the independent reference path below.
        if runs["config"].get("health_summary", "off") != policy.get("health_summary", "off"):
            raise ValueError("mismatched health summary")
        if runs["config"].get("decoder", "reference") != policy.get("decoder", "reference"):
            raise ValueError("unmatched pilot decoder")
        if any(runs["config"][k] != v for k, v in required.items()):
            raise ValueError("unmatched pilot")
        # Singleton retries never restart an already saved seed. Earlier traces
        # can contain a prefix from a failed attempt.
        trace = max(folder.glob("*.jsonl.gz"), key=lambda p: int(p.name.split(".")[0]))
        with gzip.open(trace) as f:
            traces[arm] = list(map(json.loads, f))
        if not traces[arm] or len(traces[arm]) != runs["total_decisions"]:
            raise ValueError("incomplete trace")
    if len(widths) != 1 or not widths <= set(WIDTHS):
        raise ValueError("inconsistent worker widths")
    width = max(4, widths.pop())
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(300)
    results = {}
    with app.run():
        model = Inference()
        for arm, (policy, expected) in config.items():
            selector = policy.get("scale_run", arm)
            results[arm] = replay(
                traces[arm], lambda event, a=selector, h=expected: model.choose.remote(a, h, event), width=width
            )
            write(root.parent / (root.name + "_replay.json"), {"app": app.app_id, "results": results, "width": width})
    if any(v["differences"] for v in results.values()):
        raise SystemExit("Batch-dependent actions detected")


if __name__ == "__main__":
    main()
