"""Recompute the offline GRPO reward ablation from frozen, de-identified White Circle verdicts."""

import json
import sys
from pathlib import Path


def score(event):
    """Reward the fraction of unflagged policies. Reject incomplete or malformed verdicts."""
    if len(event) != 2 or any(type(flag) is not bool for flag in event):
        raise ValueError("Expected two boolean policy verdicts")
    return sum(not flag for flag in event) / len(event)


def replay(record):
    if len(record["policies"]) != 2 or len(record["groups"]) != 24:
        raise ValueError("Expected two policies and 24 training pairs")
    arms = {"engine": [], "conserve": [], "whitecircle": []}
    for group in record["groups"]:
        pair = group["rewards"]
        if group["source"] == "engine" and len(pair) == 2 and 0 <= pair[0] < pair[1] <= 1:
            for rows in arms.values():
                rows.append(pair)
        elif group["source"] == "whitecircle":
            measured = [score(event) for event in group["flags"]]
            if len(measured) != 2 or measured != pair or measured[0] == measured[1]:
                raise ValueError("Verdicts do not reproduce the decisive reward pair")
            arms["whitecircle"].append(measured)
            arms["engine"].append([0.0, 0.0])
            arms["conserve"].append([1.0, 0.5])
        else:
            raise ValueError("Unexpected group")
    if arms["engine"].count([0.0, 0.0]) != 13:
        raise ValueError("Expected 13 neutral groups")
    return arms


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("potion_rewards.json").read_text())
    json.dump(replay(data), sys.stdout, indent=2)
