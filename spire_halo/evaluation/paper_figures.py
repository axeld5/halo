"""Render publication figures from frozen offline_eval and run_benchmark JSON exports."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

COLORS = ("#11665B", "#A74A17", "#4355A1", "#803C76", "#447897", "#6F6426")


def architecture():
    fig = Figure(figsize=(9, 3.4))
    ax = fig.subplots()
    ax.set_axis_off()
    ax.text(
        0.02,
        0.91,
        "How a specialist teaches a language model",
        fontsize=17,
        weight="bold",
    )
    for x, title, body in [
        (0.16, "AlphaDefect", "Structured state\nLegal action scores"),
        (0.5, "Demonstrations", "Text observations\nAction IDs or probabilities"),
        (0.84, "Halo student", "Adapter training\nLegal action selection"),
    ]:
        ax.text(x, 0.68, title, ha="center", weight="bold", color=COLORS[0], fontsize=13)
        ax.text(x, 0.49, body, ha="center", va="center", linespacing=1.5)
    for x in [0.33, 0.67]:
        ax.annotate(
            "",
            (x + 0.032, 0.70),
            (x - 0.032, 0.70),
            arrowprops={"arrowstyle": "->", "lw": 1.6},
        )
    ax.axhline(0.31, color="#CBD3D6")
    ax.text(0.02, 0.18, "Optional training branches", color=COLORS[1], weight="bold")
    ax.text(0.02, 0.07, "Replay uncertain choices")
    ax.text(0.53, 0.18, "Held-out evaluation", color=COLORS[2], weight="bold")
    ax.text(0.53, 0.07, "Teacher agreement and autonomous play")
    return fig


def load(index):
    hashes = {}

    def read(path):
        data = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    rows = read(index)
    if not 1 <= len(rows) <= len(COLORS):
        raise ValueError("use one to six policies per panel")
    protocol = None
    seen = set()
    for r in rows:
        off, game = (read(index.parent / r[k]) for k in ("offline", "game"))
        a, b = off["config"], game["config"]
        if any(a[k] != b[k] for k in ("model", "adapter", "prompt_mode", "temperature", "policy")):
            raise ValueError("offline and live policy mismatch")
        if b["stop_after_act"] is not None or any(
            game[k] for k in ("invalid_terminations", "stuck_runs", "truncations")
        ):
            raise ValueError("need uninterrupted full runs")
        seeds = sorted(b["seeds"])
        runs = sorted(game["per_run"], key=lambda x: x["seed"])
        if not seeds or len(set(seeds)) != len(seeds) or seeds != [x["seed"] for x in runs]:
            raise ValueError("missing or duplicate seeds")
        key = (
            seeds,
            b["character"],
            b["ascension"],
            b["seed"],
            b["temperature"],
            b["prompt_mode"],
            a["eval_data"],
            off["decisions"],
            a["constrain_legal_actions"],
            a["seed"],
        )
        if protocol is not None and protocol != key:
            raise ValueError("evaluation protocol mismatch")
        protocol = key
        if r["label"] in seen or type(r["examples"]) is not int or r["examples"] < 0:
            raise ValueError("need unique labels and nonnegative example counts")
        seen.add(r["label"])
        if any(type(x[k]) is not int or x[k] < 0 for x in runs for k in ("floor", "acts_cleared")):
            raise ValueError("invalid floor or act count")
        r["agreement"] = off["top1_teacher_agreement"]
        if off["decisions"] <= 0 or not 0 <= r["agreement"] <= 1:
            raise ValueError("invalid offline score")
        r["floor"] = np.array([x["floor"] for x in runs])
        r["clear"] = np.array([int(x["acts_cleared"] >= 1) for x in runs])
    return rows, hashes


def interval(delta):
    """Resample matched game seeds with replacement, keeping the trained policies fixed."""
    rng = np.random.default_rng(42)
    means = np.concatenate([rng.choice(delta, (100, len(delta))).mean(axis=1) for _ in range(100)])
    return np.quantile(means, [0.025, 0.975])


def render(rows, kind):
    fig = Figure(figsize=(8, 4.6), layout="constrained")
    ax = fig.subplots()
    ax.grid(axis="y", color="#DEE3E5")
    ax.set_axisbelow(True)
    ref = rows[0]
    n = len(ref["floor"])
    if kind == "scaling":
        if len({r["examples"] for r in rows}) < 2 or len({(r["family"], r["method"]) for r in rows}) != 1:
            raise ValueError("vary examples within one family and method")
        for field, label, c in zip(
            ("agreement", "clear"),
            ("Teacher agreement", "Act 1 clear"),
            COLORS[:2],
            strict=True,
        ):
            ax.scatter(
                [r["examples"] for r in rows],
                [r[field].mean() if field == "clear" else r[field] for r in rows],
                label=label,
                color=c,
                s=62,
            )
        ax.set_xlabel("Training examples")
    elif kind == "ablation":
        if any(type(r[k]) is not int or r[k] <= 0 for r in rows for k in ("tokens", "steps", "examples")):
            raise ValueError("ablation requires positive recorded budgets")
        if len(rows) < 2 or len({(r["family"], r["examples"], r["tokens"], r["steps"]) for r in rows}) != 1:
            raise ValueError("match family, examples, tokens and optimizer steps")
        ax.axvline(0, color="#67747A", lw=1)
        for i, r in enumerate(rows[1:]):
            delta = r["clear"] - ref["clear"]
            lo, hi = interval(delta)
            ax.hlines(i, lo, hi, color=COLORS[i], lw=2)
            ax.scatter(delta.mean(), i, color=COLORS[i], s=55)
        ax.set_yticks(range(len(rows) - 1), [r["label"] for r in rows[1:]])
        ax.set_xlabel(f"Act 1 clear rate minus {ref['label']} (percentage points, paired 95% bootstrap CI)")
        ax.xaxis.set_major_formatter(PercentFormatter(1, symbol=""))
    else:
        for i, r in enumerate(rows):
            if kind == "gap":
                ax.scatter(
                    r["agreement"],
                    r["clear"].mean(),
                    s=70,
                    color=COLORS[i],
                    label=r["label"],
                )
            else:
                x = np.arange(max(t["floor"].max() for t in rows) + 2)
                ax.step(
                    x,
                    [(r["floor"] >= f).mean() for f in x],
                    where="post",
                    color=COLORS[i],
                    label=r["label"],
                )
        if kind == "gap":
            ax.set_xlabel("Top-1 teacher agreement")
            ax.set_xlim(0, 1)
            ax.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_xlabel("Floor")
    if kind != "ablation":
        ax.set_ylim(-0.03, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
        ax.set_ylabel(
            {
                "scaling": "Rate",
                "gap": "Act 1 clear rate",
                "survival": "Share reaching this floor",
            }[kind]
        )
    title = {
        "gap": "Imitation and gameplay",
        "scaling": "Training set size",
        "survival": "Floor reached",
        "ablation": "Branching ablation",
    }[kind]
    ax.set_title(f"{title}  ·  {n} matched game seeds", loc="left", weight="bold", pad=16)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["architecture", "scaling", "gap", "survival", "ablation"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--index", type=Path)
    args = parser.parse_args()
    mpl.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    if args.kind == "architecture":
        fig, hashes = architecture(), {}
    else:
        if not args.index:
            parser.error("measured figures require --index")
        rows, hashes = load(args.index)
        fig = render(rows, args.kind)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(args.out / f"{args.kind}.{ext}", dpi=300, bbox_inches="tight")
    (args.out / f"{args.kind}.inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
