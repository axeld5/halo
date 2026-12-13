"""Run a development panel on a single private engine and GPU host with one backend per panel."""

import gzip
from collections import Counter
from pathlib import Path
from time import perf_counter

from spire_halo.evaluation.development_pairs import validate_terminal_row
from spire_halo.evaluation.run_benchmark import summarize_run_benchmark
from spire_halo.infra.colocated import LocalChooser
from spire_halo.infra.game_transport import local
from spire_halo.infra.game_worker import SEEDS, WIDTHS, difficulty_rules
from spire_halo.infra.gameplay import exchange, write


def run_panel(backend, out: Path, *, ascension=10, width=4, decoder="reference", count=25, act1_only=False):
    """Run a singleton pilot then independent games. Joint decoding can change greedy actions."""
    rules = difficulty_rules(ascension, act1_only=act1_only)
    if count not in (1, len(SEEDS)) or width not in WIDTHS:
        raise ValueError("unexpected development schedule")
    policy = LocalChooser(backend, decoder=decoder)
    round_sizes = Counter()
    policy_s = 0.0
    roots = SEEDS[:count]
    out.mkdir(parents=True, exist_ok=False)
    rows = {}

    def choose(event):
        nonlocal policy_s
        start = perf_counter()
        reply = policy(event)
        policy_s += perf_counter() - start
        round_sizes[len(event["prompts"])] += 1
        return reply

    def record(row):
        seed = row["seed"]
        validate_terminal_row(row, expected_seed=seed, ascension=ascension, act1_only=act1_only)
        if seed in rows:
            raise ValueError("duplicate game")
        rows[seed] = row
        write(out / f"{seed}.json", row)

    started = perf_counter()
    with local() as channel:
        if not next(channel[0]).get("replay"):
            raise ValueError("engine smoke failed")
        for index, group in enumerate((roots[:1], roots[1:])):
            if not group:
                continue
            with gzip.open(out / f"{index}.jsonl.gz", "xt") as trace:
                exchange(channel, choose, group, width, trace, record, ascension=ascension, act1_only=act1_only)
    ordered = [rows[seed] for seed in roots]
    summary = summarize_run_benchmark([(row, range(row["decisions"])) for row in ordered])
    summary.update(
        per_run=ordered,
        elapsed_s=perf_counter() - started,
        policy_s=policy_s,
        rounds_by_live_games={str(k): v for k, v in sorted(round_sizes.items())},
        config=rules
        | {"engine": "colocated", "seeds": roots, "batch_size": width, "decoder": decoder, "auto_single": True},
    )
    write(out / "diagnostic.json", summary)
    return summary
