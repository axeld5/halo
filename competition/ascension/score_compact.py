"""Score both policies with the compact training run's held-out evaluator."""

import argparse
import json
import sys
from pathlib import Path

from spire_halo.scripts.colab_canary import _evaluate, read_eval_rows


def main():
    work = Path(sys.argv[1])
    rows = read_eval_rows(work / "dataset/eval_decisions.jsonl")
    args = argparse.Namespace(
        model="google/gemma-4-E2B-it",
        compact_labels=True,
        pad_token=None,
        constrain_legal_actions=True,
        score_mixed_batches=True,
        seed=42,
        out_dir=work,
        save_decisions=True,
        max_new_tokens=32,
        eval_batch_size=16,
    )
    if len(rows) != 3480 or any(r["prompt_mode"] != "compact" for r in rows):
        raise ValueError("Unexpected evaluation panel")
    scores = {
        name: _evaluate(args, rows, "compact", "bfloat16", adapter_path=adapter)
        for name, adapter in (("base", None), ("adapter", str(work / "adapter")))
    }
    text = json.dumps(scores, indent=2, allow_nan=False)
    (work / "summary.json").write_text(text)
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
