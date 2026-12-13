# Ascension · GPT-OSS 20B matched transfer

White Circle Halo Competition · `ft-gpt-oss`

Team lead: @axeld5

We use [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public)
`ironclad_ema_v24782.pt` probabilities over legal actions in Slay the Spire 2
v0.114.0. The student reads a compact Ironclad Ascension 10 observation
and returns a decimal action ID from the ordered menu. Training uses
512 decisions from 381 roots. The 256 fixed development decisions come
from eight separate roots. These scores measure imitation on a selected
panel. They do not measure wins or survival.

For openai/gpt-oss-20b the chat template places the numeric answer in
the Harmony final channel. The loader dequantizes MXFP4 experts for
BF16 training and evaluation. The runner requests top-level Transformers
weights and excludes the separate original checkpoint directory.

## Paired development evaluation

Run from the checkout root in the public Halo 1.3.1 image on one GPU.
[Release metadata](release.json) specifies the base, adapter, dataset and
training arguments. The runner requires immutable Hub revisions and
SHA-256 digests before downloading the release inputs.

```bash
python -m competition.transfer.run eval
```

The scorer loads the pinned base independently for each arm and checks
that the portable adapter names that exact model and revision. Both arms
use BF16, seed 42, batch size one and greedy constrained replies. Compare
top-choice agreement, mean teacher probability regret, legal-action KL
and scoring coverage in `summary.json`. Inspect the paired predictions in
`base.jsonl` and `adapter.jsonl`.

The command uses anonymous Hub downloads and requires no game engine.
Keep the reusable Hub cache outside the checkout. The command prints
the path of its new temporary directory. To place outputs on a different
volume, pass `--scratch` with an existing directory outside the checkout.

## Training

```bash
python -m competition.transfer.run train
```

Halo's distributed SFT trainer runs the KL objective through
`spire_halo.scripts.colab_canary`. The recipe uses rank 16 and alpha 32
on the attention query, key, value and output projections. One epoch
uses microbatch one, eight accumulation steps, 64 optimizer updates,
initial learning rate 0.0001 and a 1,024-token prompt budget. The driver
scores the base, evaluates every 32 steps, then reloads the new adapter.
See `training/canary_summary.json`, the saved adapter and decision logs
under the printed output directory.

## Offline checks

See [data reconstruction](DATA.md) for the frozen input versions and
the optional joint tokenizer check. Given the 180k and matched dataset
snapshots, a fresh output directory and the portable adapter directory,
run the following commands without a GPU.

```bash
python -m competition.transfer.rebuild "$RELEASE_180K" "$TRANSFER/source/students.jsonl.gz" "$REBUILT"
python -m competition.transfer.run verify "$REBUILT" "$ADAPTER"
python -m pytest -q competition/transfer/test_run.py
```
