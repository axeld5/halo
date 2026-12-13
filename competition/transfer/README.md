# Ascension · Inkling-2-Mini matched transfer

White Circle Halo Competition · `ft-inkling`
Team lead: @axeld5

We trained a rank-16 LoRA on AlphaDefect’s legal-action probabilities for
512 Ironclad Ascension 10 decisions from 381 game roots across three acts.
The compact prompt contains the player observation and an ordered menu.
The model returns one decimal action ID. The matched split retains menus
with single-token action labels for both Inkling and Gemma 4 E2B and a
1,024-token limit. The 256 development decisions come from eight other
roots. This panel measures specialist imitation under constrained decoding.
It does not estimate wins or survival.

## Paired development evaluation

Run from the checkout root in the public Halo 1.3.1 Blackwell image with
one B200. The commands require immutable Hub revisions in
[release.json](release.json). A missing revision stops the download.

```bash
python -m competition.transfer.run eval
```

The runner fetches the pinned public base and tokenizer, checks both JSONL
files and the portable adapter against their SHA-256 digests, then scores
the same ordered development rows on each arm. The reference decoder uses
BF16, seed 42, batch size one, greedy legal replies and unmerged weights.
Each arm loads the same pinned snapshot independently. The Hub snapshot
cache is reusable. Keep it outside the checkout. Each run prints a fresh
temporary directory containing `base.jsonl`, `adapter.jsonl` and
`summary.json`. To place it on another volume pass `--scratch` with an
existing directory outside the checkout. No game installation, token or
upload is needed for fixed-state evaluation.

## Training

```bash
python -m competition.transfer.run train
```

This invokes Halo’s distributed SFT trainer through
`spire_halo.scripts.colab_canary` with the recorded KL arguments.
All 512 examples used the soft teacher distribution. The run used one
epoch, 64 optimizer updates, microbatch one, eight accumulation steps,
LoRA alpha 32, no dropout and initial learning rate 0.0001. The
`linear` suffix selects nested attention projections in the pinned
Inkling architecture. The training directory contains the fresh adapter,
metrics, decisions and `canary_summary.json`. Training scores the base,
checks progress every 32 steps, then reloads the export for comparison.

## Original development run

| Checkpoint | Teacher matches out of 256 | Mean legal KL |
| --- | ---: | ---: |
| Base | 74 | 2.0032 |
| Step 32 in memory | 96 | 0.9248 |
| Step 64 in memory | 109 | 0.8754 |
| Reloaded adapter | 111 | 0.8841 |

All development menus were scored. The reloaded gain was 37 decisions.
This was one training seed and one development panel. The recorded
numbers precede public packaging. Neither gameplay nor the optional
Triton gate lookup contributed to these measurements.

## Inputs and checks

* [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) supplied the base and tokenizer.
* [Matched decisions](https://huggingface.co/datasets/axel-darmouni/ascension-transfer-512) use [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) `ironclad_ema_v24782.pt` labels on Slay the Spire 2 v0.114.0 observations.
* [KL adapter](https://huggingface.co/axel-darmouni/ascension-inkling-kl512) contains the original weights. The portable config replaces the training snapshot path with the base Hub ID and revision.

To verify staged files offline, pass the directory containing `train.jsonl`
and `dev.jsonl`, then the directory containing `adapter_config.json` and
`adapter_model.safetensors`.

```bash
python -m competition.transfer.run verify "$DATASET" "$ADAPTER"
python -m pytest -q competition/transfer/test_run.py
```
