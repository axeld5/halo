# Ascension | Qwen/Qwen3-4B

`ft-hf` · Team lead: @axeld5 · Public branch [`submission/ft-hf`](https://github.com/axeld5/halo/tree/submission/ft-hf)

We used Halo to train a LoRA against AlphaDefect’s distribution over legal Ironclad actions. Each prompt contains an observation and a numbered menu. Training normalized token probabilities over the full vocabulary. At evaluation, we restricted decoding to legal actions.

**Top-1 teacher agreement rose from 0.28125 to 0.36328125** on 256 development decisions from eight game roots. Three deterministic paired evaluations used one H200, BF16 and batch size one. Training used one Hyperbolic H200. The small-menu panel informed development and cannot establish win rates or generalization to fresh games.

Run from the checkout root in Halo’s public image. The manifest also supports the unmodified base checkout.

```bash
python -m competition.transfer.run eval
```

[Recipe and training](transfer/README.md) · [Data reconstruction](transfer/DATA.md) · [Measurements](transfer/results.json) · [Writeup](https://huggingface.co/spaces/axel-darmouni/ascension-transfer)

We used Qwen/Qwen3-4B, Halo, AlphaDefect, Gemma student trajectories and observations from Mega Crit's Slay the Spire 2. The manifest lists versions and credits. The engine is required to collect fresh positions.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
