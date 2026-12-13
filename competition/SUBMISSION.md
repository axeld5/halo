# Ascension | thinkingmachines/Inkling-2-Mini

`ft-inkling` · Team lead: @axeld5 · Public branch [`submission/ft-inkling`](https://github.com/axeld5/halo/tree/submission/ft-inkling)

We used Halo to train a LoRA against AlphaDefect’s distribution over legal Ironclad actions. Each prompt contains an observation and a numbered menu. Training normalized token probabilities over the full vocabulary. At evaluation, we restricted decoding to legal actions.

**Top-1 teacher agreement rose from 0.2890625 to 0.4140625** on 256 development decisions from eight game roots. Three deterministic paired evaluations used one H200, BF16 and batch size one. Training used one Modal B200. The small-menu panel informed development and cannot establish win rates or generalization to fresh games.

Run from the checkout root in the public Halo image.

```bash
python -m competition.transfer.run eval
```

[Recipe and training](transfer/README.md) · [Data reconstruction](transfer/DATA.md) · [Measurements](transfer/results.json) · [Writeup](https://huggingface.co/spaces/axel-darmouni/ascension-transfer)

We used thinkingmachines/Inkling-2-Mini, Halo, AlphaDefect, Gemma student trajectories and observations from Mega Crit's Slay the Spire 2. The manifest lists versions and credits. The engine is required to collect fresh positions.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
