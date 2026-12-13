# Ascension · ft-gpt-oss

Team lead: @axeld5 · Public branch [submission/ft-gpt-oss](https://github.com/axeld5/halo/tree/submission/ft-gpt-oss) · [X thread](https://x.com/ADarmouni/status/2132261990139666706)

We used Halo to distill AlphaDefect's legal-action probabilities into a openai/gpt-oss-20b LoRA adapter. The student sees a compact Ironclad observation and chooses from a numbered menu.

Top-choice agreement rose from **0.28515625 to 0.62109375** on 256 development choices from eight games. Three paired H200 evaluations used constrained greedy decoding at batch one with BF16 weights. One pass over 60,000 decisions. The in-memory final model matched 160 choices. We report the portable reload.

Run `python -m competition.transfer.run eval` in the Halo image. The [manifest](submission.yaml) includes the command for the unchanged Halo checkout. [Recipe](transfer/README.md) · [Data](transfer/DATA.md) · [Results](transfer/results.json) · [Writeup](https://huggingface.co/spaces/axel-darmouni/ascension-transfer)

These repeated evaluations of one training seed measure imitation on a reused panel. Gameplay and general capability retention remain open. We reuse Gemma student observations, AlphaDefect labels and Mega Crit's Slay the Spire 2 environment. See the manifest for credits.

## Acknowledgment


- Rules read and accepted by: @axeld5, 2026-12-11
