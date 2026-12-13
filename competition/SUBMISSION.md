# Ascension · ft-hf

Team lead: @axeld5 · Public branch [submission/ft-hf](https://github.com/axeld5/halo/tree/submission/ft-hf) · [X thread](https://x.com/ADarmouni/status/2132261990139666706)

We used Halo to distill AlphaDefect's legal-action probabilities into a Qwen/Qwen3-14B LoRA adapter. The student sees a compact Ironclad observation and chooses from a numbered menu.

Top-choice agreement rose from **0.34765625 to 0.58984375** on 256 development choices from eight games. Three paired H200 evaluations used constrained greedy decoding at batch one with BF16 weights. One pass over 16,000 decisions. Among six dense sizes, 14B had the most development matches. The 32B model had the lowest mean KL.

Run `python -m competition.transfer.run eval` in the Halo image. The [manifest](submission.yaml) includes the command for the unchanged Halo checkout. [Recipe](transfer/README.md) · [Data](transfer/DATA.md) · [Results](transfer/results.json) · [Writeup](https://huggingface.co/spaces/axel-darmouni/ascension-transfer)

These repeated evaluations of one training seed measure imitation on a reused panel. Gameplay and general capability retention remain open. We reuse Gemma student observations, AlphaDefect labels and Mega Crit's Slay the Spire 2 environment. See the manifest for credits.

## Acknowledgment


- Rules read and accepted by: @axeld5, 2026-12-11
