# Ascension | Qwen/Qwen3-0.6B

Private inference study for `ft-hf` · Team lead: @axeld5

We test projecting only the legal action rows of the Qwen3 output head. Constrained evaluation and training share the same non-thinking prompt. See [the comparison procedure](ascension/QWEN_INFERENCE.md). Compare the candidate and reference on the same ordered batches before using a faster path in transfer experiments.

This branch has no public submission, verified score or reproduction command yet. The inherited Gemma experiments in `competition/ascension` describe the separate Gemma release. Shared code builds on Halo, Qwen/Qwen3-0.6B, AlphaDefect and Mega Crit’s game.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
