# Ascension | openai/gpt-oss-20b

Private inference study for `ft-gpt-oss` · Team lead: @axeld5

GPT-OSS needs the Harmony final channel before a numeric reply. We cache token IDs for repeated menu entries at that boundary. See [training notes](../spire_halo/TRAINING.md). Compare the candidate and reference on the same ordered batches before using a faster path in transfer experiments.

This branch has no public submission, verified score or reproduction command yet. The inherited Gemma experiments in `competition/ascension` describe the separate Gemma release. Shared code builds on Halo, openai/gpt-oss-20b, AlphaDefect and Mega Crit’s game.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
