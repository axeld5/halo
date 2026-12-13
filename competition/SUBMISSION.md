# Ascension · ft-gemma

Team lead: @axeld5 · Public branch [submission/ft-gemma](https://github.com/axeld5/halo/tree/submission/ft-gemma) · [X thread](https://x.com/ADarmouni/status/2132261990139666706)

We distilled AlphaDefect’s legal-action probabilities into google/gemma-4-E2B-it with Halo. Compact labels let the model learn distributions over wider menus. The student reads an observation and chooses an action without the specialist at inference.

Top-choice agreement rose from 0.25775862068965516 to 0.7261494252873564 across 3,480 development decisions. Three paired H200 evaluations used the same saved adapter, BF16 and constrained greedy decoding at batch 16. The [separate game panel](ascension/compact_games.csv) measures autonomous progress. Selection used development feedback and the evidence for a win-rate difference remains inconclusive.

Run `python competition/ascension/compare.py` from the Halo image. The [manifest](submission.yaml) includes the command on unchanged Halo. [Recipe](ascension/README.md) · [Results](ascension/repeats.json) · [Writeup](https://huggingface.co/spaces/axel-darmouni/ascension)

We used Google Gemma, AlphaDefect, Halo and Mega Crit’s Slay the Spire 2. Versions and reuse are listed in the manifest.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
