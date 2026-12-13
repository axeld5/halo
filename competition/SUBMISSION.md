# Ascension | Teaching Gemma to play Slay the Spire 2

**Development release · ft-gemma · google/gemma-4-E2B-it**
Team lead: @axeld5
Public branch: [submission/ft-gemma](https://github.com/axeld5/halo/tree/submission/ft-gemma)
[Writeup](https://huggingface.co/spaces/axel-darmouni/ascension) · [Adapter](https://huggingface.co/axel-darmouni/ascension-gemma-e2b-180k) · [Data](https://huggingface.co/datasets/axel-darmouni/ascension-ironclad-180k)

## Method and result

A weak player spends much of its time in opening fights. We increased coverage of those decisions and trained an attention LoRA adapter with Halo on AlphaDefect probabilities. When actions required multiple tokens we used the best action as a hard label.

On the fixed development panel, top-choice agreement rose from 0.260632183908046 to 0.6551724137931034. Three paired B200 evaluations used the same weights and 3,480 prompts from eight games, constrained greedy decoding and batch size 16. The public adapter won 0/25 [development](ascension/scale_development.json) and 1/256 [fresh A10 games](ascension/README.md#fresh-a10-gameplay). A single win demonstrates capability, with substantial uncertainty about win rate. The final split remains sealed.

## Reproduce

In the public Halo Blackwell image, use the self-contained `run.command` in [the manifest](submission.yaml) on either checkout. On the release branch, `python competition/ascension/compare.py` gives the same scores. [Training and data instructions](ascension/README.md) include the frozen inputs. Live play requires a separately licensed installation.

## Reuse and platforms

[Halo](https://github.com/whitecircle/halo), [Gemma](https://huggingface.co/google/gemma-4-E2B-it), [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) and Mega Crit’s Slay the Spire 2. Modal provided training and inference. Daytona ran CPU gameplay. [Lovable](https://ascension-halo.lovable.app) hosts the paired game explorer. [Nebius Token Factory](ascension/NEBIUS.md) supplied preferences and [corrections](ascension/RESCUE.md) tested on Hugging Face Jobs. [OpenRouter and Nebius](ascension/FRONTIER.md) powered a tactical comparison and live games. These studies left the released weights unchanged. A separate [Halo GRPO experiment](../spire_halo/evaluation/POTION_CONTROLS.md) used White Circle rewards and found similar agreement with a conservation rule.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
