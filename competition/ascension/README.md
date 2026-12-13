# Compact Gemma · Ironclad at Ascension 10

White Circle Halo Competition · Team lead: @axeld5

The current release uses [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) with AlphaDefect Ironclad EMA v24782 labels. The student sees a compact text observation and legal menu. Digits and uppercase letters can represent up to 36 actions. The original numeric files are converted inside the trainer and evaluator. The teacher never acts for the student.

Run from the root of the public Halo 1.3.1 image with one H200 and sufficient scratch outside the checkout.

```bash
python competition/ascension/compare.py
python competition/ascension/compare.py --train --scratch /scratch
```

The first command scores the frozen base and [published adapter](https://huggingface.co/axel-darmouni/ascension-gemma-e2b-compact595) against the same held-out choices. The second reproduces the [training recipe](compact_recipe.json) from the pinned base. Both commands retrieve immutable public files and check data hashes. Training takes hours. Only scoring is needed for review.

## Data

The [dataset](https://huggingface.co/datasets/axel-darmouni/ascension-ironclad-compact595) provides exact train and evaluation inputs. Selection starts from the ordered nested pool of 595,579 rows from 976 runs. We removed 74 rows flagged against historical diagnostics. The [screening record](compact_screen.json) contains the original row positions and IDs. Given the existing authorized parent export, reconstruct the filtered input with `python competition/ascension/rebuild_compact.py parent.jsonl train.jsonl`. No source export is required to use the published splits. To collect new trajectories one needs a licensed game and specialist weights.

## Evidence

[Paired reloads](repeats.json) measure imitation on a reused panel of eight games, using batch 16 and mixed-menu scoring. [Gameplay](compact_games.csv) records a separate frozen set of 256 starts. Each victory's final state, trace length and receipt digest agreed with the independent replay proof. The public file omits seeds and game state. The compact arm was added after the initial numeric comparison.

The earlier [180K study](https://github.com/axeld5/halo/tree/1799f8a5344e21f71fa6ac1f5d1ea77be77589ca/competition/ascension) used a distinct gameplay panel. Its original [Lovable explorer](https://ascension-halo.lovable.app/) and related [frontier](FRONTIER.md), [rescue](RESCUE.md) and [preference](NEBIUS.md) studies remain available. No preference or RL continuation was merged into the compact release weights.
