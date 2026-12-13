# Does White Circle improve potion decisions?

On eight reused development games, adding White Circle preferences to engine rescue rewards recovered 43 exact teacher matches. A rule that always saved the potion on the same 13 additional training pairs recovered 44. Engine-only training matched two more of the teacher's actual potion uses than either mixed arm did.

| Gemma 4 E2B policy | Exact matches / 829 | Potion chosen | Exact potion and target / 19 | Rest / 27 |
|---|---:|---:|---:|---:|
| Corrected Early 60k parent | 431 | 103 | 4 | 0 |
| Engine only | 399 | 151 | 6 | 0 |
| Engine + conserve | 443 | 87 | 4 | 0 |
| Engine + White Circle | 442 | 89 | 4 | 0 |

## Matched training

All three trained arms started from the same corrected adapter for `google/gemma-4-E2B-it` at revision `4adf15748de9e1a0097b6274cee9c15836c41c37`. Each ran six Halo offline GRPO updates on one Modal H100 with seed 42, learning rate 0.000005, zero KL weight and one action token per completion. Each batch accumulated four pairs. The 24 training games and action pairs stayed fixed.

Eleven pairs favored the action that survived under earlier engine continuations. For the other 13, the engine-only arm retained tied rewards with zero advantage to preserve the schedule. Those rows still count toward the DAPO denominator. The conservation arm favored playing a card over using a potion. White Circle preferred the potion on one of those 13 pairs. With two completions and within-group normalization, that single reversal is the entire preference difference between the two mixed arms.

## Paired decisions

We scored one prompt at a time, greedily choosing among legal actions. On Act 1 combat menus that offered a potion, White Circle changed 79 decisions relative to engine only. It gained 48 AlphaDefect matches and lost five. Relative to conservation it changed 12 decisions, gained three matches and lost four. Other changes moved between two actions that both differed from the teacher. All 27 campfire choices stayed fixed.

The engine-only comparison changes the amount of active supervision. The conservation comparison measures sensitivity to one training preference. With one training seed and repeated decisions from eight games, the evidence gives little reason to prefer White Circle over conservation here. These are teacher matches. Survival and autonomous wins require gameplay evaluation.

## Recompute the table

Run `python3 -m spire_halo.evaluation.potion_controls` at the repository root. Run `python3 -m unittest spire_halo.tests.test_potion_controls` to check the panel and paired counts.

The CSV contains one row per development decision in evaluation order. Game numbers are local to the panel. Action numbers restart on every row and preserve equality including the target. P means potion in combat or Rest at camp, A means another action. Gains, losses and per-game deltas compare White Circle with each named row. The file supports recounting decisions without prompts, model weights, training examples or reserved evaluation seeds. It cannot reproduce training or inference.
