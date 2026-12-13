# Ascension | 180k development release

[Article](https://huggingface.co/spaces/axel-darmouni/ascension) · [Frozen adapter](https://huggingface.co/axel-darmouni/ascension-gemma-e2b-180k/tree/45808a8f8c8a7ad5a8b368e8413e21400c708a5d) · [Training and development data](https://huggingface.co/datasets/axel-darmouni/ascension-ironclad-180k/tree/cbd1ae235b0f56dfcec80571cea4e71c7d8b8b5d)

## Score the teacher panel

From the repository root in `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` on one B200, with TMPDIR and the Hugging Face cache on writable scratch outside the checkout, run

```bash
python competition/ascension/compare.py
```

The scorer downloads the public validation file and adapter, checks their digests, then runs the pinned Gemma base and the adapter in separate processes. It prints a JSON object with the score directory and both agreement fractions. A tie for maximum teacher probability counts as agreement. Prompt order and batch size matter for BF16 inference. [Three repeats](repeats.json) in a single B200 job reproduced all 907 base and 2,280 adapted matches out of 3,480 decisions. The action digests include ordered decision identifiers. These repeats test deterministic inference using one set of weights.

The upstream competition base predates the game integration. To score either checkout, use the same self-contained Python command stored in `run.command`. Save the release manifest outside the checkout as `/tmp/ascension.yaml`, then run this from either root in the same image.

```bash
python -c 'import subprocess, yaml; subprocess.run(["bash", "-c", yaml.safe_load(open("/tmp/ascension.yaml"))["run"]["command"]], check=True)'
```

[Six runs](portable.json) alternated the clean upstream and release trees on one B200 with a shared download cache. Each run scored both models. All ordered action hashes matched the branch evaluator. The manifest reports the longest elapsed time in minutes, including the first download. These are repeated measurements of the same predictions.

The canonical evaluator stably sorts decisions by total prompt character count, batches them in groups of 16, then restores input order. This matches the original offline evaluation. With only this sorting step removed, the base matched 911 and the adapter 2,278 of the same 3,480 prompts on each checkout, across all three repeats. The alternate ordering is included in the same file under `file_order_sensitivity`. In BF16, changing the padding and batch composition can affect close decisions.

The fixed panel covers eight development games and informed selection. It is separate from the [autonomous gameplay panel](scale_development.json), where each array lists games in matching seed order and the columns are defined in the file. The base row used A10. The same seed need not give the same encounter at another difficulty.

## Fresh A10 gameplay

[Paired game outcomes](fresh_a10.csv) cover the same 256 fresh draws per adapter in eight blocks of 32. Each draw number identifies a shared starting seed. The columns give final floor, acts cleared and decisions. Three acts means a full victory. All 768 games completed with zero invalid actions. Every game counted, including those after the first win. These are separate from the 25 development games and the sealed final split.

| Adapter | Mean floor | Act 1 clears | Act 2 clears | Full wins | Decisions |
|---|---:|---:|---:|---:|---:|
| G0 · released 180k | 15.17 | 45 | 6 | 1 | 46,966 |
| G6U · uniform | 18.57 | 86 | 12 | 0 | 56,513 |
| G6T · timing | 18.79 | 85 | 17 | 0 | 57,655 |

G0 is the public checkpoint. G6U and G6T are experimental DAgger continuations of G0, each trained for 1,024 Halo updates on 16,384 student-state examples labeled by the teacher. G6T substituted 986 examples to emphasize potion timing. These comparisons describe measured outcomes. The two experimental checkpoints are outside the released training recipe.

Modal ran greedy inference on B200 with dynamic batches of up to eight independent games. Forced choices advanced automatically. No teacher, search or manual corrections were used during play. The fixed panel commitment has SHA-256 `d347e9377c192a78db85766173f93dbe8f8f95dfa7109e007f251c02c18b5d46`. The draw labels omit seed values and private traces.

The public adapter won draw 136 on floor 49. Two native engine replays verified all 652 decisions. A separate B200 execution of draws 129–160 matched all 7,182 decisions in the original block. Preserving batch membership matters. The repeat does not add another win. The primary outcome was a full win, and a single win cannot establish superiority. Mean floor measures progression.

To recompute the secondary paired floor differences, resample whole blocks with replacement. The 95% percentile intervals are approximate with only eight blocks. Run from the repository root.

```python
import csv
import random
from statistics import mean

with open("competition/ascension/fresh_a10.csv") as f:
    rows = list(csv.DictReader(f))

for a, b in [("g6u", "g0"), ("g6t", "g0"), ("g6t", "g6u")]:
    delta = [int(r[a + "_floor"]) - int(r[b + "_floor"]) for r in rows]
    blocks = [mean(delta[i:i + 32]) for i in range(0, 256, 32)]
    rng = random.Random(42)
    boot = sorted(mean(rng.choices(blocks, k=8)) for _ in range(10000))
    print(a, b, mean(delta), boot[249], boot[9749])
```

## Menu-size analysis

[Per-game counts](menu_counts.csv) follow the first appearance of each game in the public panel. The short group has 2–8 legal actions and the wide group has at least 9. Each triple lists decisions, base matches and adapter matches. There are no forced actions in this panel. The split was exploratory.

To reconstruct the table, run the branch evaluator and join the two predictions files with the validation rows by ID. Count a match when the chosen probability is within 1e-12 of the maximum. Use the same game indices for both models and both menu sizes. The following script reproduces the article’s percentile intervals in percentage points from the repository root.

```python
import csv
import itertools
from collections import Counter
from math import factorial, prod

with open("competition/ascension/menu_counts.csv") as stream:
    games = [list(map(int, row[1:])) for row in list(csv.reader(stream))[1:]]


def gains(indices):
    counts = zip(*(games[i] for i in indices), strict=True)
    n, a, b, small, sa, sb, large, la, lb = map(sum, counts)
    return 100 * (b - a) / n, 100 * ((lb - la) / large - (sb - sa) / small)


def percentile(dist, fraction):
    remaining = fraction * dist.total()
    for value, weight in sorted(dist.items()):
        remaining -= weight
        if remaining <= 0:
            return value


size = len(games)
samples = [Counter(), Counter()]
for group in itertools.combinations_with_replacement(range(size), size):
    weight = factorial(size) // prod(factorial(n) for n in Counter(group).values())
    for dist, value in zip(samples, gains(group), strict=True):
        dist[value] += weight
for dist, observed in zip(samples, gains(range(size)), strict=True):
    assert dist.total() == size**size
    print(observed, percentile(dist, 0.025), percentile(dist, 0.975))
```

The first line gives the overall increase in agreement. The second gives the difference in gains between wide and short menus. Resampling whole games preserves within-game dependence. These intervals are conditional on the selected weights and development games.

## Train from scratch

```bash
export BUNDLE=$(mktemp -d)
python competition/ascension/compare.py --prepare-training "$BUNDLE"
python competition/ascension/run.py train "$BUNDLE" --scale
```

Preparation fetches the published source rows and rebuilds the registered token cache from the pinned tokenizer. The cache stays on your machine. The training command uses the recorded [scale recipe](scale_recipe.json) and [input plan](scale_plan.json). Add `--dry-run` to validate all required hashes and print the invocation. The original B200 run used Halo at 7e5432a4, stopped at update 1,750 and resumed from its saved optimizer and data schedule through 11,250. A fresh run follows the full schedule from the beginning. Numerical differences can accumulate. Training writes a new adapter under scratch. The comparison above scores the frozen release.

## Reconstruct the training file

The selection lists 180,000 decisions from 976 runs in training order. It includes the earlier 60k schedule once. The raw source is the compact `eval_decisions.jsonl` export from each training shard produced by the AlphaDefect pipeline. Given those authorized exports, reconstruct the KL rows with

```bash
python competition/ascension/rebuild_scale.py selection.txt rebuilt.jsonl shards/*/eval_decisions.jsonl
```

Download selection.txt from the pinned dataset. Each legal ID becomes an assistant completion. The teacher probabilities stay in the same order. The script validates the selection, rejects duplicate or missing selected IDs and checks the final SHA-256 before creating the output. We verified the reconstruction on all 40 source shards. Direct training on the released JSONL needs no game installation. Generating new teacher games requires a licensed copy and the specialist model.

## White Circle reward experiment

This study used another parent. The public 180k weights were trained by imitation. The auxiliary study sent a compact state and the text of one chosen action in each US Events API message. Two inline policies judged timing and conservation. Teacher labels and continuation outcomes stayed local. The 13 decisive pairs used 26 verdict sets from the earlier calibration, alongside 11 engine rescue pairs. Each engine score was a survival fraction over paired continuations.

```bash
python competition/ascension/rewards.py
python -m spire_halo.evaluation.potion_controls
```

The first command reconstructs all three reward sequences from [frozen verdicts](potion_rewards.json). Within a pair, the first choice played a card or ended the turn and the second used a potion. The second command recounts the [paired comparison](../../spire_halo/evaluation/POTION_CONTROLS.md). Both run offline. They support reward and outcome auditing. Retraining the separate corrected parent and generating new continuations require additional research artifacts.

---


## Earlier V1 development candidate
Use the repository root in the public Halo Hopper 1.3.1 image on one H100. Place the dataset files in `$BUNDLE/dataset/` and the PEFT weights and configuration in `$BUNDLE/adapter/`. Set BUNDLE to an absolute path outside the checkout. Use a large scratch volume for TMPDIR and the Hugging Face cache.

```bash
export BUNDLE="$(mktemp -d)"
python - <<'PYTHON'
import os
from huggingface_hub import snapshot_download

for repo, kind, revision, folder in [
    ("axel-darmouni/ascension-ironclad-a10-early", "dataset", "741a88cddbc822fd606ed7d974d639a6c501ca06", "dataset"),
    ("axel-darmouni/ascension-gemma-e2b-early", "model", "90337b18ef9b4ca7f7401f39698fafb41f1f8b9f", "adapter"),
]:
    snapshot_download(repo, repo_type=kind, revision=revision, token=False,
                      local_dir=os.path.join(os.environ["BUNDLE"], folder))
PYTHON
python competition/ascension/run.py verify "$BUNDLE"
python competition/ascension/run.py train "$BUNDLE"
python competition/ascension/run.py base "$BUNDLE" --seed 42
python competition/ascension/run.py adapter "$BUNDLE" --seed 42
```

Each launch prints its arguments and uses a fresh directory under TMPDIR. Add `--dry-run` to validate inputs and inspect the command without launching. The adapter command scores the frozen submission weights. A fresh training run writes a separate adapter. To score that new adapter use the printed offline evaluator command with its own adapter path. The frozen weights have a different integrity check.

The base is google/gemma-4-E2B-it at 4adf15748de9e1a0097b6274cee9c15836c41c37. The loader pins both tokenizer and model. The recorded Early run used f05968ce, the v3-control plan, KL with hard fallback, batch four, accumulation four and length sorting inside each update. The recipe preserves the recorded CLI options apart from paths and interpreter. The evaluator scores one compact prompt at a time with greedy legal actions. It counts ties at the maximum teacher probability. Development decisions guided selection. Independent evaluation is pending.

## Data lineage

The [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) Ironclad teacher used ironclad_ema_v24782.pt with the v0.114.0 game engine. No game installation is needed for training on the released files or offline scoring. Generating new teacher exports requires your own authorized game installation and AlphaDefect setup. The original 12 shards start at indices 24, 49, …, 299 and contain 25 consecutive seeds each. Example for the first shard:

```bash
python -m spire_halo.scripts.export_run_data --teacher alphadefect --seed-prefix RUN_TRAIN_ASC_V1 --seed-start 24 --num-runs 25 --batch-size 4 --out-dir "$RAW/train_local_0024_0048"
python competition/ascension/rebuild.py "$BUNDLE/dataset" "$TMPDIR/rebuilt.jsonl" "$RAW"/train_local_*
```

Use the original directory names with four-digit first and last indices. The rebuild reads paired KL and decision exports in each shard. It uses the frozen selection order and outcome metadata, then checks the exact training hash before writing a new file. This reconstructs the measured selection rather than resampling it. Teacher hardware or version drift can change probabilities. The measured dataset is authoritative.

Development scoring used eight separate teacher runs. Live games used 25 other development seeds. The stricter overlap checks found no matches. Broader similarity flags require review before using any development data for release claims. The policy has no demonstrated Act 1 clear on this panel.
