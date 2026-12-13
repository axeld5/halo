# Ascension | 180k development release

[Article](https://huggingface.co/spaces/axel-darmouni/ascension) · [Frozen adapter](https://huggingface.co/axel-darmouni/ascension-gemma-e2b-180k/tree/45808a8f8c8a7ad5a8b368e8413e21400c708a5d) · [Training and development data](https://huggingface.co/datasets/axel-darmouni/ascension-ironclad-180k/tree/cbd1ae235b0f56dfcec80571cea4e71c7d8b8b5d)

## Score the teacher panel

From the repository root in `public.ecr.aws/whitecircle/halo:blackwell-1.3.1` on one B200, with TMPDIR and the Hugging Face cache on writable scratch outside the checkout, run

```bash
python competition/ascension/compare.py
```

The scorer downloads the public validation file and adapter, checks their digests, then runs the pinned Gemma base and the adapter in separate processes. It prints a JSON object with the score directory and both agreement fractions. A tie for maximum teacher probability counts as agreement. Prompt order and batch size matter for BF16 inference. [Three repeats](repeats.json) in a single B200 job reproduced all 907 base and 2,280 adapted matches out of 3,480 decisions. The action digests include ordered decision identifiers. These repeats test deterministic inference using one set of weights.

This is a post-training evaluator for the release branch. The upstream competition base predates the game integration. The fixed panel covers eight development games and informed selection. It is separate from the [autonomous gameplay panel](scale_development.json), where each array lists games in matching seed order and the columns are defined in the file. The base row used A10. The same seed need not give the same encounter at another difficulty.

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
