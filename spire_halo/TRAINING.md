# AlphaDefect distillation with Halo

Run from the checkout root. The competition CLI uses Halo's DistributedSFTTrainer on one device. The custom loss replaces the first reply token with the teacher distribution when every legal action has a unique single-token reply. Remaining turn tokens use hard labels. Incompatible rows fall back to hard labels and are counted. The denominator includes all weighted terms in the optimizer window. A run with no usable soft targets fails in KL mode.

## Verify the environment

Use the repository's Halo 1.3.1 image for the GPU architecture, with this checkout at /workspace. The Modal application mounts spire_halo over the packaged Halo installation. Check the real adapter save and reload with the following command in the training image.

```sh
python3 -m pytest -q -rs spire_halo/tests/test_colab_canary.py::test_halo_adapter_round_trip
```

A skip is an unverified environment. The local diagnostic option `--local-reference` uses a standalone optimizer for development and produces no Halo training evidence. Never submit that adapter. The CLI fails if it cannot load Halo by default.

## Extract and stage

Use an authorized local AlphaDefect installation and the corresponding game build. These example shards run independently. Each worker owns a teacher and engine pool, so size them to available memory. Select fresh output directories for each experiment.

```sh
python3 -m spire_halo.scripts.export_run_data --teacher alphadefect --num-runs 8 --seed-start 0 --batch-size 4 --deduplicate --out-dir data/train0
python3 -m spire_halo.scripts.export_run_data --teacher alphadefect --num-runs 8 --seed-start 8 --batch-size 4 --deduplicate --out-dir data/train1
python3 -m spire_halo.scripts.export_run_data --teacher alphadefect --num-runs 4 --seed-prefix DEV_A10 --batch-size 4 --out-dir data/dev
python3 -m spire_halo.scripts.full_a10_pipeline assemble --train-dirs data/train0 data/train1 --eval-dirs data/dev --out-dir data/assembled
python3 -m spire_halo.scripts.stage_modal_dataset --dataset-dir data/assembled --name a10_full_v1
```

Use new exports because older merged rows may have lost source seeds. Keep all related runs in one split. Assembly checks source seeds and compares rendered user states after removing action order and numbering. If prompts overlap, exclude matching training examples across every derived format and reassemble. Check remaining similar states manually. Reserve independent EVAL-prefixed run seeds for the final paired comparison. The dev scores guide model selection.

## Train and evaluate

Example on an already provisioned GPU in the training image. Replace the example model with the selected track model and use the exact same base revision for evaluation.

```sh
python3 -m spire_halo.scripts.colab_canary --halo --model google/gemma-4-E2B-it \
  --train-data data/assembled/train_kl_distill.jsonl --eval-data data/assembled/eval_all/eval_decisions.jsonl \
  --out-dir runs/alpha --epochs 2 --batch-size 4 --grad-accum 4 --action-loss-weight 3 \
  --constrain-legal-actions --skip-dataset-loss
```

Keep canary_summary.json, metrics.jsonl, the adapter, the dataset manifest, image digest, teacher version and pinned model revision together. Check training.trainer, steps, adapter_delta, fallback_rows and SHA-256 digests. Halo saves periodic checkpoints under checkpoints. Use `--resume PATH` with the same base, dataset and training settings. The Modal soft_distill_gpu entry point accepts a checkpoint directory on the runs volume. Staging without `--upload` only validates locally.

Run eval_full_run_gpu once without an adapter and once with the saved adapter on the same game build and seeds. Omit the act limit. Keep the two full JSON summaries including config and per_run. Compare the paired outcomes with the following command.

```sh
python3 -m spire_halo.evaluation.paired_runs base.json trained.json
```

Deltas are trained minus base. Intervals resample seeds 10,000 times. The exact two-sided test uses discordant victories. Keep failed runs in the denominator and report both the number of seeds and the discordant counts.

## Matched Gemma E2B pilot

Use a private pilot directory with a frozen dataset_manifest.json, train_sft_distill.jsonl, train_kl_distill.jsonl and eval_all/eval_decisions.jsonl. Each SFT row must contain the corresponding KL prompt followed by the highest probability reply, in identical row order. The generic assembler independently shuffles formats, so prepare both training files from the same ordered decisions before freezing the manifest. Never use final test data here.

The commands below launch paid Modal jobs. Each requests one H100 for up to 30 minutes with no application retries. Use a clean, committed checkout. Start with the first 32 training and validation rows and inspect the resulting adapter and summary before running both arms.

```sh
python3 -m modal run -m spire_halo.infra.gemma_pilot --dataset "$PILOT" --stage smoke
python3 -m modal run -m spire_halo.infra.gemma_pilot --dataset "$PILOT" --stage ce
python3 -m modal run -m spire_halo.infra.gemma_pilot --dataset "$PILOT" --stage kl
```

The runner validates the split, hashes and target alignment before scheduling. Both arms use seed 42, one epoch, batch 4, accumulation 4, rank 16 attention LoRA, LR 0.0002, unit action weight and constrained evaluation in batches of 16. The model revision is pinned in hf_chat.py. The regular soft_distill_gpu entry point also accepts --loss ce with an explicit SFT train file.

Run directories live on the private ascension-gemma-private volume. The GPU process logs to run.log and saves the adapter under adapter. The local results directory defaults to ../ascension-private/training. Each successful job writes result.json, metrics.jsonl, baseline_decisions.jsonl and trained_decisions.jsonl there under its run ID. Compare baseline decisions across arms before comparing trained results. Group uncertainty estimates by original run, since decisions from the same trajectory are correlated. Activation of the soft target depends on tokenizer support. Check training.single_token_rows and training.fallback_rows. A missing aggregate policy KL means at least one decision lacked a complete distribution.

### Checkpoint regression on one CUDA device

Run `python3 -m pytest -q spire_halo/tests/halo_resume_check.py` from the checkout
root in the official Halo image. This explicit test uses a tiny random Llama and
4,021 synthetic rows. It compares every saved adapter byte after 252 updates
against a restart from update 250. It also checks the final five-row update and
the resumed step log. No game files, pretrained weights or persistent volume
are needed. The test exercises the trainer and adapter reload. It does not test
cloud volume persistence or the quality of a trained policy.

To reduce padding in a separate scale experiment, pass `--sort-within-update`
to `gemma_scale plan` for both views. The flag groups similar sequence lengths
within each optimizer update. The plan digest separates those checkpoints from
the default shuffle. Keep the setting fixed across compared arms.

## Controlled A10 scaling

Use a private working directory for data, plans, credentials and run artifacts. The
`v3` plan contains natural sampling and early enrichment. The separate
`v3-control` plan pairs balanced natural sampling with early enrichment. Only
this second plan fixes per-root counts. Both controlled arms use the same 300
training roots, 22,437 examples and 1,403 optimizer updates per epoch.
Keep the same clean Git commit for both arms. Set DATA to the approved controlled
dataset directory and PLAN to a new private JSON path outside the repository.

```sh
python3 -m spire_halo.infra.gemma_scale plan v3-control "$DATA" --loss kl --epochs 1 --sort-within-update > "$PLAN"
```

Planning uses a cached tokenizer. It checks the ordered SFT and KL labels,
manifest hashes, root ledger, per-root quotas and the frozen offline development
file. Values in SCREENED pin the reviewed data. A changed dataset requires
renewed checks against both offline and live development states before pinning
a new version. Run stage only for an approved private volume. Reuse check for
already staged files.

```sh
ARM=matched_balanced_natural_22437
python3 -m spire_halo.infra.gemma_scale stage "$PLAN" "$ARM" "$DATA"
python3 -m spire_halo.infra.gemma_scale check "$PLAN" "$ARM"
```

The following command starts one paid H100 job. It uses the pilot's private
model cache and logs the exact command and commit in attempt.json.

```sh
python3 -m spire_halo.infra.gemma_scale run "$PLAN" "$ARM" --timeout 3600
```

Check the passed flag, adapter hashes, all 1,403 finite losses, final epoch,
five-example last update and both 3,480-decision exports. Then repeat stage,
check and run with ARM=matched_early_f1_8_22437. After interruption use the same
plan, arm and commit with `--resume fc-CALLID:STEP`. Only use a checkpoint
with a verified scale.json. A terminal step can recover post-training scoring
when training_complete.json and the matching adapter were already saved.
Preserve the original attempt and use the new call ID for evaluation.

For full games use `spire_halo.infra.gameplay` with `--scale-plan "$PLAN"
--calls "$BALANCED_CALL" "$EARLY_CALL"`. Run one seed first, check
`spire_halo.infra.game_replay` with the same plan and calls, then expand the
same experiment to 25 seeds. The controller checks terminal rows at write and
resume. Use selection.json for the registered sampling contrast. The original
v3 natural run uses `--natural-call "$NATURAL_CALL"` with its own v3 plan and
a separate experiment name for a comparison against base. Never pool unrelated
plan digests or training commits into the controlled comparison.

### Strict 60k pair

Use the screened v4 directory containing `matched_balanced_60000` and
`matched_early_60000`. The two arms have matching quotas on 976 roots,
41,137 decisions from winning runs each and 3,750 updates per epoch.
Create the offline plan before using the staging and verification steps above.

```bash
python3 -m spire_halo.infra.gemma_scale plan v4 "$DATA" --loss kl --epochs 1 --sort-within-update > "$PLAN"
python3 -m spire_halo.evaluation.development_pairs --pair sampling60k "$BALANCED/runs.json" "$EARLY/runs.json"
```

Run the second command after both complete development exports are available.
Keep this comparison separate from the three earlier v3 contrasts.

For a separate throughput trial, add `--microbatch 8` to the plan command.
This uses two accumulation passes per update. The default uses four passes
of four. Both schedules keep 16 examples per complete update. The plan hash
and checkpoint namespace change. Compare memory on long prompts and evaluate
the resulting policy separately because floating-point reductions can differ.

### Single-pass Blackwell runs

Each frozen input directory contains the ordered raw KL file, the held-out
development file, `dataset_manifest.json` and `targets.bin`. The two nested
views use 976 training roots. Start each run from the pinned base model.
The larger view already includes the smaller one. Continuing from the
smaller adapter would train those examples twice.

```bash
ARM=nested_180000
PLAN="$DATA/$ARM.json"
python3 -m spire_halo.infra.gemma_scale plan "$ARM" "$DATA" --microbatch 8 --sort-within-update > "$PLAN"
python3 -m spire_halo.infra.gemma_scale stage "$PLAN" "$ARM" "$DATA"
python3 -m spire_halo.infra.gemma_scale run "$PLAN" "$ARM" --timeout 14400
```

For `nested_595579`, use a maximum of 43200 seconds. Both jobs use Halo
Blackwell 1.3.1 on one B200 with one KL epoch. The 180k job performs
11,250 updates. The full job performs 37,224, including 11 examples in
the last update. The collator records row counts and a digest over the
actual row indices. Uninterrupted runs must match the registered permutation.
Checkpoint recovery checks the remaining count. Keep the recovered attempt
and its order digest separate from the original.

To recreate a missing cache from an existing plan and ordered raw source,
run `python3 -m spire_halo.scripts.rebuild_targets "$PLAN" "$DATA/$ARM"`
with the pinned tokenizer cached locally. This rebuilds one block at a time
and checks the exact byte hash before installing the cache. Training also
checks raw file hashes and runs the usual seeded leakage audit.

Use `--scale-plan "$PLAN" --base-call "$CALL"` with the gameplay and replay
commands to compare the verified export with its base. Report this comparison
separately from matched sampling experiments.

## Health features for compact observations

Use `--prompt-mode compact --health-summary rest_v1` with `export_run_data`
or `collect_dagger_data` to add health features only at rest sites. The broader
`health_v1` scope also supports combat exports via `export_teacher_data`.
See [gameplay](GAMEPLAY.md#optional-health-summaries) for the calculation.

For existing compact rows, create a separate view of each training and
validation file. The converter accepts KL, GRPO and evaluation rows with
a prompt, or SFT rows with system, user and assistant messages.

```sh
python3 -m spire_halo.scripts.health_rows train.jsonl train-rest.jsonl --health-summary rest_v1
python3 -m spire_halo.scripts.health_rows eval.jsonl eval-rest.jsonl --health-summary rest_v1
```

The converter refuses existing destinations. Keep source splits and order,
regenerate the dataset manifest, and check token lengths with the target
tokenizer. Offline scoring reads the rendered prompts directly. When playing
live, specify the scope used to create the training view.

## Optional Gemma experiments in Halo

Use fresh output directories for each experiment with `python -m spire_halo.scripts.colab_canary --halo --loss kl` and the usual model, data and output arguments. Keep the current checkpoint on its original options. New checkpoints record the label, sampling and loss settings in `distill_options.json`. Legacy checkpoints accept the defaults for the new options.

* Start with `--batch-size 8 --grad-accum 2 --sort-within-update`. Add `--adaptive-max-rows 12` to minimize padded input tokens across the two microbatches of each update. This keeps update membership and the weighted denominator fixed. The cap bounds rows and the original peak input grid. It cannot bound GPU memory because reply projection shapes also change.
* Test `--bucket-updates 8` separately. It sorts 128 shuffled examples at a time for the above settings and shuffles whole updates within each bucket. It changes optimizer group membership. Compare held-out performance as well as useful tokens per second.
* With constrained decoding, compare `--legal-mass-weight 1` (original) against `0.25` and `0`. The first soft token trains on teacher cross-entropy over legal tokens plus this weight times the negative log probability assigned to the whole legal set. This has the teacher-to-student KL gradient because teacher entropy is fixed. At zero, a singleton menu supplies no action gradient. Suffixes and fallback rows keep hard cross-entropy. The reported action KL always uses the full vocabulary. The implementation still computes full logits.
* For [DAgger](DAgger.md) use the aggregated numeric KL archive with all held-out masks applied. Add `--compact-labels --constrain-legal-actions` to convert numeric training rows after leakage checks and apply the same codec during all evaluations. This requires unpacked data and compact evaluation prompts. Avoid converting the input file twice. See [action labels](ACTION_LABELS.md).
* For a matching adapter, use `python -m spire_halo.infra.colocated --compact-labels --adapter PATH --device cuda --width 4 TRAINING_SEEDS...` with allocated training roots and the configured local engine. The reference decoder scores each game separately. Prefix decoding is restricted to ordinary decimal adapters. Compare action traces before promoting any change to the evaluation protocol.

### Activation memory and evaluation coverage

For unpacked Gemma 4 training on CUDA with Halo, try `--retain-activation-slots 6144` on a fresh run. The limit counts padded token positions in each microbatch (batch size times padded sequence length). At or below the limit, the trainer retains activations for backward. Longer batches use gradient checkpointing. Zero keeps the usual checkpointing behavior. The limit is part of the resume configuration.

Measure peak memory on representative batches before scaling up. In a 128-update Gemma E2B H200 probe, 254 of 256 microbatches fit the limit. Training took 69 seconds versus 112 seconds at zero, with peak allocated memory increasing from 16 to 32 GiB. Other model sizes and attention implementations can change the memory requirement.

For constrained greedy evaluation with the canary or offline evaluator, add `--score-mixed-batches --constrain-legal-actions` and use temperature zero. The backend reuses the first generation scores for rows whose legal choices all take one token, even when a neighboring row needs several tokens. Multi-token rows remain unscored. Report coverage and compare KL on the same row IDs when evaluating different action encodings.
