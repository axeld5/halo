# Evaluate the terminal adapters from a matched scale plan

Use a private plan from gemma_scale and the two successful training call IDs.
The order for v3 is natural then early-enriched. For v2 it is wins-only then
all outcomes. These commands start paid inference. They use the local CPU
engine unless --daytona or --docker is supplied. Review costs and permissions
before use. Keep the game protocol fixed across both arms.

```sh
python3 -m spire_halo.infra.gameplay scale_pilot --modal --batch 4 \
  --scale-plan "$PLAN" --calls "$REFERENCE" "$CANDIDATE"
python3 -m spire_halo.infra.game_replay ../ascension-private/gameplay/scale_pilot \
  --scale-plan "$PLAN" --calls "$REFERENCE" "$CANDIDATE"
```

Check that replay completed with zero action differences. The one-root pilot
is a transport check. Do not select an adapter from its score. Preserve the
pilot when expanding to all development roots.

```sh
test ! -e ../ascension-private/gameplay/scale_dev25 &&
cp -R ../ascension-private/gameplay/scale_pilot ../ascension-private/gameplay/scale_dev25 &&
python3 -m spire_halo.infra.gameplay scale_dev25 --modal --batch 4 --count 25 \
  --scale-plan "$PLAN" --calls "$REFERENCE" "$CANDIDATE"
```

Use a new name per objective. The controller checks both successful attempts
against the same recipe, commit, dev hash, coverage and terminal step. The GPU
checks the adapter files before loading. Each run export records the plan digest,
commit, training view and adapter hashes. Only the two requested arms run. This
path never changes the three original pilot adapter choices or their outputs.

When expansion starts, the controller removes the pilot summaries from the copy.
It publishes new summaries after both arms finish. Check the latest attempt
succeeded and both summaries contain all 25 per-seed records.
Use the paired development CLI for a predeclared family of comparisons.

## Check training prompts against live development routes

Previously recorded student policies can visit different states from the teacher
on the same development roots. Before staging a new view, run this local CPU check
on a completed live evaluation and each candidate training file.

```sh
python3 -m spire_halo.infra.game_audit ../ascension-private/gameplay/live_dev25 \
  "$DATASET"/matched_*/train_kl_distill.jsonl
```

The check verifies the archive manifest, replays all games in the local engine,
compares each prompt, legal menu and terminal outcome, then checks training states
independent of menu order and hand or potion slot order. It prints line numbers
and game positions and exits nonzero on overlap. Omit the training files for pure
replay. A repeated state can arise naturally on distinct seeds. Investigate matches
on the training side and retain the original development data unchanged. This check
supplements the existing seed, teacher trajectory and validation checks.

## Optional wider worker

For a new experiment, use `--batch 8` consistently for pilot and expansion.
Each request can carry up to eight independent games. GPU decoding remains
singleton. The pilot replay reads the configured width. Check the replay before
expansion and compare only runs using the same width. Additional local engines
use more memory and can increase CPU time. The expected benefit is fewer
controller round trips. Keep four for comparisons with the original pilot.
