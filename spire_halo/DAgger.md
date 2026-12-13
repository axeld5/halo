# Aggregate student states for the next DAgger iteration

Start with episodes from the student-state collector. Each archive holds the frozen student's actions and a teacher distribution on every legal menu it visited. Replay each game independently first. Store a receipt containing `arm`, `seed`, `sha256` of the episode file and `decisions` in a separate directory as `ARM_SEED.json` or `SEED.json`. Receipts attest to replay externally. The aggregator verifies their hashes and checks the records locally.

Supply complete rounds oldest first. To incorporate the next frozen student, append its round and rebuild into a fresh output directory. This retains historical examples that were outside earlier sample budgets. A collection manifest names its training `roots`, `teacher` and either `policies[arm] = [policy, adapter_hashes]` or the two fields `spec` and `adapter`. Use a consistent teacher across rounds. Only allocated A10 Ironclad roots matching `RUN_TRAIN_ASC_V1_0000` through `0999` are eligible. Explicitly exclude unresolved roots with repeated `--exclude-root` arguments.

```sh
python3 -m spire_halo.scripts.aggregate_dagger \
  --round early first/manifest.json first/episodes first/verified \
  --round next second/manifest.json second/episodes second/verified \
  --heldout eval_all/eval_decisions.jsonl --heldout dev25/eval_decisions.jsonl \
  --state-keys masks/live.bin --quarantine masks/other_matches.txt \
  --limit 1128 --seed 42 --out next_round
```

Pass every relevant compact held-out split with `--heldout`. A shared root fails the build. The built-in state comparison ignores health annotations and action, hand and potion ordering. For live archives, the optional `--state-keys` input holds concatenated 32-byte values of `bytes.fromhex(spire_halo.infra.game_audit.state_key(prompt))`. When stronger checks identify additional overlaps, pass the affected training states' **same state keys** in `--quarantine`, one lowercase hexadecimal digest per line. Repeat either option for multiple inputs. Refresh these masks after each evaluation. The aggregator cannot discover omitted archives or compute external near-duplicate metrics.

The newest copy of a repeated visible state wins. Sampling cycles through rounds, then teacher action categories, then roots, without replacement. Categories separate potion use and hold, Rest and Smith, other campfire choices, and other decisions by teacher disagreement. Exhausted categories yield their slots. Long runs cannot consume an entire category ahead of shorter runs. A shortfall fails the build.

Only `train_kl_distill.jsonl` goes to the compact KL training stage. It contains the original prompt, ordered legal completions and teacher probabilities with a seed and unique ID. Keep `provenance.jsonl` private for source lookup by ID. The manifest records input hashes, policy details, sampling counts and both output hashes. No checkpoint is trained or uploaded here.

### Previous choice experiment

To add context to compact Ironclad CardSelect prompts, run
`python -m spire_halo.scripts.previous_choice --screen SCREEN --manifest-sha256 SHA256 --train SAMPLE --out NEW_FILE`.
Use the trusted digest of the ordered, replay-verified V1 training screen manifest. The transform looks up the preceding retained decision from that same episode and uses the action the student actually took. Gaps in the screen leave the prompt unchanged. Sampling order and teacher targets are preserved.

Pair models trained on this view with `--previous-choice` in the colocated Act 1 collector. This flag is opt-in. Measure the effect on matched games before using the view in a full-game study.
