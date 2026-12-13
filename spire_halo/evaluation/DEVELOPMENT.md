# Paired A10 development comparisons

Freeze the training objective, epoch budget and call IDs before looking at outcomes.
Use the same 25 development roots for every arm. For the primary comparison alone run

```sh
python3 -m spire_halo.evaluation.development_pairs \
  --pair sampling "$BALANCED/runs.json" "$EARLY/runs.json"
```

All effects are candidate minus reference. These are the fixed names and ordered views.

| Name | Reference | Candidate | Question |
|---|---|---|---|
| sampling | matched_balanced_natural_22437 | matched_early_f1_8_22437 | Primary effect of early sampling at matched root quotas |
| balance | matched_natural_22437 | matched_balanced_natural_22437 | Secondary effect of balancing roots |
| recipe | matched_natural_22437 | matched_early_f1_8_22437 | Total recipe change |

Add each available contrast with another `--pair`. Scale runs must agree on plan,
version, training commit, objective and epochs. Calls must differ between views.
A separate natural systems check cannot substitute for a matched natural run.
Use `--base-pair early_base "$BASE/runs.json" "$EARLY/runs.json"` for a descriptive
comparison against an unadapted model. The adapter path and exported fields are
checked for consistency. Verify checkpoints, data hashes, actual root quotas and
runtime settings independently before interpreting a contrast.

Act 1 clearance is primary. Apply Holm at familywise 0.05 to the three two-sided
exact McNemar tests, retaining p=1 for unavailable or all-tied contrasts in the
adjustment. Leave unavailable effects unreported. Base comparisons are outside
this family. Do not select among losses, epochs or repeated looks by these p-values.
Floor 9 survival, mean floor and invalid decisions are secondary diagnostics.
The 95% intervals resample paired roots 10,000 times with seed 42. They are
marginal and conditional on the trained checkpoints. Zero discordance gives a
degenerate bootstrap interval and cannot establish equality. The one-sided upper
bound assumes independent representative roots. Reused development roots are
for tuning. Confirmation requires untouched data after selection is frozen.

Retain invalid policy terminations as nonclears with a positive invalid-action
count. Missing games, ambiguous outcomes, infrastructure errors, stuck games
or truncations halt comparison. The lower-level `paired_runs.compare` computes
descriptive statistics for arbitrary seed panels. Use `development_pairs` for
model selection and provenance enforcement.
