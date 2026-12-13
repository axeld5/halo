# Short actions with a frozen Inkling teacher

Measure one Halo teacher-distillation update on 2,048 tokens. Seed 42
generates six synthetic turn histories and four possible attacks per
history. The strongest attack determines the supervised action ID.
Only that digit and Inkling's end-of-message and end-of-sampling tokens
carry labels. This workload models a long masked context followed by
a short action. FineWeb lacks those labels. No development data enters
the benchmark. It measures training cost only.

## Run

Inside the matching Halo image, start in the candidate checkout with
one idle H200. Mount an unmodified checkout of
`f46dfdbb0bd1217101ed308fd449485d0602d01e` at /base. Give the
result file a fresh name on writable scratch storage.

```bash
HF_HUB_CACHE=/scratch/hub python competition/policy_benchmark/compare.py --base /base --output /scratch/policy.json
```

For one measurement, run `python competition/policy_benchmark/compare.py --print-command`
and execute the printed command from either checkout. The command passes
[measure.py](measure.py) through standard input. Each checkout supplies
its own Halo package. Model revisions and the row generator are in that file.

## Read the result

Each process loads two BF16 copies of
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9).
The teacher holds the frozen
[policy adapter](https://huggingface.co/axel-darmouni/ascension-inkling-kl512/tree/bb2999527eb7a96a9e73ee8c5eeca6df5f9466f6).
The student starts with fresh rank-16 LoRA on the nested attention
projections and relative position biases. It uses reentrant gradient
checkpointing, equal weights for forward KL and cross-entropy, and
AdamW at 0.0001. Each process takes one warm-up update followed by
five timed updates at batch size one.

The clock runs from gradient clearing through Halo's `compute_loss`,
backward and the optimizer update, with GPU synchronization at both ends.
Row preparation, model loading and gradient hashing are outside it.
Each process reports the mean seconds per timed step and the maximum
allocated CUDA bytes across those steps.

The comparison starts fresh processes in base/head, head/base, base/head
order. It retains all six traces and reports each side's median. It stops
on a change in GPU identity, input rows, initial or final adapter bytes,
loss, gradient norm or gradient bytes, including during warm-up.
