# Short game decisions with a frozen Gemma teacher

Measure Halo teacher distillation on 2,048-token histories of a four-card score game. Each row asks for the index of the highest scoring card. Only the index, turn marker and newline carry labels. FineWeb lacks these short supervised decisions. The benchmark measures training cost only.

The student and teacher load [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37). The teacher also loads the frozen [Ascension policy adapter](https://huggingface.co/axel-darmouni/ascension-gemma-e2b-180k/tree/e51e12b048cedc6308e6a7a4a5095cc3f09ec1f9). The generated rows use no gameplay traces. The causal shift leaves 2,047 positions. Three complete 512-row chunks have no labels, so the loss can skip them while keeping the final 511 positions together.

## Run

Inside the matching Halo image, start in the candidate checkout with one idle GPU. Mount an unmodified checkout of `f46dfdbb0bd1217101ed308fd449485d0602d01e` at `/base`. Give the result file a fresh name on writable scratch storage.

```bash
HF_HUB_CACHE=/scratch/hub python competition/policy_benchmark/compare.py --base /base --output /scratch/policy.json
```

For one measurement, run `python competition/policy_benchmark/compare.py --print-command` and execute the printed command from either checkout. The command passes [measure.py](measure.py) through standard input. Each checkout supplies its own Halo package. Model revisions and the row generator are in that file.

## Read the result

Each process loads both BF16 models with eager attention. The student starts with fresh rank-16 LoRA on the same 100 text attention projections as the teacher. Each process takes one warm-up update followed by five timed updates. Seed 42 fixes the rows and adapter initialization. Each update uses one example, equal weights for forward KL and cross-entropy, and AdamW at 0.0001.

The clock runs from gradient clearing through Halo's `compute_loss`, backward and the optimizer update, with GPU synchronization at both ends. Row preparation, model loading and gradient hashing are outside it. Each process reports the mean seconds per timed step and the maximum allocated CUDA bytes across those steps.

The comparison starts fresh processes in base/head, head/base, base/head order. It retains all six traces and reports each side's median. It stops on a change in GPU identity, input rows, initial or final adapter bytes, loss, gradient norm or gradient bytes, including during warm-up.
