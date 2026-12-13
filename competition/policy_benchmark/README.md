# Short decisions with a frozen teacher

Measure one Halo teacher-distillation update on 2,048 tokens, of which only a route number and its end token carry labels. The teacher and student each load [GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee). The teacher also loads the frozen [Ascension policy adapter](https://huggingface.co/axel-darmouni/ascension-gptoss-kl512/tree/e566d2a7b7e994b5d6a6c8ce108a50e5993afa56). Each row gives the costs of four routes after a long history and asks for the cheapest one. This reproduces the completion mask of a short policy decision. FineWeb has no such labels. This benchmark measures training cost only.

The generator renders the complete turn with the Harmony template and fixes the system date to 2026-12-13. It trims the oldest costs until the row fits. The action follows the final channel marker. After the causal shift, the 2,047 positions include three fully masked 667-row chunks. The loss still scores the last 46 positions together.

## Run

Inside the matching Halo image, start in the candidate checkout with one idle GPU. Mount an unmodified checkout of `f46dfdbb0bd1217101ed308fd449485d0602d01e` at `/base`. Give the result file a fresh name on writable scratch storage.

```bash
HF_HUB_CACHE=/scratch/hub python competition/policy_benchmark/compare.py --base /base --output /scratch/policy.json
```

For one measurement, run `python competition/policy_benchmark/compare.py --print-command` and execute the printed command from either checkout. The command passes [measure.py](measure.py) through standard input. Each checkout supplies its own Halo package. Model revisions and the row generator are in that file.

## Read the result

Each process decodes the MXFP4 experts to BF16. Both models use grouped matrix multiplication for the experts and eager attention to preserve attention sinks. The student starts with fresh rank-16 LoRA on the four attention projections and takes one warm-up update followed by five timed updates. Seed 42 fixes the rows and adapter initialization. Each update uses one example, equal weights for forward KL and cross-entropy, and AdamW at 0.0001.

The clock runs from gradient clearing through Halo's `compute_loss`, backward and the optimizer update, with GPU synchronization at both ends. Row preparation, model loading and gradient hashing are outside it. Each process reports the mean seconds per timed step and the maximum allocated CUDA bytes across those steps.

The comparison starts fresh processes in base/head, head/base, base/head order. It retains all six traces and reports each side's median. It stops on a change in GPU identity, input rows, initial or final adapter bytes, loss, gradient norm or gradient bytes, including during warm-up.
