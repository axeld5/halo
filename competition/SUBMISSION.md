# Skipping masked prompts in Halo teacher distillation

`opt-hf` · `other` · `Qwen/Qwen3-0.6B` · Public branch [`submission/opt-hf`](https://github.com/axeld5/halo/tree/submission/opt-hf)

On one H200, median time per update went from 0.2647486834000006 to 0.1962547107999967 seconds. The workload trains attention LoRA from Qwen3-1.7B on a generated routing task. Only the action and end token carry labels in each 4096-token row. Three processes per side each run one warm-up update and five timed updates at batch size one. Every loss, gradient digest and final adapter digest matched.

Both models still score the complete sequence. Halo finds the first shifted label used by any row and slices both logits tensors at the start of the chunk containing that label. Earlier fully masked chunks are skipped. It pads only the per-token losses and optional gate before pooling, preserving the original reduction order.

Run in the Halo image from this checkout with an unmodified `f46dfdbb0bd1217101ed308fd449485d0602d01e` tree mounted at `/base`. Use a fresh output path.

```bash
python competition/policy_benchmark/compare.py --base /base --output /scratch/policy.json
```

The manifest embeds the command tested from both checkouts. [Logs](policy_logs/policy.json) and [writeup](https://huggingface.co/spaces/axel-darmouni/ascension-policy) cover the comparison. We used Halo and both public Qwen3 checkpoints. One scalar read synchronizes the device for each batch. Dense supervision has no shared prefix to skip. The chunked and cross-tokenizer paths are unchanged.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
