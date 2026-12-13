# Skipping masked prompts in GPT-OSS 20B teacher distillation

`opt-gpt-oss` · `other` · `openai/gpt-oss-20b` · Public branch [`submission/opt-gpt-oss`](https://github.com/axeld5/halo/tree/submission/opt-gpt-oss)

On one H200, median time per update went from 0.6525045932000012 to 0.6001910414000576 seconds. The workload trains fresh attention LoRA on generated four-route cost decisions. The teacher uses the frozen `axel-darmouni/ascension-gptoss-kl512` adapter on the same base. Only the action ID and end token carry labels in each 2048-token row. Three processes per side each run one warm-up update and five timed updates at batch size one. Every loss, gradient digest and final adapter digest matched.

Both models still score the complete sequence. Halo finds the first shifted label used by any row and slices both logits tensors at the start of the chunk containing that label. Earlier fully masked chunks are skipped. It pads only the per-token losses and optional gate before pooling, preserving the original reduction order.

Run in the Halo image from this checkout with an unmodified `f46dfdbb0bd1217101ed308fd449485d0602d01e` tree mounted at `/base`. Use a fresh output path.

```bash
python competition/policy_benchmark/compare.py --base /base --output /scratch/policy.json
```

The manifest embeds the command for a single checkout. [Logs](policy_logs/policy.json) and [writeup](https://huggingface.co/spaces/axel-darmouni/ascension-policy-gptoss) cover the comparison. We used Halo, the public GPT-OSS 20B checkpoint and our teacher adapter. One scalar read synchronizes the device for each batch. Dense supervision has no shared prefix to skip. The chunked and cross-tokenizer paths are unchanged.

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
