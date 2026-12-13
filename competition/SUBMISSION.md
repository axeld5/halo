# Sharing frozen experts during GPT-OSS 20B teacher distillation

`opt-gpt-oss` · `other` · `openai/gpt-oss-20b` · Public branch [`submission/opt-gpt-oss`](https://github.com/axeld5/halo/tree/submission/opt-gpt-oss)

On one H200, median peak allocation during timed updates went from 113,883,707,392 to 73,183,496,192 bytes. Median step time went from 0.6509185067999965 to 0.599462638 seconds per update. Both models must fit during loading. The measured peak covers allocated CUDA tensor memory during timed training updates after setup and warm-up. It excludes the load peak, allocator reserves and device-wide usage.

The benchmark passes an explicit student LoraConfig and a frozen PEFT teacher of the same family. For this single-device adapter-only setup, Halo compares the frozen three-dimensional BF16 gate/up and down projection weights after placement. Byte-identical pairs share storage through separate parameters. Adapters, router weights, routing logic and forward passes remain independent. Both models still score the complete sequence. Halo skips only fully masked leading loss chunks. The first supervised chunk retains its original shape. Padding the per-token terms with zeros before pooling preserves the reduction order.

The workload trains fresh attention LoRA against the frozen `axel-darmouni/ascension-gptoss-kl512` adapter on generated four-route cost decisions. All losses, trainable gradient hashes and final adapter hashes matched across three launches per side.

Use the Halo image from this checkout with an unmodified `f46dfdbb0bd1217101ed308fd449485d0602d01e` tree mounted at `/base`. Choose a fresh output file.

```bash
python competition/policy_benchmark/compare.py --base /base --output /scratch/policy.json
```

The manifest embeds the single-checkout command. [Current traces](policy_logs/policy.json), [earlier masked-chunk comparison](https://github.com/axeld5/halo/tree/80349d46bfa73b1ea7d4f8f49e77d6afb5cf59fb/competition/policy_logs) and [writeup](https://huggingface.co/spaces/axel-darmouni/ascension-policy-gptoss).

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
