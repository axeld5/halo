# Sharing frozen experts during Inkling 2 Mini teacher distillation

`opt-inkling` · `other` · `thinkingmachines/Inkling-2-Mini` · Public branch [`submission/opt-inkling`](https://github.com/axeld5/halo/tree/submission/opt-inkling)

On one H200, median peak allocation during timed updates went from 119,193,829,888 to 69,745,827,840 bytes. Median step time went from 3.402417380399993 to 3.3595053042000016 seconds per update. Both models must fit during loading. The measured peak covers allocated CUDA tensor memory during timed training updates after setup and warm-up. It excludes the load peak, allocator reserves and device-wide usage.

The benchmark passes an explicit student LoraConfig and a frozen PEFT teacher of the same family. For this single-device adapter-only setup, Halo compares the frozen three-dimensional BF16 gate/up and down projection weights after placement. Byte-identical pairs share storage through separate parameters. Adapters, router weights, routing logic and forward passes remain independent. Both models still score the complete sequence. Halo skips only fully masked leading loss chunks. The first supervised chunk retains its original shape. Padding the per-token terms with zeros before pooling preserves the reduction order.

The workload trains fresh attention LoRA against the frozen `axel-darmouni/ascension-inkling-kl512` adapter on generated game decisions with four candidate attacks. All losses, trainable gradient hashes and final adapter hashes matched across three launches per side.

Use the Halo image from this checkout with an unmodified `f46dfdbb0bd1217101ed308fd449485d0602d01e` tree mounted at `/base`. Choose a fresh output file.

```bash
python competition/policy_benchmark/compare.py --base /base --output /scratch/policy.json
```

The manifest embeds the single-checkout command. [Current traces](policy_logs/policy.json), [earlier masked-chunk comparison](https://github.com/axeld5/halo/tree/f920a64fbe5d84ca83845f79e4ba9af5d5fc32ec/competition/policy_logs) and [writeup](https://huggingface.co/spaces/axel-darmouni/ascension-policy-inkling).

## Acknowledgment

- Rules read and accepted by: @axeld5, 2026-12-11
