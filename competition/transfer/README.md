# Ascension · thinkingmachines/Inkling-2-Mini

White Circle Halo Competition · ft-inkling · Team lead: @axeld5

Checkpoint 1750 after 14,000 decisions of a scheduled 60,000. Keep the 7,500-step learning-rate horizon and use checkpoints/checkpoint-1750.

The [recipe](release.json) pins the model, public split, portable adapter and training arguments. Run from the checkout root inside Halo 1.3.1 on one H200. Choose scratch outside the checkout with enough free space for the training checkpoints.

```bash
python -m competition.transfer.run eval
python -m competition.transfer.run train --scratch /scratch
```

The first command scores the public adapter. The second trains from the pinned base. The runner prints its temporary directory. Evaluation uses legal constrained greedy action IDs over compact Ironclad observations. Full-vocabulary soft-target training falls back to hard labels for unsupported menus. [Measurements](results.json) are repeated reloads on the same development positions. [Data reconstruction](DATA.md) checks both files against their SHA-256 digests.

[Public adapter](https://huggingface.co/axel-darmouni/ascension-inkling-kl60k-step1750) · [Dataset](https://huggingface.co/datasets/axel-darmouni/ascension-transfer-60k) · [Report](https://huggingface.co/spaces/axel-darmouni/ascension-transfer)
