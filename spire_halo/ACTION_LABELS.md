# Compact action labels v1

Opt into this codec for both training and constrained HF inference with the same adapter. The ordinary decimal policy and trainer remain available. Record `compact-labels-v1` with the adapter, converted file hash and gameplay protocol. Keep the original decimal archive for replay and leakage screening.

## Prepare a training archive

```sh
python -m spire_halo.scripts.label_rows train_kl_distill.jsonl labelled.jsonl
python -m spire_halo.scripts.label_rows labelled.jsonl restored.jsonl --reverse
```

The converter accepts compact full-run KL/GRPO or SFT records, including health summaries. It requires a new output path and publishes only a complete file. It keeps numeric IDs, metadata, reward order, hand slots, enemy indices and action descriptions unchanged. Only the model-facing menu prefixes, system instruction and assistant answers change for widths 11 through 36. Labels are 0–9 and A–Z. Wider menus retain decimal answers and may still need multiple tokens. Restoration preserves JSON values. Whitespace between JSON fields may differ.

For an already converted archive, use the standard KL target builder. For decimal rows in memory, use `spire_halo.policies.compact_labels.build_label_targets(rows, tokenizer, max_prompt_length=4096)` instead. It rejects a hard fallback on menus of up to 36 choices. Both paths use the existing teacher distribution and Halo trainer. Keep evaluation archives numeric.

## Gameplay and offline evaluation

```python
from spire_halo.policies.compact_labels import CompactLabelBackend
from spire_halo.policies.hf_chat import GEMMA_E2B

backend = CompactLabelBackend(
    GEMMA_E2B, adapter_path=adapter, mode="compact", constrain_legal_actions=True
)
```

Pass this backend to the usual compact policy. Send decimal prompts and ordered legal IDs from zero. The backend renders the model menu, constrains generation, and restores numeric text before parsing. Reported token IDs describe the actual generated labels. Action log probabilities remain keyed by engine ID. Keep the standard gameplay service on its original backend until a matching label adapter is explicitly selected.
