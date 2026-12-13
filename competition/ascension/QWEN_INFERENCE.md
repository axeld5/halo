# Qwen3 compact action inference

Use the same compact prompts and legal menus for the base and the adapter. Each call accepts one to four aligned requests and keeps singleton forward shapes. Here `prompts` is a list of message lists and `menus` contains the corresponding lists of integer action IDs.

```python
from spire_halo.infra.game_greedy import greedy_actions
from spire_halo.policies.hf_backend import HFPolicyBackend

backend = HFPolicyBackend(
    "Qwen/Qwen3-0.6B", mode="compact", constrain_legal_actions=True,
    device_map="cuda", adapter_path=None,  # or a trained LoRA directory
)
reference = greedy_actions(backend, prompts, menus, variant="prefix")
candidate = greedy_actions(backend, prompts, menus, variant="selective")
assert candidate == reference
```

For single-token menus the candidate projects the final hidden state onto only the legal output rows. The reference computes the full last-token projection. Both use constrained prefix decoding when a reply spans multiple tokens. Selective projection requires a plain linear output head. LoRA on attention is supported. Reduced-precision rounding can change close decisions, so compare paired actions on development data for each checkpoint and device before timing it.

For the verified Qwen3-0.6B template, constrained generation and distillation request `enable_thinking=False`. This places the empty thinking block in the prompt so supervision starts on the action. Unconstrained generation retains the tokenizer default. An explicit `chat_template_kwargs` setting takes precedence.

Run the checkpoint-free CPU checks with `python -m pytest -q spire_halo/tests/test_qwen_boundary.py spire_halo/tests/test_game_greedy.py`. These checks establish behavior on tiny models. GPU throughput and trained policy quality require separate measurements.
