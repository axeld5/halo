"""Experimental action-only decoding for the fixed, greedy compact gameplay policy."""

import inspect
from collections import defaultdict
from dataclasses import dataclass

import torch

from spire_halo.policies.batch_decoding import _NEUTRAL_LOGITS_PROCESSING, find_single_token_replies
from spire_halo.policies.hf_chat import encode_prompts
from spire_halo.policies.parsing import render_action_reply


@dataclass
class Menu:
    """Token branches include every legal EOS at a complete but still ambiguous prefix."""

    branches: dict
    forced: dict

    @classmethod
    def compile(cls, replies, actions, eos):
        branches = defaultdict(set)
        candidates = defaultdict(list)
        for reply, action in zip(replies, actions, strict=True):
            if not reply or set(reply).intersection(eos):
                raise ValueError("empty reply or embedded EOS")
            prefix = ()
            for token in reply:
                branches[prefix].add(token)
                candidates[prefix].append(action)
                prefix += (token,)
            if branches[prefix].intersection(eos):
                raise ValueError("duplicate token sequence")
            branches[prefix].update(eos)
            candidates[prefix].append(action)
            for token in eos:
                candidates[(*prefix, token)].append(action)
        return cls(
            {p: sorted(v) for p, v in branches.items()}, {p: v[0] for p, v in candidates.items() if len(v) == 1}
        )


def _until_decided(backend, prompt, replies, actions, eos):
    from transformers import GenerationConfig, GenerationMixin, StoppingCriteriaList  # noqa: PLC0415

    menu = Menu.compile(replies, actions, eos)
    if () in menu.forced:
        return menu.forced[()]
    ids, mask, pad = backend._left_pad([prompt], eos)
    start = ids.shape[1]

    ambiguous = None

    def allowed(batch_id, row):
        nonlocal ambiguous
        prefix = tuple(row[start:].tolist())
        choices = menu.branches[prefix]
        # With one greedy sequence this is the only branch the next stop check can see.
        ambiguous = [token for token in choices if (*prefix, token) not in menu.forced]
        return choices

    def decided(input_ids, scores, **kwargs):
        if ambiguous is None:
            raise RuntimeError("expected prefix mask before stopping check")
        last = input_ids[:, -1]
        if not ambiguous:
            return torch.ones_like(last, dtype=torch.bool)
        done = last != ambiguous[0]
        for token in ambiguous[1:]:
            done &= last != token
        return done

    options = {}
    if "use_model_defaults" in inspect.signature(GenerationMixin.generate).parameters:
        options["use_model_defaults"] = False
    generated = backend._model.generate(
        input_ids=ids,
        attention_mask=mask,
        generation_config=GenerationConfig(
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            return_dict_in_generate=False,
            output_scores=False,
            max_new_tokens=max(map(len, replies)) + 1,
            eos_token_id=sorted(eos),
            pad_token_id=pad,
            **_NEUTRAL_LOGITS_PROCESSING,
        ),
        **options,
        prefix_allowed_tokens_fn=allowed,
        stopping_criteria=StoppingCriteriaList([decided]),
    )
    return menu.forced[tuple(generated[0, start:].tolist())]


def _selected_logits(model, inputs, tokens):
    from transformers import (  # noqa: PLC0415
        Gemma4ForConditionalGeneration,
        Inkling2ForConditionalGeneration,
        Inkling2LoopForConditionalGeneration,
        InklingForConditionalGeneration,
        Qwen3ForCausalLM,
    )

    base = model
    if hasattr(model, "peft_config"):
        if any(config.peft_type != "LORA" for config in model.peft_config.values()):
            raise ValueError("selective projection requires plain LoRA")
        base = model.get_base_model()
    inkling2 = (Inkling2ForConditionalGeneration, Inkling2LoopForConditionalGeneration)
    inkling = (InklingForConditionalGeneration, *inkling2)
    if type(base) not in (Gemma4ForConditionalGeneration, Qwen3ForCausalLM, *inkling):
        raise ValueError("selective projection requires Gemma 4, Qwen3 or Inkling")
    if type(base.lm_head) is not torch.nn.Linear:
        raise ValueError("unsupported output head")
    head = base.lm_head
    if head.bias is not None or head._forward_hooks or head._forward_pre_hooks:
        raise ValueError("unsupported output head")
    weight = head.weight
    if type(base) is not Gemma4ForConditionalGeneration:
        # Qwen3 and Inkling slice positions in the outer model.
        inputs = {k: v for k, v in inputs.items() if k != "logits_to_keep"}
    if type(base) in inkling:
        weight = weight[: base.config.text_config.unpadded_vocab_size]
    # Singleton rows never contain padding. Inkling 2 checks an explicit mask
    # with a device reduction and a Python branch before its short convolutions.
    if type(base) not in inkling2:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    hidden = base.model(**inputs, return_dict=True).last_hidden_state[:, -1:]
    if type(base) is InklingForConditionalGeneration:
        hidden = hidden / base.config.text_config.logits_mup_width_multiplier
    logits = torch.nn.functional.linear(hidden, weight.index_select(0, tokens))
    if type(base) in inkling2:
        return base.logit_softcap(logits.float())[0, 0]
    if type(base) in (InklingForConditionalGeneration, Qwen3ForCausalLM):
        return logits[0, 0].float()
    cap = base.config.get_text_config().final_logit_softcapping
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits[0, 0].float()


def _one_token(model, ids, tokens, selective):
    ids = ids[None, :]
    inputs = {
        "input_ids": ids,
        "position_ids": torch.arange(ids.shape[1], device=ids.device)[None, :],
        "logits_to_keep": 1,
        "use_cache": False,
    }
    if selective:
        return _selected_logits(model, inputs, tokens)
    return model(**inputs, attention_mask=torch.ones_like(ids)).logits[0, -1].index_select(0, tokens).float()


def prefix_round(backend, prompts, menus):
    """Split an eight-game round into supported chunks without changing forward shapes."""
    if len(prompts) != len(menus) or not 1 <= len(prompts) <= 8:
        raise ValueError("invalid gameplay round")
    texts = []
    for start in range(0, len(prompts), 4):
        texts.extend(greedy_actions(backend, prompts[start : start + 4], menus[start : start + 4], variant="prefix"))
    return texts


@torch.inference_mode()
def greedy_actions(backend, prompts, menus, *, variant):
    """Return compact action texts in request order. Keep singleton forward shapes for every variant."""
    if variant not in ("greedy", "prefix", "selective"):
        raise ValueError("unknown variant")
    if backend.mode != "compact" or not backend.constrain_legal_actions:
        raise ValueError("expected constrained compact backend")
    if not 1 <= len(prompts) <= 4 or len(prompts) != len(menus):
        raise ValueError("expected one to four aligned prompts and menus")
    if any(not ids or len(ids) != len(set(ids)) for ids in menus):
        raise ValueError("expected nonempty unique legal IDs")
    backend.load()
    model = backend._model
    if model.training:
        raise ValueError("expected eval model")
    encoded = encode_prompts(backend._tokenizer, prompts, backend.chat_template_kwargs, action_reply=True)
    eos = backend._eos_token_ids()
    replies = backend._legal_reply_ids(encoded, menus, eos)
    texts = [None] * len(prompts)
    singles = []
    packed = []
    for i, (prompt, options, actions) in enumerate(zip(encoded, replies, menus, strict=True)):
        tokens = find_single_token_replies([options])
        if tokens is None:
            if variant == "greedy":
                texts[i] = backend.generate(prompts[i], legal_action_ids=actions, temperature=0).text
            else:
                choice = _until_decided(backend, prompt, options, actions, eos)
                texts[i] = render_action_reply(choice, mode="compact")
            continue
        # The full vocabulary argmax breaks ties by lowest token ID.
        pairs = sorted(zip(tokens[0], actions, strict=True))
        packed.extend(prompt.input_ids)
        packed.extend(t for t, _ in pairs)
        singles.append((i, len(prompt.input_ids), pairs))
    if singles:
        # Send all ragged inputs before launching forwards. Read winners only once.
        data = torch.tensor(packed, device=model.device, dtype=torch.long)
        offset = 0
        winners = []
        for _, length, pairs in singles:
            end = offset + length
            next_offset = end + len(pairs)
            logits = _one_token(model, data[offset:end], data[end:next_offset], variant == "selective")
            winners.append(logits.argmax())
            offset = next_offset
        for (i, _, pairs), index in zip(singles, torch.stack(winners).tolist(), strict=True):
            texts[i] = render_action_reply(pairs[index][1], mode="compact")
    return texts
