"""A transformers chat model's loading, and the prompt and reply token ids its policy decodes and trains on.

A prompt is the chat template with its generation prompt, tokenized without special tokens, behind the BOS the
tokenizer emits when the template renders none, as Halo's trainer adds it.
"""

import contextlib
import functools
import hashlib
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from spire_halo.policies.backends import Messages

# Pin the public model identifier so saved PEFT adapters remain portable across machines.
GEMMA_E2B = "google/gemma-4-E2B-it"
GEMMA_REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"

# Inkling-2-Mini fcd43a42 ignores add_generation_prompt. Only this verified
# chat template needs the explicit text-turn prefix for constrained actions.
_INKLING_TEMPLATE_SHA = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"
_INKLING_TEXT = "<|message_model|><|content_text|>"

# openai/gpt-oss-20b 6cee5e81 leaves the channel undecided at generation time.
_GPT_OSS_TEMPLATE_SHA = "a4c9919cbbd4acdd51ccffe22da049264b1b73e59055fa58811a99efbd7c8146"
_HARMONY_MESSAGE = "<|message|>"


# Each tokenizer's emitted BOS id (or None), probed once per tokenizer instance.
_emitted_bos_ids: weakref.WeakKeyDictionary[Any, int | None] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class EncodedPrompt:
    """A rendered prompt: its template text, that text's tokens, and the tokens the model reads (BOS first)."""

    text: str
    rendered_ids: tuple[int, ...]
    input_ids: tuple[int, ...]


def load_hf_chat_model(
    model_name_or_path: str, *, torch_dtype: str, device_map: str, pad_token: str | None = None
) -> tuple[Any, Any]:
    """Return (tokenizer, model), the model as `AutoModelForImageTextToText` when transformers maps the checkpoint's
    `model_type` to it, else `AutoModelForCausalLM`; `pad_token` fills a tokenizer that names none.

    Raises ValueError on a `torch_dtype` that is neither 'auto' nor a torch dtype name.
    """
    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES  # noqa: PLC0415

    dtype = "auto" if torch_dtype == "auto" else getattr(torch, torch_dtype, None)
    if not (dtype == "auto" or isinstance(dtype, torch.dtype)):
        raise ValueError(f"torch_dtype must be 'auto' or a torch dtype name like 'bfloat16', got {torch_dtype!r}")
    revision = {"revision": GEMMA_REVISION} if model_name_or_path == GEMMA_E2B else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **revision)
    if tokenizer.pad_token is None and pad_token is not None:
        tokenizer.pad_token = pad_token
    config = AutoConfig.from_pretrained(model_name_or_path, **revision)
    multimodal = config.model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    model_class = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    # Match Halo's whole-model loader for both LoRA training and evaluation. On GPU
    # the default packed GPT-OSS experts can run inference but cannot train.
    quant = getattr(config, "quantization_config", None)
    load_options = {}
    if config.model_type == "gpt_oss" and isinstance(quant, Mapping) and quant.get("quant_method") == "mxfp4":
        from transformers import Mxfp4Config  # noqa: PLC0415

        load_options["quantization_config"] = Mxfp4Config(dequantize=True)
    # `torch_dtype` rather than `dtype`: transformers 5 still reads it, and 4.x knows no other.
    return tokenizer, model_class.from_pretrained(
        model_name_or_path, torch_dtype=dtype, device_map=device_map, **revision, **load_options
    )


def find_emitted_bos_id(tokenizer: Any) -> int | None:
    """The BOS id the tokenizer prepends on encode (probed on "" once per tokenizer, as Halo does), else None."""
    if tokenizer in _emitted_bos_ids:
        return _emitted_bos_ids[tokenizer]
    bos = getattr(tokenizer, "bos_token_id", None)
    ids = list(tokenizer("", add_special_tokens=True)["input_ids"])
    emitted = bos if bos is not None and ids[:1] == [bos] else None
    # A tokenizer no weak reference can reach is probed again on every call.
    with contextlib.suppress(TypeError):
        _emitted_bos_ids[tokenizer] = emitted
    return emitted


def _template_digest(template: Any) -> str | None:
    return hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None


def encode_prompts(
    tokenizer: Any,
    messages_batch: Sequence[Messages],
    chat_template_kwargs: Mapping[str, Any] | None = None,
    *,
    action_reply: bool = False,
) -> list[EncodedPrompt]:
    """Render each prompt with the generation prompt and tokenize them all in one call, as the model reads them."""
    if not messages_batch:
        return []
    kwargs = dict(chat_template_kwargs or {})
    texts = [
        tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, **kwargs)
        for messages in messages_batch
    ]
    template = kwargs.get("chat_template", getattr(tokenizer, "chat_template", None))
    digest = _template_digest(template)
    if digest == _INKLING_TEMPLATE_SHA:
        for i, messages in enumerate(messages_batch):
            if messages and messages[-1]["role"] == "user" and not texts[i].endswith(_INKLING_TEXT):
                texts[i] += _INKLING_TEXT
    elif action_reply and digest == _GPT_OSS_TEMPLATE_SHA:
        for i, messages in enumerate(messages_batch):
            if messages and messages[-1]["role"] == "user":
                if not texts[i].endswith("<|start|>assistant"):
                    raise ValueError("Unexpected GPT-OSS generation prompt before the final channel")
                texts[i] += "<|channel|>final" + _HARMONY_MESSAGE
    bos = find_emitted_bos_id(tokenizer)
    encoded = []
    for text, ids in zip(texts, tokenizer(texts, add_special_tokens=False)["input_ids"], strict=True):
        rendered = tuple(ids)
        encoded.append(
            EncodedPrompt(text, rendered, (bos, *rendered) if bos is not None and rendered[:1] != (bos,) else rendered)
        )
    return encoded


def encode_prompt(
    tokenizer: Any,
    messages: Messages,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    *,
    action_reply: bool = False,
) -> EncodedPrompt:
    """`encode_prompts` of the one prompt."""
    return encode_prompts(tokenizer, [messages], chat_template_kwargs, action_reply=action_reply)[0]


def _split_continuation(full_ids: Sequence[int], prefix_ids: Sequence[int]) -> list[int] | None:
    width = len(prefix_ids)
    return list(full_ids[width:]) if tuple(full_ids[:width]) == tuple(prefix_ids) else None


def find_continuation_ids(tokenizer: Any, prompt: EncodedPrompt, text: str) -> list[int] | None:
    """The tokens `text` adds after `prompt`, or None when the tokenizer merges it into the prompt's last token."""
    full = tokenizer(prompt.text + text, add_special_tokens=False)["input_ids"]
    return _split_continuation(full, prompt.rendered_ids)


def _added_token_tail(
    prompt: EncodedPrompt, contents: Mapping[int, str], encode: Callable[[str], tuple[int, ...]]
) -> str | None:
    """The prompt's text from its last added token on, when it tokenizes alone into the prompt's last tokens."""
    ids = prompt.rendered_ids
    index = next((index for index in range(len(ids) - 1, -1, -1) if ids[index] in contents), None)
    start = -1 if index is None else prompt.text.rfind(contents[ids[index]])
    if start < 0:
        return None
    tail = prompt.text[start:]
    return tail if encode(tail) == ids[index:] else None


@functools.lru_cache(maxsize=256)
def _harmony_ids(tokenizer_ref: weakref.ReferenceType, text: str) -> tuple[int, ...]:
    """Reuse the exact marker + number encoding across turns without keeping a loaded tokenizer alive."""
    return tuple(tokenizer_ref()(text, add_special_tokens=False)["input_ids"])


def resolve_continuation_ids(
    tokenizer: Any, prompts: Sequence[EncodedPrompt], texts_batch: Sequence[Sequence[str]]
) -> list[list[list[int] | None]]:
    """`find_continuation_ids` of each of `texts_batch[i]` after `prompts[i]`, tokenizing only the prompt's tail.

    The tail runs from the prompt's last added token (a chat template's turn marker) and is tokenized once per unique
    tail and text; a prompt with no added token, or whose tail tokenizes otherwise alone, is tokenized whole per text.
    """
    added = getattr(tokenizer, "get_added_vocab", dict)()
    contents = {token_id: content for content, token_id in added.items()}
    harmony_ref = None
    if (
        added.get(_HARMONY_MESSAGE) == 200008
        and _template_digest(getattr(tokenizer, "chat_template", None)) == _GPT_OSS_TEMPLATE_SHA
    ):
        with contextlib.suppress(TypeError):
            ref = weakref.ref(tokenizer)
            hash(ref)
            harmony_ref = ref

    @functools.cache
    def encode(text: str) -> tuple[int, ...]:
        if harmony_ref is not None and text.startswith(_HARMONY_MESSAGE):
            suffix = text[len(_HARMONY_MESSAGE) :]
            if not suffix or (suffix.isascii() and suffix.isdecimal()):
                return _harmony_ids(harmony_ref, text)
        return tuple(tokenizer(text, add_special_tokens=False)["input_ids"])

    resolved = []
    for prompt, texts in zip(prompts, texts_batch, strict=True):
        tail = _added_token_tail(prompt, contents, encode)
        if tail is None:
            resolved.append([find_continuation_ids(tokenizer, prompt, text) for text in texts])
        else:
            # Added tokens are split out before anything else, so the text after the last one tokenizes as it does alone.
            resolved.append([_split_continuation(encode(tail + text), encode(tail)) for text in texts])
    return resolved
