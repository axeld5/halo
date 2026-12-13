"""`OpenAICompatibleBackend`: a stdlib policy backend for any OpenAI-compatible `/chat/completions` server.

A batch is sent as concurrent requests on a thread pool the backend keeps, at most `max_concurrency` in flight (the
whole batch when None), and answered in input order.
"""

import functools
import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from spire_halo.policies.backends import GenerationResult, Messages, PolicyBackendError, resolve_legal_ids_batch

# Request fields `OpenAICompatibleBackend` sets itself; `extra_body` may not repeat one.
OPENAI_REQUEST_KEYS = frozenset({"model", "messages", "max_tokens", "temperature", "top_p", "seed"})


class OpenAICompatibleBackend:
    """A stdlib client for `<base_url>/chat/completions` (vLLM, SGLang, OpenRouter and other compatible servers).

    The key is `api_key`, else the `api_key_env` variable, else none is sent. `extra_body` adds request
    fields (`logprobs`, `chat_template_kwargs`, ...) and may not repeat one this client sets. With a `seed`, the
    backend's n-th request carries `seed + n`, so the samples of a GRPO group's identical prompts differ yet replay.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 60.0,
        extra_body: Mapping[str, Any] | None = None,
        max_concurrency: int | None = None,
        seed: int | None = None,
    ) -> None:
        extra = dict(extra_body or {})
        if repeated := sorted(OPENAI_REQUEST_KEYS & set(extra)):
            raise ValueError(f"extra_body repeats {repeated}, which the backend sets from its own arguments")
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError(f"max_concurrency must be at least 1 or None, got {max_concurrency}")
        if not timeout_s > 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout_s = timeout_s
        self.extra_body = extra
        self.max_concurrency = max_concurrency
        self.seed = seed
        self._api_key = api_key if api_key is not None else os.environ.get(api_key_env)
        self._sent = 0
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._executor_width = 0

    def generate(
        self,
        messages: Messages,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids: Sequence[int] | None = None,
    ) -> GenerationResult:
        """POST one chat completion and return its first choice; raises PolicyBackendError on any failure.

        `legal_action_ids` is not sent: the server decodes freely and `parse_action` judges the reply.
        """
        [seed] = self._reserve_seeds(1)
        return self._post(messages, seed, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)

    def generate_batch(
        self,
        messages_batch: Sequence[Messages],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        legal_action_ids_batch: Sequence[Sequence[int] | None] | None = None,
    ) -> list[GenerationResult]:
        """Send one request per prompt, concurrently, and return the replies in input order.

        Each request takes the next seed in input order. The first failed request raises its PolicyBackendError once
        the requests in flight have finished.
        """
        resolve_legal_ids_batch(messages_batch, legal_action_ids_batch)
        if not messages_batch:
            return []
        post = functools.partial(self._post, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        width = min(self.max_concurrency or len(messages_batch), len(messages_batch))
        seeds = self._reserve_seeds(len(messages_batch))
        pool = self._pool(width)
        futures = [pool.submit(post, messages, seed) for messages, seed in zip(messages_batch, seeds, strict=True)]
        wait(futures)
        return [future.result() for future in futures]

    def unload(self) -> None:
        """Do nothing: the server owns the weights it serves."""

    def load_adapter(self, adapter_path: Path | str) -> None:
        """Always raises NotImplementedError: the server owns the weights it serves."""
        raise NotImplementedError(
            f"an OpenAI-compatible server owns its weights; load {adapter_path} on the server "
            "(e.g. vLLM's --lora-modules) and name it as `model`"
        )

    def _reserve_seeds(self, count: int) -> list[int | None]:
        with self._lock:
            first, self._sent = self._sent, self._sent + count
        return [None if self.seed is None else self.seed + first + index for index in range(count)]

    def _pool(self, width: int) -> ThreadPoolExecutor:
        """The request pool, grown to `width` threads; it never holds more than `max_concurrency`."""
        with self._lock:
            if self._executor is None or self._executor_width < width:
                if self._executor is not None:
                    self._executor.shutdown(wait=False)
                self._executor = ThreadPoolExecutor(max_workers=width, thread_name_prefix="openai-request")
                self._executor_width = width
            return self._executor

    def _post(
        self, messages: Messages, seed: int | None, *, max_new_tokens: int, temperature: float, top_p: float
    ) -> GenerationResult:
        body = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            **({} if seed is None else {"seed": seed}),
            **self.extra_body,
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise PolicyBackendError(f"{self.url} answered HTTP {error.code}: {detail}") from error
        except (OSError, http.client.HTTPException) as error:
            raise PolicyBackendError(f"could not reach {self.url} or read its reply: {error!r}") from error
        except ValueError as error:
            raise PolicyBackendError(f"{self.url} sent a body that is not JSON: {error}") from error
        latency_s = time.perf_counter() - start
        try:
            choice = payload["choices"][0]
            text = choice["message"].get("content") or ""
            usage = payload.get("usage") or {}
            prompt_tokens, completion_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
            content_logprobs = (choice.get("logprobs") or {}).get("content")
            logprobs = tuple(float(token["logprob"]) for token in content_logprobs) if content_logprobs else None
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            raise PolicyBackendError(
                f"{self.url} sent no choices[0].message, or malformed usage or logprobs: {str(payload)[:500]}"
            ) from error
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=latency_s,
            logprobs=logprobs,
        )
