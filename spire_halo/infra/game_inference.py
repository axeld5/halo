"""One private H100, with a fresh backend whenever the policy changes."""

import os
from pathlib import Path
from time import perf_counter

import modal

from spire_halo.infra.game_transport import digest
from spire_halo.infra.gemma_pilot import image, volume
from spire_halo.policies.hf_chat import GEMMA_E2B

app = modal.App("ascension-gameplay")
ADAPTERS = {"base": None, "sft": "ce-fc-01M9MXDJJFFSPT3ERJTFEF581N", "kl": "kl-fc-01M9MXHZEKKRE99QRHM3QBWS7M"}


def hashes(root):
    return {f"adapter/{p.name}": digest(p) for p in (root / "adapter").iterdir() if p.is_file()}


@app.cls(
    image=image,
    env={"HF_HUB_OFFLINE": "1"},
    volumes={"/runs": volume},
    gpu="H100",
    max_containers=1,
    scaledown_window=60,
    timeout=150,
    retries=0,
)
class Inference:
    backend = None
    current = None
    loaded_hashes = None

    @modal.method()
    def choose(self, arm, expected, event, *, decoder="reference", profile=False):
        start = perf_counter()
        cold = self.current != arm
        from spire_halo.policies.hf_backend import HFPolicyBackend  # noqa: PLC0415

        if decoder not in ("reference", "prefix"):
            raise ValueError("unsupported gameplay decoder")
        if self.current == arm and expected != self.loaded_hashes:
            raise ValueError("remote adapter mismatch")
        if self.current != arm:
            if arm in ADAPTERS:
                run = ADAPTERS[arm]
            else:
                from spire_halo.infra.scale_gameplay import adapter_run  # noqa: PLC0415

                run = adapter_run(arm)
            root = Path("/runs") / run if run else None
            actual = hashes(root) if root else {}
            if (root and not actual) or actual != expected:
                raise ValueError("remote adapter mismatch")
            if self.backend:
                self.backend.unload()
                self.backend = self.current = self.loaded_hashes = None
            self.backend = HFPolicyBackend(
                GEMMA_E2B,
                adapter_path=root / "adapter" if root else None,
                device_map="cuda",
                mode="compact",
                constrain_legal_actions=True,
                seed=42,
            )
            self.current = arm
            self.loaded_hashes = actual
        # Keep one RPC per round but preserve singleton decoding across changing game cohorts.
        ready = perf_counter()
        if decoder == "prefix":
            from spire_halo.infra.game_greedy import prefix_round  # noqa: PLC0415

            texts = prefix_round(self.backend, event["prompts"], event["legal"])
        else:
            texts = []
            for prompt, legal in zip(event["prompts"], event["legal"], strict=True):
                (result,) = self.backend.generate_batch([prompt], legal_action_ids_batch=[legal], temperature=0)
                texts.append(result.text)
        reply = {"request": event["request"], "texts": texts}
        if profile:
            reply["worker"] = {
                "region": os.environ.get("MODAL_REGION"),
                "new_backend": cold,
                "setup_s": ready - start,
                "decode_s": perf_counter() - ready,
            }
        return reply
