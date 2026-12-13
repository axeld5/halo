"""Instrument the existing greedy decoder on an already provisioned GPU, without launching a service."""

from collections import Counter
from time import perf_counter

from spire_halo.policies.batch_decoding import find_single_token_replies
from spire_halo.policies.hf_backend import HFPolicyBackend


def scores(tokens, legal, logits):
    pairs = sorted(zip(tokens, legal, logits, strict=True), key=lambda x: (-x[2], x[0]))
    return {"logits": {a: v for _, a, v in pairs}, "margin": pairs[0][2] - pairs[1][2] if len(pairs) > 1 else None}


class ProfileBackend(HFPolicyBackend):
    """Time synchronized phases and retain legal logits for single-token menus only."""

    def measure(self, prompts, menus):
        import torch  # noqa: PLC0415

        self.times = Counter()
        self.tokens = self.logits = None
        self.sync = torch.cuda.synchronize
        self.sync()
        self.start = perf_counter()
        handle = self._model.register_forward_hook(self._forward)
        try:
            replies = self.generate_batch(prompts, legal_action_ids_batch=menus, temperature=0)
            self._mark("score_and_decode" if self.tokens else "generation_and_decode")
        finally:
            handle.remove()
        diagnostics = [None] * len(menus)
        if self.tokens:
            if self.logits is None:
                raise RuntimeError("missing forward logits")
            diagnostics = [
                scores(tokens, ids, row[list(tokens)].float().tolist())
                for row, tokens, ids in zip(self.logits, self.tokens, menus, strict=True)
            ]
            self.logits = None
        return [r.text for r in replies], diagnostics, self.times

    def _mark(self, name):
        self.sync()
        now = perf_counter()
        self.times[name] += now - self.start
        self.start = now

    def _legal_reply_ids(self, prompts, legal_batch, eos_token_ids):
        self._mark("tokenize_and_setup")
        replies = super()._legal_reply_ids(prompts, legal_batch, eos_token_ids)
        self.tokens = find_single_token_replies(replies)
        self._mark("legal_encoding")
        return replies

    def _left_pad(self, prompts, eos_token_ids):
        padded = super()._left_pad(prompts, eos_token_ids)
        self._mark("pad_and_transfer")
        return padded

    def _forward(self, module, args, output):
        if self.tokens:
            self.logits = output.logits[:, -1].detach()
            self._mark("prefill_with_position_ids")


def _measure_layout(backend, groups, joint, compare):
    times = Counter()
    diagnostics = []

    def choose(prompts, menus):
        texts = []
        width = len(prompts) if joint else 1
        for i in range(0, len(prompts), width):
            batch, stats, elapsed = backend.measure(prompts[i : i + width], menus[i : i + width])
            times.update(elapsed)
            texts.extend(batch)
            diagnostics.extend(stats)
        return texts

    differences = compare(groups, choose)
    rows = [r for g in groups for r in g]
    by_key = {r.key: s for r, s in zip(rows, diagnostics, strict=True)}
    return differences, by_key, times


def profile(backend, plans, compare, watch):
    import torch  # noqa: PLC0415

    start = perf_counter()
    backend.load()
    torch.cuda.synchronize()
    result = {"load_s": perf_counter() - start, "layouts": {}}
    baseline = {}
    for name, groups in plans.items():
        for joint in (False, True):
            differences, by_key, times = _measure_layout(backend, groups, joint, compare)
            if not joint:
                baseline = by_key
            for diff in differences:
                diff["singleton"] = baseline[diff["key"]]
                diff["observed"] = by_key[diff["key"]]
            result["layouts"][name + ("_joint" if joint else "_singleton")] = {
                "seconds": times,
                "differences": differences,
                "watched": [{"key": k, "scores": v} for k, v in by_key.items() if k in watch],
                "decisions": len(by_key),
                "generation_rows": sum(v is None for v in by_key.values()),
            }
    return result
