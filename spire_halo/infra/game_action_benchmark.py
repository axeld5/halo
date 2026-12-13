"""Compare experimental action decoders against fresh singleton inference on private fixtures."""

import argparse
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch
import transformers

from spire_halo.infra.game_benchmark import action, layouts, load_fixture, pilot_history
from spire_halo.infra.game_greedy import _one_token, greedy_actions
from spire_halo.infra.game_profile import scores
from spire_halo.infra.game_transport import digest
from spire_halo.infra.gameplay import configs
from spire_halo.policies.batch_decoding import find_single_token_replies
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION, encode_prompts

VARIANTS = ("reference", "greedy", "prefix", "selective")


def _backend(tiny, adapter):
    options = {"mode": "compact", "constrain_legal_actions": True, "seed": 42}
    if not tiny:
        backend = HFPolicyBackend(GEMMA_E2B, adapter_path=adapter, device_map="cuda", **options)
        backend.load()
        return backend
    tokenizer = transformers.AutoTokenizer.from_pretrained(GEMMA_E2B, revision=GEMMA_REVISION, local_files_only=True)
    torch.manual_seed(42)
    config = transformers.Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )
    model = transformers.Gemma4ForConditionalGeneration(transformers.Gemma4Config(text_config=config)).eval()
    return HFPolicyBackend.from_loaded(model, tokenizer, model_name_or_path="random-tiny-gemma4", **options)


def _run(backend, group, variant):
    prompts = [r.prompt for r in group]
    menus = [r.legal for r in group]
    if variant == "reference":
        return [
            backend.generate(p, temperature=0, legal_action_ids=m).text for p, m in zip(prompts, menus, strict=True)
        ]
    return greedy_actions(backend, prompts, menus, variant=variant)


def _measure(backend, groups, variant, wide):
    actions = {}
    timings = []
    multi = []
    for group in groups:
        start = perf_counter()
        texts = _run(backend, group, variant)
        elapsed = perf_counter() - start
        timings.append(elapsed)
        if any(r.key in wide for r in group):
            multi.append(elapsed)
        for row, text in zip(group, texts, strict=True):
            if row.key in actions:
                raise ValueError("duplicate replay position")
            actions[row.key] = action(text, row.legal)
    total = sum(timings)
    return actions, {
        "seconds": total,
        "decisions_s": len(actions) / total,
        "group_p50_ms": median(timings) * 1000,
        "group_p95_ms": quantiles(timings, n=100)[94] * 1000 if len(timings) >= 100 else None,
        "multi_groups": len(multi),
        "multi_group_s": sum(multi),
    }


def differences(expected, observed):
    if expected.keys() != observed.keys():
        raise ValueError("replay changed positions or legal menus")
    return [
        {"key": key, "expected": value, "actual": observed[key]}
        for key, value in expected.items()
        if observed[key] != value
    ]


def benchmark(backend, groups, args):
    lengths = {}
    wide = set()
    recorded = {}
    for group in groups:
        prompts = encode_prompts(
            backend._tokenizer, [r.prompt for r in group], backend.chat_template_kwargs, action_reply=True
        )
        replies = backend._legal_reply_ids(prompts, [r.legal for r in group], backend._eos_token_ids())
        for row, prompt, options in zip(group, prompts, replies, strict=True):
            lengths[row.key] = len(prompt.input_ids)
            recorded[row.key] = row.action
            if find_single_token_replies([options]) is None:
                wide.add(row.key)
    plans = layouts(groups, lengths)
    report = {"decisions": len(recorded), "multi_rows": len(wide), "runs": []}
    variants = ["reference", *args.variants]
    for variant in variants:
        _run(backend, groups[0], variant)
        if wide:
            _run(backend, next(g for g in groups if any(r.key in wide for r in g)), variant)
    baseline = None
    for layout_index, name in enumerate(args.layouts):
        for iteration in range(args.repeats):
            offset = (iteration + layout_index) % len(variants)
            for variant in variants[offset:] + variants[:offset]:
                observed, stats = _measure(backend, plans[name], variant, wide)
                if baseline is None:
                    baseline = observed
                    if not args.tiny:
                        report["reference_vs_archive"] = differences(recorded, baseline)
                stats.update(
                    layout=name, variant=variant, repeat=iteration + 1, differences=differences(baseline, observed)
                )
                report["runs"].append(stats)
    return report


@torch.inference_mode()
def audit_projection(backend, groups, watch):
    """Compare legal scores in separate singleton forwards outside the timed replay."""
    model = backend._model
    result = {
        "rows": 0,
        "max_abs_delta": 0.0,
        "changed_logits_rows": 0,
        "ties": 0,
        "min_reference_margin": None,
        "flips": [],
        "watched": [],
    }
    for group in groups:
        for row in group:
            prompts = encode_prompts(backend._tokenizer, [row.prompt], backend.chat_template_kwargs, action_reply=True)
            replies = backend._legal_reply_ids(prompts, [row.legal], backend._eos_token_ids())
            single = find_single_token_replies(replies)
            if single is None:
                continue
            pairs = sorted(zip(single[0], row.legal, strict=True))
            tokens = [t for t, _ in pairs]
            legal = [a for _, a in pairs]
            ids = torch.tensor(prompts[0].input_ids, device=model.device)
            index = torch.tensor(tokens, device=model.device)
            full, selected = [_one_token(model, ids, index, flag) for flag in (False, True)]
            if not torch.isfinite(torch.stack([full, selected])).all().item():
                raise ValueError("nonfinite legal logits")
            delta = (full - selected).abs().max().item()
            result["max_abs_delta"] = max(result["max_abs_delta"], delta)
            result["changed_logits_rows"] += int(delta > 0)
            result["rows"] += 1
            base = scores(tokens, legal, full.tolist())
            margin = base["margin"]
            if margin is not None:
                result["ties"] += int(margin == 0)
                current = result["min_reference_margin"]
                if current is None or margin < current:
                    result["min_reference_margin"] = margin
            flipped = full.argmax().item() != selected.argmax().item()
            if flipped or row.key in watch:
                info = {"key": row.key, "reference": base, "selective": scores(tokens, legal, selected.tolist())}
                if flipped:
                    result["flips"].append(info)
                if row.key in watch:
                    result["watched"].append(info)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tiny", action="store_true", help="random CPU Gemma, no trained weights or policy claims")
    mode.add_argument("--cuda", action="store_true", help="already provisioned GPU with cached checkpoint")
    parser.add_argument(
        "--layouts", nargs="+", choices=("original", "reversed", "packed", "mixed"), default=["original", "mixed"]
    )
    parser.add_argument("--variants", nargs="+", choices=VARIANTS[1:], default=list(VARIANTS[1:]))
    parser.add_argument("--audit", action="store_true", help="compare full and selective logits in two extra passes")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    root = args.root
    if root.name not in ("live_pilot", "live_dev25") or args.repeats < 1:
        parser.error("use live_pilot or live_dev25 and positive repeats")
    if args.cuda and not torch.cuda.is_available():
        parser.error("CUDA device unavailable")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(root / name) != expected:
            raise ValueError(f"checksum mismatch for {name}")
    if args.tiny:
        torch.set_num_threads(1)
    training = root.parent.parent / "training"
    result = {
        "fixture": root.name,
        "model": "random-tiny-gemma4" if args.tiny else GEMMA_E2B,
        "tokenizer_revision": GEMMA_REVISION,
        "model_revision": None if args.tiny else GEMMA_REVISION,
        "dtype": "float32" if args.tiny else "bfloat16",
        "adapters": not args.tiny,
        "device": "cpu" if args.tiny else torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "arms": {},
    }
    for arm, (policy, hashes) in configs(training).items():
        groups, _ = load_fixture(root, arm, policy, hashes)
        adapter = policy["adapter"]
        local = training / Path(adapter).relative_to("/runs") if adapter else None
        backend = _backend(args.tiny, local)
        try:
            report = benchmark(backend, groups, args)
            if args.audit:
                _, watch = pilot_history(root, arm, groups)
                report["projection"] = audit_projection(backend, groups, watch)
            result["arms"][arm] = report
        finally:
            backend.unload()
    print(json.dumps(result, indent=2))  # noqa: T201
    if any(
        v.get("reference_vs_archive")
        or v.get("projection", {}).get("flips")
        or any(r["differences"] for r in v["runs"])
        for v in result["arms"].values()
    ):
        raise SystemExit("replay drift")


if __name__ == "__main__":
    main()
