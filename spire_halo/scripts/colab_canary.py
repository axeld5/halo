"""Colab canary: score a chat model on held-out teacher decisions, LoRA-distill it on the teacher, and score it again.

The competition path requires the pinned Halo training image, a seeded training export and a separate validation
export. It saves the adapter and records hashes in canary_summary.json. Use --local-reference only to test the
standalone loss on a development machine. See spire_halo/TRAINING.md.
"""

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, get_args

from spire_halo.env.prompts import PromptMode
from spire_halo.evaluation.offline_eval import evaluate_offline_decisions, read_eval_rows
from spire_halo.policies.compact_labels import CompactLabelBackend
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.training.soft_distill import (
    EvalCallback,
    LossType,
    SoftDistillConfig,
    resolve_device,
    resolve_torch_dtype,
    run_soft_distill,
)
from spire_halo.training.telemetry import MetricsLogger, scalar_fields

DEFAULT_MODEL = "google/gemma-4-E2B-it"
SUMMARY_FILE = "canary_summary.json"
METRICS_FILE = "metrics.jsonl"
COMPARED_METRICS = (
    "top1_teacher_agreement",
    "non_forced_top1_agreement",
    "mean_teacher_prob_chosen",
    "mean_prob_regret",
    "mean_policy_kl",
    "parse_success_rate",
    "illegal_action_rate",
)
_DEFAULTS = SoftDistillConfig(model_name_or_path=DEFAULT_MODEL)


def _parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[dict[str, Any]], PromptMode]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="a Hub id or local checkpoint of a chat model")
    parser.add_argument(
        "--train-data",
        type=Path,
        required=True,
        help="kl_distill.jsonl / grpo_distill.jsonl (kl) or sft_distill.jsonl",
    )
    parser.add_argument("--initial-adapter", type=Path, help="Start a fresh Halo schedule from a local LoRA")
    parser.add_argument("--packed-plan", type=Path, help="Use a registered KL cache matching the raw training file")
    parser.add_argument("--eval-data", type=Path, required=True, help="eval_decisions.jsonl from a held-out split")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--loss", choices=get_args(LossType), default=_DEFAULTS.loss_type)
    parser.add_argument("--epochs", type=int, default=_DEFAULTS.epochs)
    parser.add_argument("--lr", type=float, default=_DEFAULTS.learning_rate)
    parser.add_argument("--batch-size", type=int, default=_DEFAULTS.batch_size)
    parser.add_argument("--grad-accum", type=int, default=_DEFAULTS.grad_accum)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=_DEFAULTS.lora_r)
    parser.add_argument("--lora-alpha", type=int, help="default: twice --lora-r")
    parser.add_argument("--lora-targets", default=",".join(_DEFAULTS.lora_target_modules), help="comma-separated")
    parser.add_argument("--max-prompt-length", type=int, default=_DEFAULTS.max_prompt_length)
    parser.add_argument("--max-new-tokens", type=int, default=32, help="the eval's reply budget, unconstrained")
    parser.add_argument("--torch-dtype", default=_DEFAULTS.torch_dtype, help="auto: bfloat16, float16 on a T4")
    parser.add_argument("--pad-token", help="the pad token for a tokenizer that names none")
    parser.add_argument("--constrain-legal-actions", action="store_true", help="the eval decodes only legal replies")
    parser.add_argument(
        "--score-mixed-batches",
        action="store_true",
        help="reuse first-token scores for eligible rows in mixed greedy HF evaluation batches",
    )
    parser.add_argument("--skip-baseline-eval", action="store_true")
    parser.add_argument("--skip-dataset-loss", action="store_true", help="skip full-dataset loss passes at start/end")
    parser.add_argument(
        "--action-loss-weight",
        type=float,
        default=_DEFAULTS.action_loss_weight,
        help="weight of the soft action-token loss relative to trailing stop tokens",
    )
    parser.add_argument(
        "--entropy-weight-alpha",
        type=float,
        default=_DEFAULTS.entropy_weight_alpha,
        help="weight each soft row's action loss by 1 + alpha * H(teacher); 0 weighs every row alike",
    )
    parser.add_argument("--seed", type=int, default=_DEFAULTS.seed)
    parser.add_argument("--metrics-out", type=Path, help=f"the metrics JSONL (default: <out-dir>/{METRICS_FILE})")
    parser.add_argument("--eval-every-steps", type=int, default=0, help="score the eval rows mid-training; 0: off")
    parser.add_argument("--wandb-project", help="also log the metrics to this W&B project")
    parser.add_argument("--wandb-run-name")
    trainer = parser.add_mutually_exclusive_group()
    trainer.add_argument("--halo", dest="halo", action="store_true", default=True, help="Use Halo SFT (default)")
    trainer.add_argument(
        "--local-reference", dest="halo", action="store_false", help="Diagnostic loop only, ineligible for submission"
    )
    parser.add_argument("--save-decisions", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--evaluate-saved", action="store_true", help="Finish post-training scoring from a verified Halo export"
    )
    parser.add_argument("--compact-labels", action="store_true")
    parser.add_argument("--legal-mass-weight", type=float, default=1.0)
    parser.add_argument("--bucket-updates", type=int, default=1)
    parser.add_argument("--adaptive-max-rows", type=int, default=0)
    parser.add_argument(
        "--retain-activation-slots",
        type=int,
        default=0,
        help="Gemma 4 Halo only. Keep activations at or below this padded token count per microbatch. 0 disables.",
    )
    parser.add_argument("--sort-within-update", action="store_true")
    args = parser.parse_args(argv)
    if args.retain_activation_slots and (not args.halo or args.packed_plan or args.retain_activation_slots < 0):
        parser.error("--retain-activation-slots requires a positive limit and unpacked --halo")
    if args.legal_mass_weight != 1 and not args.halo:
        parser.error("--legal-mass-weight requires --halo")
    if args.sort_within_update and not args.halo:
        parser.error("--sort-within-update requires --halo")
    if args.initial_adapter:
        if not args.halo or args.resume or args.evaluate_saved or args.packed_plan:
            parser.error("--initial-adapter requires a fresh unpacked Halo schedule")
        if (
            not args.initial_adapter.is_dir()
            or args.out_dir.resolve().is_relative_to(args.initial_adapter.resolve())
            or args.initial_adapter.resolve().is_relative_to(args.out_dir.resolve())
        ):
            parser.error("Use separate initial adapter and output directories")
    if args.resume and not args.halo:
        parser.error("--resume requires --halo")
    if args.eval_batch_size < 1 or args.eval_every_steps < 0:
        parser.error(
            f"need --eval-batch-size >= 1 and --eval-every-steps >= 0, got {args.eval_batch_size}, "
            f"{args.eval_every_steps}"
        )
    if args.score_mixed_batches and not args.constrain_legal_actions:
        parser.error("--score-mixed-batches requires --constrain-legal-actions")
    args.metrics_out = args.metrics_out or args.out_dir / METRICS_FILE
    args.lora_targets = tuple(target.strip() for target in args.lora_targets.split(",") if target.strip())
    rows = read_eval_rows(args.eval_data)
    if len(modes := sorted({row["prompt_mode"] for row in rows})) != 1:
        parser.error(f"{args.eval_data} mixes prompt modes {modes}; export one mode per eval file")
    if args.compact_labels and (
        not args.halo
        or args.packed_plan
        or args.loss != "kl"
        or modes[0] != "compact"
        or not args.constrain_legal_actions
    ):
        parser.error("--compact-labels needs unpacked Halo KL with constrained compact evaluation")
    return args, rows, modes[0]


def _score(
    args: argparse.Namespace,
    rows: Sequence[Mapping[str, Any]],
    prompt_mode: PromptMode,
    backend: HFPolicyBackend,
    decisions_out: Path | None = None,
) -> dict[str, Any]:
    policy = LLMActionPolicy(backend, prompt_mode=prompt_mode, max_new_tokens=args.max_new_tokens)
    return evaluate_offline_decisions(policy, rows, batch_size=args.eval_batch_size, decisions_out=decisions_out)


def _evaluate(
    args: argparse.Namespace,
    rows: Sequence[Mapping[str, Any]],
    prompt_mode: PromptMode,
    dtype: str,
    adapter_path: str | None = None,
    baseline: bool = False,
) -> dict[str, Any]:
    """`evaluate_offline_decisions` of the model (with `adapter_path`), freeing its memory after."""
    backend_type = CompactLabelBackend if args.compact_labels else HFPolicyBackend
    backend = backend_type(
        args.model,
        adapter_path=adapter_path,
        pad_token=args.pad_token,
        torch_dtype=dtype,
        device_map=resolve_device(),
        constrain_legal_actions=args.constrain_legal_actions,
        score_mixed_batches=args.score_mixed_batches,
        mode=prompt_mode,
        seed=args.seed,
    )
    try:
        name = "trained" if adapter_path and not baseline else "baseline"
        target = args.out_dir / f"{name}_decisions.jsonl" if args.save_decisions else None
        return _score(args, rows, prompt_mode, backend, target)
    finally:
        backend.unload()


def _live_eval_callback(
    args: argparse.Namespace, rows: Sequence[Mapping[str, Any]], prompt_mode: PromptMode
) -> EvalCallback:
    """The mid-training eval: the eval rows scored on the model being trained, in memory, with no save or reload."""

    def evaluate(model: Any, tokenizer: Any, _step: int) -> dict[str, Any]:
        backend_type = CompactLabelBackend if args.compact_labels else HFPolicyBackend
        backend = backend_type.from_loaded(
            model,
            tokenizer,
            model_name_or_path=args.model,
            pad_token=args.pad_token,
            constrain_legal_actions=args.constrain_legal_actions,
            score_mixed_batches=args.score_mixed_batches,
            mode=prompt_mode,
        )
        return scalar_fields(_score(args, rows, prompt_mode, backend))

    return evaluate


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def format_comparison(before: Mapping[str, Any] | None, after: Mapping[str, Any], training: Mapping[str, Any]) -> str:
    """The before-and-after table the canary prints: the eval metrics, then the training loss and action KL."""
    pairs = [(name, None if before is None else before.get(name), after.get(name)) for name in COMPARED_METRICS]
    pairs += [
        ("train_loss", training["initial_loss"], training["final_loss"]),
        ("train_action_kl", training["initial_action_kl"], training["final_action_kl"]),
    ]
    lines = [f"{'metric':<26}{'before':>10}{'after':>10}"]
    lines += [f"{name:<26}{_cell(old):>10}{_cell(new):>10}" for name, old, new in pairs]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args, rows, prompt_mode = _parse_args(argv)
    if args.halo:
        from spire_halo.scripts.stage_modal_dataset import (  # noqa: PLC0415
            RowAudit,
            iter_rows,
            reject_leaks,
            sha256_file,
        )
        from spire_halo.training.halo_distill import halo_classes  # noqa: PLC0415

        halo_classes()
        train, validation = RowAudit(), RowAudit()
        train.add(iter_rows(args.train_data))
        validation.add(rows)
        reject_leaks(train, validation, allow_unseeded=False)
    packed = {"initial_adapter": args.initial_adapter} if args.initial_adapter else {}
    if args.packed_plan:
        from spire_halo.infra.gemma_scale import validate  # noqa: PLC0415
        from spire_halo.infra.long_plan import PINS  # noqa: PLC0415
        from spire_halo.training.packed_targets import load_packed  # noqa: PLC0415

        record = json.loads(args.packed_plan.read_text())
        if not args.halo or record["version"] not in PINS:
            raise ValueError("Packed targets require a registered Halo scale plan")
        spec = validate(record, record["version"])
        cfg = record["recipe"]
        if (
            args.model != cfg["model"]
            or args.loss != "kl"
            or not args.skip_dataset_loss
            or args.entropy_weight_alpha
            or args.max_prompt_length != cfg["max_prompt_length"]
        ):
            raise ValueError("Incompatible token cache")
        packed["packed_targets"] = load_packed(args.train_data, args.train_data.parent / "targets.bin", spec)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    dtype = resolve_torch_dtype(args.torch_dtype)
    config = SoftDistillConfig(
        model_name_or_path=args.model,
        loss_type=args.loss,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha or 2 * args.lora_r,
        lora_target_modules=args.lora_targets,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_prompt_length=args.max_prompt_length,
        torch_dtype=dtype,
        seed=args.seed,
        pad_token=args.pad_token,
        action_loss_weight=args.action_loss_weight,
        skip_dataset_loss=args.skip_dataset_loss,
        sort_within_update=args.sort_within_update,
        compact_labels=args.compact_labels,
        legal_mass_weight=args.legal_mass_weight,
        bucket_updates=args.bucket_updates,
        adaptive_max_rows=args.adaptive_max_rows,
        retain_activation_slots=args.retain_activation_slots,
        entropy_weight_alpha=args.entropy_weight_alpha,
    )
    wandb = {
        "wandb_project": args.wandb_project,
        "wandb_run_name": args.wandb_run_name,
        "wandb_config": asdict(config),
    }
    with MetricsLogger(args.metrics_out, **wandb) as metrics:
        saved = args.out_dir / "training_complete.json"
        if args.evaluate_saved:
            if not args.halo or args.resume or args.skip_baseline_eval:
                raise ValueError("Evaluation recovery requires a completed Halo export")
            record = json.loads(saved.read_text())
            if record.get("score_mixed_batches", False) != args.score_mixed_batches:
                raise ValueError("Saved baseline used a different --score-mixed-batches setting")
            training, before = record["training"], record["baseline"]
            if (
                {
                    "legal_mass_weight": 1.0,
                    "bucket_updates": 1,
                    "adaptive_max_rows": 0,
                    "retain_activation_slots": 0,
                    "compact_labels": False,
                    **training["config"],
                }
                != json.loads(json.dumps(asdict(config)))
                or record["train"] != sha256_file(args.train_data)
                or record["validation"] != sha256_file(args.eval_data)
                or record["weights"] != sha256_file(args.out_dir / "adapter/adapter_model.safetensors")
            ):
                raise ValueError("Saved training inputs or adapter changed")
            training["adapter_dir"] = str(args.out_dir / "adapter")
        else:
            before = (
                None
                if args.skip_baseline_eval
                else (
                    _evaluate(args, rows, prompt_mode, dtype, adapter_path=str(args.initial_adapter), baseline=True)
                    if args.initial_adapter
                    else _evaluate(args, rows, prompt_mode, dtype)
                )
            )
            if before is not None:
                metrics.log("baseline_eval", scalar_fields(before), step=0)
            training = run_soft_distill(
                args.train_data,
                args.out_dir,
                config,
                halo_training=args.halo,
                resume=args.resume,
                metrics_logger=metrics,
                eval_callback=_live_eval_callback(args, rows, prompt_mode) if args.eval_every_steps else None,
                eval_every_steps=args.eval_every_steps,
                **packed,
            )
            if args.halo and args.save_decisions and before is not None:
                record = {
                    "training": training,
                    "baseline": before,
                    "train": sha256_file(args.train_data),
                    "validation": sha256_file(args.eval_data),
                    "weights": sha256_file(args.out_dir / "adapter/adapter_model.safetensors"),
                }
                if args.score_mixed_batches:
                    record["score_mixed_batches"] = True
                pending = saved.with_suffix(".tmp")
                pending.write_text(json.dumps(record))
                pending.replace(saved)
        after = _evaluate(args, rows, prompt_mode, dtype, adapter_path=training["adapter_dir"])
        metrics.log("post_eval", scalar_fields(after), step=training["steps"])
    summary = {
        "eval_data": str(args.eval_data),
        "train_data": str(args.train_data),
        "prompt_mode": prompt_mode,
        "constrain_legal_actions": args.constrain_legal_actions,
        "baseline": before,
        "trained": after,
        "training": training,
        "metrics": str(args.metrics_out),
    }
    if args.score_mixed_batches:
        summary["score_mixed_batches"] = True
    if args.halo:
        summary["sha256"] = {
            "train": sha256_file(args.train_data),
            "validation": sha256_file(args.eval_data),
            "adapter": {
                str(path.relative_to(args.out_dir)): sha256_file(path)
                for path in (args.out_dir / "adapter").rglob("*")
                if path.is_file()
            },
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    paths = f"\nsummary: {args.out_dir / SUMMARY_FILE}\nmetrics: {args.metrics_out}\n"
    sys.stdout.write(format_comparison(before, after, training) + paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
