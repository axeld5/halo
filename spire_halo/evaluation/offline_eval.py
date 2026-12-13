"""Score a policy on held-out teacher decisions with no game engine: teacher agreement, probability, regret and, for a
backend that scores every legal reply, the KL from the teacher to the policy.

Rows are `export_teacher_data`'s `eval_decisions.jsonl`. Run `python3 -m spire_halo.evaluation.offline_eval
--eval-data <jsonl> --policy random`; `--out` takes the summary JSON.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from spire_halo.env.prompts import validate_prompt_mode
from spire_halo.evaluation.benchmark import add_policy_arguments, build_policy, validate_policy_arguments
from spire_halo.evaluation.decision_pairs import disagreement_report
from spire_halo.policies.backends import GenerationResult
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION
from spire_halo.policies.llm_policy import DecisionRecord, LLMActionPolicy
from spire_halo.policies.random_policy import RandomLegalPolicy

EVAL_ROW_KEYS = frozenset(
    {
        "id",
        "seed",
        "character",
        "ascension",
        "encounter",
        "step",
        "prompt",
        "prompt_mode",
        "legal_action_ids",
        "teacher_probs",
        "best_action_id",
        "teacher_value",
        "teacher_entropy",
    }
)
# An action whose teacher probability is within this of the top one counts as the teacher's choice.
TIE_TOLERANCE = 1e-12


def validate_eval_row(row: Mapping[str, Any]) -> None:
    """Raise ValueError on a row without exactly EVAL_ROW_KEYS, or whose ids, probabilities and best id disagree."""
    if set(row) != EVAL_ROW_KEYS:
        raise ValueError(f"eval row {row.get('id')!r} has keys {sorted(row)}, not {sorted(EVAL_ROW_KEYS)}")
    validate_prompt_mode(row["prompt_mode"])
    probs = row["teacher_probs"]
    if row["legal_action_ids"] != list(range(len(probs))) or not probs:
        raise ValueError(
            f"eval row {row['id']!r}: legal ids {row['legal_action_ids']} do not index {len(probs)} probs"
        )
    if not all(math.isfinite(p) and p >= 0.0 for p in probs) or abs(math.fsum(probs) - 1.0) > 1e-6:
        raise ValueError(f"eval row {row['id']!r}: teacher probabilities {probs} are not a distribution")
    if (
        type(row["best_action_id"]) is not int
        or row["best_action_id"] not in row["legal_action_ids"]
        or probs[row["best_action_id"]] != max(probs)
    ):
        raise ValueError(f"eval row {row['id']!r}: best_action_id {row['best_action_id']} is not the teacher's top")


def read_eval_rows(path: Path) -> list[dict[str, Any]]:
    """Read and validate every row of an eval JSONL; raises ValueError on a bad row or an empty file."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        validate_eval_row(row)
    if not rows:
        raise ValueError(f"{path} holds no eval row")
    return rows


def _decide(
    policy: LLMActionPolicy | RandomLegalPolicy, rows: Sequence[Mapping[str, Any]], batch_size: int
) -> tuple[list[int | None], list[str], list[GenerationResult]]:
    """Each row's chosen id (None when invalid), its parse status, and the backend's generations."""
    if isinstance(policy, RandomLegalPolicy):
        actions = [policy.select_action({}, [{"id": i} for i in row["legal_action_ids"]]) for row in rows]
        return actions, ["valid"] * len(rows), []
    if modes := {row["prompt_mode"] for row in rows} - {policy.prompt_mode}:
        raise ValueError(f"the rows were rendered in {sorted(modes)} but the policy parses {policy.prompt_mode!r}")
    # Batches of similar prompt lengths leave little left padding; the records go back to row order.
    order = sorted(range(len(rows)), key=lambda index: sum(len(m["content"]) for m in rows[index]["prompt"]))
    records: list[DecisionRecord | None] = [None] * len(rows)
    for start in range(0, len(rows), batch_size):
        batch = order[start : start + batch_size]
        decided = policy.decide_prompts(
            [rows[index]["prompt"] for index in batch],
            [rows[index]["legal_action_ids"] for index in batch],
            step_indices=[rows[index]["step"] for index in batch],
        )
        for index, record in zip(batch, decided, strict=True):
            records[index] = record
    parsed = [record.parsed for record in records]
    return [p.action_id for p in parsed], [p.status for p in parsed], [record.generation for record in records]


def _mean_or_none(values: Sequence[float | int | None]) -> float | None:
    return None if not values or any(value is None for value in values) else statistics.fmean(values)


def _policy_divergence(
    teacher_probs: Sequence[float], action_logprobs: Mapping[int, float] | None
) -> tuple[float | None, float | None]:
    """(KL(teacher || policy), cross-entropy) over the legal actions, or Nones without the policy's distribution."""
    if action_logprobs is None:
        return None, None
    if (
        set(action_logprobs) != set(range(len(teacher_probs)))
        or any(not math.isfinite(v) or v > 0 for v in action_logprobs.values())
        or not math.isclose(math.fsum(math.exp(v) for v in action_logprobs.values()), 1, abs_tol=1e-5)
    ):
        raise ValueError("expected complete normalized legal action log probabilities or None")
    terms = [(p, action_logprobs[action]) for action, p in enumerate(teacher_probs) if p > 0.0]
    return math.fsum(p * (math.log(p) - logq) for p, logq in terms), -math.fsum(p * logq for p, logq in terms)


def evaluate_offline_decisions(
    policy: LLMActionPolicy | RandomLegalPolicy,
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 1,
    decisions_out: Path | None = None,
) -> dict[str, Any]:
    """Ask `policy` for an action on every row (`batch_size` prompts per backend call) and score it against the teacher.

    A reply that does not parse or names an illegal id chooses probability 0, the largest regret. Token means are
    None when any decision has no count, and the policy's KL and cross-entropy from the teacher are None unless every
    generation carries `action_logprobs`. `non_forced_top1_agreement` leaves out one-action rows (None if all are).
    Restricted means use only scored decisions. Coverage counts complete legal distributions, including forced rows.
    Raises ValueError on no row, a bad batch size, an invalid distribution or a prompt mode mismatch.
    """
    if not rows or batch_size < 1:
        raise ValueError(f"need at least one row and a batch size >= 1, got {len(rows)} rows and {batch_size}")
    actions, statuses, generations = _decide(policy, rows, batch_size)
    chosen = [0.0 if a is None else row["teacher_probs"][a] for row, a in zip(rows, actions, strict=True)]
    tops = [max(row["teacher_probs"]) for row in rows]
    agreed = [p >= top - TIE_TOLERANCE for p, top in zip(chosen, tops, strict=True)]
    probs = [row["teacher_probs"] for row in rows]
    distributions = [g.action_logprobs for g in generations] if generations else [None] * len(rows)
    divergences = [_policy_divergence(p, q) for p, q in zip(probs, distributions, strict=True)]
    scored = [(kl, ce) for kl, ce in divergences if kl is not None and ce is not None]
    if decisions_out is not None:
        decisions_out.parent.mkdir(exist_ok=True, parents=True)
        with decisions_out.open("w", encoding="utf-8") as handle:
            for i, row in enumerate(rows):
                record = {
                    key: row[key] for key in ("id", "seed", "step", "encounter", "best_action_id", "teacher_entropy")
                }
                record.update(
                    action=actions[i],
                    status=statuses[i],
                    agreed=bool(agreed[i]),
                    regret=tops[i] - chosen[i],
                    policy_kl=divergences[i][0],
                    policy_ce=divergences[i][1],
                    legal_count=len(probs[i]),
                )
                handle.write(json.dumps(record, allow_nan=False) + "\n")
    return {
        "decisions": len(rows),
        "top1_teacher_agreement": statistics.fmean(agreed),
        "non_forced_top1_agreement": _mean_or_none([a for a, p in zip(agreed, probs, strict=True) if len(p) > 1]),
        "mean_teacher_prob_chosen": statistics.fmean(chosen),
        "mean_prob_regret": statistics.fmean(top - p for p, top in zip(chosen, tops, strict=True)),
        "parse_success_rate": 1.0 - statuses.count("parse_error") / len(rows),
        "illegal_action_rate": statuses.count("illegal_action_id") / len(rows),
        "scored_decisions": len(scored),
        "scored_coverage": len(scored) / len(rows),
        "mean_policy_kl_scored": _mean_or_none([kl for kl, _ in scored]),
        "mean_policy_ce_scored": _mean_or_none([ce for _, ce in scored]),
        "mean_policy_kl": _mean_or_none([kl for kl, _ in divergences]),
        "mean_policy_ce": _mean_or_none([ce for _, ce in divergences]),
        "mean_latency_s": statistics.fmean(g.latency_s for g in generations) if generations else 0.0,
        "mean_prompt_tokens": _mean_or_none([g.prompt_tokens for g in generations]) if generations else None,
        "mean_completion_tokens": _mean_or_none([g.completion_tokens for g in generations]) if generations else None,
    }


def _parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[dict[str, Any]]]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_policy_arguments(parser)
    parser.set_defaults(prompt_mode=None)  # the rows' own prompt mode unless one is named
    parser.add_argument("--eval-data", type=Path, required=True, help="an eval_decisions.jsonl")
    parser.add_argument(
        "--score-mixed-batches",
        action="store_true",
        help="reuse first-token scores for eligible rows in mixed greedy HF evaluation batches",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="prompts per backend call")
    parser.add_argument("--out", type=Path, help="write the summary JSON here")
    parser.add_argument("--decisions-out", type=Path, help="write one decision per teacher row")
    parser.add_argument("--compare-decisions", type=Path, help="reference prediction JSONL for singleton confirmation")
    parser.add_argument("--disagreements-out", type=Path, help="write changed actions and parse statuses as JSONL")
    args = parser.parse_args(argv)
    paths = [
        p.resolve()
        for p in (args.eval_data, args.out, args.decisions_out, args.compare_decisions, args.disagreements_out)
        if p
    ]
    if len(set(paths)) != len(paths):
        parser.error("use different input and output paths")
    if args.compare_decisions or args.disagreements_out:
        if not (args.decisions_out and args.compare_decisions and args.disagreements_out):
            parser.error("supply --decisions-out, --compare-decisions and --disagreements-out together")
        if args.batch_size != 1 or args.temperature != 0:
            parser.error("singleton confirmation requires batch size 1 and temperature 0")
        if not args.compare_decisions.is_file():
            parser.error("missing reference decisions")
    validate_policy_arguments(parser, args)
    if args.score_mixed_batches and (not args.constrain_legal_actions or args.temperature != 0):
        parser.error("--score-mixed-batches requires --constrain-legal-actions and --temperature 0")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be at least 1, got {args.batch_size}")
    rows = read_eval_rows(args.eval_data)
    modes = sorted({row["prompt_mode"] for row in rows})
    if len(modes) > 1 or args.prompt_mode not in (None, modes[0]):
        parser.error(f"--prompt-mode {args.prompt_mode} cannot parse {args.eval_data}, rendered in {modes}")
    args.prompt_mode = modes[0]
    return args, rows


def main(argv: list[str] | None = None) -> int:
    args, rows = _parse_args(argv)
    eval_hash = hashlib.sha256(args.eval_data.read_bytes()).hexdigest()
    summary = evaluate_offline_decisions(
        build_policy(args, score_mixed_batches=args.score_mixed_batches),
        rows,
        batch_size=args.batch_size,
        decisions_out=args.decisions_out,
    )
    if args.compare_decisions:
        summary["comparison"] = disagreement_report(
            rows, args.compare_decisions, args.decisions_out, args.disagreements_out, tolerance=TIE_TOLERANCE
        )
    config = {
        "eval_data": str(args.eval_data),
        "eval_sha256": eval_hash,
        "revision": GEMMA_REVISION if args.policy == "hf" and args.model == GEMMA_E2B else None,
        "policy": args.policy,
        "prompt_mode": args.prompt_mode,
        "model": args.model,
        "adapter": None if args.adapter is None else str(args.adapter),
        "constrain_legal_actions": args.constrain_legal_actions,
        "seed": args.seed,
        "temperature": args.temperature,
        "batch_size": args.batch_size,
    }
    if args.score_mixed_batches:
        config["score_mixed_batches"] = True
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"config": config, **summary}, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(" ".join(f"{key}={value}" for key, value in summary.items()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
