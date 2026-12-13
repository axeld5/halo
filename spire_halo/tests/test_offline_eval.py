"""Tests for `offline_eval`'s length-bucketed batches and its KL, cross-entropy and non-forced agreement metrics."""

import json
import math
from typing import Any

import pytest

from spire_halo.env.prompts import render_observation_prompt
from spire_halo.evaluation.offline_eval import _policy_divergence, evaluate_offline_decisions, main
from spire_halo.policies.backends import GenerationResult
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.policies.random_policy import RandomLegalPolicy


def _row(index: int, probs: list[float], padding: int = 0) -> dict[str, Any]:
    observation = {"character": "IRONCLAD", "decision": "Combat", "in_combat": False, "over": False, "won": False}
    actions = [{"id": i, "action": f"Act {i}" + " qx" * padding} for i in range(len(probs))]
    observation |= {"hp": 1, "max_hp": 1, "actions": actions}
    return {
        "id": f"S:{index}",
        "seed": "S",
        "character": "IRONCLAD",
        "ascension": 0,
        "encounter": "weak",
        "step": index,
        "prompt": render_observation_prompt(observation, mode="compact"),
        "prompt_mode": "compact",
        "legal_action_ids": list(range(len(probs))),
        "teacher_probs": probs,
        "best_action_id": probs.index(max(probs)),
        "teacher_value": 0.0,
        "teacher_entropy": -math.fsum(p * math.log(p) for p in probs if p > 0.0),
    }


class _ScoringBackend:
    """Replies with each prompt's step-th policy distribution's argmax and reports that distribution; records every
    batch's prompt lengths."""

    mode = "compact"

    def __init__(self, policy_probs: dict[int, list[float]] | None) -> None:
        self.policy_probs, self.batches = policy_probs, []

    def generate_batch(self, messages_batch, *, legal_action_ids_batch, **kwargs) -> list[GenerationResult]:
        self.batches.append([sum(len(m["content"]) for m in messages) for messages in messages_batch])
        results = []
        for messages, legal in zip(messages_batch, legal_action_ids_batch, strict=True):
            step = "".join(m["content"] for m in messages).count("qx") // len(legal)
            probs = (self.policy_probs or {}).get(step, [1.0 / len(legal)] * len(legal))
            logprobs = {action: math.log(p) for action, p in zip(legal, probs, strict=True)}
            best = max(legal, key=logprobs.__getitem__)
            results.append(
                GenerationResult(str(best), action_logprobs=None if self.policy_probs is None else logprobs)
            )
        return results


def test_batches_hold_prompts_of_similar_length_and_scores_map_back_to_their_rows(tmp_path):
    # Row i's prompt grows with its padding; the policy's top action for padding p is p % 2.
    paddings = [9, 0, 7, 2, 5, 1, 8, 3]
    rows = [_row(i, [0.9, 0.1] if pad % 2 == 0 else [0.1, 0.9], padding=pad) for i, pad in enumerate(paddings)]
    policy_probs = {pad: [0.8, 0.2] if pad % 2 == 0 else [0.2, 0.8] for pad in paddings}
    backend = _ScoringBackend(policy_probs)
    out = tmp_path / "predictions.jsonl"
    summary = evaluate_offline_decisions(
        LLMActionPolicy(backend, prompt_mode="compact"), rows, batch_size=3, decisions_out=out
    )
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [record["id"] for record in records] == [row["id"] for row in rows]
    assert [record["action"] for record in records] == [pad % 2 for pad in paddings]
    assert all(record["agreed"] and record["regret"] == 0 for record in records)
    lengths = [length for batch in backend.batches for length in batch]
    assert lengths == sorted(lengths) and [len(batch) for batch in backend.batches] == [3, 3, 2]
    # Every row agrees with its own teacher only if each reply went back to the row that asked for it.
    assert summary["top1_teacher_agreement"] == 1.0 and summary["mean_prob_regret"] == 0.0


def test_kl_and_cross_entropy_follow_the_policy_distribution():
    teacher = [[0.5, 0.5], [0.7, 0.2, 0.1], [1.0]]
    rows = [_row(i, probs, padding=i) for i, probs in enumerate(teacher)]
    policy_probs = {0: [0.5, 0.5], 1: [0.6, 0.3, 0.1], 2: [1.0]}
    summary = evaluate_offline_decisions(LLMActionPolicy(_ScoringBackend(policy_probs), prompt_mode="compact"), rows)
    kl = 0.7 * math.log(0.7 / 0.6) + 0.2 * math.log(0.2 / 0.3)
    ce = [math.log(2), -(0.7 * math.log(0.6) + 0.2 * math.log(0.3) + 0.1 * math.log(0.1)), 0.0]
    assert summary["mean_policy_kl"] == pytest.approx(kl / 3, abs=1e-12)
    assert summary["mean_policy_ce"] == pytest.approx(sum(ce) / 3, abs=1e-12)
    assert summary["scored_decisions"] == 3 and summary["scored_coverage"] == 1
    for key in ("mean_policy_kl", "mean_policy_ce"):
        assert summary[key] == summary[key + "_scored"]
    # Row 0 is tied (agreement either way) and row 2 forced: only row 1 is a choice, and the policy matches it.
    assert summary["non_forced_top1_agreement"] == 1.0 and summary["top1_teacher_agreement"] == 1.0


def test_policy_divergence_is_none_without_every_distribution_and_forced_rows_leave_non_forced_agreement_empty():
    rows = [_row(0, [0.6, 0.4]), _row(1, [1.0], padding=1)]
    summary = evaluate_offline_decisions(LLMActionPolicy(_ScoringBackend(None), prompt_mode="compact"), rows)
    assert (summary["mean_policy_kl"], summary["mean_policy_ce"]) == (None, None)
    assert summary["non_forced_top1_agreement"] == 1.0 and summary["top1_teacher_agreement"] == 1.0
    forced_only = evaluate_offline_decisions(RandomLegalPolicy(0), [_row(0, [1.0])])
    assert forced_only["non_forced_top1_agreement"] is None and forced_only["mean_policy_kl"] is None


def test_mixed_coverage_includes_real_zero_and_excludes_missing(tmp_path):
    class Mixed(_ScoringBackend):
        def generate_batch(self, messages_batch, *, legal_action_ids_batch, **kwargs):
            result = super().generate_batch(messages_batch, legal_action_ids_batch=legal_action_ids_batch, **kwargs)
            return [
                r if len(legal) < 11 else GenerationResult("10")
                for r, legal in zip(result, legal_action_ids_batch, strict=True)
            ]

    rows = [_row(0, [0.5, 0.5]), _row(1, [0.0] * 10 + [1.0]), _row(2, [1.0])]
    path = tmp_path / "predictions"
    summary = evaluate_offline_decisions(
        LLMActionPolicy(Mixed({}), prompt_mode="compact"), rows, batch_size=3, decisions_out=path
    )
    assert summary["scored_decisions"] == 2
    assert summary["scored_coverage"] == 2 / 3
    assert summary["mean_policy_kl"] is summary["mean_policy_ce"] is None
    assert summary["mean_policy_kl_scored"] == 0
    assert summary["mean_policy_ce_scored"] == pytest.approx(math.log(2) / 2)
    assert summary["top1_teacher_agreement"] == 1
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[1]["policy_ce"] is records[1]["policy_kl"] is None
    assert records[2]["policy_ce"] == 0


@pytest.mark.parametrize("scores", [{0: 0.0}, {0: 0.0, 1: 0.0}, {0: float("nan"), 1: 0.0}])
def test_bad_policy_scores(scores):
    with pytest.raises(ValueError, match="normalized"):
        _policy_divergence([1.0, 0.0], scores)


def test_singleton_cli_pairs_by_identity(tmp_path):
    rows = [_row(i, [0.75, 0.25]) for i in range(3)]
    data = tmp_path / "eval.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ref = tmp_path / "reference"
    new = tmp_path / "candidate"
    diff = tmp_path / "differences"
    out = tmp_path / "summary"
    args = ["--eval-data", str(data), "--policy", "random", "--decisions-out", str(new), "--out", str(out)]
    assert main(args) == 0
    predictions = list(map(json.loads, new.read_text().splitlines()))
    predictions[0]["action"] = 1 - predictions[0]["action"]
    predictions[0]["agreed"] = not predictions[0]["agreed"]
    ref.write_text("".join(json.dumps(r) + "\n" for r in reversed(predictions)))
    args += ["--compare-decisions", str(ref), "--disagreements-out", str(diff)]
    assert main(args) == 0
    result = json.loads(out.read_text())
    assert result["comparison"]["differences"] == 1
    assert result["scored_coverage"] == result["scored_decisions"] == 0
    assert result["mean_policy_kl_scored"] is result["mean_policy_ce_scored"] is None
    assert json.loads(diff.read_text())["id"] == "S:0"
    with pytest.raises(SystemExit):
        main(args + ["--batch-size", "2"])
    with pytest.raises(SystemExit):
        main(args + ["--decisions-out", str(ref)])
    predictions[0]["best_action_id"] = 1
    ref.write_text("".join(json.dumps(r) + "\n" for r in predictions))
    with pytest.raises(ValueError, match="teacher mismatch"):
        main(args)
    ref.write_text(json.dumps(predictions[0]) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        main(args)
    ref.write_text(ref.read_text() * 2)
    with pytest.raises(ValueError, match="duplicate"):
        main(args)


@pytest.mark.parametrize("extra", [[], ["--constrain-legal-actions", "--temperature", "0.5"]])
def test_score_mixed_batches_offline_requires_constrained_greedy(tmp_path, capsys, extra):
    with pytest.raises(SystemExit):
        main(
            [
                "--eval-data",
                str(tmp_path / "unused"),
                "--policy",
                "hf",
                "--model",
                "unused",
                "--score-mixed-batches",
                *extra,
            ]
        )
    assert "--score-mixed-batches requires" in capsys.readouterr().err
