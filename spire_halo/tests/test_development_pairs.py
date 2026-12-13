"""Matched A10 scale comparisons."""

import pytest

from spire_halo.evaluation.development_pairs import BALANCED, EARLY, NATURAL, family, validate_terminal_row
from spire_halo.evaluation.paired_runs import compare, holm
from spire_halo.infra.game_worker import RULES, SEEDS
from spire_halo.infra.gameplay import score_panel
from spire_halo.policies.hf_chat import GEMMA_E2B, GEMMA_REVISION


def sample(clears=0):
    config = RULES | {
        "seeds": SEEDS.copy(),
        "policy": "hf",
        "model": GEMMA_E2B,
        "revision": GEMMA_REVISION,
        "seed": 42,
        "auto_single": True,
        "prompt_mode": "compact",
        "temperature": 0,
        "constrain_legal_actions": True,
        "engine": "daytona",
        "batch_size": 4,
    }
    rows = [
        RULES
        | {
            "seed": seed,
            "acts_cleared": int(i < clears),
            "invalid_actions": 0,
            "decisions": 20,
            "victory": False,
            "act_cleared": False,
            "act": 1 + int(i < clears),
            "floor": 18 if i < clears else 8,
            "truncated": False,
            "stuck": False,
            "invalid_terminated": False,
            "run_won": False,
            "defeat": True,
        }
        for i, seed in enumerate(SEEDS)
    ]
    return {"config": config, "per_run": rows}


def test_paired_metrics_and_holm():
    candidate = sample(6)
    candidate["per_run"].reverse()
    result = family({"kl": (sample(), candidate), "ce": (sample(), sample())})
    kl = result["kl"]["metrics"]
    assert kl["act1_clear"]["exact_p"] == 0.03125
    assert result["kl"]["act1_holm_p"] == 0.0625
    assert result["ce"]["act1_holm_p"] == 1
    assert kl["floor9"]["delta"] == 6 / 25
    assert kl["floor"]["leave_one_out"] == [50 / 24, 60 / 24]
    assert kl["floor"]["ties"] == 19
    assert result["ce"]["metrics"]["act1_clear"]["discordant"] == 0


def test_holm_monotone_and_input_validation():
    assert holm({"c": 0.4, "a": 0.02, "b": 0.025}) == {"a": 0.06, "b": 0.06, "c": 0.4}
    for invalid in [{}, {"p": -0.1}, {"p": float("nan")}]:
        with pytest.raises(ValueError):
            holm(invalid)


@pytest.mark.parametrize(
    "key,value",
    [
        ("stuck", True),
        ("truncated", True),
        ("infrastructure_failure", True),
        ("seed", SEEDS[-1]),
        ("floor", -1),
        ("stop_after_act", 0),
    ],
)
def test_bad_row_pauses_comparison(key, value):
    candidate = sample()
    candidate["per_run"][0][key] = value
    with pytest.raises(ValueError):
        family({"kl": (sample(), candidate)})


def test_invalid_termination_retained_as_nonclear():
    candidate = sample()
    candidate["per_run"][0].update(invalid_terminated=True, invalid_actions=3)
    result = family({"kl": (sample(), candidate)})["kl"]
    assert result["invalid_terminations"]["candidate"] == SEEDS[:1]
    assert result["metrics"]["runs"] == 25
    assert result["metrics"]["act1_clear"]["candidate"] == 0


def test_engine_mismatch():
    candidate = sample()
    candidate["config"]["engine"] = "docker"
    with pytest.raises(ValueError, match="engine"):
        family({"kl": (sample(), candidate)})


def test_wide_worker_requires_matched_width():
    base, candidate = sample(), sample()
    candidate["config"]["batch_size"] = 8
    with pytest.raises(ValueError):
        family({"wide": (base, candidate)})
    base["config"]["batch_size"] = 8
    assert family({"wide": (base, candidate)})["wide"]["metrics"]["runs"] == 25


def test_truncated_clear_never_creates_four_point_gain():
    candidate = sample(1)
    candidate["per_run"][0].update(stuck=True, truncated=True)
    for check in (compare, lambda a, b: family({"pilot": (a, b)})):
        with pytest.raises(ValueError, match="incomplete"):
            check(sample(), candidate)


@pytest.mark.parametrize(
    "changes",
    [
        {"victory": True},
        {"defeat": False},
        {"act_cleared": True},
        {"act": 2},
        {"acts_cleared": 3},
        {"invalid_actions": -1},
        {"invalid_actions": 21},
        {"invalid_terminated": True},
        {"decisions": 0},
        {"invalid_terminated": True, "invalid_actions": 3, "acts_cleared": 1, "act": 2},
        {"engine_failure": True},
        {"engine_error": "timeout"},
        {"truncated": 0},
        {"run_won": 1},
    ],
)
def test_bad_terminal(changes):
    with pytest.raises(ValueError):
        validate_terminal_row(sample()["per_run"][0] | changes)


def test_seed_integrity_and_invalid_actions():
    a, b = sample(), sample()
    b["per_run"][0]["invalid_actions"] = 2
    b["per_run"].reverse()
    result = family({"pilot": (a, b)})["pilot"]["metrics"]
    assert result["invalid_actions"]["candidate"] == {"count": 2, "decisions": 500, "by_seed": {SEEDS[0]: 2}}
    assert result["act1_clear"]["all_tied"] and result["act1_clear"]["degenerate_ci"]
    assert result["act1_clear"]["discordance_upper95"] == pytest.approx(0.112928, abs=0.00001)
    assert result["act1_clear"]["by_seed"] == dict.fromkeys(SEEDS, 0)
    with pytest.raises(ValueError, match="expected"):
        validate_terminal_row(b["per_run"][0], expected_seed=SEEDS[0])
    b["per_run"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        family({"pilot": (a, b)})


def scale(view, call, clears=0, plan="a" * 64, version="v3-control"):
    export = sample(clears)
    run = f"scale/{version}/{plan}/{view}/fc-{call}"
    export["config"].update(
        plan=plan,
        objective="kl",
        epochs=1,
        training_commit="b" * 40,
        scale_run=run,
        adapter=f"/runs/{run}/adapter",
        view=view,
    )
    return export


def test_ordered_family_and_base():
    a, b, c = scale(NATURAL, 1), scale(BALANCED, 2), scale(EARLY, 3, 6)
    base = sample()
    base["config"]["adapter"] = None
    result = family(
        {"sampling": (b, c), "balance": (a, b), "recipe": (a, c), "early_base": (base, c)}, base_pairs={"early_base"}
    )
    assert result["sampling"]["act1_holm_p"] == 0.09375
    assert result["sampling"]["metrics"]["act1_clear"]["candidate_count"] == 6
    assert result["early_base"]["act1_holm_p"] is None
    assert family({"sampling": (b, c)})["sampling"]["act1_holm_p"] == 0.09375
    with pytest.raises(ValueError):
        family({"sampling": (c, b)})
    with pytest.raises(ValueError):
        family({"balance": (a, b), "sampling": (scale(BALANCED, 5), c)})
    with pytest.raises(ValueError):
        family({"sampling": (a, c)})
    with pytest.raises(ValueError):
        family({"early_base": (base, c)})
    with pytest.raises(ValueError):
        family({"early_base": (b, c)}, base_pairs={"early_base"})


@pytest.mark.parametrize(
    "changes",
    [
        {"training_commit": "c" * 40},
        {"epochs": 2},
        {"epochs": True},
        {"objective": "ce"},
        {"plan": "b" * 64},
        {"adapter": "wrong"},
        {"view": BALANCED},
        {"scale_run": None},
    ],
)
def test_provenance_fields(changes):
    candidate = scale(EARLY, 2)
    candidate["config"].update(changes)
    with pytest.raises(ValueError):
        family({"sampling": (scale(BALANCED, 1), candidate)})


def test_distinct_calls_and_separate_systems_check():
    with pytest.raises(ValueError, match="calls"):
        family({"sampling": (scale(BALANCED, 1), scale(EARLY, 1))})
    with pytest.raises(ValueError, match="plan"):
        family({"recipe": (scale(NATURAL, 1, version="v3", plan="c" * 64), scale(EARLY, 2))})


def test_sampling60k_is_a_separate_ordered_comparison():
    a = scale("matched_balanced_60000", 1, version="v4")
    b = scale("matched_early_60000", 2, version="v4")
    assert family({"sampling60k": (a, b)})["sampling60k"]["holm_family"] == ["sampling60k"]
    for name, pair in [("sampling60k", (b, a)), ("sampling", (a, b)), ("sampling60k", (sample(), sample()))]:
        with pytest.raises(ValueError):
            family({name: pair})


def test_controller_uses_registered_v4_contrast():
    balanced = "matched_balanced_60000"
    early = "matched_early_60000"
    a, b = scale(balanced, 1, version="v4"), scale(early, 2, version="v4")
    assert score_panel({balanced: a, early: b}) == family({"sampling60k": (a, b)})
    with pytest.raises(ValueError):
        score_panel({early: b, balanced: a})


def test_controller_requires_ordered_recovery_pair():
    a, b = scale("teacher", 1, version="recovery"), scale("student_mix", 2, version="recovery")
    assert score_panel({"teacher": a, "student_mix": b}) == family({"recovery": (a, b)})
    with pytest.raises(ValueError):
        score_panel({"student_mix": b, "teacher": a})
    with pytest.raises(ValueError):
        family({"sampling60k": (a, b)})


@pytest.mark.parametrize("version", ["nested_180000", "nested_595579"])
def test_nested_exports_require_explicit_base(version):
    base = sample()
    base["config"]["adapter"] = None
    trained = scale(version, 1, version=version)
    name = f"{version}_minus_base"
    comparison = score_panel({"base": base, version: trained})[name]
    assert comparison["comparison"] == "base"
    assert comparison["act1_holm_p"] is None
    assert comparison["provenance"]["candidate"]["version"] == version
    with pytest.raises(ValueError, match="explicit base"):
        family({name: (scale(version, 2, version=version), trained)})
    with pytest.raises(ValueError, match="invalid nested"):
        score_panel({"base": base, version: scale(EARLY, 1, version=version)})
    for changes in ({"objective": "ce"}, {"epochs": 2}):
        bad = scale(version, 1, version=version)
        bad["config"].update(changes)
        with pytest.raises(ValueError, match="invalid nested"):
            score_panel({"base": base, version: bad})


def test_decoder_contrasts():
    left, right = sample(), sample()
    right["config"]["decoder"] = "prefix"
    with pytest.raises(ValueError, match="mismatched decoder"):
        family({"kl": (left, right)})
    with pytest.raises(ValueError, match="mismatched decoder"):
        compare(left, right)
    left["config"]["decoder"] = "prefix"
    family({"kl": (left, right)})
    right["config"]["decoder"] = "unknown"
    with pytest.raises(ValueError, match="unsupported gameplay decoder"):
        family({"kl": (left, right)})


def test_health_scope_must_match():
    a, b = sample(), sample()
    b["config"]["health_summary"] = "rest_v1"
    with pytest.raises(ValueError, match="health summary"):
        family({"kl": (a, b)})
    with pytest.raises(ValueError, match="health summary"):
        compare(a, b)
    a["config"]["health_summary"] = "rest_v1"
    family({"kl": (a, b)})
    b["config"]["health_summary"] = "unknown"
    with pytest.raises(ValueError, match="unsupported health"):
        family({"kl": (a, b)})


@pytest.mark.parametrize("level", [0, 5])
def test_difficulty_is_explicit(level):
    row = sample()["per_run"][0] | {"ascension": level}
    validate_terminal_row(row, ascension=level)
    with pytest.raises(ValueError, match="settings"):
        validate_terminal_row(row)
    with pytest.raises(ValueError, match="difficulty"):
        validate_terminal_row(row, ascension=False)


def test_act1_target_is_separate_from_full_win():
    clear = sample(1)["per_run"][0] | {"stop_after_act": 0, "victory": True, "act_cleared": True, "defeat": False}
    loss = sample()["per_run"][0] | {"stop_after_act": 0}
    for row in [clear, loss]:
        validate_terminal_row(row, act1_only=True)
        with pytest.raises(ValueError):
            validate_terminal_row(row)
        with pytest.raises(ValueError):
            validate_terminal_row(row | {"run_won": True}, act1_only=True)
    with pytest.raises(ValueError):
        validate_terminal_row(clear | {"act_cleared": False}, act1_only=True)
