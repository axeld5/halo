"""Tests for the offline GRPO pipeline: the Halo config audit, rows, trainer checks, then live collection and the loop."""

import ast
import functools
import itertools
import json
import logging
import math
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.engine import Sts2EngineClient
from spire_halo.env.observation import find_hidden_keys
from spire_halo.env.prompts import render_observation_prompt
from spire_halo.evaluation.seeds import EVAL_COMBAT_SPECS, TRAIN_COMBAT_SPECS
from spire_halo.policies.backends import MockPolicyBackend
from spire_halo.policies.llm_policy import LLMActionPolicy
from spire_halo.policies.runner import take_decision
from spire_halo.tests.test_spire_env import live_engine
from spire_halo.training import checkpoints, grpo_iteration, halo_runner, iterative_grpo, rollout_collector
from spire_halo.training.checkpoints import (
    compute_adapter_delta,
    find_latest_checkpoint,
    verify_adapter_checkpoint_delta,
    verify_trainer_state,
)
from spire_halo.training.grpo_groups import OfflineGRPOGroup
from spire_halo.training.halo_runner import (
    REPO_ROOT,
    Z_NORM_STD_EPS,
    materialize_iteration_config,
    merge_adapter_into_base,
    prune_merged_base,
    run_dry_run_trainer,
)
from spire_halo.training.iterative_grpo import run_iterative_grpo
from spire_halo.training.rollout_collector import collect_grpo_rollouts, resolve_branch_reseed

TRAINING_DIR = REPO_ROOT / "spire_halo" / "training"
OFFLINE_GRPO_SCRIPT = str(halo_runner.OFFLINE_GRPO_SCRIPT)
SFT_SCRIPT = "scripts/training/sft.py"
CONFIG_SCRIPTS = {
    "grpo_inkling2_mini.yaml": OFFLINE_GRPO_SCRIPT,
    "grpo_gemma4_e4b.yaml": OFFLINE_GRPO_SCRIPT,
    "sft_inkling2_mini.yaml": SFT_SCRIPT,
    "sft_gemma4_e4b.yaml": SFT_SCRIPT,
}
GRPO_CONFIGS = [name for name, script in CONFIG_SCRIPTS.items() if script == OFFLINE_GRPO_SCRIPT]
INKLING_SFT_EXAMPLE = REPO_ROOT / "examples" / "sft" / "inkling2" / "inkling2-mini-1gpu-lora.yaml"
# Fields of the transformers and TRL base classes Halo's configs extend, as far as these configs set them; Halo's own
# classes are read from its source. `test_third_party_keys_are_ones_halo_itself_sets_or_reads` checks every entry.
THIRD_PARTY_FIELDS = {
    "transformers.TrainingArguments": frozenset(
        {
            "output_dir",
            "seed",
            "learning_rate",
            "lr_scheduler_type",
            "warmup_steps",
            "num_train_epochs",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "gradient_checkpointing",
            "gradient_checkpointing_kwargs",
            "save_strategy",
            "save_total_limit",
            "eval_strategy",
            "eval_steps",
            "logging_steps",
            "report_to",
        }
    ),
    "trl.ModelConfig": frozenset(
        {
            "model_name_or_path",
            "attn_implementation",
            "use_peft",
            "lora_r",
            "lora_alpha",
            "lora_dropout",
            "lora_target_modules",
        }
    ),
    "trl.SFTConfig": frozenset({"packing", "max_length", "dataset_num_proc"}),
}
# TRL's SFTConfig extends transformers' TrainingArguments.
THIRD_PARTY_PARENTS = {"trl.SFTConfig": ("transformers.TrainingArguments",)}

LIVE_SPECS = TRAIN_COMBAT_SPECS[:4]
PROMPT = [{"role": "system", "content": "Reply with one number."}, {"role": "user", "content": "actions:\n0 End turn"}]


def _assistant(text: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": text}]


GROUP = OfflineGRPOGroup(
    group_id="g",
    seed="S",
    step_index=0,
    prompt=PROMPT,
    completions=[_assistant("0"), _assistant("1")],
    rewards=[1.0, -0.5],
)


# --- The Halo config audit: every key read off Halo's own dataclass source, without importing Halo ---


@functools.cache
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _module_file(module: str) -> Path:
    path = REPO_ROOT / Path(*module.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def _imports(tree: ast.Module) -> dict[str, str]:
    return {
        alias.asname or alias.name: f"{node.module}.{alias.name}"
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module
        for alias in node.names
    }


def _top_level(tree: ast.Module, name: str) -> ast.AST | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == name for target in node.targets):
            return node.value
    return None


def _resolve(module: str, name: str) -> tuple[str, ast.AST] | str:
    """`name` as seen from `module`: (defining Halo module, its node), or the dotted name of a third-party symbol."""
    tree = _tree(_module_file(module))
    if (node := _top_level(tree, name)) is not None:
        return module, node
    dotted = _imports(tree).get(name)
    if dotted is None:
        raise AssertionError(f"{module} neither defines nor imports {name}")
    source, _, symbol = dotted.rpartition(".")
    if source.split(".")[0] != "halo":
        return f"{source.split('.')[0]}.{symbol}"
    return _resolve(source, symbol)


def _literal_choices(module: str, annotation: ast.AST) -> tuple[Any, ...] | None:
    if isinstance(annotation, ast.Subscript) and getattr(annotation.value, "id", None) == "Literal":
        elements = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
        return tuple(ast.literal_eval(element) for element in elements)
    if isinstance(annotation, ast.BinOp):
        sides = [_literal_choices(module, side) for side in (annotation.left, annotation.right)]
        if any(side is not None for side in sides):
            return tuple(choice for side in sides if side is not None for choice in side) + (None,)
        return None
    if isinstance(annotation, ast.Name) and annotation.id[0].isupper():
        resolved = _resolve(module, annotation.id)
        if isinstance(resolved, tuple) and not isinstance(resolved[1], ast.ClassDef):
            return _literal_choices(*resolved)
    return None


def _is_init_field(statement: ast.AnnAssign) -> bool:
    if (
        isinstance(statement.annotation, ast.Subscript)
        and getattr(statement.annotation.value, "id", None) == "ClassVar"
    ):
        return False
    value = statement.value
    if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "field":
        return not any(kw.arg == "init" and ast.literal_eval(kw.value) is False for kw in value.keywords)
    return True


def _class_schema(module: str, name: str) -> tuple[set[str], dict[str, tuple[Any, ...]], set[str]]:
    """The init fields of a Halo config class and its Halo bases, their Literal choices, and its third-party bases."""
    resolved = _resolve(module, name)
    if isinstance(resolved, str):
        return set(), {}, {resolved}
    module, node = resolved
    if not isinstance(node, ast.ClassDef):
        raise AssertionError(f"{module}.{name} is built at runtime, so its fields cannot be read from source")
    fields: set[str] = set()
    literals: dict[str, tuple[Any, ...]] = {}
    external: set[str] = set()
    # As dataclasses does: the bases' fields (the first base's last), then the class's own declarations over them,
    # where a ClassVar or field(init=False) removes a base's key.
    for base in reversed(node.bases):
        base_fields, base_literals, base_external = _class_schema(module, base.id)
        fields |= base_fields
        literals |= base_literals
        external |= base_external
    for statement in node.body:
        if not (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)):
            continue
        name = statement.target.id
        literals.pop(name, None)
        if not _is_init_field(statement):
            fields.discard(name)
            continue
        fields.add(name)
        if (choices := _literal_choices(module, statement.annotation)) is not None:
            literals[name] = choices
    return fields, literals, external


def _script_schema(script: str) -> tuple[set[str], dict[str, tuple[Any, ...]]]:
    """Every key the script's `parse_script_args` call accepts, and the Literal choices of Halo's own fields."""
    tree = _tree(REPO_ROOT / script)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "parse_script_args"
    ]
    assert len(calls) == 1, f"{script} should parse its configs in one parse_script_args call"
    imports = _imports(tree)
    keys: set[str] = set()
    literals: dict[str, tuple[Any, ...]] = {}
    owners: set[str] = set()
    for argument in calls[0].args:
        module, _, symbol = imports[argument.id].rpartition(".")
        if module.split(".")[0] == "halo":
            class_fields, class_literals, external = _class_schema(module, symbol)
        else:
            class_fields, class_literals, external = set(), {}, {f"{module.split('.')[0]}.{symbol}"}
        keys |= class_fields
        literals |= class_literals
        owners |= external
    while parents := {parent for owner in owners for parent in THIRD_PARTY_PARENTS.get(owner, ())} - owners:
        owners |= parents
    unknown_owners = owners - set(THIRD_PARTY_FIELDS)
    assert not unknown_owners, f"{script} parses third-party classes {unknown_owners} the audit has no fields for"
    return keys | set().union(*(THIRD_PARTY_FIELDS[owner] for owner in owners)), literals


def _config(name: str) -> dict[str, Any]:
    return yaml.safe_load((TRAINING_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(CONFIG_SCRIPTS))
def test_every_config_key_is_a_field_its_halo_script_declares(name):
    keys, literals = _script_schema(CONFIG_SCRIPTS[name])
    config = _config(name)
    assert not set(config) - keys, f"{name} sets keys no config of {CONFIG_SCRIPTS[name]} declares"
    for key, value in config.items():
        if key in literals:
            assert value in literals[key], f"{name}: {key}={value!r} is not one of {literals[key]}"


def test_the_audit_reads_halo_fields_and_rejects_strangers():
    keys, literals = _script_schema(OFFLINE_GRPO_SCRIPT)
    assert {"kl_beta", "drop_degenerate_groups", "use_chunked_grpo_logprobs", "pad_token", "moe_balancing"} <= keys
    assert {"expert_parallel_size", "dataset", "seed"} <= keys
    # Not keys: a ClassVar (OfflineGRPOScriptArguments.conversation_field), a field(init=False) and SFT-only fields.
    assert not {"conversation_field", "max_length", "packing", "RETIRED_CHOICES"} & keys
    assert literals["loss_type"] == ("grpo", "dapo", "dr_grpo")
    assert "none" in literals["moe_balancing"]
    sft_keys, _ = _script_schema(SFT_SCRIPT)
    assert {"packing", "max_length", "conversation_field", "assistant_message_template"} <= sft_keys
    assert "kl_beta" not in sft_keys


@functools.cache
def _example_keys() -> frozenset[str]:
    return frozenset(
        key for path in (REPO_ROOT / "examples").rglob("*.yaml") for key in yaml.safe_load(path.read_text()) or {}
    )


@functools.cache
def _halo_source() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in (REPO_ROOT / "halo").rglob("*.py"))


def test_third_party_keys_are_ones_halo_itself_sets_or_reads():
    for owner, keys in THIRD_PARTY_FIELDS.items():
        for key in keys:
            evidence = key in _example_keys() or re.search(rf"\.{key}\b", _halo_source())
            assert evidence, f"{owner}.{key} is set by no shipped example and read nowhere in halo/"


@pytest.mark.parametrize("name", GRPO_CONFIGS)
def test_grpo_configs_state_a_valid_objective_and_a_loadable_save(name):
    config = _config(name)
    assert config["loss_type"] != "bnpo" and config["kl_beta"] >= 0.0 and config["min_log_prob"] < 0.0
    assert config["drop_degenerate_groups"] is True and config["use_peft"] is True
    assert (config["save_strategy"], config["logging_steps"], config["report_to"]) == ("steps", 1, "none")
    # The placeholder test split then holds trained groups only, which drop_degenerate_groups cannot empty; it is
    # neither evaluated nor mapped for generation examples.
    assert "test_size" not in config
    assert (config["eval_strategy"], config["generate_eval_examples"]) == ("no", False)


@pytest.mark.parametrize("name", ["grpo_inkling2_mini.yaml", "sft_inkling2_mini.yaml"])
def test_inkling_configs_take_the_shipped_recipe_model_settings(name):
    config, example = _config(name), yaml.safe_load(INKLING_SFT_EXAMPLE.read_text())
    for key in ("model_name_or_path", "pad_token", "moe_balancing", "lora_target_modules", "lora_dropout"):
        assert config[key] == example[key], key
    assert config["pad_token"] == "<|endoftext|>"


def test_sft_config_keeps_the_shipped_recipe_memory_shape():
    config, example = _config("sft_inkling2_mini.yaml"), yaml.safe_load(INKLING_SFT_EXAMPLE.read_text())
    for key in ("packing", "max_length", "per_device_train_batch_size", "gradient_accumulation_steps"):
        assert config[key] == example[key], key
    assert config["report_to"] == "none"


@pytest.mark.parametrize("name", GRPO_CONFIGS)
def test_grpo_configs_step_on_32_rows_at_a_lora_rate_that_never_decays(name):
    config = _config(name)
    assert config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] == 32
    assert (config["learning_rate"], config["lr_scheduler_type"]) == (3.0e-05, "constant")


@pytest.mark.parametrize("name", [name for name, script in CONFIG_SCRIPTS.items() if script == SFT_SCRIPT])
def test_sft_configs_evaluate_at_a_fraction_of_the_run(name):
    config = _config(name)
    assert config["eval_strategy"] == "steps" and 0.0 < config["eval_steps"] < 1.0


def test_gemma_e4b_config_keeps_the_stock_template_on_sdpa():
    config = _config("grpo_gemma4_e4b.yaml")
    assert config["model_name_or_path"] == "google/gemma-4-E4B-it" and config["attn_implementation"] == "sdpa"
    assert "chat_template" not in config and "force_chat_template" not in config


def test_mirrored_halo_constants_match_halo():
    tree = _tree(REPO_ROOT / "halo" / "trainers" / "grpo" / "objective" / "advantages.py")
    assert ast.literal_eval(_top_level(tree, "STD_EPS")) == Z_NORM_STD_EPS
    clips = [
        tuple(ast.literal_eval(argument) for argument in node.args[1:])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "clip"
    ]
    assert clips == [(-halo_runner.ADVANTAGE_CLIP, halo_runner.ADVANTAGE_CLIP)]
    corpus = _tree(REPO_ROOT / "halo" / "data" / "sources" / "corpus.py")
    assert ast.literal_eval(_top_level(corpus, "_PLACEHOLDER_TEST_ROWS")) == halo_runner.HALO_PLACEHOLDER_TEST_ROWS


# --- Rows ---


def test_a_group_becomes_exactly_the_halo_row():
    row = GROUP.to_halo_row()
    assert row == {"prompt": PROMPT, "completions": [_assistant("0"), _assistant("1")], "rewards": [1.0, -0.5]}
    assert row["prompt"] is not GROUP.prompt
    assert not GROUP.is_degenerate and replace(GROUP, rewards=[0.5, 0.5]).is_degenerate


def test_an_empty_reply_stays_verbatim():
    # Halo renders an empty reply as the template's header and closer, so the row keeps what the model wrote.
    assert replace(GROUP, completions=[_assistant(""), _assistant("1")]).to_halo_row()["completions"][0] == _assistant(
        ""
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"rewards": [1.0]}, "at least two"),
        ({"completions": [_assistant("0")], "rewards": [1.0]}, "at least two"),
        ({"rewards": [1.0, 2.0, 3.0]}, "at least two completions and one reward each"),
        ({"rewards": [1.0, math.nan]}, "finite"),
        ({"rewards": [math.inf, 1.0]}, "finite"),
        ({"rewards": [True, 1.0]}, "finite"),
        ({"prompt": []}, "holds no message"),
        ({"prompt": [{"role": "user", "content": "  "}]}, "empty content"),
        ({"prompt": [{"role": "user", "content": '{"hand": [], "draw": [1, 2]}'}]}, "hidden keys"),
        ({"prompt": [{"role": "user", "content": "hp 80/80\nrng_counters: Shuffle 3\nactions:"}]}, "rng_counters"),
        ({"prompt": [{"role": "user", "content": "enemy 0 Seapunk {'move': 'SEA_KICK_MOVE'}"}]}, "'move'"),
        ({"prompt": [{"role": "user", "content": "x", "name": "n"}]}, "message"),
        ({"completions": [_assistant("0"), [{"role": "user", "content": "1"}]]}, "role 'assistant'"),
        ({"completions": [_assistant("0"), _assistant("1") * 2]}, "one assistant message"),
    ],
)
def test_malformed_groups_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        replace(GROUP, **change).to_halo_row()


def test_a_compact_prompt_with_pile_lines_and_card_names_passes_the_hidden_key_check():
    text = "IRONCLAD Combat round 1 turn 1\nhand: 0 Draw(1), 1 Remove(0)\ndraw 5: Strike(1) x5\nactions:\n0 End turn"
    assert replace(GROUP, prompt=[{"role": "user", "content": text}]).to_halo_row()["prompt"][0]["content"] == text


def test_branch_reseeds_are_fixed_by_their_coordinates_and_fit_the_engine():
    reseeds = {
        resolve_branch_reseed(0, spec, step, branch) for spec in range(4) for step in range(3) for branch in range(4)
    }
    assert len(reseeds) == 48 and all(0 <= reseed < 2**32 for reseed in reseeds)
    assert resolve_branch_reseed(7, 1, 2, 3) == resolve_branch_reseed(7, 1, 2, 3) != resolve_branch_reseed(8, 1, 2, 3)


# --- Trainer outputs ---


def _write_state(directory: Path, losses: list[float]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    history = [{"step": index + 1, "loss": loss} for index, loss in enumerate(losses)]
    (directory / "trainer_state.json").write_text(json.dumps({"global_step": len(losses), "log_history": history}))


def test_trainer_state_is_read_from_the_latest_complete_checkpoint(tmp_path):
    _write_state(tmp_path / "checkpoint-2", [0.5, 0.25])
    _write_state(tmp_path / "checkpoint-10", [0.5, 0.25, 0.125])
    (tmp_path / "checkpoint-12").mkdir()  # no trainer_state.json: an interrupted save
    assert find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint-10"
    assert verify_trainer_state(tmp_path)["global_step"] == 3
    _write_state(tmp_path, [1.0])
    assert verify_trainer_state(tmp_path)["global_step"] == 1


@pytest.mark.parametrize("losses", [[0.5, math.nan], [math.inf], []])
def test_a_missing_or_non_finite_loss_fails(tmp_path, losses):
    _write_state(tmp_path / "checkpoint-1", losses)
    with pytest.raises(RuntimeError, match="non-finite|no step with a loss"):
        verify_trainer_state(tmp_path)


def test_no_trainer_state_fails(tmp_path):
    assert find_latest_checkpoint(tmp_path) is None
    with pytest.raises(RuntimeError, match="holds no trainer_state.json"):
        verify_trainer_state(tmp_path)


def test_adapter_delta_is_the_l2_norm_of_the_change():
    before = {"a.lora_A.weight": [[1.0, 2.0]], "a.lora_B.weight": [0.0, 0.0]}
    assert compute_adapter_delta(before, before) == 0.0
    after = {"a.lora_A.weight": [[1.0, 2.0]], "a.lora_B.weight": [3.0, 4.0]}
    assert compute_adapter_delta(before, after) == 5.0
    with pytest.raises(ValueError, match="different tensors"):
        compute_adapter_delta(before, {"a.lora_B.weight": [0.0, 0.0]})
    with pytest.raises(ValueError, match="changed size"):
        compute_adapter_delta(before, {**after, "a.lora_B.weight": [1.0]})
    with pytest.raises(ValueError, match="not finite"):
        compute_adapter_delta(before, {**after, "a.lora_B.weight": [math.nan, 0.0]})


def _write_json_adapter(directory: Path, tensors: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / checkpoints.DRY_RUN_ADAPTER_FILE).write_text(json.dumps(tensors))
    return directory


def test_adapter_checkpoint_delta_measures_lora_b_from_zero_and_fails_when_nothing_moved(tmp_path):
    trained = _write_json_adapter(tmp_path / "trained", {"x.lora_A.weight": [9.0], "x.lora_B.weight": [0.0, 2.0]})
    assert verify_adapter_checkpoint_delta(None, trained) == 2.0
    untouched = _write_json_adapter(tmp_path / "untouched", {"x.lora_A.weight": [9.0], "x.lora_B.weight": [0.0, 0.0]})
    with pytest.raises(RuntimeError, match="did not change"):
        verify_adapter_checkpoint_delta(None, untouched)
    with pytest.raises(RuntimeError, match="did not change"):
        verify_adapter_checkpoint_delta(trained, trained)
    assert verify_adapter_checkpoint_delta(untouched, trained) == 2.0
    with pytest.raises(FileNotFoundError):
        verify_adapter_checkpoint_delta(None, tmp_path)


def test_adapter_checkpoint_delta_reads_safetensors(tmp_path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    lora_b = "base_model.model.layers.0.self_attn.q_proj.lora_B.weight"
    tensors = {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(2, 4), lora_b: torch.zeros(4, 2)}
    (tmp_path / "zero").mkdir()
    save_file(tensors, str(tmp_path / "zero" / "adapter_model.safetensors"))
    (tmp_path / "trained").mkdir()
    save_file(
        {**tensors, lora_b: torch.full((4, 2), 0.5, dtype=torch.bfloat16)},
        str(tmp_path / "trained" / "adapter_model.safetensors"),
    )
    assert verify_adapter_checkpoint_delta(None, tmp_path / "trained") == pytest.approx(math.sqrt(8 * 0.25))
    with pytest.raises(RuntimeError, match="did not change"):
        verify_adapter_checkpoint_delta(None, tmp_path / "zero")


def test_materialized_config_sets_the_iteration_and_keeps_the_rest(tmp_path):
    base = TRAINING_DIR / "grpo_inkling2_mini.yaml"
    path = materialize_iteration_config(
        base,
        dataset_path=tmp_path / "grpo.jsonl",
        output_dir=tmp_path / "iter_2" / "trainer",
        seed=7,
        extra_overrides={"model_name_or_path": "/merged"},
    )
    assert path == tmp_path / "iter_2" / "iter_config.yaml"
    config, original = yaml.safe_load(path.read_text()), _config("grpo_inkling2_mini.yaml")
    assert config["dataset"] == [str((tmp_path / "grpo.jsonl").resolve())]
    assert (config["output_dir"], config["seed"]) == (str((tmp_path / "iter_2" / "trainer").resolve()), 7)
    assert config["model_name_or_path"] == "/merged"
    changed = {"dataset", "output_dir", "seed", "model_name_or_path"}
    assert {key: value for key, value in config.items() if key not in changed} == {
        key: value for key, value in original.items() if key not in changed
    }
    keys, _ = _script_schema(OFFLINE_GRPO_SCRIPT)
    assert set(config) <= keys


def _write_rows(path: Path, groups: list[OfflineGRPOGroup]) -> Path:
    path.write_text("".join(json.dumps(group.to_halo_row()) + "\n" for group in groups))
    return path


def test_dry_run_trainer_steps_on_spread_groups_and_skips_tied_ones(tmp_path):
    tied = replace(GROUP, completions=[_assistant("0"), _assistant("2")], rewards=[1.0, 1.0])
    rows = _write_rows(tmp_path / "grpo.jsonl", [GROUP, tied, GROUP])
    output = run_dry_run_trainer(rows, tmp_path / "trainer", iteration=1, seed=0)
    checkpoint = find_latest_checkpoint(output)
    assert checkpoint == output / "checkpoint-2"
    state = verify_trainer_state(output)
    assert (state["global_step"], state["dropped_degenerate_groups"]) == (2, 1)
    assert verify_adapter_checkpoint_delta(None, checkpoint) > 0.0
    # Halo's z-norm of [1, -0.5]: sample std, plus its epsilon.
    advantage = 0.75 / (math.sqrt(2 * 0.75**2) + Z_NORM_STD_EPS)
    weights = json.loads((checkpoint / "adapter_model.json").read_text())[
        "base_model.model.dry_run_head.lora_B.weight"
    ]
    # Each step moves the head by -lr * gradient = lr * advantage * (f("0") - f("1")) / 2, and two steps ran.
    first, second = halo_runner._text_features("0"), halo_runner._text_features("1")
    rate = halo_runner.DRY_RUN_LEARNING_RATE
    assert weights == pytest.approx([rate * advantage * (a - b) for a, b in zip(first, second, strict=True)])


def test_the_merge_loads_the_base_onto_the_gpu_with_a_flag_the_merge_script_declares(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(halo_runner.subprocess, "run", lambda command, **kwargs: commands.append(command))
    merge_adapter_into_base(tmp_path / "adapter", tmp_path / "merged", repo_root=tmp_path)
    [command] = commands
    assert command[command.index("--device_map") + 1] == "auto"
    script = (REPO_ROOT / halo_runner.MERGE_ADAPTER_SCRIPT).read_text()
    assert "add_device_map_arg(parser)" in script and "device_map=args.device_map" in script
    assert '"--device_map"' in (REPO_ROOT / "scripts" / "cli_arguments.py").read_text()


def test_a_merged_base_is_pruned_unless_the_latest_adapter_trains_on_it(tmp_path):
    adapter, merged = tmp_path / "iter_3" / "trainer" / "checkpoint-4", tmp_path / "iter_2" / "merged_base"
    adapter.mkdir(parents=True)
    for base in (merged, merged.parent.parent / "iter_3" / "merged_base"):
        (merged / "model.safetensors").parent.mkdir(parents=True, exist_ok=True)
        (merged / "model.safetensors").write_text("weights")
        (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
        prune_merged_base(merged.parent, adapter)
        assert merged.is_dir() == (base == merged)
    prune_merged_base(tmp_path / "iter_1", adapter)


def test_dry_run_trainer_refuses_a_used_output_dir(tmp_path):
    rows = _write_rows(tmp_path / "grpo.jsonl", [GROUP])
    run_dry_run_trainer(rows, tmp_path / "out", iteration=1, seed=0)
    with pytest.raises(ValueError, match="not empty"):
        run_dry_run_trainer(rows, tmp_path / "out", iteration=2, seed=0)


def test_the_loop_checks_its_settings_before_starting_an_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(iterative_grpo, "SpireEnv", lambda: pytest.fail("an engine started"))
    for kwargs in ({"group_size": 1}, {"grouping": "tree"}, {"iterations": 0}, {"num_states": 0}, {"eval_seeds": 99}):
        with pytest.raises(ValueError):
            run_iterative_grpo(_mock_policy(0), TRAINING_DIR / "grpo_gemma4_e4b.yaml", tmp_path, **kwargs)


def test_dry_run_trainer_refuses_all_tied_groups_and_malformed_rows(tmp_path):
    rows = _write_rows(tmp_path / "tied.jsonl", [replace(GROUP, rewards=[0.0, 0.0])])
    with pytest.raises(ValueError, match="removed every one"):
        run_dry_run_trainer(rows, tmp_path / "out", iteration=1, seed=0)
    (tmp_path / "extra.jsonl").write_text(json.dumps({**GROUP.to_halo_row(), "seed": "S"}) + "\n")
    with pytest.raises(ValueError, match="not prompt/completions/rewards"):
        run_dry_run_trainer(tmp_path / "extra.jsonl", tmp_path / "out", iteration=1, seed=0)


def test_collection_refuses_bad_settings():
    policy = LLMActionPolicy(MockPolicyBackend(mode="compact"), prompt_mode="compact")
    for kwargs in ({"group_size": 1}, {"branch_points": 0}, {"branch_stride": 0}, {"grouping": "tree"}):
        with pytest.raises(ValueError):
            collect_grpo_rollouts(None, policy, LIVE_SPECS, **kwargs)
    with pytest.raises(ValueError, match="no combat spec"):
        collect_grpo_rollouts(None, policy, [])


# --- Live: the engine ---


@pytest.fixture(scope="module")
def client():
    with Sts2EngineClient() as engine_client:
        yield engine_client


@pytest.fixture
def env(client):
    with SpireEnv(client=client, max_invalid_actions=3) as spire_env:
        yield spire_env
    assert client.returncode is None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _mock_policy(seed: int, mode: str = "compact") -> LLMActionPolicy:
    return LLMActionPolicy(MockPolicyBackend(mode=mode, seed=seed), prompt_mode=mode)


@live_engine
def test_live_root_groups_share_the_opening_prompt(env, tmp_path):
    groups, summary = collect_grpo_rollouts(
        env,
        _mock_policy(0, "json"),
        LIVE_SPECS,
        group_size=3,
        trajectories_out=tmp_path / "trajectories.jsonl",
        grpo_out=tmp_path / "grpo.jsonl",
    )
    assert [group.group_id for group in groups] == [f"{spec.seed}/root" for spec in LIVE_SPECS]
    for group, spec in zip(groups, LIVE_SPECS, strict=True):
        assert group.prompt == render_observation_prompt(env.reset(**asdict(spec)), mode="json")
        assert not find_hidden_keys(json.loads(group.prompt[1]["content"]))
        assert (group.seed, group.step_index, len(group.completions)) == (spec.seed, 0, 3)
    rows = _read_jsonl(tmp_path / "grpo.jsonl")
    assert rows == [group.to_halo_row() for group in groups]
    assert all(list(row) == ["prompt", "completions", "rewards"] for row in rows)
    trajectories = _read_jsonl(tmp_path / "trajectories.jsonl")
    assert len(trajectories) == summary.total_episodes == 12
    assert [line["trace"]["reward"] for line in trajectories] == [
        reward for group in groups for reward in group.rewards
    ]
    assert [line["trace"]["decisions"][0]["raw_text"] for line in trajectories] == [
        completion[0]["content"] for group in groups for completion in group.completions
    ]
    assert summary.grouping == "root" and summary.total_groups == 4
    assert summary.non_degenerate_groups + summary.degenerate_groups == 4 and summary.non_degenerate_groups > 0
    assert summary.wins + summary.losses + summary.truncations + summary.invalid_terminations == 12
    assert (summary.parse_success_rate, summary.illegal_action_rate) == (1.0, 0.0)


@live_engine
def test_live_snapshot_branches_share_their_state_and_replay_exactly(env, tmp_path):
    kwargs = {"group_size": 3, "grouping": "snapshot_branch", "branch_points": 2, "branch_stride": 2, "seed": 5}
    groups, summary = collect_grpo_rollouts(
        env,
        _mock_policy(1),
        LIVE_SPECS[:3],
        trajectories_out=tmp_path / "t.jsonl",
        grpo_out=tmp_path / "a.jsonl",
        **kwargs,
    )
    assert 0 < summary.total_groups == len(groups) <= 6 and summary.total_episodes == 3 * len(groups)
    assert summary.non_degenerate_groups > 0
    for spec in LIVE_SPECS[:3]:
        steps = [group.step_index for group in groups if group.seed == spec.seed]
        assert 1 <= len(steps) <= 2 and all(later - earlier >= 2 for earlier, later in itertools.pairwise(steps))
    trajectories = _read_jsonl(tmp_path / "t.jsonl")
    for group in groups:
        branches = [line for line in trajectories if line["group_id"] == group.group_id]
        assert len(branches) == 3 and {line["first_step"] for line in branches} == {group.step_index}
        for line, completion, reward in zip(branches, group.completions, group.rewards, strict=True):
            reply = line["trace"]["decisions"][group.step_index]
            assert reply["raw_text"] == completion[0]["content"] and line["trace"]["reward"] == reward
            assert line["trace"]["steps"] >= group.step_index
    # The same seeds replay the same branches; another reseed draws other futures from the same states.
    collect_grpo_rollouts(env, _mock_policy(1), LIVE_SPECS[:3], grpo_out=tmp_path / "b.jsonl", **kwargs)
    assert (tmp_path / "a.jsonl").read_text() == (tmp_path / "b.jsonl").read_text()
    reseeded, _ = collect_grpo_rollouts(env, _mock_policy(1), LIVE_SPECS[:3], **(kwargs | {"seed": 6}))
    assert [group.prompt for group in reseeded][0] == groups[0].prompt
    assert [group.rewards for group in reseeded] != [group.rewards for group in groups]


@live_engine
def test_live_a_reseed_that_changes_the_visible_state_is_refused(env, monkeypatch):
    restore = env.restore

    def leaky_restore(snapshot=0, *, reseed=None):
        observation = restore(snapshot, reseed=reseed)
        return observation if reseed is None else observation | {"hp": observation["hp"] - 1}

    monkeypatch.setattr(env, "restore", leaky_restore)
    with pytest.raises(RuntimeError, match="changed the visible state"):
        collect_grpo_rollouts(env, _mock_policy(0), LIVE_SPECS[:1], group_size=2, grouping="snapshot_branch")


@live_engine
def test_live_iterative_dry_run_trains_verifies_and_reloads(env, tmp_path, caplog):
    policy = _mock_policy(0)
    with caplog.at_level(logging.INFO, logger="spire_halo"):
        summary = run_iterative_grpo(
            policy,
            TRAINING_DIR / "grpo_inkling2_mini.yaml",
            tmp_path,
            num_states=4,
            group_size=3,
            iterations=2,
            eval_seeds=4,
            dry_run_trainer=True,
            config_overrides={"learning_rate": 3e-5},
            env=env,
        )
    assert summary["settings"]["config_overrides"] == {"learning_rate": 3e-5}
    checkpoints = [Path(record["adapter_dir"]) for record in summary["iterations"]]
    assert policy.backend.loaded_adapters == [str(path) for path in checkpoints]
    assert policy.backend.unloads == 2
    for iteration, (record, checkpoint) in enumerate(zip(summary["iterations"], checkpoints, strict=True), start=1):
        iteration_dir = tmp_path / f"iter_{iteration}"
        assert checkpoint == find_latest_checkpoint(iteration_dir / "trainer")
        assert record["global_step"] == record["rollouts"]["non_degenerate_groups"] > 0
        assert all(math.isfinite(loss) for loss in record["losses"]) and record["adapter_delta"] > 0.0
        rows = _read_jsonl(iteration_dir / "grpo.jsonl")
        assert len(rows) == record["rollouts"]["total_groups"] == 4
        config = yaml.safe_load((iteration_dir / "iter_config.yaml").read_text())
        assert config["dataset"] == [str((iteration_dir / "grpo.jsonl").resolve())]
        assert config["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini"
        assert config["learning_rate"] == 3e-5
    for key in ("baseline_eval", "post_update_eval"):
        assert summary[key]["combats"] == 4
        assert [row["seed"] for row in summary[key]["per_seed"]] == [spec.seed for spec in EVAL_COMBAT_SPECS[:4]]
    assert json.loads((tmp_path / "run_summary.json").read_text()) == json.loads(json.dumps(summary))
    sequence = [
        "ENV initialized",
        "LLM action",
        "ENV step",
        "combat finished",
        "trajectory reward",
        "optimizer step",
        "updated policy loaded",
    ]
    messages = [record.getMessage() for record in caplog.records]
    positions = [
        next(index for index, message in enumerate(messages) if message.startswith(stage)) for stage in sequence
    ]
    assert positions == sorted(positions)


@live_engine
def test_live_loop_stops_before_training_on_all_tied_groups(env, tmp_path, monkeypatch):
    def tied_rollouts(*args, **kwargs):
        groups, summary = collect_grpo_rollouts(*args, **kwargs)
        return groups, replace(summary, non_degenerate_groups=0, degenerate_groups=summary.total_groups)

    monkeypatch.setattr(grpo_iteration, "collect_grpo_rollouts", tied_rollouts)
    with pytest.raises(RuntimeError, match="all-alike rewards"):
        run_iterative_grpo(
            _mock_policy(0),
            TRAINING_DIR / "grpo_gemma4_e4b.yaml",
            tmp_path,
            num_states=1,
            group_size=2,
            eval_seeds=1,
            dry_run_trainer=True,
            env=env,
        )
    assert not (tmp_path / "iter_1" / "trainer").exists()


@live_engine
def test_live_real_path_trains_each_iteration_on_the_previous_adapter_merged(env, tmp_path, monkeypatch):
    merges, runs = [], []

    def fake_merge(adapter_dir, merged_dir, *, repo_root):
        # The adapter being merged trained on its own iteration's merged base, which must still be there.
        trained_on = adapter_dir.parents[1] / "merged_base"
        assert trained_on.is_dir() or adapter_dir.parents[1].name == "iter_1"
        merges.append((adapter_dir, merged_dir))
        merged_dir.mkdir(parents=True)
        (merged_dir / "model.safetensors").write_text("weights")
        return merged_dir

    def fake_halo_run(config_path, *, repo_root):
        config = yaml.safe_load(config_path.read_text())
        runs.append(config)
        return run_dry_run_trainer(Path(config["dataset"][0]), Path(config["output_dir"]), iteration=len(runs), seed=0)

    monkeypatch.setattr(halo_runner, "merge_adapter_into_base", fake_merge)
    monkeypatch.setattr(halo_runner, "run_halo_offline_grpo", fake_halo_run)
    summary = run_iterative_grpo(
        _mock_policy(0),
        TRAINING_DIR / "grpo_inkling2_mini.yaml",
        tmp_path,
        group_size=3,
        iterations=3,
        eval_seeds=1,
        env=env,
    )
    adapters = [Path(record["adapter_dir"]) for record in summary["iterations"]]
    assert merges == [
        (adapters[0], tmp_path / "iter_2" / "merged_base"),
        (adapters[1], tmp_path / "iter_3" / "merged_base"),
    ]
    assert [config["model_name_or_path"] for config in runs] == [
        "thinkingmachines/Inkling-2-Mini",
        str((tmp_path / "iter_2" / "merged_base").resolve()),
        str((tmp_path / "iter_3" / "merged_base").resolve()),
    ]
    # Only the merged base the last adapter trained on is kept.
    assert [path.parent.name for path in sorted(tmp_path.glob("iter_*/merged_base"))] == ["iter_3"]


@live_engine
def test_live_loop_refuses_a_placeholder_test_split_of_tied_groups(env, tmp_path, monkeypatch):
    def tied_head(*args, **kwargs):
        groups, summary = collect_grpo_rollouts(*args, **kwargs)
        return [replace(group, rewards=[0.0] * len(group.rewards)) for group in groups], summary

    monkeypatch.setattr(grpo_iteration, "collect_grpo_rollouts", tied_head)
    with pytest.raises(RuntimeError, match="Halo takes as the test split"):
        run_iterative_grpo(
            _mock_policy(0),
            TRAINING_DIR / "grpo_gemma4_e4b.yaml",
            tmp_path,
            num_states=1,
            group_size=2,
            eval_seeds=1,
            dry_run_trainer=True,
            env=env,
        )


@live_engine
def test_live_an_invalid_spine_reply_never_branches_the_same_state_twice(env, monkeypatch):
    invalid = LLMActionPolicy(MockPolicyBackend(mode="compact", scripted_outputs=["pass"] * 2), prompt_mode="compact")
    spine_calls = []

    def first_two_spine_replies_invalid(env, policy, observation, *, step_index):
        spine_calls.append(step_index)
        return take_decision(env, invalid if len(spine_calls) <= 2 else policy, observation, step_index=step_index)

    monkeypatch.setattr(rollout_collector, "take_decision", first_two_spine_replies_invalid)
    kwargs = {"group_size": 2, "grouping": "snapshot_branch", "branch_points": 3, "branch_stride": 1}
    groups, _ = collect_grpo_rollouts(env, _mock_policy(0), LIVE_SPECS[:1], **kwargs)
    prompts = [json.dumps(group.prompt) for group in groups]
    assert len(groups) == 3 and len(set(prompts)) == 3
    assert [group.step_index for group in groups][:2] == [0, 3]
