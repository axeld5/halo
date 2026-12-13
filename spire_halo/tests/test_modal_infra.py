"""Tests for the Linux game bundle, the Modal job specs (POCs, eval, distillation and full-run eval), the staging CLI
and the Modal app (on a stub `modal`).

The live tests stage a bundle from the local install and play combats on an engine booted from it alone.
"""

import ast
import importlib
import json
import platform
import re
import struct
import subprocess
import sys
import types
from pathlib import Path, PurePosixPath
from typing import Any, get_args

import pytest
import yaml

from spire_halo.env.adapter import SpireEnv
from spire_halo.env.engine import (
    DOTNET_BIN_ENV,
    GAME_DIR_ENV,
    HEADLESS_DLL_ENV,
    EngineCommand,
    Sts2EngineClient,
    resolve_dotnet_bin,
    resolve_game_dir,
)
from spire_halo.env.localization import TABLES, LocalizationCatalog
from spire_halo.evaluation import benchmark, run_benchmark
from spire_halo.infra.bundle import (
    MANIFEST_FILE,
    RUNTIMECONFIG_PATHS,
    is_stageable_game_file,
    managed_game_assemblies,
    remote_sts2_env,
    rewrite_runtimeconfig,
    stage_linux_bundle,
    verify_bundle,
)
from spire_halo.infra.distill_jobs import (
    DEFAULT_DISTILL_EVAL_DATA,
    DEFAULT_DISTILL_LORA_TARGETS,
    DEFAULT_DISTILL_TRAIN_DATA,
    build_distill_args,
    build_full_run_eval_args,
)
from spire_halo.infra.jobs import (
    DEFAULT_GRPO_CONFIG,
    DEFAULT_POLICY_MODEL,
    DOTNET_INSTALL_COMMANDS,
    GPU_ENV,
    GPU_IMAGE_MAP,
    GPU_MEMORY_GB,
    HALO_BLACKWELL_IMAGE,
    HALO_HOPPER_IMAGE,
    HF_SECRET_ENV,
    build_eval_args,
    build_image_env,
    build_poc1_args,
    build_poc2_args,
    build_smoke_args,
    find_model_pad_token,
    reject_undersized_training_gpu,
    resolve_gpu,
)
from spire_halo.infra.pe_header import (
    PE_MACHINE_AMD64,
    PE_MACHINE_ARM64,
    PE_MACHINE_I386,
    TARGET_MACHINES,
    TargetArch,
    read_pe_machine,
)
from spire_halo.policies.random_policy import RandomLegalPolicy
from spire_halo.scripts import colab_canary, poc1_combat, smoke_test, stage_modal_game
from spire_halo.tests.test_spire_env import live_engine
from spire_halo.training import iterative_grpo
from spire_halo.training.iterative_grpo import REPO_ROOT, RUN_SUMMARY_FILE

MODAL_APP_PATH = REPO_ROOT / "spire_halo" / "infra" / "modal_app.py"
INKLING_PAD_TOKEN = "<|endoftext|>"
GEMMA_E4B = "google/gemma-4-E4B-it"
RID_TARGET = ".NETCoreApp,Version=v9.0/osx-arm64"
# The shapes of a real install: game assemblies (one under a NuGet lib/ path), the runtime pack's DLLs, native files.
MANAGED = {
    "sts2/0.1.0": "sts2.dll",
    "GodotSharp/4.5.1": "lib/net8.0/GodotSharp.dll",
    "0Harmony/2.4.2.0": "0Harmony.dll",
    "System.IO.Hashing/9.0.0": "lib/net9.0/System.IO.Hashing.dll",
    "SmartFormat/3.3.0": "lib/netstandard2.1/SmartFormat.dll",
}
RUNTIME_PACK_DLLS = ("System.Private.CoreLib.dll", "System.Runtime.dll", "mscorlib.dll", "netstandard.dll")
NATIVE_FILES = ("libcoreclr.dylib", "libsteam_api.dylib", "createdump")
SHA256 = re.compile(r"[0-9a-f]{64}")
LIVE_COMBATS = 2
# The CPU of this host's .NET runtime, which the live tests boot the staged bundle on.
HOST_ARCH = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"


def _deps() -> dict[str, Any]:
    target: dict[str, Any] = {library: {"runtime": {asset: {}}} for library, asset in MANAGED.items()}
    target["runtimepack.Microsoft.NETCore.App.Runtime.osx-arm64/9.0.7"] = {
        "runtime": {name: {} for name in RUNTIME_PACK_DLLS},
        "native": {name: {} for name in NATIVE_FILES},
    }
    target["Godot.SourceGenerators/4.5.1"] = {}
    return {"runtimeTarget": {"name": RID_TARGET}, "targets": {".NETCoreApp,Version=v9.0": {}, RID_TARGET: target}}


def _runtimeconfig(engine_dir: Path) -> dict[str, Any]:
    return {
        "runtimeOptions": {
            "tfm": "net9.0",
            "framework": {"name": "Microsoft.NETCore.App", "version": "9.0.0"},
            "configProperties": {
                "Sts2GameDir": "/Users/someone/.local/share/sls2/game/v0.114.0",
                "Sts2GameVersion": "v0.114.0",
                "Sts2Vocab": f"{engine_dir}/Sts2Headless/../catalog/vocab.txt",
                "Sts2NoDownsideRelics": f"{engine_dir}/Sts2Headless/../catalog/no_downside_relics.txt",
                "System.GC.Server": False,
            },
        }
    }


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _pe_image(machine: int, *, pe_offset: int = 0x80) -> bytes:
    """A minimal PE image: the MZ header, `e_lfanew` at 0x3c, the PE signature and the COFF machine."""
    dos_header = bytearray(pe_offset)
    dos_header[:2] = b"MZ"
    struct.pack_into("<I", dos_header, 0x3C, pe_offset)
    return bytes(dos_header) + b"PE\0\0" + struct.pack("<H", machine) + bytes(18)


def _fake_install(root: Path, *, sts2_machine: int = PE_MACHINE_AMD64) -> tuple[Path, Path]:
    """A game directory and a headless build shaped like the real ones; returns (game_dir, headless_dir).

    The game's `sts2.dll` carries `sts2_machine` and its other managed assemblies are AnyCPU, as in the real builds.
    """
    game_dir, engine_dir = root / "game", root / "engine"
    for name in [PurePosixPath(asset).name for asset in MANAGED.values()]:
        game_dir.mkdir(parents=True, exist_ok=True)
        (game_dir / name).write_bytes(_pe_image(sts2_machine if name == "sts2.dll" else PE_MACHINE_I386))
    for name in [*RUNTIME_PACK_DLLS, *NATIVE_FILES]:
        _write(game_dir / name, f"bytes of {name}")
    _write(game_dir / "sts2.deps.json", json.dumps(_deps()))
    _write(game_dir / "sts2.runtimeconfig.json", "{}")
    _write(game_dir / "sts2.xml", "<doc/>")
    for table in (*TABLES, "card_library"):
        _write(game_dir / "res/localization/eng" / f"{table}.json", json.dumps({f"{table}.title": table}))
    _write(game_dir / "res/localization/completion.json", json.dumps({"eng": 1}))
    _write(game_dir / "res/localization/fra/cards.json", "{}")
    for name in ("vocab.txt", "aliases.txt", "no_downside_relics.txt"):
        _write(engine_dir / "catalog" / name, f"{name}\n")
    _write(engine_dir / "catalog/v0.114.0/catalog.json", "{}")
    headless_dir = engine_dir / "Sts2Headless/bin/Release/net9.0"
    for name in ("Sts2Headless.dll", "Sts2Headless.deps.json", "Sts2Headless", "Sts2Headless.pdb"):
        _write(headless_dir / name, f"bytes of {name}")
    _write(headless_dir / "Sts2Headless.runtimeconfig.json", json.dumps(_runtimeconfig(engine_dir)))
    return game_dir, headless_dir


@pytest.fixture
def fake_install(tmp_path: Path) -> tuple[Path, Path]:
    return _fake_install(tmp_path / "install")


def _stage(fake_install: tuple[Path, Path], out_dir: Path, **kwargs: Any) -> dict[str, Any]:
    game_dir, headless_dir = fake_install
    return stage_linux_bundle(game_dir=game_dir, headless_dir=headless_dir, out_dir=out_dir, **kwargs)


# --- The bundle ---


def test_managed_game_assemblies_are_every_runtime_asset_but_the_runtime_packs():
    assert managed_game_assemblies(_deps()) == {PurePosixPath(asset).name for asset in MANAGED.values()}


@pytest.mark.parametrize(
    ("deps", "message"),
    [
        ({"runtimeTarget": {"name": "missing"}, "targets": {}}, "no target named"),
        ({"runtimeTarget": {"name": "t"}, "targets": {"t": {"x/1": {"runtime": {"x.dll": {}}}}}}, "no sts2.dll"),
    ],
)
def test_managed_game_assemblies_refuse_a_deps_file_without_the_game(deps, message):
    with pytest.raises(ValueError, match=message):
        managed_game_assemblies(deps)


@pytest.mark.parametrize(
    ("rel_path", "stageable"),
    [
        ("sts2.dll", True),
        ("GodotSharp.dll", True),
        ("0Harmony.dll", True),
        ("System.IO.Hashing.dll", True),
        ("sts2.deps.json", True),
        ("release_info.json", True),
        ("res/localization/eng/cards.json", True),
        ("res/localization/completion.json", True),
        ("System.Private.CoreLib.dll", False),
        ("System.Runtime.dll", False),
        ("mscorlib.dll", False),
        ("netstandard.dll", False),
        ("libcoreclr.dylib", False),
        ("libsteam_api.dylib", False),
        ("createdump", False),
        ("sts2.runtimeconfig.json", False),
        ("sts2.xml", False),
        ("res/localization/fra/cards.json", False),
        ("res/localization/eng/notes.txt", False),
        ("nested/sts2.dll", False),
    ],
)
def test_is_stageable_game_file_keeps_game_assemblies_and_english_tables_only(rel_path, stageable):
    managed = managed_game_assemblies(_deps())
    assert is_stageable_game_file(Path(rel_path), managed) is stageable
    assert is_stageable_game_file(PurePosixPath(rel_path), managed) is stageable


@pytest.mark.parametrize("mount_root", ["/mnt/sts2", "/content/sts2"])
def test_rewrite_runtimeconfig_points_every_host_path_into_the_bundle(tmp_path, mount_root):
    raw = _runtimeconfig(tmp_path)
    original = json.loads(json.dumps(raw))
    config = rewrite_runtimeconfig(raw, mount_root=mount_root)
    properties = config["runtimeOptions"]["configProperties"]
    assert properties["Sts2GameDir"] == f"{mount_root}/game"
    assert properties["Sts2Vocab"] == f"{mount_root}/catalog/vocab.txt"
    assert properties["Sts2NoDownsideRelics"] == f"{mount_root}/catalog/no_downside_relics.txt"
    assert properties["Sts2GameVersion"] == "v0.114.0" and properties["System.GC.Server"] is False
    assert config["runtimeOptions"]["framework"] == original["runtimeOptions"]["framework"]
    assert raw == original


@pytest.mark.parametrize(
    ("mutate", "mount_root", "message"),
    [
        (lambda config: config["runtimeOptions"].pop("configProperties"), "/mnt/sts2", "configProperties"),
        (lambda config: config.pop("runtimeOptions"), "/mnt/sts2", "configProperties"),
        (lambda config: config["runtimeOptions"]["configProperties"].pop("Sts2Vocab"), "/mnt/sts2", "Sts2Vocab"),
        (lambda config: None, "mnt/sts2", "absolute"),
    ],
)
def test_rewrite_runtimeconfig_refuses_a_config_it_cannot_rewrite(tmp_path, mutate, mount_root, message):
    raw = _runtimeconfig(tmp_path)
    mutate(raw)
    with pytest.raises(ValueError, match=message):
        rewrite_runtimeconfig(raw, mount_root=mount_root)


def test_remote_sts2_env_points_the_engine_client_at_the_mount():
    assert remote_sts2_env() == {
        DOTNET_BIN_ENV: "/root/.dotnet/dotnet",
        HEADLESS_DLL_ENV: "/mnt/sts2/headless/Sts2Headless.dll",
        GAME_DIR_ENV: "/mnt/sts2/game",
        "DOTNET_ROOT": "/root/.dotnet",
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    }
    colab = remote_sts2_env("/content/sts2", dotnet_bin="/usr/local/dotnet/dotnet")
    assert colab[HEADLESS_DLL_ENV] == "/content/sts2/headless/Sts2Headless.dll"
    assert colab[GAME_DIR_ENV] == "/content/sts2/game" and colab["DOTNET_ROOT"] == "/usr/local/dotnet"
    with pytest.raises(ValueError, match="absolute"):
        remote_sts2_env("sts2")


def test_stage_linux_bundle_copies_the_clean_layout_and_hashes_it(fake_install, tmp_path):
    out_dir = tmp_path / "bundle"
    manifest = _stage(fake_install, out_dir)
    expected = {f"game/{PurePosixPath(asset).name}" for asset in MANAGED.values()}
    expected |= {f"game/res/localization/eng/{table}.json" for table in (*TABLES, "card_library")}
    expected |= {"game/sts2.deps.json", "game/res/localization/completion.json"}
    expected |= {
        "headless/Sts2Headless.dll",
        "headless/Sts2Headless.deps.json",
        "headless/Sts2Headless.runtimeconfig.json",
    }
    expected |= {"catalog/vocab.txt", "catalog/aliases.txt", "catalog/no_downside_relics.txt"}
    assert set(manifest["files"]) == expected
    assert manifest["game_version"] == "v0.114.0" and manifest["mount_root"] == "/mnt/sts2"
    assert manifest["target_arch"] == "x64"
    assert manifest["file_count"] == len(expected)
    assert manifest["total_bytes"] == sum((out_dir / rel).stat().st_size for rel in expected)
    assert all(SHA256.fullmatch(record["sha256"]) for record in manifest["files"].values())
    assert json.loads((out_dir / MANIFEST_FILE).read_text()) == manifest
    staged = json.loads((out_dir / "headless/Sts2Headless.runtimeconfig.json").read_text())
    for key, rel in RUNTIMECONFIG_PATHS.items():
        assert staged["runtimeOptions"]["configProperties"][key] == f"/mnt/sts2/{rel}"
    # The default catalog is the one the build's runtimeconfig names.
    assert (out_dir / "catalog/vocab.txt").read_text() == "vocab.txt\n"


def test_stage_linux_bundle_fails_loud_on_a_missing_file(fake_install, tmp_path):
    game_dir, headless_dir = fake_install
    (game_dir / "0Harmony.dll").unlink()
    with pytest.raises(FileNotFoundError, match="0Harmony.dll"):
        _stage(fake_install, tmp_path / "a")
    (game_dir / "0Harmony.dll").write_bytes(_pe_image(PE_MACHINE_I386))
    (game_dir / "res/localization/eng/cards.json").unlink()
    with pytest.raises(FileNotFoundError, match="cards.json"):
        _stage(fake_install, tmp_path / "b")
    _write(game_dir / "res/localization/eng/cards.json", "{}")
    (headless_dir.parents[3] / "catalog/vocab.txt").unlink()
    with pytest.raises(FileNotFoundError, match="vocab.txt"):
        _stage(fake_install, tmp_path / "c")


def test_stage_linux_bundle_replaces_only_a_previous_bundle(fake_install, tmp_path):
    out_dir = tmp_path / "bundle"
    _stage(fake_install, out_dir)
    with pytest.raises(FileExistsError, match="overwrite"):
        _stage(fake_install, out_dir)
    _write(out_dir / "game/stale.dll", "left from an older stage")
    _stage(fake_install, out_dir, overwrite=True, mount_root="/content/sts2")
    assert not (out_dir / "game/stale.dll").exists()
    assert json.loads((out_dir / MANIFEST_FILE).read_text())["mount_root"] == "/content/sts2"
    other = tmp_path / "not_a_bundle"
    _write(other / "keep.txt", "mine")
    with pytest.raises(FileExistsError, match="not a bundle"):
        _stage(fake_install, other, overwrite=True)
    assert (other / "keep.txt").read_text() == "mine"


def test_verify_bundle_refuses_a_tampered_extra_missing_or_misplaced_bundle(fake_install, tmp_path):
    out_dir = tmp_path / "bundle"
    manifest = _stage(fake_install, out_dir, mount_root=str(out_dir))
    assert verify_bundle(out_dir) == manifest
    _write(out_dir / "game/sts2.dll", "tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_bundle(out_dir)
    _stage(fake_install, out_dir, mount_root=str(out_dir), overwrite=True)
    _write(out_dir / "game/System.Private.CoreLib.dll", "a leftover")
    with pytest.raises(RuntimeError, match="does not list"):
        verify_bundle(out_dir)
    (out_dir / "game/System.Private.CoreLib.dll").unlink()
    (out_dir / "catalog/aliases.txt").unlink()
    with pytest.raises(RuntimeError, match="lacks"):
        verify_bundle(out_dir)
    elsewhere = tmp_path / "elsewhere"
    _stage(fake_install, elsewhere, mount_root="/mnt/sts2")
    with pytest.raises(RuntimeError, match="staged for /mnt/sts2"):
        verify_bundle(elsewhere)


def test_verify_bundle_refuses_a_bundle_staged_for_another_target_arch(tmp_path):
    arm_install = _fake_install(tmp_path / "arm", sts2_machine=PE_MACHINE_ARM64)
    out_dir = tmp_path / "bundle"
    manifest = _stage(arm_install, out_dir, mount_root=str(out_dir), target_arch="arm64")
    assert manifest["target_arch"] == "arm64" and verify_bundle(out_dir, expected_arch="arm64") == manifest
    assert verify_bundle(out_dir) == manifest
    with pytest.raises(RuntimeError, match="target arch 'arm64', not 'x64'; stage it again with --target-arch x64"):
        verify_bundle(out_dir, expected_arch="x64")


def test_target_machines_cover_every_checked_target_arch():
    assert set(TARGET_MACHINES) | {"any"} == set(get_args(TargetArch))


@pytest.mark.parametrize("machine", [PE_MACHINE_I386, PE_MACHINE_AMD64, PE_MACHINE_ARM64, 0x1C0])
def test_read_pe_machine_reads_the_coff_machine_where_e_lfanew_points(tmp_path, machine):
    for pe_offset in (0x40, 0x80, 0x100):
        dll = tmp_path / f"{pe_offset}.dll"
        dll.write_bytes(_pe_image(machine, pe_offset=pe_offset))
        assert read_pe_machine(dll) == machine


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"bytes of sts2.dll", "no MZ header"),
        (b"MZ", "no MZ header"),
        (_pe_image(PE_MACHINE_AMD64).replace(b"PE\0\0", b"NE\0\0"), "no PE signature at offset 0x80"),
        (_pe_image(PE_MACHINE_AMD64)[:0x82], "no PE signature"),
    ],
)
def test_read_pe_machine_refuses_a_file_that_is_not_a_pe_image(tmp_path, content, message):
    dll = tmp_path / "sts2.dll"
    dll.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        read_pe_machine(dll)


@pytest.mark.parametrize(
    ("sts2_machine", "target_arch", "refused"),
    [
        (PE_MACHINE_AMD64, "x64", None),
        (PE_MACHINE_I386, "x64", None),
        (PE_MACHINE_ARM64, "x64", r"sts2\.dll \(ARM64\); the macOS arm64 game .*data_sts2_macos_x86_64/"),
        (PE_MACHINE_ARM64, "arm64", None),
        (PE_MACHINE_I386, "arm64", None),
        (PE_MACHINE_AMD64, "arm64", r"sts2\.dll \(x86-64\); pass --game-dir the arm64 build"),
        (0x1C0, "x64", r"sts2\.dll \(machine 0x01c0\)"),
        (PE_MACHINE_ARM64, "any", None),
        (PE_MACHINE_AMD64, "any", None),
    ],
)
def test_stage_linux_bundle_refuses_a_game_dll_its_target_arch_cannot_load(
    tmp_path, sts2_machine, target_arch, refused
):
    install = _fake_install(tmp_path / "install", sts2_machine=sts2_machine)
    out_dir = tmp_path / "bundle"
    if refused is None:
        manifest = _stage(install, out_dir, target_arch=target_arch)
        assert manifest["target_arch"] == target_arch
        assert read_pe_machine(out_dir / "game/sts2.dll") == sts2_machine
        return
    # A previous bundle survives a refused stage: the check runs before anything in `out_dir` is deleted.
    _stage(_fake_install(tmp_path / "good"), out_dir)
    with pytest.raises(ValueError, match=refused):
        _stage(install, out_dir, target_arch=target_arch, overwrite=True)
    assert json.loads((out_dir / MANIFEST_FILE).read_text())["target_arch"] == "x64"


def test_stage_linux_bundle_refuses_a_managed_assembly_that_is_not_a_pe_image(fake_install, tmp_path):
    game_dir, _ = fake_install
    _write(game_dir / "0Harmony.dll", "not an assembly")
    with pytest.raises(ValueError, match="0Harmony.dll is not a PE image"):
        _stage(fake_install, tmp_path / "bundle", target_arch="x64")
    assert _stage(fake_install, tmp_path / "bundle", target_arch="any")["target_arch"] == "any"
    with pytest.raises(ValueError, match="target_arch must be one of"):
        _stage(fake_install, tmp_path / "other", target_arch="x86")


# --- The job specs ---


def test_gpu_image_map_follows_the_halo_modal_table():
    assert GPU_IMAGE_MAP == {"H200": HALO_HOPPER_IMAGE, "H100": HALO_HOPPER_IMAGE, "B200": HALO_BLACKWELL_IMAGE}
    modal_doc = (REPO_ROOT / "human-docs" / "modal.md").read_text()
    for gpu, memory in GPU_MEMORY_GB.items():
        assert re.search(rf'`"{gpu}"`.*\({memory} GB', modal_doc), gpu
    assert set(GPU_MEMORY_GB) == set(GPU_IMAGE_MAP)
    assert HALO_HOPPER_IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
    assert HALO_BLACKWELL_IMAGE == "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
    assert resolve_gpu(None) == resolve_gpu("") == "H200" and resolve_gpu("B200") == "B200"
    for gpu in ("A100", "L40S"):
        with pytest.raises(ValueError, match=GPU_ENV):
            resolve_gpu(gpu)


def test_inkling_training_is_refused_on_an_80_gb_gpu_and_gemma_is_not():
    inkling = yaml.safe_load((REPO_ROOT / DEFAULT_GRPO_CONFIG).read_text())["model_name_or_path"]
    with pytest.raises(ValueError, match=r"H100 has 80 GB.*\['B200', 'H200'\]"):
        reject_undersized_training_gpu(inkling, "H100")
    for gpu in ("H200", "B200"):
        reject_undersized_training_gpu(inkling, gpu)
    for gpu in GPU_IMAGE_MAP:
        reject_undersized_training_gpu("google/gemma-4-E4B-it", gpu)


def test_image_env_keeps_halo_caches_on_the_runs_volume_and_finds_the_bundle():
    env = build_image_env("B200")
    assert env["PYTHONPATH"] == "/workspace" and env[GPU_ENV] == "B200"
    assert env["HF_HOME"] == "/mnt/halo/hf" and env["HF_DATASETS_CACHE"] == "/mnt/halo/hf/datasets"
    assert env["TMPDIR"] == "/mnt/halo/tmp" and env["HALO_DATA_ROOT"] == "/mnt/halo"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True" and env["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
    assert remote_sts2_env().items() <= env.items()
    installs = " ".join(DOTNET_INSTALL_COMMANDS)
    assert "--channel 9.0 --runtime dotnet --install-dir /root/.dotnet" in installs and "libicu" in installs


def test_find_model_pad_token_reads_the_training_configs(tmp_path):
    assert find_model_pad_token(DEFAULT_POLICY_MODEL) == INKLING_PAD_TOKEN
    assert find_model_pad_token("google/gemma-4-E4B-it") is None
    assert find_model_pad_token("no/such-model") is None
    config = yaml.safe_load((REPO_ROOT / DEFAULT_GRPO_CONFIG).read_text())
    assert config["model_name_or_path"] == DEFAULT_POLICY_MODEL
    for name, token in (("a.yaml", "<pad>"), ("b.yaml", "<eos>")):
        _write(tmp_path / name, yaml.safe_dump({"model_name_or_path": "m", "pad_token": token}))
    with pytest.raises(ValueError, match="different pad tokens"):
        find_model_pad_token("m", config_dir=tmp_path)


def test_smoke_args_parse_with_the_smoke_cli():
    args = build_smoke_args(num_combats=5, out=PurePosixPath("/mnt/halo/smoke/x/t.jsonl"))
    assert args[:2] == ["-m", "spire_halo.scripts.smoke_test"]
    parsed = smoke_test._parse_args(args[2:])
    assert parsed.num_combats == 5 and parsed.out == Path("/mnt/halo/smoke/x/t.jsonl")


def test_poc1_args_parse_with_the_poc1_cli():
    args = build_poc1_args(
        model=DEFAULT_POLICY_MODEL,
        out_dir=PurePosixPath("/mnt/halo/poc1/x"),
        seed=42,
        encounter="weak",
        num_combats=3,
        pad_token=INKLING_PAD_TOKEN,
        constrain_legal_actions=True,
    )
    assert args[:2] == ["-m", "spire_halo.scripts.poc1_combat"]
    parsed = poc1_combat._parse_args(args[2:])
    assert (parsed.policy, parsed.model, parsed.prompt_mode, parsed.pad_token) == (
        "hf",
        DEFAULT_POLICY_MODEL,
        "compact",
        INKLING_PAD_TOKEN,
    )
    assert (parsed.combat_seed, parsed.num_combats, parsed.encounter) == (42, 3, "weak")
    assert parsed.constrain_legal_actions and parsed.out_dir == Path("/mnt/halo/poc1/x")


def test_poc2_args_parse_with_the_loop_cli_and_override_the_learning_rate():
    work_dir = PurePosixPath("/mnt/halo/poc2/x")
    args = build_poc2_args(work_dir=work_dir, config=str(REPO_ROOT / DEFAULT_GRPO_CONFIG), learning_rate=3e-5)
    assert args[:2] == ["-m", "spire_halo.training.iterative_grpo"]
    parsed = iterative_grpo._parse_args(args[2:])
    assert (parsed.policy, parsed.model, parsed.pad_token) == ("hf", DEFAULT_POLICY_MODEL, INKLING_PAD_TOKEN)
    assert (parsed.num_states, parsed.group_size, parsed.grouping, parsed.branch_points) == (16, 4, "root", 2)
    assert (parsed.iterations, parsed.eval_seeds, parsed.learning_rate) == (2, 8, 3e-5)
    assert parsed.work_dir == Path(work_dir) and not parsed.constrain_legal_actions
    default = iterative_grpo._parse_args(
        build_poc2_args(work_dir=work_dir, config=str(REPO_ROOT / DEFAULT_GRPO_CONFIG))[2:]
    )
    assert default.learning_rate is None and default.report_to is None
    assert (default.batch_size, default.reward_preset, default.fresh_train_seeds) == (1, "combat_hp", False)


def test_poc2_args_carry_the_batch_reward_preset_and_fresh_seeds():
    args = build_poc2_args(
        work_dir=PurePosixPath("/w"),
        config=str(REPO_ROOT / DEFAULT_GRPO_CONFIG),
        batch_size=8,
        reward_preset="minimal",
        fresh_train_seeds=True,
        report_to="wandb",
    )
    parsed = iterative_grpo._parse_args(args[2:])
    assert (parsed.batch_size, parsed.reward_preset, parsed.fresh_train_seeds) == (8, "minimal", True)
    assert parsed.report_to == "wandb" and parsed.metrics_out == Path("/w/metrics.jsonl")


def test_eval_args_parse_with_the_benchmark_cli():
    args = build_eval_args(
        model=DEFAULT_POLICY_MODEL,
        out_dir=PurePosixPath("/mnt/halo/eval/x"),
        adapter_path=PurePosixPath("/mnt/halo/poc2/x/iter_1/trainer/checkpoint-4"),
        split="a10_eval",
        num_seeds=16,
        pad_token=INKLING_PAD_TOKEN,
    )
    assert args[:2] == ["-m", "spire_halo.evaluation.benchmark"]
    parsed = benchmark._parse_args(args[2:])
    assert (parsed.policy, parsed.split, parsed.num_seeds, parsed.temperature) == ("hf", "a10_eval", 16, 0.0)
    assert parsed.adapter == Path("/mnt/halo/poc2/x/iter_1/trainer/checkpoint-4")
    assert parsed.out == Path("/mnt/halo/eval/x/summary.json")
    assert parsed.trajectories_out == Path("/mnt/halo/eval/x/trajectories.jsonl")
    assert "--adapter" not in build_eval_args(model="m", out_dir=PurePosixPath("/o"))
    assert (parsed.batch_size, parsed.reward_preset) == (1, "combat_hp")
    batched = benchmark._parse_args(
        build_eval_args(model="m", out_dir=PurePosixPath("/o"), batch_size=16, reward_preset="minimal")[2:]
    )
    assert (batched.batch_size, batched.reward_preset) == (16, "minimal")


_DISTILL_PATHS = {"model": "m", "train_data": Path("t"), "eval_data": Path("e"), "out_dir": Path("o")}


def _eval_rows_file(path: Path) -> Path:
    row = {
        "id": "EVAL_000:0",
        "seed": "EVAL_000",
        "character": "IRONCLAD",
        "ascension": 10,
        "encounter": "weak",
        "step": 0,
        "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "IRONCLAD COMBAT round 1"}],
        "prompt_mode": "compact",
        "legal_action_ids": [0, 1],
        "teacher_probs": [0.75, 0.25],
        "best_action_id": 0,
        "teacher_value": 0.1,
        "teacher_entropy": 0.56,
    }
    _write(path, json.dumps(row) + "\n")
    return path


def test_distill_args_parse_with_the_canary_cli(tmp_path):
    eval_data = _eval_rows_file(tmp_path / "eval_decisions.jsonl")
    args = build_distill_args(
        model=DEFAULT_POLICY_MODEL,
        train_data=PurePosixPath("/mnt/halo/datasets/a10/train_kl_distill.jsonl"),
        eval_data=eval_data,
        out_dir=PurePosixPath("/mnt/halo/distill/x"),
        pad_token=INKLING_PAD_TOKEN,
        wandb_project="spire",
        wandb_run_name="a10",
    )
    assert args[:2] == ["-m", "spire_halo.scripts.colab_canary"] and "--entropy-weight-alpha" not in args
    parsed, rows, mode = colab_canary._parse_args(args[2:])
    assert (parsed.model, parsed.loss, parsed.epochs, parsed.lr) == (DEFAULT_POLICY_MODEL, "kl", 2, 2e-4)
    assert (parsed.batch_size, parsed.grad_accum, parsed.eval_batch_size) == (4, 4, 16)
    assert (parsed.lora_r, parsed.lora_alpha, parsed.lora_targets) == (16, None, DEFAULT_DISTILL_LORA_TARGETS)
    assert {"gate_proj", "up_proj", "down_proj"} <= set(parsed.lora_targets)
    assert (parsed.action_loss_weight, parsed.eval_every_steps, parsed.seed) == (3.0, 250, 42)
    assert parsed.skip_dataset_loss and not parsed.skip_baseline_eval and parsed.constrain_legal_actions
    assert (parsed.pad_token, parsed.wandb_project, parsed.wandb_run_name) == (INKLING_PAD_TOKEN, "spire", "a10")
    assert parsed.train_data == Path("/mnt/halo/datasets/a10/train_kl_distill.jsonl") and len(rows) == 1
    assert parsed.out_dir == Path("/mnt/halo/distill/x") and mode == "compact"
    tuned = build_distill_args(
        model="m",
        train_data=Path("t"),
        eval_data=eval_data,
        out_dir=Path("o"),
        loss="ce",
        lora_alpha=8,
        lora_targets=("q_proj", "v_proj"),
        skip_dataset_loss=False,
        skip_baseline_eval=True,
        constrain_legal_actions=False,
    )
    parsed = colab_canary._parse_args(tuned[2:])[0]
    assert (parsed.loss, parsed.lora_alpha, parsed.lora_targets) == ("ce", 8, ("q_proj", "v_proj"))
    assert parsed.skip_baseline_eval and not parsed.skip_dataset_loss and not parsed.constrain_legal_actions
    assert parsed.pad_token is None and parsed.wandb_project is None
    weighted = build_distill_args(model="m", train_data="t", eval_data="e", out_dir="o", entropy_weight_alpha=0.5)
    assert weighted[weighted.index("--entropy-weight-alpha") + 1] == "0.5"


def test_full_run_eval_args_carry_the_run_settings_and_the_shared_policy_flags():
    args = build_full_run_eval_args(
        model=DEFAULT_POLICY_MODEL,
        out_dir=PurePosixPath("/mnt/halo/eval_run/x"),
        adapter_path=PurePosixPath("/mnt/halo/distill/x/adapter"),
        pad_token=INKLING_PAD_TOKEN,
        stop_after_act=1,
    )
    assert args[:2] == ["-m", "spire_halo.evaluation.run_benchmark"]
    parsed = run_benchmark._parse_args(args[2:])
    assert (parsed.ascension, parsed.num_runs, parsed.seed_prefix) == (10, 16, "EVAL_RUN_A10")
    assert (parsed.stop_after_act, parsed.batch_size) == (1, 4)
    assert str(parsed.out) == "/mnt/halo/eval_run/x/summary.json"
    assert str(parsed.adapter) == "/mnt/halo/distill/x/adapter"
    assert (parsed.policy, parsed.model, parsed.prompt_mode) == ("hf", DEFAULT_POLICY_MODEL, "compact")
    assert parsed.pad_token == INKLING_PAD_TOKEN and parsed.constrain_legal_actions and parsed.temperature == 0.0
    plain = build_full_run_eval_args(model="m", out_dir=PurePosixPath("/o"), constrain_legal_actions=False)
    assert "--stop-after-act" not in plain and "--adapter" not in plain and "--constrain-legal-actions" not in plain


@pytest.mark.parametrize(
    ("build", "kwargs", "message"),
    [
        (build_smoke_args, {"num_combats": 0, "out": Path("o")}, "at least 1"),
        (build_poc1_args, {"model": "m", "out_dir": Path("o"), "prompt_mode": "yaml"}, "prompt_mode"),
        (build_poc1_args, {"model": "", "out_dir": Path("o")}, "needs a model"),
        (build_poc2_args, {"work_dir": Path("w"), "learning_rate": 0.0}, "positive"),
        (build_poc2_args, {"work_dir": Path("w"), "group_size": 1}, "group_size"),
        (build_poc2_args, {"work_dir": Path("w"), "grouping": "tree"}, "grouping"),
        (build_poc2_args, {"work_dir": Path("w"), "iterations": 0}, "at least 1"),
        (build_eval_args, {"model": "m", "out_dir": Path("o"), "num_seeds": 17}, "1..16"),
        (build_eval_args, {"model": "m", "out_dir": Path("o"), "split": "test"}, "split"),
        (build_eval_args, {"model": "m", "out_dir": Path("o"), "batch_size": 0}, "at least 1"),
        (build_eval_args, {"model": "m", "out_dir": Path("o"), "reward_preset": "dense"}, "reward_preset"),
        (build_poc2_args, {"work_dir": Path("w"), "batch_size": 0}, "batch_size"),
        (build_poc2_args, {"work_dir": Path("w"), "grouping": "snapshot_branch", "batch_size": 2}, "snapshot_branch"),
        (build_poc2_args, {"work_dir": Path("w"), "reward_preset": "dense"}, "reward_preset"),
        (build_distill_args, {**_DISTILL_PATHS, "model": ""}, "needs a model"),
        (build_distill_args, {**_DISTILL_PATHS, "loss": "mse"}, "loss"),
        (build_distill_args, {**_DISTILL_PATHS, "epochs": 0}, "at least 1"),
        (build_distill_args, {**_DISTILL_PATHS, "grad_accum": 0}, "grad_accum"),
        (build_distill_args, {**_DISTILL_PATHS, "eval_batch_size": 0}, "eval_batch_size"),
        (build_distill_args, {**_DISTILL_PATHS, "lora_alpha": 0}, "lora_alpha"),
        (build_distill_args, {**_DISTILL_PATHS, "lora_targets": ()}, "lora_targets"),
        (build_distill_args, {**_DISTILL_PATHS, "lora_targets": ("q_proj,k_proj",)}, "lora_targets"),
        (build_distill_args, {**_DISTILL_PATHS, "learning_rate": 0.0}, "learning_rate > 0"),
        (build_distill_args, {**_DISTILL_PATHS, "action_loss_weight": -1.0}, "action_loss_weight > 0"),
        (build_distill_args, {**_DISTILL_PATHS, "entropy_weight_alpha": -0.1}, "entropy_weight_alpha >= 0"),
        (build_distill_args, {**_DISTILL_PATHS, "eval_every_steps": -1}, "eval_every_steps >= 0"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "num_runs": 0}, "num_runs"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "batch_size": 0}, "batch_size"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "ascension": 11}, "0..10"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "ascension": -1}, "0..10"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "stop_after_act": 3}, "stop_after_act"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "seed_prefix": "TRAIN_A10"}, "held-out"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "seed_prefix": "RUN_TRAIN_1"}, "held-out"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "seed_prefix": ""}, "held-out"),
        (build_full_run_eval_args, {"model": "m", "out_dir": Path("o"), "prompt_mode": "yaml"}, "prompt_mode"),
    ],
)
def test_builders_refuse_a_bad_setting_before_any_container_starts(build, kwargs, message):
    with pytest.raises(ValueError, match=message):
        build(**kwargs)


def test_loop_cli_refuses_a_non_positive_learning_rate():
    with pytest.raises(SystemExit):
        iterative_grpo._parse_args(
            ["--config", str(REPO_ROOT / DEFAULT_GRPO_CONFIG), "--work-dir", "w", "--learning-rate", "-1"]
        )


# --- The staging CLI ---


def test_stage_cli_dry_run_stages_and_never_calls_modal(fake_install, tmp_path, monkeypatch, capsys):
    def no_subprocess(*args, **kwargs):
        raise AssertionError(f"a dry run ran {args}")

    monkeypatch.setattr(stage_modal_game.subprocess, "run", no_subprocess)
    game_dir, headless_dir = fake_install
    out_dir = tmp_path / "bundle"
    argv = ["--game-dir", str(game_dir), "--headless-dir", str(headless_dir), "--out-dir", str(out_dir)]
    assert stage_modal_game.main(argv) == 0
    out = capsys.readouterr().out
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text())
    assert f"files={manifest['file_count']} (catalog=3, game=" in out and "headless=3)" in out
    assert "target_arch=x64" in out and manifest["target_arch"] == "x64"
    assert re.search(r"manifest_sha256=[0-9a-f]{64}", out) and '"Sts2Vocab": "/mnt/sts2/catalog/vocab.txt"' in out
    assert "next: python3 -m spire_halo.scripts.stage_modal_game --overwrite --upload" in out
    assert stage_modal_game.main([*argv, "--overwrite", "--mount-root", "/content/sts2"]) == 0
    colab = capsys.readouterr().out
    assert f"{GAME_DIR_ENV}=/content/sts2/game" in colab and "smoke_test" in colab
    with pytest.raises(ValueError, match=r"runtime on arm64 cannot load sts2\.dll \(x86-64\)"):
        stage_modal_game.main([*argv, "--overwrite", "--target-arch", "arm64"])


def test_stage_cli_upload_creates_a_v2_volume_then_puts_the_bundle(fake_install, tmp_path, monkeypatch, capsys):
    calls, volume_exists = [], False

    def fake_run(command, **kwargs):
        calls.append(command)
        failed = command[2] == "rm" or (command[2] == "ls" and not volume_exists)
        assert kwargs["check"] is (command[2] not in ("ls", "rm"))
        return subprocess.CompletedProcess(command, int(failed))

    game_dir, headless_dir = fake_install
    out_dir = tmp_path / "bundle"
    argv = ["--game-dir", str(game_dir), "--headless-dir", str(headless_dir), "--out-dir", str(out_dir), "--upload"]
    monkeypatch.setattr(stage_modal_game.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="modal CLI"):
        stage_modal_game.main(argv)
    monkeypatch.setattr(stage_modal_game.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(stage_modal_game.subprocess, "run", fake_run)
    assert stage_modal_game.main([*argv, "--overwrite", "--volume", "my-game"]) == 0
    assert calls == [
        ["modal", "volume", "ls", "my-game", "/"],
        ["modal", "volume", "create", "--version=2", "my-game"],
        ["modal", "volume", "put", "--force", "my-game", f"{out_dir}/", "/"],
    ]
    assert "$ modal volume put --force my-game" in capsys.readouterr().out
    # On a Volume an earlier upload filled, every entry a bundle holds is removed first; a missing one is no error.
    calls.clear()
    volume_exists = True
    assert stage_modal_game.main([*argv, "--overwrite", "--volume", "my-game"]) == 0
    entries = sorted(path.name for path in out_dir.iterdir())
    assert calls == [
        ["modal", "volume", "ls", "my-game", "/"],
        *[["modal", "volume", "rm", "-r", "my-game", f"/{entry}"] for entry in stage_modal_game.BUNDLE_ENTRIES],
        ["modal", "volume", "put", "--force", "my-game", f"{out_dir}/", "/"],
    ]
    assert sorted(stage_modal_game.BUNDLE_ENTRIES) == entries


# --- The Modal app, on a stub `modal` ---


class _StubImage:
    def __init__(self, registry: str) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = [("from_registry", (registry,), {})]

    def __getattr__(self, name: str) -> Any:
        def record(*args: Any, **kwargs: Any) -> "_StubImage":
            self.calls.append((name, args, kwargs))
            return self

        return record

    def call(self, name: str) -> tuple[tuple[Any, ...], dict[str, Any]]:
        (found,) = [(args, kwargs) for called, args, kwargs in self.calls if called == name]
        return found


class _StubVolume:
    def __init__(self, name: str, kwargs: dict[str, Any], *, read_only: bool = False) -> None:
        self.name, self.kwargs, self.is_read_only, self.commits, self.reloads = name, kwargs, read_only, 0, 0

    def read_only(self) -> "_StubVolume":
        return _StubVolume(self.name, self.kwargs, read_only=True)

    def commit(self) -> None:
        self.commits += 1

    def reload(self) -> None:
        self.reloads += 1


class _StubApp:
    def __init__(self, name: str) -> None:
        self.name, self.functions, self.entrypoints = name, {}, []

    def function(self, **kwargs: Any) -> Any:
        def register(function: Any) -> Any:
            self.functions[function.__name__] = kwargs
            return function

        return register

    def local_entrypoint(self) -> Any:
        def register(function: Any) -> Any:
            self.entrypoints.append(function.__name__)
            return function

        return register


def _stub_modal() -> types.ModuleType:
    modal = types.ModuleType("modal")
    modal.App = _StubApp
    modal.Image = types.SimpleNamespace(from_registry=_StubImage)
    modal.Volume = types.SimpleNamespace(from_name=lambda name, **kwargs: _StubVolume(name, kwargs))
    modal.Secret = types.SimpleNamespace(from_name=lambda name: ("secret", name))
    return modal


def _import_modal_app(monkeypatch: pytest.MonkeyPatch, **env: str) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, "modal", _stub_modal())
    monkeypatch.delitem(sys.modules, "spire_halo.infra.modal_app", raising=False)
    for name in (GPU_ENV, HF_SECRET_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return importlib.import_module("spire_halo.infra.modal_app")


def test_modal_app_builds_the_documented_image_volumes_and_functions(monkeypatch):
    app = _import_modal_app(monkeypatch)
    image = app.image
    assert image.calls[0] == ("from_registry", (HALO_HOPPER_IMAGE,), {})
    assert image.call("entrypoint") == (([],), {})
    assert image.call("run_commands") == (DOTNET_INSTALL_COMMANDS, {})
    assert image.call("env") == ((build_image_env("H200"),), {})
    (local_dir,), add_kwargs = image.call("add_local_dir")
    assert local_dir == REPO_ROOT / "spire_halo" and add_kwargs["remote_path"] == "/workspace/spire_halo"
    assert {"**/__pycache__", "**/*.pyc"} <= set(add_kwargs["ignore"])
    assert image.calls[-1][0] == "add_local_dir"
    runs, game = app.VOLUMES["/mnt/halo"], app.VOLUMES["/mnt/sts2"]
    assert (runs.name, runs.kwargs, runs.is_read_only) == (
        "halo-runs",
        {"create_if_missing": True, "version": 2},
        False,
    )
    assert (game.name, game.kwargs, game.is_read_only) == ("sts2-game-private", {"version": 2}, True)
    functions = app.app.functions
    gpu_jobs = ("poc1_single_combat", "poc2_tiny_grpo", "eval_checkpoint", "soft_distill_gpu", "eval_full_run_gpu")
    assert set(functions) == {"smoke_engine_cpu", *gpu_jobs}
    assert "gpu" not in functions["smoke_engine_cpu"] and functions["smoke_engine_cpu"]["cpu"] == 2.0
    for name in gpu_jobs:
        assert functions[name]["gpu"] == "H200" and functions[name]["secrets"] == [("secret", "huggingface-secret")]
        assert (functions[name]["cpu"], functions[name]["memory"]) == (8.0, 65536)
    assert functions["soft_distill_gpu"]["timeout"] == app.POC2_TIMEOUT_S
    # Distillation plays no game, so it mounts the runs Volume alone; every other job also mounts the bundle.
    assert functions["soft_distill_gpu"]["volumes"] == {"/mnt/halo": runs}
    others = {name: spec for name, spec in functions.items() if name != "soft_distill_gpu"}
    assert all(spec["image"] is image for spec in functions.values())
    assert all(spec["volumes"] is app.VOLUMES for spec in others.values())
    assert app.app.entrypoints == ["main"]


@pytest.mark.parametrize(("gpu", "registry"), [("B200", HALO_BLACKWELL_IMAGE), ("H100", HALO_HOPPER_IMAGE)])
def test_modal_app_follows_the_selected_gpu(monkeypatch, gpu, registry):
    app = _import_modal_app(monkeypatch, **{GPU_ENV: gpu, HF_SECRET_ENV: ""})
    assert app.image.calls[0] == ("from_registry", (registry,), {})
    assert app.image.call("env")[0][0][GPU_ENV] == gpu
    assert app.app.functions["poc2_tiny_grpo"]["gpu"] == gpu and app.SECRETS == []


def test_modal_app_refuses_an_unknown_gpu(monkeypatch):
    with pytest.raises(ValueError, match="A100"):
        _import_modal_app(monkeypatch, **{GPU_ENV: "A100"})


def test_modal_app_imports_modal_once_and_the_helpers_never_need_it():
    tree = ast.parse(MODAL_APP_PATH.read_text())
    top_level = [node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom)]
    nested = [node for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)]
    assert nested == top_level and any(
        alias.name == "modal" for node in top_level for alias in getattr(node, "names", [])
    )
    blocked = (
        "import sys; sys.modules['modal'] = None; import spire_halo.infra.bundle, spire_halo.infra.jobs, "
        "spire_halo.infra.distill_jobs, spire_halo.scripts.stage_modal_game, spire_halo.scripts.stage_modal_dataset, "
        "spire_halo.scripts.full_a10_pipeline"
    )
    assert subprocess.run([sys.executable, "-c", blocked], cwd=REPO_ROOT, check=False).returncode == 0


@pytest.fixture
def remote(monkeypatch, fake_install, tmp_path):
    """The stub app with its runs Volume and game mount in `tmp_path`; returns (app, argv calls)."""
    app = _import_modal_app(monkeypatch)
    bundle = tmp_path / "sts2"
    _stage(fake_install, bundle, mount_root=str(bundle))
    monkeypatch.setattr(app, "STS2_ROOT", bundle)
    monkeypatch.setattr(app, "RUNS_ROOT", tmp_path / "halo")
    calls = []

    def fake_run(argv, *, cwd, check):
        calls.append(argv)
        assert (argv[0], cwd, check) == (sys.executable, app.REMOTE_WORKSPACE, True)
        if "spire_halo.scripts.colab_canary" in argv:
            _write(Path(argv[argv.index("--out-dir") + 1]) / colab_canary.SUMMARY_FILE, json.dumps({"job": "distill"}))
        elif "--work-dir" in argv:
            _write(Path(argv[argv.index("--work-dir") + 1]) / RUN_SUMMARY_FILE, json.dumps({"job": "poc2"}))
        elif "--out-dir" in argv:
            _write(Path(argv[argv.index("--out-dir") + 1]) / "summary.json", json.dumps({"job": "poc1"}))
        elif "--out" in argv and "smoke_test" not in argv[2]:
            _write(Path(argv[argv.index("--out") + 1]), json.dumps({"job": argv[2].rsplit(".", 1)[1]}))
        if "--fail" in argv:
            raise subprocess.CalledProcessError(1, argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    return app, calls


def test_remote_jobs_run_their_cli_and_commit_the_runs_volume(remote, tmp_path):
    app, calls = remote
    assert app.poc2_tiny_grpo(learning_rate=3e-5) == {"job": "poc2"}
    argv = calls[-1]
    assert argv[1:3] == ["-m", "spire_halo.training.iterative_grpo"]
    assert (
        argv[argv.index("--learning-rate") + 1] == "3e-05" and argv[argv.index("--config") + 1] == DEFAULT_GRPO_CONFIG
    )
    assert "--learning-rate" not in (app.poc2_tiny_grpo(), calls[-1])[1]
    app.poc2_tiny_grpo(batch_size=8, reward_preset="minimal", fresh_train_seeds=True)
    assert calls[-1][calls[-1].index("--batch-size") + 1] == "8" and "--fresh-train-seeds" in calls[-1]
    assert calls[-1][calls[-1].index("--reward-preset") + 1] == "minimal" and "--report-to" not in calls[-1]
    app.poc2_tiny_grpo(report_to="wandb")
    assert calls[-1][calls[-1].index("--report-to") + 1] == "wandb"
    assert app.poc1_single_combat(seed=7) == {"job": "poc1"}
    assert calls[-1][calls[-1].index("--pad-token") + 1] == INKLING_PAD_TOKEN
    assert calls[-1][calls[-1].index("--combat-seed") + 1] == "7"
    smoke = app.smoke_engine_cpu(num_combats=2)
    assert smoke["game_version"] == "v0.114.0" and calls[-1][1:3] == ["-m", "spire_halo.scripts.smoke_test"]
    assert (tmp_path / "halo/hf/datasets").is_dir() and (tmp_path / "halo/tmp").is_dir()
    assert app.runs_volume.commits == 6 and app.runs_volume.reloads == 6


def test_job_dirs_started_in_one_second_never_collide(remote, monkeypatch):
    app, _ = remote
    epoch = app.time.gmtime(0)
    monkeypatch.setattr(app.time, "gmtime", lambda: epoch)
    first, second = app._job_dir("poc2"), app._job_dir("poc2")
    assert first != second and first.parent == second.parent == app.RUNS_ROOT / "poc2"
    assert re.fullmatch(r"19700101-000000-[0-9a-f]{6}", first.name)


def test_remote_poc2_refuses_inkling_on_an_h100_before_running_anything(monkeypatch, fake_install, tmp_path):
    app = _import_modal_app(monkeypatch, **{GPU_ENV: "H100"})
    monkeypatch.setattr(app.subprocess, "run", lambda *args, **kwargs: pytest.fail("a job ran"))
    monkeypatch.setattr(app, "RUNS_ROOT", tmp_path / "halo")
    with pytest.raises(ValueError, match="H200"):
        app.poc2_tiny_grpo()
    assert not (tmp_path / "halo").exists() and app.runs_volume.commits == 0
    monkeypatch.setattr(app.poc2_tiny_grpo, "remote", lambda: pytest.fail("remote launched"), raising=False)
    with pytest.raises(ValueError, match="H200"):
        app.main(job="poc2")


def test_remote_eval_loads_an_adapter_from_the_runs_volume(remote, tmp_path):
    app, calls = remote
    with pytest.raises(FileNotFoundError, match="no adapter directory"):
        app.eval_checkpoint(adapter_path="poc2/x/iter_1/trainer/checkpoint-4")
    assert calls == []
    adapter = tmp_path / "halo/poc2/x/iter_1/trainer/checkpoint-4"
    adapter.mkdir(parents=True)
    assert app.eval_checkpoint(adapter_path="poc2/x/iter_1/trainer/checkpoint-4", num_seeds=4) == {"job": "benchmark"}
    argv = calls[-1]
    assert argv[argv.index("--adapter") + 1] == str(adapter) and argv[argv.index("--num-seeds") + 1] == "4"
    assert argv[argv.index("--pad-token") + 1] == INKLING_PAD_TOKEN
    app.eval_checkpoint(num_seeds=4, batch_size=4)
    assert calls[-1][calls[-1].index("--batch-size") + 1] == "4"


def test_remote_jobs_commit_and_raise_when_the_cli_fails(remote, monkeypatch):
    app, _ = remote
    monkeypatch.setattr(app, "build_smoke_args", lambda **kwargs: ["-m", "spire_halo.scripts.smoke_test", "--fail"])
    with pytest.raises(subprocess.CalledProcessError):
        app.smoke_engine_cpu()
    assert app.runs_volume.commits == 1


def test_remote_jobs_refuse_a_bundle_not_staged_for_x64(remote, fake_install):
    app, calls = remote
    _stage(fake_install, app.STS2_ROOT, mount_root=str(app.STS2_ROOT), overwrite=True, target_arch="any")
    with pytest.raises(RuntimeError, match="target arch 'any', not 'x64'"):
        app.smoke_engine_cpu()
    assert calls == [] and app.runs_volume.commits == 0


def test_remote_jobs_refuse_a_bundle_that_differs_from_its_manifest(remote):
    app, calls = remote
    _write(app.STS2_ROOT / "game/sts2.dll", "an older upload")
    with pytest.raises(RuntimeError, match="SHA-256"):
        app.smoke_engine_cpu()
    assert calls == [] and app.runs_volume.commits == 0


def _stage_dataset(runs_root: Path) -> None:
    for relative in (DEFAULT_DISTILL_TRAIN_DATA, DEFAULT_DISTILL_EVAL_DATA):
        _write(runs_root / relative, "{}\n")


def test_remote_distill_reads_a_staged_dataset_and_needs_no_game_bundle(remote, tmp_path, monkeypatch):
    app, calls = remote
    with pytest.raises(FileNotFoundError, match="no train_data file at .*train_kl_distill.jsonl on the halo-runs"):
        app.soft_distill_gpu()
    assert calls == [] and app.runs_volume.commits == 0 and app.runs_volume.reloads == 1
    _stage_dataset(tmp_path / "halo")
    # A missing bundle is no obstacle: distillation never checks or mounts it.
    monkeypatch.setattr(app, "STS2_ROOT", tmp_path / "no-bundle")
    assert app.soft_distill_gpu(epochs=3, entropy_weight_alpha=0.25, wandb_project="spire") == {"job": "distill"}
    argv = calls[-1]
    assert argv[1:3] == ["-m", "spire_halo.scripts.colab_canary"]
    assert "--halo" in argv and "--local-reference" not in argv
    assert argv[argv.index("--train-data") + 1] == str(tmp_path / "halo" / DEFAULT_DISTILL_TRAIN_DATA)
    assert argv[argv.index("--eval-data") + 1] == str(tmp_path / "halo" / DEFAULT_DISTILL_EVAL_DATA)
    assert argv[argv.index("--pad-token") + 1] == INKLING_PAD_TOKEN and argv[argv.index("--epochs") + 1] == "3"
    assert argv[argv.index("--entropy-weight-alpha") + 1] == "0.25" and "--wandb-run-name" not in argv
    assert Path(argv[argv.index("--out-dir") + 1]).parent == tmp_path / "halo" / "distill"
    assert (app.runs_volume.commits, app.runs_volume.reloads) == (1, 3)
    app.soft_distill_gpu(model=GEMMA_E4B, pad_token="<pad>")
    assert calls[-1][calls[-1].index("--pad-token") + 1] == "<pad>" and "--entropy-weight-alpha" not in calls[-1]


def test_remote_distill_refuses_inkling_on_an_h100_locally_and_remotely(monkeypatch, tmp_path):
    app = _import_modal_app(monkeypatch, **{GPU_ENV: "H100"})
    monkeypatch.setattr(app.subprocess, "run", lambda *args, **kwargs: pytest.fail("a job ran"))
    monkeypatch.setattr(app, "RUNS_ROOT", tmp_path / "halo")
    with pytest.raises(ValueError, match=r"Inkling-2-Mini needs 96 GB.*H200"):
        app.soft_distill_gpu()
    assert app.runs_volume.reloads == 0 and app.runs_volume.commits == 0
    monkeypatch.setattr(app.soft_distill_gpu, "remote", lambda: pytest.fail("remote launched"), raising=False)
    with pytest.raises(ValueError, match="H200"):
        app.main(job="distill")
    # Gemma 4 E4B fits the H100: it gets past the GPU check to the dataset check.
    with pytest.raises(FileNotFoundError, match="train_data"):
        app.soft_distill_gpu(model=GEMMA_E4B)


def test_remote_full_run_eval_loads_an_adapter_and_checks_the_bundle(remote, tmp_path):
    app, calls = remote
    with pytest.raises(FileNotFoundError, match="no adapter directory"):
        app.eval_full_run_gpu(adapter_path="distill/x/adapter")
    assert calls == [] and app.runs_volume.commits == 0
    adapter = tmp_path / "halo/distill/x/adapter"
    adapter.mkdir(parents=True)
    assert app.eval_full_run_gpu(adapter_path="distill/x/adapter", num_runs=4) == {"job": "run_benchmark"}
    argv = calls[-1]
    assert argv[1:3] == ["-m", "spire_halo.evaluation.run_benchmark"] and "--stop-after-act" not in argv
    assert argv[argv.index("--adapter") + 1] == str(adapter) and argv[argv.index("--num-runs") + 1] == "4"
    assert argv[argv.index("--pad-token") + 1] == INKLING_PAD_TOKEN and "--constrain-legal-actions" in argv
    assert Path(argv[argv.index("--out") + 1]).parent.parent == tmp_path / "halo" / "eval_run"
    app.eval_full_run_gpu(stop_after_act=1, seed_prefix="EVAL_RUN_B")
    assert calls[-1][calls[-1].index("--stop-after-act") + 1] == "1" and "EVAL_RUN_B" in calls[-1]
    assert app.runs_volume.commits == 2
    with pytest.raises(ValueError, match="held-out"):
        app.eval_full_run_gpu(seed_prefix="TRAIN_X")
    _write(app.STS2_ROOT / "game/sts2.dll", "an older upload")
    with pytest.raises(RuntimeError, match="SHA-256"):
        app.eval_full_run_gpu()
    assert len(calls) == 2 and app.runs_volume.commits == 2


def test_main_launches_the_distill_and_full_run_jobs(monkeypatch, capsys):
    app = _import_modal_app(monkeypatch)
    for name, job in (("soft_distill_gpu", "distill"), ("eval_full_run_gpu", "eval_run")):
        monkeypatch.setattr(getattr(app, name), "remote", lambda name=name: {"ran": name}, raising=False)
        app.main(job=job)
        assert json.loads(capsys.readouterr().out) == {"ran": name}
    with pytest.raises(SystemExit, match="distill"):
        app.main(job="dagger")
    h100 = _import_modal_app(monkeypatch, **{GPU_ENV: "H100"})
    monkeypatch.setattr(h100.eval_full_run_gpu, "remote", lambda: {"ran": "eval_run"}, raising=False)
    h100.main(job="eval_run")
    assert json.loads(capsys.readouterr().out) == {"ran": "eval_run"}


# --- Live: the engine boots from a bundle staged from the local install ---


@live_engine
def test_live_engine_plays_combats_from_the_staged_bundle_alone(tmp_path, monkeypatch):
    manifest = stage_linux_bundle(out_dir=tmp_path, mount_root=str(tmp_path), target_arch=HOST_ARCH)
    assert verify_bundle(tmp_path, expected_arch=HOST_ARCH) == manifest
    files = manifest["files"]
    assert all(SHA256.fullmatch(record["sha256"]) for record in files.values())
    assert not [rel for rel in files if rel.endswith((".dylib", ".so", ".exe")) or rel.endswith("createdump")]
    game_dlls = {PurePosixPath(rel).name for rel in files if rel.startswith("game/") and rel.endswith(".dll")}
    assert game_dlls == managed_game_assemblies(json.loads((tmp_path / "game/sts2.deps.json").read_text()))
    assert {"sts2.dll", "GodotSharp.dll", "0Harmony.dll", "System.IO.Hashing.dll"} <= game_dlls
    assert not game_dlls & {"System.Private.CoreLib.dll", "System.Runtime.dll", "mscorlib.dll", "netstandard.dll"}
    properties = json.loads((tmp_path / "headless/Sts2Headless.runtimeconfig.json").read_text())["runtimeOptions"][
        "configProperties"
    ]
    assert all(properties[key] == str(tmp_path / rel) for key, rel in RUNTIMECONFIG_PATHS.items())
    # No STS2_GAME_DIR: the engine finds the game, the vocabulary and the relic list through the rewritten config.
    monkeypatch.delenv(GAME_DIR_ENV, raising=False)
    dotnet = resolve_dotnet_bin()
    command = EngineCommand(
        argv=(str(dotnet), str(tmp_path / "headless/Sts2Headless.dll"), "serve"),
        env={"DOTNET_ROOT": str(dotnet.resolve().parent), "DOTNET_CLI_TELEMETRY_OPTOUT": "1"},
    )
    vocab = (tmp_path / "catalog/vocab.txt").read_text(encoding="utf-8").splitlines()
    with Sts2EngineClient(command) as client:
        assert len(client.vocab()) == 2 + sum(1 for line in vocab[2:] if line)
        env = SpireEnv(client=client, catalog=LocalizationCatalog.from_game_dir(tmp_path / "game"))
        for seed in range(LIVE_COMBATS):
            policy = RandomLegalPolicy(seed)
            observation, done = env.reset(seed, character="IRONCLAD", encounter="weak"), False
            while not done:
                observation, _, done, info = env.step(policy.select_action(observation, env.legal_actions()))
            assert info["victory"] != info["defeat"] and not info["truncated"] and info["steps"] > 0
        assert client.returncode is None


@live_engine
def test_live_install_is_refused_for_the_other_cpu_and_its_sts2_dll_is_built_for_this_one(tmp_path):
    other = "x64" if HOST_ARCH == "arm64" else "arm64"
    with pytest.raises(ValueError, match=rf"runtime on {other} cannot load sts2\.dll"):
        stage_linux_bundle(out_dir=tmp_path / "other", target_arch=other)
    host_machine = PE_MACHINE_ARM64 if HOST_ARCH == "arm64" else PE_MACHINE_AMD64
    assert read_pe_machine(resolve_game_dir() / "sts2.dll") == host_machine


X64_GAME_DIR = Path.home() / ".local/share/sls2/game/v0.114.0-x64"


@live_engine
@pytest.mark.skipif(not X64_GAME_DIR.is_dir(), reason=f"no x86-64 game build at {X64_GAME_DIR}")
def test_live_x64_game_build_stages_for_x64_and_is_refused_for_arm64(tmp_path):
    manifest = stage_linux_bundle(game_dir=X64_GAME_DIR, out_dir=tmp_path, mount_root=str(tmp_path))
    assert manifest["target_arch"] == "x64" and verify_bundle(tmp_path, expected_arch="x64") == manifest
    assert read_pe_machine(tmp_path / "game/sts2.dll") == PE_MACHINE_AMD64
    dlls = [tmp_path / rel for rel in manifest["files"] if rel.startswith("game/") and rel.endswith(".dll")]
    assert {read_pe_machine(dll) for dll in dlls} == {PE_MACHINE_I386, PE_MACHINE_AMD64}
    with pytest.raises(ValueError, match=r"runtime on arm64 cannot load sts2\.dll \(x86-64\)"):
        stage_linux_bundle(game_dir=X64_GAME_DIR, out_dir=tmp_path / "arm", target_arch="arm64")


@live_engine
def test_live_poc1_cli_plays_and_summarizes_seeded_combats(tmp_path, caplog):
    argv = ["--policy", "mock", "--prompt-mode", "compact", "--combat-seed", "42", "--num-combats", "2"]
    with caplog.at_level("INFO", logger="spire_halo"):
        assert poc1_combat.main([*argv, "--out-dir", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    traces = [json.loads(line) for line in (tmp_path / "trajectories.jsonl").read_text().splitlines()]
    assert summary["combats"] == len(traces) == 2 and summary["config"]["combat_seed"] == 42
    assert [trace["seed"] for trace in traces] == ["SEED_42", "SEED_43"]
    assert [row["reward"] for row in summary["per_seed"]] == [trace["reward"] for trace in traces]
    messages = [record.getMessage() for record in caplog.records]
    stages = ["ENV initialized", "LLM action", "combat finished"]
    positions = [
        next(index for index, message in enumerate(messages) if message.startswith(stage)) for stage in stages
    ]
    assert positions == sorted(positions)
    assert sum(message.startswith("LLM action") for message in messages) == summary["total_decisions"]
    assert all("trajectory reward=" in message for message in messages if message.startswith("combat finished"))
