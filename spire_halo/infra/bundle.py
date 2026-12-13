"""The Linux game bundle: the game's own managed assemblies and English tables, the headless engine and its catalog.

A bundle is staged for one mount root (`/mnt/sts2` on Modal, `/content/sts2` on Colab): the engine's runtimeconfig is
rewritten to point there, since the build bakes its host's absolute paths. `manifest.json` records every file's hash.
"""

import copy
import hashlib
import json
import shutil
from collections.abc import Collection, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from spire_halo.env.engine import (
    DOTNET_BIN_ENV,
    GAME_DIR_ENV,
    HEADLESS_DLL_ENV,
    resolve_game_dir,
    resolve_headless_dll,
)
from spire_halo.env.localization import LOCALIZATION_SUBDIR, TABLES
from spire_halo.infra.pe_header import TargetArch, validate_target_arch, verify_dll_arch

DEFAULT_REMOTE_STS2_ROOT = "/mnt/sts2"
DEFAULT_MODAL_GAME_VOLUME = "sts2-game-private"
DEFAULT_REMOTE_DOTNET_BIN = "/root/.dotnet/dotnet"

GAME_SUBDIR = "game"
HEADLESS_SUBDIR = "headless"
CATALOG_SUBDIR = "catalog"
MANIFEST_FILE = "manifest.json"

GAME_DEPS_FILE = "sts2.deps.json"
# Staged when the install has one; v0.114.0 ships none.
RELEASE_INFO_FILE = "release_info.json"
LOCALIZATION_COMPLETION = PurePosixPath("res/localization/completion.json")
# The .NET runtime the game ships for its own platform: the host's runtime loads these, never the game directory.
RUNTIME_PACK_PREFIX = "runtimepack."

HEADLESS_DLL = "Sts2Headless.dll"
HEADLESS_DEPS = "Sts2Headless.deps.json"
HEADLESS_RUNTIMECONFIG = "Sts2Headless.runtimeconfig.json"
GAME_VERSION_PROPERTY = "Sts2GameVersion"
# The runtimeconfig properties holding a host path, and where each points inside a bundle.
RUNTIMECONFIG_PATHS = {
    "Sts2GameDir": GAME_SUBDIR,
    "Sts2Vocab": f"{CATALOG_SUBDIR}/vocab.txt",
    "Sts2NoDownsideRelics": f"{CATALOG_SUBDIR}/no_downside_relics.txt",
}
REQUIRED_CATALOG_FILES = ("vocab.txt", "no_downside_relics.txt")
# The engine reads it beside vocab.txt when present and runs without aliases otherwise.
OPTIONAL_CATALOG_FILES = ("aliases.txt",)


def _require_mount_root(mount_root: str) -> PurePosixPath:
    root = PurePosixPath(mount_root)
    if not root.is_absolute():
        raise ValueError(f"mount_root must be an absolute POSIX path, got {mount_root!r}")
    return root


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _config_properties(config: Mapping[str, Any]) -> dict[str, Any]:
    properties = config.get("runtimeOptions", {}).get("configProperties")
    if not isinstance(properties, dict):
        raise ValueError("the runtimeconfig has no runtimeOptions.configProperties mapping; rebuild Sts2Headless")
    return properties


def managed_game_assemblies(deps: Mapping[str, Any]) -> frozenset[str]:
    """The file names of the game's own managed assemblies: each library's runtime assets but the runtime pack's.

    Reads the target `runtimeTarget.name` names in a `sts2.deps.json`. Raises ValueError when that target is absent
    or lists no `sts2.dll`.
    """
    target_name = deps.get("runtimeTarget", {}).get("name")
    target = deps.get("targets", {}).get(target_name)
    if not isinstance(target, dict):
        raise ValueError(f"{GAME_DEPS_FILE} has no target named by its runtimeTarget ({target_name!r})")
    names = frozenset(
        PurePosixPath(asset).name
        for library, entry in target.items()
        if not library.startswith(RUNTIME_PACK_PREFIX)
        for asset in entry.get("runtime", {})
    )
    if "sts2.dll" not in names:
        raise ValueError(f"{GAME_DEPS_FILE} lists no sts2.dll among its runtime assemblies: {sorted(names)}")
    return names


def is_stageable_game_file(rel_path: PurePosixPath | Path, managed_assemblies: Collection[str]) -> bool:
    """Whether a file of the game directory goes in the bundle: a managed game assembly, the game's deps and
    release info, or an English localization table. Runtime-pack DLLs and every native binary are left out.
    """
    rel = PurePosixPath(*Path(rel_path).parts)
    if len(rel.parts) == 1:
        return (rel.suffix == ".dll" and rel.name in managed_assemblies) or rel.name in (
            GAME_DEPS_FILE,
            RELEASE_INFO_FILE,
        )
    return rel == LOCALIZATION_COMPLETION or (
        rel.parent == PurePosixPath(LOCALIZATION_SUBDIR) and rel.suffix == ".json"
    )


def rewrite_runtimeconfig(
    raw_config: Mapping[str, Any], *, mount_root: str = DEFAULT_REMOTE_STS2_ROOT
) -> dict[str, Any]:
    """Return a copy of `Sts2Headless.runtimeconfig.json` whose host paths point inside a bundle at `mount_root`.

    Raises ValueError when `configProperties` or one of its path keys is missing, or `mount_root` is relative.
    """
    root = _require_mount_root(mount_root)
    config = copy.deepcopy(dict(raw_config))
    properties = _config_properties(config)
    if missing := sorted(set(RUNTIMECONFIG_PATHS) - set(properties)):
        raise ValueError(f"the runtimeconfig's configProperties lack {missing}; rebuild Sts2Headless")
    properties.update({key: str(root / rel) for key, rel in RUNTIMECONFIG_PATHS.items()})
    return config


def remote_sts2_env(
    mount_root: str = DEFAULT_REMOTE_STS2_ROOT, *, dotnet_bin: str = DEFAULT_REMOTE_DOTNET_BIN
) -> dict[str, str]:
    """The environment that points `resolve_engine_command` at a bundle mounted at `mount_root`."""
    root = _require_mount_root(mount_root)
    return {
        DOTNET_BIN_ENV: dotnet_bin,
        HEADLESS_DLL_ENV: str(root / HEADLESS_SUBDIR / HEADLESS_DLL),
        GAME_DIR_ENV: str(root / GAME_SUBDIR),
        "DOTNET_ROOT": str(PurePosixPath(dotnet_bin).parent),
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    }


def _file_record(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _copy(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"the bundle needs {source}, which does not exist")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _clear_out_dir(out_dir: Path, *, overwrite: bool) -> None:
    if not out_dir.exists() or not any(out_dir.iterdir()):
        return
    if not overwrite:
        raise FileExistsError(f"{out_dir} is not empty; pass overwrite=True (--overwrite) to replace a staged bundle")
    if not (out_dir / MANIFEST_FILE).is_file():
        raise FileExistsError(f"{out_dir} holds no {MANIFEST_FILE}, so it is not a bundle; refusing to delete it")
    shutil.rmtree(out_dir)


def _stageable_game_files(game_dir: Path, target_arch: TargetArch) -> list[Path]:
    """The game files the bundle takes, relative to `game_dir`, after checking they are complete and load on
    `target_arch`."""
    managed = managed_game_assemblies(_read_json(game_dir / GAME_DEPS_FILE))
    if missing := sorted(name for name in managed if not (game_dir / name).is_file()):
        raise FileNotFoundError(f"{game_dir} lacks the managed assemblies {missing} that {GAME_DEPS_FILE} lists")
    tables = [PurePosixPath(LOCALIZATION_SUBDIR) / f"{table}.json" for table in TABLES] + [LOCALIZATION_COMPLETION]
    if missing := [str(rel) for rel in tables if not (game_dir / rel).is_file()]:
        raise FileNotFoundError(f"{game_dir} lacks the localization files {missing}")
    files = [
        source.relative_to(game_dir)
        for source in sorted(game_dir.rglob("*"))
        if source.is_file() and is_stageable_game_file(source.relative_to(game_dir), managed)
    ]
    verify_dll_arch([game_dir / rel for rel in files if rel.suffix == ".dll"], target_arch)
    return files


def stage_linux_bundle(
    *,
    game_dir: Path | None = None,
    headless_dir: Path | None = None,
    catalog_dir: Path | None = None,
    out_dir: Path,
    mount_root: str = DEFAULT_REMOTE_STS2_ROOT,
    overwrite: bool = False,
    target_arch: TargetArch = "x64",
) -> dict[str, Any]:
    """Copy a bundle for `mount_root` and a `target_arch` runtime into `out_dir`, write its `manifest.json` and
    return the manifest.

    Defaults: the engine's game directory and headless build, and the catalog the build's runtimeconfig names.
    Raises FileNotFoundError on a missing file the engine needs, ValueError on a game DLL `target_arch` cannot load,
    FileExistsError on a non-empty `out_dir` unless `overwrite` replaces a previous bundle there.
    """
    validate_target_arch(target_arch)
    headless_dir = headless_dir or resolve_headless_dll().parent
    game_dir = game_dir or resolve_game_dir()
    raw_config = _read_json(headless_dir / HEADLESS_RUNTIMECONFIG)
    config = rewrite_runtimeconfig(raw_config, mount_root=mount_root)
    raw_properties = _config_properties(raw_config)
    if not (game_version := raw_properties.get(GAME_VERSION_PROPERTY)):
        raise ValueError(f"{headless_dir / HEADLESS_RUNTIMECONFIG} names no {GAME_VERSION_PROPERTY}")
    catalog_dir = catalog_dir or Path(raw_properties["Sts2Vocab"]).resolve().parent

    game_files = _stageable_game_files(game_dir, target_arch)

    _clear_out_dir(out_dir, overwrite=overwrite)
    for rel in game_files:
        _copy(game_dir / rel, out_dir / GAME_SUBDIR / rel)
    for name in (HEADLESS_DLL, HEADLESS_DEPS):
        _copy(headless_dir / name, out_dir / HEADLESS_SUBDIR / name)
    (out_dir / HEADLESS_SUBDIR / HEADLESS_RUNTIMECONFIG).write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    for name in REQUIRED_CATALOG_FILES:
        _copy(catalog_dir / name, out_dir / CATALOG_SUBDIR / name)
    for name in OPTIONAL_CATALOG_FILES:
        if (catalog_dir / name).is_file():
            _copy(catalog_dir / name, out_dir / CATALOG_SUBDIR / name)

    files = {
        path.relative_to(out_dir).as_posix(): _file_record(path)
        for path in sorted(out_dir.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "game_version": game_version,
        "mount_root": mount_root,
        "target_arch": target_arch,
        "file_count": len(files),
        "total_bytes": sum(record["bytes"] for record in files.values()),
        "files": files,
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_bundle(bundle_dir: Path, expected_arch: TargetArch | None = None) -> dict[str, Any]:
    """Return the manifest of the bundle at `bundle_dir` after checking every file against it.

    Raises RuntimeError when the bundle was staged for another mount root or (with `expected_arch`) another target
    arch, or a file is missing, differs from its hash, or is not in the manifest (a leftover the engine would load).
    """
    manifest = _read_json(bundle_dir / MANIFEST_FILE)
    if PurePosixPath(manifest["mount_root"]) != PurePosixPath(bundle_dir.as_posix()):
        raise RuntimeError(
            f"the bundle at {bundle_dir} was staged for {manifest['mount_root']}; its runtimeconfig points there, "
            f"so stage it again with --mount-root {bundle_dir}"
        )
    if expected_arch is not None and manifest.get("target_arch") != expected_arch:
        raise RuntimeError(
            f"the bundle at {bundle_dir} was staged for target arch {manifest.get('target_arch')!r}, not "
            f"{expected_arch!r}; stage it again with --target-arch {expected_arch}"
        )
    present = {
        path.relative_to(bundle_dir).as_posix()
        for path in bundle_dir.rglob("*")
        if path.is_file() and path != bundle_dir / MANIFEST_FILE
    }
    if extra := sorted(present - set(manifest["files"])):
        raise RuntimeError(f"{bundle_dir} holds files its manifest does not list: {extra}; remove them")
    if missing := sorted(set(manifest["files"]) - present):
        raise RuntimeError(f"{bundle_dir} lacks files its manifest lists: {missing}")
    if changed := sorted(rel for rel, record in manifest["files"].items() if _file_record(bundle_dir / rel) != record):
        raise RuntimeError(f"{bundle_dir} holds files whose size or SHA-256 differ from its manifest: {changed}")
    return manifest
