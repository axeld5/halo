"""Stage the Linux game bundle locally and, with `--upload`, put it on the private Modal Volume.

Run `python3 -m spire_halo.scripts.stage_modal_game` for a local dry run into `--out-dir`. `--mount-root /content/sts2`
stages the same layout for Colab. Nothing leaves this machine without `--upload`.
"""

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import get_args

from spire_halo.infra.bundle import (
    CATALOG_SUBDIR,
    DEFAULT_MODAL_GAME_VOLUME,
    DEFAULT_REMOTE_DOTNET_BIN,
    DEFAULT_REMOTE_STS2_ROOT,
    GAME_SUBDIR,
    HEADLESS_RUNTIMECONFIG,
    HEADLESS_SUBDIR,
    MANIFEST_FILE,
    remote_sts2_env,
    stage_linux_bundle,
)
from spire_halo.infra.pe_header import TargetArch

# A staged bundle's top-level entries, removed from the Volume before an upload so a file a newer game build no longer
# ships never stays behind to fail `verify_bundle`.
BUNDLE_ENTRIES = (GAME_SUBDIR, HEADLESS_SUBDIR, CATALOG_SUBDIR, MANIFEST_FILE)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game-dir", type=Path, help="default: the engine's game directory ($STS2_GAME_DIR)")
    parser.add_argument("--headless-dir", type=Path, help="default: the directory of $STS2_HEADLESS_DLL")
    parser.add_argument("--catalog-dir", type=Path, help="default: the catalog the build's runtimeconfig names")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/sts2_linux_bundle"))
    parser.add_argument("--mount-root", default=DEFAULT_REMOTE_STS2_ROOT, help="where the bundle is mounted remotely")
    parser.add_argument(
        "--target-arch",
        choices=get_args(TargetArch),
        default="x64",
        help="the CPU whose runtime loads the game's DLLs (x64 for Modal and Colab)",
    )
    parser.add_argument("--volume", default=DEFAULT_MODAL_GAME_VOLUME)
    parser.add_argument("--overwrite", action="store_true", help="replace a bundle already staged in --out-dir")
    parser.add_argument("--upload", action="store_true", help="put the bundle on the Modal Volume --volume")
    return parser.parse_args(argv)


def build_upload_commands(volume: str, out_dir: Path) -> tuple[list[str], list[list[str]], list[str]]:
    """The `modal` CLI calls that create the Volume (v2), remove an earlier upload's entries, and put the bundle at its
    root."""
    create = ["modal", "volume", "create", "--version=2", volume]
    removes = [["modal", "volume", "rm", "-r", volume, f"/{entry}"] for entry in BUNDLE_ENTRIES]
    # `put` appends the local basename to a remote path ending in "/"; the trailing "/" makes it empty, so the
    # bundle's contents land at the Volume root rather than under the bundle directory's name.
    put = ["modal", "volume", "put", "--force", volume, f"{out_dir}/", "/"]
    return create, removes, put


def _run(command: list[str], *, check: bool) -> None:
    sys.stdout.write(f"$ {shlex.join(command)}\n")
    subprocess.run(command, check=check)


def _upload(volume: str, out_dir: Path) -> None:
    if shutil.which("modal") is None:
        raise SystemExit("--upload needs the modal CLI: `pip install -U modal && modal setup`")
    create, removes, put = build_upload_commands(volume, out_dir)
    exists = subprocess.run(["modal", "volume", "ls", volume, "/"], capture_output=True, check=False).returncode == 0
    if exists:
        for remove in removes:
            # An entry an earlier upload never wrote fails to remove, harmlessly; `put` then fails loud on its own.
            _run(remove, check=False)
    else:
        _run(create, check=True)
    _run(put, check=True)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = stage_linux_bundle(
        game_dir=args.game_dir,
        headless_dir=args.headless_dir,
        catalog_dir=args.catalog_dir,
        out_dir=args.out_dir,
        mount_root=args.mount_root,
        overwrite=args.overwrite,
        target_arch=args.target_arch,
    )
    per_dir = Counter(rel.split("/", 1)[0] for rel in manifest["files"])
    digest = hashlib.sha256((args.out_dir / MANIFEST_FILE).read_bytes()).hexdigest()
    runtimeconfig = json.loads((args.out_dir / HEADLESS_SUBDIR / HEADLESS_RUNTIMECONFIG).read_text(encoding="utf-8"))
    lines = [
        f"bundle={args.out_dir} game_version={manifest['game_version']} mount_root={manifest['mount_root']} "
        f"target_arch={manifest['target_arch']}",
        f"files={manifest['file_count']} ({', '.join(f'{name}={count}' for name, count in sorted(per_dir.items()))}) "
        f"total_mb={manifest['total_bytes'] / 1e6:.2f}",
        f"manifest_sha256={digest}",
        f"runtimeconfig={json.dumps(runtimeconfig['runtimeOptions']['configProperties'])}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    if args.upload:
        _upload(args.volume, args.out_dir)
    if args.mount_root == DEFAULT_REMOTE_STS2_ROOT:
        steps = (
            []
            if args.upload
            else [f"python3 -m spire_halo.scripts.stage_modal_game --overwrite --upload --volume {args.volume}"]
        )
        steps.append("modal run -m spire_halo.infra.modal_app::smoke_engine_cpu")
    else:
        env = " ".join(f"{key}={value}" for key, value in remote_sts2_env(args.mount_root).items())
        steps = [
            f"copy {args.out_dir} to {args.mount_root} and install the .NET 9 runtime at {DEFAULT_REMOTE_DOTNET_BIN}",
            f"{env} python3 -m spire_halo.scripts.smoke_test --num-combats 5",
        ]
    sys.stdout.write("".join(f"next: {step}\n" for step in steps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
