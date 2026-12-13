"""The COFF machine of a PE image (a .NET assembly), and the check that a bundle's assemblies load on its target CPU.

An IL-only AnyCPU assembly carries the i386 machine; an assembly built for one platform (the macOS arm64 game's
`sts2.dll`) carries that CPU's machine, and a runtime on another CPU refuses it with a BadImageFormatException.
"""

import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, get_args

PE_MACHINE_I386 = 0x014C
PE_MACHINE_AMD64 = 0x8664
PE_MACHINE_ARM64 = 0xAA64
MACHINE_NAMES = {PE_MACHINE_I386: "AnyCPU/x86", PE_MACHINE_AMD64: "x86-64", PE_MACHINE_ARM64: "ARM64"}

TargetArch = Literal["x64", "arm64", "any"]
# The machines a runtime on each CPU loads; `any` checks nothing.
TARGET_MACHINES = {
    "x64": frozenset({PE_MACHINE_I386, PE_MACHINE_AMD64}),
    "arm64": frozenset({PE_MACHINE_I386, PE_MACHINE_ARM64}),
}
_REMEDIES = {
    "x64": (
        "the macOS arm64 game ships an ARM64-only sts2.dll: pass --game-dir a copy of the x86-64 build's "
        "data_sts2_macos_x86_64/ directory, or --target-arch arm64 for a local ARM64 run"
    ),
    "arm64": "pass --game-dir the arm64 build's data_sts2_macos_arm64/ directory, or --target-arch x64",
}
_DOS_HEADER_BYTES = 64
_PE_OFFSET_FIELD = 0x3C


def read_pe_machine(dll_path: Path) -> int:
    """Return the COFF `Machine` field of the PE image at `dll_path`.

    Raises ValueError when the file has no `MZ` DOS header or no `PE\\0\\0` signature where `e_lfanew` points.
    """
    with dll_path.open("rb") as stream:
        dos_header = stream.read(_DOS_HEADER_BYTES)
        if len(dos_header) < _DOS_HEADER_BYTES or dos_header[:2] != b"MZ":
            raise ValueError(f"{dll_path} is not a PE image: it has no MZ header")
        (pe_offset,) = struct.unpack_from("<I", dos_header, _PE_OFFSET_FIELD)
        stream.seek(pe_offset)
        signature = stream.read(6)
    if len(signature) < 6 or signature[:4] != b"PE\0\0":
        raise ValueError(f"{dll_path} is not a PE image: no PE signature at offset {pe_offset:#x}")
    return struct.unpack_from("<H", signature, 4)[0]


def validate_target_arch(target_arch: str) -> None:
    """Raise ValueError on a target arch outside `TargetArch`."""
    if target_arch not in get_args(TargetArch):
        raise ValueError(f"target_arch must be one of {get_args(TargetArch)}, got {target_arch!r}")


def verify_dll_arch(dll_paths: Iterable[Path], target_arch: TargetArch) -> None:
    """Raise ValueError naming every DLL whose PE machine a runtime on `target_arch` would refuse.

    `any` checks nothing. A file that is not a PE image raises too, through `read_pe_machine`.
    """
    validate_target_arch(target_arch)
    if target_arch == "any":
        return
    allowed = TARGET_MACHINES[target_arch]
    machines = {path: read_pe_machine(path) for path in sorted(dll_paths)}
    if wrong := {path: machine for path, machine in machines.items() if machine not in allowed}:
        listed = ", ".join(
            f"{path.name} ({MACHINE_NAMES.get(machine, f'machine {machine:#06x}')})" for path, machine in wrong.items()
        )
        raise ValueError(f"a runtime on {target_arch} cannot load {listed}; {_REMEDIES[target_arch]}")
