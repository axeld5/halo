"""Client for the headless Slay the Spire 2 engine (`Sts2Headless.dll serve`), stdlib only.

One `Sts2EngineClient` owns one engine process; the wire format it speaks lives in `spire_halo.env.protocol`.
"""

import contextlib
import json
import operator
import os
import selectors
import shutil
import struct
import subprocess
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from spire_halo.env.protocol import EngineError, EngineTimeoutError, encode_request, unwrap_reply

DOTNET_BIN_ENV = "STS2_DOTNET_BIN"
HEADLESS_DLL_ENV = "STS2_HEADLESS_DLL"
GAME_DIR_ENV = "STS2_GAME_DIR"
DEFAULT_HEADLESS_DLL = (
    Path.home()
    / "Desktop/projects/AlphaDefect-Public/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
)
DEFAULT_GAME_DIR = Path.home() / ".local/share/sls2/game/v0.114.0"

# Seconds `close()` waits for the engine to exit after the close request before it kills the process.
CLOSE_GRACE_S = 5.0


@dataclass(frozen=True)
class EngineCommand:
    """How to start the engine: `argv`, and `env` merged over the parent's environment."""

    argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)


def resolve_dotnet_bin() -> Path:
    """Return `$STS2_DOTNET_BIN`, else `dotnet` on PATH, else `~/.dotnet/dotnet`."""
    if configured := os.environ.get(DOTNET_BIN_ENV):
        return Path(configured).expanduser()
    if found := shutil.which("dotnet"):
        return Path(found)
    return Path.home() / ".dotnet" / "dotnet"


def resolve_headless_dll() -> Path:
    """Return `$STS2_HEADLESS_DLL`, else the default AlphaDefect build output."""
    configured = os.environ.get(HEADLESS_DLL_ENV)
    return Path(configured).expanduser() if configured else DEFAULT_HEADLESS_DLL


def resolve_game_dir() -> Path:
    """Return `$STS2_GAME_DIR`, else the default staged v0.114.0 game directory."""
    configured = os.environ.get(GAME_DIR_ENV)
    return Path(configured).expanduser() if configured else DEFAULT_GAME_DIR


def resolve_engine_command(
    *, dotnet_bin: Path | None = None, dll: Path | None = None, game_dir: Path | None = None
) -> EngineCommand:
    """Build the `dotnet Sts2Headless.dll serve` command; raises EngineError when a resolved path is missing.

    `DOTNET_ROOT` is a passed `dotnet_bin`'s directory, else a non-empty `$DOTNET_ROOT`, else the resolved binary's.
    """
    explicit_dotnet = dotnet_bin is not None
    dotnet_bin = dotnet_bin or resolve_dotnet_bin()
    dll = dll or resolve_headless_dll()
    game_dir = game_dir or resolve_game_dir()
    if not dotnet_bin.is_file():
        raise EngineError(f"no dotnet executable at {dotnet_bin}; install the .NET 9 runtime or set {DOTNET_BIN_ENV}")
    if not dll.is_file():
        raise EngineError(f"no Sts2Headless.dll at {dll}; build the headless engine or set {HEADLESS_DLL_ENV}")
    if not game_dir.is_dir():
        raise EngineError(f"no game directory at {game_dir}; stage the StS2 game files or set {GAME_DIR_ENV}")
    dotnet_root = str(dotnet_bin.resolve().parent)
    env = {
        GAME_DIR_ENV: str(game_dir),
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_ROOT": dotnet_root if explicit_dotnet else os.environ.get("DOTNET_ROOT") or dotnet_root,
    }
    return EngineCommand(argv=(str(dotnet_bin), str(dll), "serve"), env=env)


def _terminate(process: subprocess.Popen[bytes], selector: selectors.BaseSelector) -> None:
    selector.close()
    if process.poll() is None:
        process.kill()
    process.wait()
    for stream in (process.stdin, process.stdout):
        if stream is not None:
            stream.close()


class Sts2EngineClient:
    """One engine process, which holds one game; run one client per game for parallel games.

    An error reply raises EngineError and leaves the process usable. A timeout, an engine exit or a
    malformed reply kills the process, since the reply stream can no longer be trusted.
    """

    def __init__(
        self, command: EngineCommand | None = None, *, timeout_s: float = 30.0, stderr_path: Path | None = None
    ) -> None:
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        command = command or resolve_engine_command()
        self._command, self._timeout_s, self._stderr_path = command, timeout_s, stderr_path
        with contextlib.ExitStack() as stack:
            stderr = stack.enter_context(open(stderr_path, "ab")) if stderr_path else subprocess.DEVNULL
            try:
                self._process = subprocess.Popen(
                    command.argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    env={**os.environ, "LC_ALL": "en_US.UTF-8", **command.env},
                    bufsize=0,
                )
            except OSError as error:
                raise EngineError(f"could not start the engine with {command.argv}: {error}") from error
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._process.stdout, selectors.EVENT_READ)
        self._finalizer = weakref.finalize(self, _terminate, self._process, self._selector)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def open_sibling(self) -> "Sts2EngineClient":
        """A new engine process started as this one was: the same command, timeout and stderr log."""
        return Sts2EngineClient(self._command, timeout_s=self._timeout_s, stderr_path=self._stderr_path)

    @property
    def returncode(self) -> int | None:
        """The engine process's exit code, or None while it runs."""
        return self._process.poll()

    def reset_combat(
        self,
        spec: Mapping[str, Any],
        *,
        labels: bool = True,
        loop_cut: bool = False,
        obs_format: int | None = None,
        auto_single: bool = False,
    ) -> bytes:
        """Start a single combat from a `CombatSpec` dict (`character`, `ascension`, `seed`, `act`, `encounter`, ...).

        `loop_cut` has the engine offer only "end turn" at a position's 4th repeat within a turn while the enemies
        lose no HP (`RunSession.LoopCut`), so an infinite same-turn loop cannot stall the combat. `obs_format` encodes
        the binary frames in that observation format instead of the character's default (`Observation.FormatFor`).
        `auto_single` has the engine take every one-candidate decision itself before it replies.
        """
        request = {"op": "reset", "mode": "combat", "spec": dict(spec), "labels": labels}
        request |= {"loop_cut": True} if loop_cut else {}
        request |= {"obs_format": operator.index(obs_format)} if obs_format is not None else {}
        return self._request(request | ({"auto_single": True} if auto_single else {}))

    def reset_run(
        self,
        character: str,
        ascension: int,
        seed: str,
        *,
        labels: bool = True,
        snapshots: bool = False,
        loop_cut: bool = False,
        obs_format: int | None = None,
        route_summary: bool = False,
        auto_single: bool = False,
    ) -> bytes:
        """Start a full run at Neow; `snapshots` appends player and combat records to map and combat-start frames.

        `loop_cut`, `obs_format` and `auto_single` are `reset_combat`'s, applied to the whole run; `route_summary` adds
        the route summary record to map frames (`Observation.RouteSummary`).
        """
        request = {
            "op": "reset",
            "mode": "run",
            "character": character,
            "ascension": operator.index(ascension),
            "seed": seed,
            "labels": labels,
            "snapshots": snapshots,
        }
        request |= {"loop_cut": True} if loop_cut else {}
        request |= {"obs_format": operator.index(obs_format)} if obs_format is not None else {}
        request |= {"route_summary": True} if route_summary else {}
        return self._request(request | ({"auto_single": True} if auto_single else {}))

    def step(self, action: int, *, auto_single: bool = False) -> bytes:
        """Take candidate `action` (0 .. num_actions - 1) of the current decision and return the next frame.

        `auto_single` has the engine take every one-candidate decision after it before replying.
        """
        request = {"op": "step", "action": operator.index(action)}
        return self._request(request | ({"auto_single": True} if auto_single else {}))

    def state(self) -> dict[str, Any]:
        """Return the engine's read-only canonical state: player, piles, enemies and `choices` in action order."""
        return self._request_json({"op": "state"})

    def player(self) -> dict[str, Any]:
        """Return `{"snapshot": <player JSON text>, "act", "floor"}` without taking a step."""
        return self._request_json({"op": "player"})

    def run_info(self) -> dict[str, Any]:
        """Return the run's `runinfo`: every act's pre-drawn rooms, the current act's map and the player's summary.

        The act room lists name encounters the player has not seen; `extract_visible_map_rooms` reads the map alone.
        """
        return self._request_json({"op": "runinfo"})

    def vocab(self) -> list[str]:
        """Return the engine's vocabulary keys (`CARD.STRIKE_IRONCLAD`, ...) in ID order."""
        return self._request({"op": "vocab"}).decode("utf-8").split("\n")

    def snapshot(self, slot: int = 0) -> dict[str, Any]:
        """Store the current position in `slot`, overwriting it; returns `{"slot", "objects", "ms"}`."""
        return self._request_json({"op": "snapshot", "slot": operator.index(slot)})

    def restore(
        self,
        slot: int = 0,
        *,
        reseed: int | None = None,
        first: int | None = None,
        branch: int | None = None,
        auto_single: bool = False,
    ) -> bytes:
        """Restore `slot` (which stays stored), then branch/reseed if asked, then take `first` if given."""
        request: dict[str, Any] = {"op": "restore", "slot": operator.index(slot)}
        for name, value in (("reseed", reseed), ("branch", branch)):
            if value is not None:
                value = operator.index(value)
                if not 0 <= value < 2**32:
                    raise ValueError(f"{name} must fit an unsigned 32-bit int, got {value}")
                request[name] = value
        if first is not None:
            request["first"] = operator.index(first)
        if auto_single:
            request["auto_single"] = True
        return self._request(request)

    def drop(self, slot: int | None = None) -> dict[str, Any]:
        """Free `slot`, or every slot when None; returns `{"dropped", "slots"}`."""
        request: dict[str, Any] = {"op": "drop"}
        if slot is not None:
            request["slot"] = operator.index(slot)
        return self._request_json(request)

    def close(self) -> None:
        """Ask the engine to exit, kill it if it has not within the grace period, and release the pipes."""
        if not self._finalizer.alive:
            return
        if self._process.poll() is None:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                self._process.stdin.write(encode_request({"op": "close"}))
                self._process.stdin.flush()
                self._process.wait(timeout=CLOSE_GRACE_S)
        self._finalizer()

    def _request(self, request: Mapping[str, Any]) -> bytes:
        if not self._finalizer.alive:
            raise EngineError("this Sts2EngineClient is closed; open a new one")
        try:
            self._process.stdin.write(encode_request(request))
            self._process.stdin.flush()
        except OSError as error:
            self._finalizer()
            raise EngineError(f"the engine stopped reading requests (exit code {self.returncode}): {error}") from error
        deadline = time.monotonic() + self._timeout_s
        (size,) = struct.unpack("<i", self._read_exact(4, deadline))
        if size < 0:
            self._finalizer()
            raise EngineError(f"the engine sent a negative reply length {size}; the process was killed")
        return unwrap_reply(self._read_exact(size, deadline))

    def _request_json(self, request: Mapping[str, Any]) -> Any:
        return json.loads(self._request(request).decode("utf-8"))

    def _read_exact(self, size: int, deadline: float) -> bytes:
        received = bytearray()
        while len(received) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._selector.select(remaining):
                self._finalizer()
                raise EngineTimeoutError(
                    f"no complete reply from the engine within {self._timeout_s:g}s; "
                    "the process was killed, open a new Sts2EngineClient"
                )
            chunk = os.read(self._process.stdout.fileno(), size - len(received))
            if not chunk:
                self._finalizer()
                raise EngineError(f"the engine exited mid-reply (exit code {self.returncode})")
            received += chunk
        return bytes(received)
