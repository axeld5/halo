"""Training telemetry: a crash-safe JSONL log of timestamped events, mirrored to W&B on request, phase timers and VRAM.

Every `MetricsLogger.log` call is one JSON line, flushed before it returns, so a run that dies keeps its curve.
"""

import json
import math
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

GIGABYTE = 1e9


def scalar_fields(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """The entries of `metrics` that are a number, a string, a bool or None: the ones a JSONL row or chart takes."""
    return {key: value for key, value in metrics.items() if value is None or isinstance(value, int | float | str)}


def _numeric_fields(metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        key: value for key, value in metrics.items() if isinstance(value, int | float) and not isinstance(value, bool)
    }


class MetricsLogger:
    """Appends one JSON line per event to `jsonl_path`; with `wandb_project`, also logs its numbers to a W&B run.

    The file is opened for append, so a rerun into the same directory adds to the earlier run's lines. Raises
    RuntimeError when `wandb_project` is given and wandb is not installed.
    """

    def __init__(
        self,
        jsonl_path: Path,
        *,
        wandb_project: str | None = None,
        wandb_run_name: str | None = None,
        wandb_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self._wandb_run: Any = None
        if wandb_project is not None:
            try:
                import wandb  # noqa: PLC0415
            except ImportError as error:
                raise RuntimeError(
                    f"W&B project {wandb_project!r} was requested but wandb is not installed; "
                    "pip install wandb, or drop the W&B project to log to the JSONL file only"
                ) from error
            self._wandb_run = wandb.init(project=wandb_project, name=wandb_run_name, config=dict(wandb_config or {}))
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.jsonl_path.open("a", encoding="utf-8", buffering=1)
        self._start = time.monotonic()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close(exit_code=0 if exc is None else 1)

    def log(self, event: str, metrics: Mapping[str, Any], *, step: int | None = None) -> dict[str, Any]:
        """Write `metrics` as one line under `event` (and `step`), flushed at once; returns the record written.

        Raises ValueError on a NaN or infinite number, which JSON cannot hold; nothing is written then.
        """
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "elapsed_s": round(time.monotonic() - self._start, 4),
            "event": event,
            **({"step": step} if step is not None else {}),
            **metrics,
        }
        try:
            line = json.dumps(record, allow_nan=False)
        except ValueError as error:
            bad = sorted(key for key, value in _numeric_fields(record).items() if not math.isfinite(value))
            raise ValueError(f"{event} metrics hold a non-finite number in {bad or 'a nested value'}") from error
        self._file.write(line + "\n")
        self._file.flush()
        if self._wandb_run is not None:
            numbers = {f"{event}/{key}": value for key, value in _numeric_fields(metrics).items()}
            self._wandb_run.log(numbers, **({"step": step} if step is not None else {}))
        return record

    def close(self, *, exit_code: int = 0) -> None:
        """Close the file and finish the W&B run with `exit_code` (non-zero marks it failed); later calls do nothing."""
        if not self._file.closed:
            self._file.close()
        if self._wandb_run is not None:
            self._wandb_run.finish(exit_code=exit_code)
            self._wandb_run = None


class PhaseTimer:
    """A context manager whose `elapsed_s` is the wall time its block took, by `time.perf_counter`."""

    def __init__(self) -> None:
        self.elapsed_s = 0.0
        self._start = 0.0

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.elapsed_s = time.perf_counter() - self._start


def _cuda_torch(device: str) -> Any:
    """torch when `device` is `cuda` and a GPU is visible, else None; a process that never imported torch has
    allocated nothing on a GPU, so torch is not imported here."""
    torch = sys.modules.get("torch")
    return torch if device == "cuda" and torch is not None and torch.cuda.is_available() else None


def reset_peak_vram(device: str) -> None:
    """Restart the peak `read_vram_gb` reports; does nothing off a GPU."""
    if (torch := _cuda_torch(device)) is not None:
        torch.cuda.reset_peak_memory_stats()


def read_vram_gb(device: str) -> dict[str, float]:
    """This process's `peak_vram_gb` since the last reset and its `allocated_vram_gb` now; empty off a GPU."""
    if (torch := _cuda_torch(device)) is None:
        return {}
    return {
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / GIGABYTE, 3),
        "allocated_vram_gb": round(torch.cuda.memory_allocated() / GIGABYTE, 3),
    }
