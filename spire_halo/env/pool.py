"""`SpireEnvPool`: several envs, each on its own engine process, kept open across calls and stepped together.

Every engine round trip waits on a pipe, which releases the GIL, so `map` overlaps the envs' round trips on threads.
"""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Protocol, Self, TypeVar

_Result = TypeVar("_Result")


class PooledEnv(Protocol):
    """An env a pool can hold: `SpireEnv`, `SpireRunEnv` or any env that opens siblings and closes."""

    def open_sibling(self) -> "PooledEnv": ...

    def close(self) -> None: ...


class SpireEnvPool:
    """`base_env` and `size - 1` siblings it opens (`open_sibling`), as `envs`, with one thread per env.

    Closing the pool closes every sibling at once and leaves `base_env`, which its owner closes, open.
    """

    def __init__(self, base_env: PooledEnv, size: int) -> None:
        if size < 1:
            raise ValueError(f"size must be at least 1, got {size}")
        self.envs: list[Any] = [base_env]
        self._executor = ThreadPoolExecutor(max_workers=size, thread_name_prefix="spire-env")
        try:
            self.envs += self.map(lambda _: base_env.open_sibling(), range(size - 1))
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.envs)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.envs)

    @property
    def base_env(self) -> Any:
        """The env the pool was opened on, `envs[0]`."""
        return self.envs[0]

    def map(self, function: Callable[..., _Result], *iterables: Iterable[Any]) -> list[_Result]:
        """`function` over the zipped `iterables` (as builtin `map`) on the pool's threads, results in input order; the
        first error raises once every call has finished, so no env is left mid-round-trip."""
        futures = [self._executor.submit(function, *args) for args in zip(*iterables, strict=True)]
        wait(futures)
        return [future.result() for future in futures]

    def close(self) -> None:
        """Close every sibling concurrently and stop the threads; later calls do nothing."""
        siblings, self.envs = self.envs[1:], self.envs[:1]
        wait([self._executor.submit(env.close) for env in siblings])
        self._executor.shutdown(wait=True)
