"""Optional tqdm progress bar for OC simulations (falls back to no-op if tqdm missing)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Generator


class _NullPbar:
    def update(self, n: int = 1) -> None:
        pass

    def close(self) -> None:
        pass


@contextmanager
def simulation_progress_bar(
    total: int,
    desc: str,
    *,
    unit: str = "trial",
    enabled: bool = True,
) -> Generator[Any, None, None]:
    if not enabled or total <= 0:
        yield _NullPbar()
        return
    try:
        from tqdm import tqdm
    except ImportError:
        yield _NullPbar()
        return
    pbar = tqdm(total=total, desc=desc, unit=unit)
    try:
        yield pbar
    finally:
        pbar.close()
