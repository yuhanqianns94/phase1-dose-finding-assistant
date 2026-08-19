"""Shared console input helpers."""

from __future__ import annotations

from typing import Optional

_EXIT_TOKENS = frozenset({"exit", "quit"})


def read_line_or_exit(prompt: str) -> Optional[str]:
    """
    Read one line from stdin. If the user types ``exit`` or ``quit`` (case-insensitive),
    return ``None`` so the caller can end the run. Otherwise return stripped text (may be empty).
    """
    line = input(prompt).strip()
    if line.lower() in _EXIT_TOKENS:
        return None
    return line
