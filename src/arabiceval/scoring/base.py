from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Score:
    """``value`` is graded; ``passed`` is the binary verdict used for pass rates."""

    value: float
    passed: bool
    detail: str = ""
