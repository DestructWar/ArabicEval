"""Verifiable instruction-following checks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from arabiceval.normalize import arabic_ratio, light, normalize
from arabiceval.schema import DatasetError, Item
from arabiceval.scoring.base import Score


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.strip().splitlines() if line.strip()]


def _has(text: str, needle: str) -> bool:
    return normalize(needle) in normalize(text)


CHECKS: dict[str, Callable[[str, Any], bool]] = {
    "min_words": lambda t, v: len(t.split()) >= int(v),
    "max_words": lambda t, v: len(t.split()) <= int(v),
    "words": lambda t, v: len(t.split()) == int(v),
    "lines": lambda t, v: len(_lines(t)) == int(v),
    "starts_with": lambda t, v: normalize(t).startswith(normalize(str(v))),
    "ends_with": lambda t, v: normalize(t).endswith(normalize(str(v))),
    "includes": lambda t, v: all(_has(t, x) for x in v),
    "excludes": lambda t, v: not any(_has(t, x) for x in v),
    "excludes_chars": lambda t, v: not any(c in light(t) for c in v),
    "arabic_only": lambda t, v: (arabic_ratio(t) == 1.0) is bool(v),
    "line_prefix": lambda t, v: all(line.startswith(str(v)) for line in _lines(t)),
}


def score_constraints(item: Item, response: str) -> Score:
    unknown = set(item.params) - set(CHECKS)
    if unknown:
        raise DatasetError(f"{item.id}: unknown constraints: {', '.join(sorted(unknown))}")
    failed = [name for name, value in item.params.items() if not CHECKS[name](response, value)]
    value = 1 - len(failed) / len(item.params)
    return Score(value, not failed, "all constraints met" if not failed else "failed: " + ", ".join(failed))
