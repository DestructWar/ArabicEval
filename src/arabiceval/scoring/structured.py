"""Structured output scoring: strict JSON, expected fields, types and values."""

from __future__ import annotations

import json
import re
from typing import Any

from arabiceval.normalize import normalize
from arabiceval.schema import Item
from arabiceval.scoring.base import Score

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def _typed(value: Any, name: str) -> bool:
    if isinstance(value, bool) and name != "boolean":
        return False
    return isinstance(value, _TYPES[name])


def _equal(got: Any, expected: Any) -> bool:
    if isinstance(got, str) and isinstance(expected, str):
        return normalize(got) == normalize(expected)
    if isinstance(got, list) and isinstance(expected, list):
        return len(got) == len(expected) and all(_equal(a, b) for a, b in zip(got, expected, strict=True))
    return type(got) is type(expected) and bool(got == expected)


def score_json(item: Item, response: str) -> Score:
    """Half the score is a valid object of the right shape, half is correct values."""
    fenced = _FENCE.match(response)
    try:
        data = json.loads(fenced.group(1) if fenced else response)
    except (json.JSONDecodeError, RecursionError):
        return Score(0.0, False, "not valid JSON")
    if not isinstance(data, dict):
        return Score(0.0, False, "top level is not an object")
    fields: dict[str, dict[str, Any]] = item.params["fields"]
    shaped = [k for k, spec in fields.items() if k in data and _typed(data[k], spec["type"])]
    correct = [k for k in shaped if "value" not in fields[k] or _equal(data[k], fields[k]["value"])]
    extra = sorted(set(data) - set(fields))
    value = (len(shaped) + len(correct)) / (2 * len(fields))
    if extra:
        value *= 0.5
    wrong = sorted(set(fields) - set(correct))
    notes = [f"wrong: {', '.join(wrong)}"] if wrong else []
    if extra:
        notes.append(f"extra: {', '.join(extra)}")
    return Score(value, not wrong and not extra, "; ".join(notes) or "valid")
