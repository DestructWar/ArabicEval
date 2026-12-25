"""Dataset item schema and validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

CATEGORIES: dict[str, str] = {
    "msa": "Modern Standard Arabic",
    "saudi": "Saudi Arabic",
    "hijazi": "Hijazi dialect",
    "grammar": "Arabic grammar",
    "reading": "Reading comprehension",
    "reasoning": "Logical reasoning",
    "instruction": "Instruction following",
    "translation": "Translation quality",
    "context": "Context understanding",
    "hallucination": "Hallucination detection",
    "structured": "Structured output",
}
SPLITS = ("dev", "test")
SCORERS = ("choice", "exact", "contains", "number", "token_f1", "chrf", "constraints", "json", "abstain")
MAX_TEXT = 20_000
_NEEDS_REFERENCES = {"exact", "contains", "number", "token_f1", "chrf"}
_KNOWN_FIELDS = {
    "id",
    "category",
    "split",
    "prompt",
    "scorer",
    "references",
    "choices",
    "answer",
    "context",
    "params",
    "source",
    "license",
}


class DatasetError(ValueError):
    """Raised when a dataset does not satisfy the schema."""


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    category: str
    split: str
    prompt: str
    scorer: str
    references: tuple[str, ...] = ()
    choices: tuple[str, ...] = ()
    answer: int | None = None
    context: str = ""
    params: Mapping[str, Any] = field(default_factory=dict)
    source: str = ""
    license: str = ""


def _text(raw: Mapping[str, Any], key: str, problems: list[str], *, required: bool = False) -> str:
    value = raw.get(key, "")
    if not isinstance(value, str):
        problems.append(f"'{key}' must be a string")
        return ""
    if required and not value.strip():
        problems.append(f"'{key}' is required")
    if len(value) > MAX_TEXT:
        problems.append(f"'{key}' is longer than {MAX_TEXT} characters")
    return value


def _text_list(raw: Mapping[str, Any], key: str, problems: list[str]) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        problems.append(f"'{key}' must be a list of non-empty strings")
        return ()
    return tuple(value)


def parse_item(raw: Any) -> Item:
    """Build an :class:`Item`, reporting every problem at once."""
    if not isinstance(raw, Mapping):
        raise DatasetError("item must be an object")
    problems: list[str] = []
    unknown = sorted(set(raw) - _KNOWN_FIELDS)
    if unknown:
        problems.append(f"unknown fields: {', '.join(unknown)}")
    category = _text(raw, "category", problems, required=True)
    split = _text(raw, "split", problems, required=True)
    scorer = _text(raw, "scorer", problems, required=True)
    if category and category not in CATEGORIES:
        problems.append(f"unknown category '{category}'")
    if split and split not in SPLITS:
        problems.append(f"unknown split '{split}'")
    if scorer and scorer not in SCORERS:
        problems.append(f"unknown scorer '{scorer}'")
    references = _text_list(raw, "references", problems)
    choices = _text_list(raw, "choices", problems)
    answer = raw.get("answer")
    if scorer == "choice":
        if not 2 <= len(choices) <= 6:
            problems.append("choice items need 2 to 6 choices")
        if len(set(choices)) != len(choices):
            problems.append("choices must be distinct")
        if isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer < len(choices):
            problems.append("'answer' must be the index of a choice")
    elif answer is not None:
        problems.append("'answer' is only valid for choice items")
    if scorer in _NEEDS_REFERENCES and not references:
        problems.append(f"scorer '{scorer}' needs at least one reference")
    params = raw.get("params", {})
    if not isinstance(params, Mapping):
        problems.append("'params' must be an object")
        params = {}
    if scorer == "constraints" and not params:
        problems.append("constraints items need 'params'")
    if scorer == "json" and not isinstance(params.get("fields"), Mapping):
        problems.append("json items need 'params.fields'")
    item = Item(
        id=_text(raw, "id", problems, required=True),
        category=category,
        split=split,
        prompt=_text(raw, "prompt", problems, required=True),
        scorer=scorer,
        references=references,
        choices=choices,
        answer=answer if isinstance(answer, int) else None,
        context=_text(raw, "context", problems),
        params=dict(params),
        source=_text(raw, "source", problems, required=True),
        license=_text(raw, "license", problems, required=True),
    )
    if problems:
        raise DatasetError(f"{raw.get('id', '<no id>')}: " + "; ".join(problems))
    return item
