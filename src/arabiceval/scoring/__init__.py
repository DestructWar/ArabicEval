"""Deterministic scorers. Each returns a score in [0, 1] with an explanation."""

from __future__ import annotations

from collections.abc import Callable

from arabiceval.schema import Item
from arabiceval.scoring.base import Score
from arabiceval.scoring.choice import score_choice
from arabiceval.scoring.constraints import score_constraints
from arabiceval.scoring.structured import score_json
from arabiceval.scoring.text import score_abstain, score_chrf, score_contains, score_exact, score_number, score_token_f1

_REGISTRY: dict[str, Callable[[Item, str], Score]] = {
    "choice": score_choice,
    "exact": score_exact,
    "contains": score_contains,
    "number": score_number,
    "token_f1": score_token_f1,
    "chrf": score_chrf,
    "constraints": score_constraints,
    "json": score_json,
    "abstain": score_abstain,
}


def score(item: Item, response: str) -> Score:
    """Score one response. An empty response always scores zero."""
    if not response.strip():
        return Score(0.0, False, "empty response")
    return _REGISTRY[item.scorer](item, response)


__all__ = ["Score", "score"]
