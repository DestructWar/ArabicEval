"""Multiple-choice answer extraction."""

from __future__ import annotations

import re

from arabiceval.normalize import light, normalize, strip_diacritics
from arabiceval.schema import Item
from arabiceval.scoring.base import Score

LABELS = ("أ", "ب", "ج", "د", "هـ", "و")
_INDEX = {"أ": 0, "ا": 0, "ب": 1, "ج": 2, "د": 3, "ه": 4, "و": 5, **{c: i for i, c in enumerate("abcdef")}}
_LETTER = "[أابجدهوa-f]"
_LEADING = re.compile(rf"^[\s(\[*\"']*({_LETTER})(?=$|[\s)\].:،,*\"'-])", re.IGNORECASE)
_ANNOUNCED = re.compile(
    rf"(?:الاجابة|الإجابة|الجواب|الخيار|answer|option)(?:\s+(?:الصحيحة?|هي|هو|is))*\s*[:(\[*]*\s*({_LETTER})(?=$|[\s)\].:،,*])",
    re.IGNORECASE,
)


def extract_choice(response: str, choices: tuple[str, ...]) -> int | None:
    """Return the selected index, or None when the response is ambiguous."""
    text = strip_diacritics(light(response))
    announced = {_INDEX[m.lower()] for m in _ANNOUNCED.findall(text)}
    if len(announced) == 1:
        index = announced.pop()
        return index if index < len(choices) else None
    if announced:
        return None
    # A full choice text beats a leading letter: "و" and "أ" are also ordinary words.
    padded = f" {normalize(response)} "
    found = [i for i, c in enumerate(choices) if f" {normalize(c)} " in padded]
    if len(found) > 1:
        # Keep the longest when the others are contained in it.
        longest = max(found, key=lambda i: len(normalize(choices[i])))
        if all(normalize(choices[i]) in normalize(choices[longest]) for i in found):
            found = [longest]
    if len(found) == 1:
        return found[0]
    leading = _LEADING.match(text)
    if leading and (not found or len(text) <= 3):
        index = _INDEX[leading.group(1).lower()]
        return index if index < len(choices) else None
    return None


def score_choice(item: Item, response: str) -> Score:
    chosen = extract_choice(response, item.choices)
    if chosen is None:
        return Score(0.0, False, "no single choice found")
    correct = chosen == item.answer
    return Score(float(correct), correct, f"chose {LABELS[chosen]}")
