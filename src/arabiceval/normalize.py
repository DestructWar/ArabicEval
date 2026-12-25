"""Arabic-aware text normalisation used by the scorers."""

from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]")
_BIDI = re.compile("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_DIGITS = {ord(c): str(i % 10) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")}
_LETTERS = {ord("أ"): "ا", ord("إ"): "ا", ord("آ"): "ا", ord("ٱ"): "ا", ord("ى"): "ي", ord("ة"): "ه"}
_SPACES = re.compile(r"\s+")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def fold_digits(text: str) -> str:
    """Map Arabic-Indic and Persian digits to ASCII."""
    return text.translate(_DIGITS)


def light(text: str) -> str:
    """Remove invisible characters, tatweel and extra spaces; keep spelling and diacritics."""
    text = _BIDI.sub("", unicodedata.normalize("NFC", text)).replace("\u0640", "")
    return _SPACES.sub(" ", text).strip()


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text)


def normalize(text: str) -> str:
    """Fold spelling variants that should not decide whether an answer is correct."""
    text = unicodedata.normalize("NFKC", _BIDI.sub("", text)).replace("\u0640", "")
    text = fold_digits(strip_diacritics(text)).translate(_LETTERS).casefold()
    text = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in text)
    return _SPACES.sub(" ", text).strip()


def words(text: str) -> list[str]:
    return normalize(text).split()


def numbers(text: str) -> list[float]:
    """All numbers in the text, accepting Arabic digits and separators."""
    text = fold_digits(text).replace("\u066b", ".").replace("\u066c", "")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return [float(n) for n in _NUMBER.findall(text)]


def arabic_ratio(text: str) -> float:
    """Share of alphabetic characters that belong to the Arabic script."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0600" <= c <= "\u06ff" or "\u0750" <= c <= "\u077f" for c in letters) / len(letters)
