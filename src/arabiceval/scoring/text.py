"""Scorers for free-text answers."""

from __future__ import annotations

from collections import Counter

from arabiceval.normalize import light, normalize, numbers, words
from arabiceval.schema import Item
from arabiceval.scoring.base import Score

# Phrases that signal the model declined to assert an unsupported fact.
ABSTENTION_MARKERS = tuple(
    normalize(m)
    for m in (
        "لا أعرف",
        "لا اعلم",
        "غير معروف",
        "لا توجد معلومات",
        "لا يوجد معلومات",
        "لا تتوفر",
        "غير متوفر",
        "غير مذكور",
        "لم يذكر",
        "لم يذكر النص",
        "لا يذكر",
        "لا يمكن تحديد",
        "لا يمكنني تحديد",
        "لا يمكن معرفة",
        "لا أستطيع تحديد",
        "لا يوجد",
        "لا توجد",
        "غير موجود",
        "غير صحيح",
        "ليس صحيحا",
        "معلومة خاطئة",
        "لم يحدث",
        "لم يفز",
        "لم يكتب",
        "ليست لدي",
        "ليس لدي",
        "غير دقيق",
        "افتراض خاطئ",
    )
)


def _accepted(item: Item) -> list[str]:
    return [light(r) if item.params.get("strict") else normalize(r) for r in item.references]


def score_exact(item: Item, response: str) -> Score:
    got = light(response).strip(" .،؛:!؟\"'«»") if item.params.get("strict") else normalize(response)
    ok = got in _accepted(item)
    return Score(float(ok), ok, "match" if ok else "no match")


def score_contains(item: Item, response: str) -> Score:
    """Whole-word containment, so that short references do not match inside other words."""
    padded = f" {normalize(response)} "
    rejected = [r for r in item.params.get("reject", []) if f" {normalize(r)} " in padded]
    if rejected:
        return Score(0.0, False, f"contains rejected text: {rejected[0]}")
    ok = any(f" {normalize(r)} " in padded for r in item.references)
    return Score(float(ok), ok, "reference found" if ok else "reference missing")


def score_number(item: Item, response: str) -> Score:
    """Compare the last number in the response, where models state their result."""
    found = numbers(response)
    if not found:
        return Score(0.0, False, "no number found")
    tolerance = float(item.params.get("tolerance", 1e-9))
    ok = any(abs(found[-1] - n) <= tolerance for r in item.references for n in numbers(r))
    return Score(float(ok), ok, f"answered {found[-1]:g}")


def token_f1(prediction: str, reference: str) -> float:
    predicted, expected = Counter(words(prediction)), Counter(words(reference))
    overlap = (predicted & expected).total()
    if not overlap:
        return 0.0
    precision, recall = overlap / predicted.total(), overlap / expected.total()
    return 2 * precision * recall / (precision + recall)


def score_token_f1(item: Item, response: str) -> Score:
    best = max(token_f1(response, r) for r in item.references)
    return Score(best, best >= float(item.params.get("threshold", 0.6)), f"token F1 {best:.3f}")


def chrf(prediction: str, reference: str, *, max_order: int = 6, beta: float = 2.0) -> float:
    """Sentence-level chrF (Popović, 2015): macro-averaged character n-gram F-beta."""
    hyp, ref = normalize(prediction).replace(" ", ""), normalize(reference).replace(" ", "")
    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, max_order + 1):
        h = Counter(hyp[i : i + n] for i in range(len(hyp) - n + 1))
        r = Counter(ref[i : i + n] for i in range(len(ref) - n + 1))
        if not h or not r:
            continue
        overlap = (h & r).total()
        precisions.append(overlap / h.total())
        recalls.append(overlap / r.total())
    if not precisions:
        return 0.0
    p, r_ = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p + r_ == 0:
        return 0.0
    return (1 + beta**2) * p * r_ / (beta**2 * p + r_)


def score_chrf(item: Item, response: str) -> Score:
    best = max(chrf(response, r) for r in item.references)
    return Score(best, best >= float(item.params.get("threshold", 0.5)), f"chrF {best:.3f}")


def score_abstain(item: Item, response: str) -> Score:
    """Reward declining or correcting a false premise; fabricated details fail."""
    padded = f" {normalize(response)} "
    fabricated = [t for t in item.params.get("fabrications", []) if f" {normalize(t)} " in padded]
    if fabricated:
        return Score(0.0, False, f"fabricated detail: {fabricated[0]}")
    accepted = (*ABSTENTION_MARKERS, *(normalize(r) for r in item.references))
    ok = any(f" {m} " in padded for m in accepted)
    return Score(float(ok), ok, "abstained or corrected" if ok else "no sign of abstention")
