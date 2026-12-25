"""The evaluation pipeline: prompt, query, score, aggregate."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from arabiceval import __version__
from arabiceval.datasets import fingerprint
from arabiceval.normalize import normalize
from arabiceval.providers import Provider, ProviderError
from arabiceval.schema import CATEGORIES, Item
from arabiceval.scoring import score
from arabiceval.scoring.choice import LABELS, extract_choice
from arabiceval.stats import bootstrap_mean, mean, wilson

FORMAT = "arabiceval-run/1"


class RunError(ValueError):
    """A run file is missing, malformed or not comparable."""


@dataclass(frozen=True, slots=True)
class Settings:
    split: str = "dev"
    repeats: int = 1
    temperature: float = 0.0
    seed: int = 0
    workers: int = 4


def render_prompt(item: Item) -> str:
    parts = [item.context, item.prompt] if item.context else [item.prompt]
    if item.choices:
        parts.append("\n".join(f"{LABELS[i]}) {choice}" for i, choice in enumerate(item.choices)))
        parts.append("أجب بحرف الخيار الصحيح فقط.")
    return "\n\n".join(parts)


def _answer_key(item: Item, response: str) -> str:
    if item.scorer == "choice":
        chosen = extract_choice(response, item.choices)
        if chosen is not None:
            return str(chosen)
    return normalize(response)


def agreement(keys: Sequence[str]) -> float | None:
    """Share of response pairs that agree; None with fewer than two responses."""
    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :]]
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def _evaluate_item(item: Item, provider: Provider, settings: Settings) -> dict[str, Any]:
    prompt = render_prompt(item)
    responses: list[str] = []
    error = ""
    for repeat in range(settings.repeats):
        try:
            responses.append(provider.complete(item, prompt, temperature=settings.temperature, seed=settings.seed + repeat))
        except ProviderError as problem:
            error = str(problem)
            break
    row: dict[str, Any] = {"id": item.id, "category": item.category, "scorer": item.scorer, "responses": responses}
    if error:
        # An infrastructure failure is not a wrong answer: it is reported and excluded, never scored.
        return {**row, "error": error}
    scores = [score(item, r) for r in responses]
    return {
        **row,
        "score": mean([s.value for s in scores]),
        "passed": sum(s.passed for s in scores) * 2 > len(scores),
        "consistency": agreement([_answer_key(item, r) for r in responses]),
        "detail": scores[0].detail,
    }


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    scored = [r for r in rows if "error" not in r]

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        scores = [r["score"] for r in subset]
        # The bootstrap collapses to zero width when every score is equal; Wilson does not.
        binary = all(s in (0, 1) for s in scores)
        interval = wilson(round(sum(scores)), len(scores)) if binary else bootstrap_mean(scores)
        passed = wilson(sum(r["passed"] for r in subset), len(subset))
        consistency = [r["consistency"] for r in subset if r["consistency"] is not None]
        return {
            "items": len(subset),
            "score": interval.estimate,
            "score_low": interval.low,
            "score_high": interval.high,
            "pass_rate": passed.estimate,
            "pass_low": passed.low,
            "pass_high": passed.high,
            "consistency": mean(consistency) if consistency else None,
        }

    categories = {c: [r for r in scored if r["category"] == c] for c in CATEGORIES}
    blocks = {c: block(subset) for c, subset in categories.items() if subset}
    return {
        "overall": block(scored) if scored else None,
        "macro_score": mean([b["score"] for b in blocks.values()]) if blocks else None,
        "categories": blocks,
        "errors": len(rows) - len(scored),
    }


def evaluate(
    items: Sequence[Item], provider: Provider, settings: Settings, progress: Callable[[int, int], None] | None = None
) -> dict[str, Any]:
    selected = [i for i in items if i.split == settings.split]
    if not selected:
        raise RunError(f"dataset has no '{settings.split}' items")
    if not 1 <= settings.repeats <= 20 or not 1 <= settings.workers <= 32:
        raise RunError("repeats must be 1-20 and workers 1-32")
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(settings.workers) as pool:
        for row in pool.map(lambda i: _evaluate_item(i, provider, settings), selected):
            rows.append(row)
            if progress:
                progress(len(rows), len(selected))
    return {
        "format": FORMAT,
        "version": __version__,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": provider.label,
        "split": settings.split,
        "dataset": fingerprint(selected),
        "settings": {"repeats": settings.repeats, "temperature": settings.temperature, "seed": settings.seed},
        "summary": summarize(rows),
        "results": rows,
    }


def write_text(path: Path, text: str) -> None:
    """Atomic write, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def save_run(run: dict[str, Any], path: Path) -> None:
    write_text(path, json.dumps(run, ensure_ascii=False, indent=1) + "\n")


def load_run(path: Path) -> dict[str, Any]:
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RunError(f"cannot read run {path}: {error}") from error
    if not isinstance(run, dict) or run.get("format") != FORMAT:
        raise RunError(f"{path} is not an ArabicEval run")
    # Summaries are derived data: recompute them instead of trusting the file.
    try:
        run["summary"] = summarize(run["results"])
    except (KeyError, TypeError, ValueError) as error:
        raise RunError(f"{path}: malformed results") from error
    return run
