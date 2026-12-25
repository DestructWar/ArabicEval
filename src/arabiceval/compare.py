"""Paired comparison of two runs, and the leaderboard."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from arabiceval.pipeline import RunError
from arabiceval.schema import CATEGORIES
from arabiceval.stats import holm, mean, paired_permutation


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Compare on the items both runs scored. Category p-values are Holm-adjusted."""
    if a["dataset"] != b["dataset"]:
        raise RunError("runs used different datasets or splits")
    left = {r["id"]: r for r in a["results"] if "error" not in r}
    right = {r["id"]: r for r in b["results"] if "error" not in r}
    shared = [i for i in left if i in right]
    if not shared:
        raise RunError("runs share no scored items")

    def block(ids: Sequence[str]) -> dict[str, Any]:
        x, y = [left[i]["score"] for i in ids], [right[i]["score"] for i in ids]
        return {
            "items": len(ids),
            "a": mean(x),
            "b": mean(y),
            "difference": mean(y) - mean(x),
            "p_value": paired_permutation(x, y),
        }

    categories = {c: block(ids) for c in CATEGORIES if (ids := [i for i in shared if left[i]["category"] == c])}
    for entry, adjusted in zip(categories.values(), holm([c["p_value"] for c in categories.values()]), strict=True):
        entry["p_adjusted"] = adjusted
    return {
        "a": a["model"],
        "b": b["model"],
        "overall": block(shared),
        "categories": categories,
        "excluded": len(a["results"]) - len(shared),
        "regressions": [i for i in shared if left[i]["passed"] and not right[i]["passed"]],
        "improvements": [i for i in shared if right[i]["passed"] and not left[i]["passed"]],
    }


def leaderboard(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank complete test-split runs of one dataset by macro score."""
    if not runs:
        raise RunError("no runs given")
    if any(r["split"] != "test" for r in runs):
        raise RunError("leaderboards accept only runs on the test split")
    if len({r["dataset"] for r in runs}) != 1:
        raise RunError("runs used different datasets")
    if incomplete := [r["model"] for r in runs if r["summary"]["errors"]]:
        raise RunError(f"incomplete runs (provider errors): {', '.join(incomplete)}")
    if len({r["model"] for r in runs}) != len(runs):
        raise RunError("each model may appear once")
    ranked = sorted(runs, key=lambda r: -r["summary"]["macro_score"])
    rows = []
    for position, run in enumerate(ranked):
        best = ranked[0]
        rows.append(
            {
                "rank": position + 1,
                "model": run["model"],
                "macro_score": run["summary"]["macro_score"],
                "overall": run["summary"]["overall"],
                "categories": run["summary"]["categories"],
                "p_vs_first": None if run is best else compare(best, run)["overall"]["p_value"],
            }
        )
    return rows
