"""Statistics: bootstrap and Wilson intervals, paired permutation test, Holm correction, kappa."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Interval:
    estimate: float
    low: float
    high: float


def mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def bootstrap_mean(values: Sequence[float], *, samples: int = 2000, level: float = 0.95, seed: int = 7) -> Interval:
    """Percentile bootstrap interval of the mean, resampling items."""
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(samples))
    tail = (1 - level) / 2
    low = means[int(tail * (samples - 1))]
    high = means[math.ceil((1 - tail) * (samples - 1))]
    return Interval(mean(values), low, high)


def wilson(successes: int, total: int, *, z: float = 1.959964) -> Interval:
    """Wilson score interval, which stays inside [0, 1] and behaves for small samples."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("invalid counts")
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half))


def paired_permutation(a: Sequence[float], b: Sequence[float], *, samples: int = 10_000, seed: int = 7) -> float:
    """Two-sided p-value for the mean paired difference; exact when at most 14 pairs differ."""
    if len(a) != len(b):
        raise ValueError("samples must be paired")
    differences = [x - y for x, y in zip(a, b, strict=True) if x != y]
    if not differences:
        return 1.0
    observed = abs(math.fsum(differences)) - 1e-12
    if len(differences) <= 14:
        total = 1 << len(differences)
        hits = sum(
            abs(math.fsum(d if mask >> i & 1 else -d for i, d in enumerate(differences))) >= observed
            for mask in range(total)
        )
        return hits / total
    rng = random.Random(seed)
    hits = 0
    for _ in range(samples):
        bits = rng.getrandbits(len(differences))
        hits += abs(math.fsum(d if bits >> i & 1 else -d for i, d in enumerate(differences))) >= observed
    return (hits + 1) / (samples + 1)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def weighted_kappa(a: Sequence[int], b: Sequence[int], *, categories: int) -> float | None:
    """Quadratic-weighted Cohen's kappa for ratings 1..categories; None when undefined."""
    if len(a) != len(b) or not a:
        raise ValueError("ratings must be paired and non-empty")
    n = len(a)
    observed = math.fsum((x - y) ** 2 for x, y in zip(a, b, strict=True)) / n
    share_a = [a.count(k) / n for k in range(1, categories + 1)]
    share_b = [b.count(k) / n for k in range(1, categories + 1)]
    expected = math.fsum(
        share_a[i] * share_b[j] * (i - j) ** 2 for i in range(categories) for j in range(categories)
    )
    return None if expected == 0 else 1 - observed / expected
