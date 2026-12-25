"""Measure scorer throughput on the bundled dataset: python benchmarks/scoring.py"""

import statistics
import time

from arabiceval.datasets import builtin_paths, load
from arabiceval.pipeline import render_prompt
from arabiceval.scoring import score

items = load(builtin_paths())
pairs = [(item, item.references[0] if item.references else render_prompt(item)) for item in items]
rates = []
for _ in range(20):
    start = time.perf_counter()
    for _ in range(20):
        for item, response in pairs:
            score(item, response)
    rates.append(20 * len(pairs) / (time.perf_counter() - start))
print(f"{statistics.median(rates):,.0f} responses/s (median of 20 rounds, {len(pairs)} items)")
