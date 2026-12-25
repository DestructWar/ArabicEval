"""Providers that need no network: trivial baselines and recorded responses."""

from __future__ import annotations

import json
import random
from pathlib import Path

from arabiceval.providers.base import ProviderError
from arabiceval.schema import Item
from arabiceval.scoring.choice import LABELS


class BaselineProvider:
    """Non-learning baselines. Any useful model should beat them clearly."""

    NAMES = ("first-choice", "random", "echo", "refuse")

    def __init__(self, name: str) -> None:
        if name not in self.NAMES:
            raise ProviderError(f"unknown baseline '{name}' (use {', '.join(self.NAMES)})")
        self.name = name

    @property
    def label(self) -> str:
        return f"baseline:{self.name}"

    def complete(self, item: Item, prompt: str, *, temperature: float, seed: int) -> str:
        if self.name == "refuse":
            return "لا أعرف."
        if self.name == "echo":
            return item.context or item.prompt
        if not item.choices:
            return (item.context or item.prompt).split(".")[0]
        if self.name == "first-choice":
            return LABELS[0]
        return LABELS[random.Random(f"{seed}:{item.id}").randrange(len(item.choices))]


class ReplayProvider:
    """Scores responses recorded elsewhere: JSONL lines with ``id`` and ``response``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.responses: dict[str, list[str]] = {}
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except OSError as error:
            raise ProviderError(f"cannot read {path}: {error.strerror}") from error
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                self.responses.setdefault(str(row["id"]), []).append(str(row["response"]))
            except (ValueError, KeyError, TypeError) as error:
                raise ProviderError(f"{path.name}:{number}: expected 'id' and 'response'") from error

    @property
    def label(self) -> str:
        return f"replay:{self.path.stem}"

    def complete(self, item: Item, prompt: str, *, temperature: float, seed: int) -> str:
        recorded = self.responses.get(item.id)
        if not recorded:
            raise ProviderError(f"no recorded response for {item.id}")
        return recorded[seed % len(recorded)]
