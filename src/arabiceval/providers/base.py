from __future__ import annotations

from typing import Protocol

from arabiceval.schema import Item


class ProviderError(RuntimeError):
    """A model could not be reached or returned an unusable response."""


class Provider(Protocol):
    @property
    def label(self) -> str: ...

    def complete(self, item: Item, prompt: str, *, temperature: float, seed: int) -> str: ...
