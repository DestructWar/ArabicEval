"""Model providers, addressed as ``kind:name``."""

from __future__ import annotations

from pathlib import Path

from arabiceval.providers.base import Provider, ProviderError
from arabiceval.providers.http import OllamaProvider, OpenAIProvider
from arabiceval.providers.local import BaselineProvider, ReplayProvider


def create(spec: str, *, base_url: str | None = None, timeout: float = 60.0) -> Provider:
    """Create a provider from ``baseline:``, ``replay:``, ``ollama:`` or ``openai:``."""
    kind, _, name = spec.partition(":")
    if not name:
        raise ProviderError(f"model must look like 'kind:name', got '{spec}'")
    if kind == "baseline":
        return BaselineProvider(name)
    if kind == "replay":
        return ReplayProvider(Path(name))
    if kind == "ollama":
        return OllamaProvider(name, base_url or "http://127.0.0.1:11434", timeout)
    if kind == "openai":
        return OpenAIProvider(name, base_url or "https://api.openai.com/v1", timeout)
    raise ProviderError(f"unknown provider '{kind}' (use baseline, replay, ollama or openai)")


__all__ = ["Provider", "ProviderError", "create"]
