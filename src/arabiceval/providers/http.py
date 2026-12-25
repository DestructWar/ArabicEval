"""HTTP providers. API keys come only from the environment and never reach artifacts."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from arabiceval.providers.base import ProviderError
from arabiceval.schema import Item

KEY_VARIABLE = "ARABICEVAL_API_KEY"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_RETRY = {408, 429, 500, 502, 503, 504}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Redirects could forward the API key to another host."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def check_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ProviderError("base URL must be an http(s) address")
    if parts.username or parts.password:
        raise ProviderError("do not put credentials in the base URL")
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK:
        raise ProviderError("plain http is only allowed for this computer")
    return url.rstrip("/")


def post_json(url: str, body: dict[str, Any], *, key: str | None, timeout: float, attempts: int = 3) -> Any:
    headers = {"Content-Type": "application/json", "User-Agent": "arabiceval"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
    for attempt in range(1, attempts + 1):
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                payload = response.read(MAX_RESPONSE_BYTES + 1)
            if len(payload) > MAX_RESPONSE_BYTES:
                raise ProviderError("response is too large")
            return json.loads(payload)
        except urllib.error.HTTPError as error:
            if error.code not in _RETRY or attempt == attempts:
                raise ProviderError(f"server answered HTTP {error.code}") from None
        except json.JSONDecodeError:
            raise ProviderError("server did not return JSON") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == attempts:
                raise ProviderError(f"cannot reach {urlsplit(url).hostname}: {type(error).__name__}") from None
        time.sleep(0.5 * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


class OpenAIProvider:
    """Any server with an OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        self.model, self.base_url, self.timeout = model, check_url(base_url), timeout

    @property
    def label(self) -> str:
        return f"openai:{self.model}"

    def complete(self, item: Item, prompt: str, *, temperature: float, seed: int) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "seed": seed,
        }
        data = post_json(f"{self.base_url}/chat/completions", body, key=os.environ.get(KEY_VARIABLE), timeout=self.timeout)
        try:
            return str(data["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError):
            raise ProviderError("unexpected response shape") from None


class OllamaProvider:
    def __init__(self, model: str, base_url: str, timeout: float) -> None:
        self.model, self.base_url, self.timeout = model, check_url(base_url), timeout

    @property
    def label(self) -> str:
        return f"ollama:{self.model}"

    def complete(self, item: Item, prompt: str, *, temperature: float, seed: int) -> str:
        body = {"model": self.model, "prompt": prompt, "stream": False, "options": {"temperature": temperature, "seed": seed}}
        data = post_json(f"{self.base_url}/api/generate", body, key=None, timeout=self.timeout)
        if not isinstance(data, dict) or not isinstance(data.get("response"), str):
            raise ProviderError("unexpected response shape")
        return str(data["response"])
