"""Loading JSONL, JSON and CSV datasets, with split separation."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from typing import Any

from arabiceval.normalize import normalize
from arabiceval.schema import DatasetError, Item, parse_item

MAX_FILE_BYTES = 64 * 1024 * 1024
_JSON_COLUMNS = ("params",)
_LIST_COLUMNS = ("references", "choices")


def builtin_paths() -> list[Path]:
    """The bundled dataset: one file per split."""
    root = resources.files("arabiceval") / "data"
    return [Path(str(root / f"{split}.jsonl")) for split in ("dev", "test")]


def _read_csv(text: str, name: str) -> Iterable[Any]:
    for number, row in enumerate(csv.DictReader(text.splitlines(keepends=True)), start=2):
        raw: dict[str, Any] = {k: v for k, v in row.items() if k is not None and v not in (None, "")}
        for column in _LIST_COLUMNS:
            if column in raw:
                raw[column] = [part.strip() for part in raw[column].split("|")]
        try:
            for column in _JSON_COLUMNS:
                if column in raw:
                    raw[column] = json.loads(raw[column])
            if "answer" in raw:
                raw["answer"] = int(raw["answer"])
        except ValueError as error:
            raise DatasetError(f"{name}:{number}: {error}") from error
        yield raw


def _read_raw(path: Path) -> Iterable[Any]:
    if not path.is_file():
        raise DatasetError(f"dataset not found: {path}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise DatasetError(f"{path.name} is larger than {MAX_FILE_BYTES // 2**20} MiB")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise DatasetError(f"{path.name} is not UTF-8") from error
    suffix = path.suffix.lower()
    if suffix == ".csv":
        yield from _read_csv(text, path.name)
    elif suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise DatasetError(f"{path.name}: {error}") from error
        if not isinstance(data, list):
            raise DatasetError(f"{path.name}: expected a list of items")
        yield from data
    elif suffix == ".jsonl":
        for number, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise DatasetError(f"{path.name}:{number}: {error}") from error
    else:
        raise DatasetError(f"unsupported dataset format '{path.suffix}' (use .jsonl, .json or .csv)")


def load(paths: Sequence[Path]) -> list[Item]:
    """Load and validate files. Duplicate ids and prompts shared by both splits are errors."""
    items: list[Item] = []
    problems: list[str] = []
    for path in paths:
        for raw in _read_raw(path):
            try:
                items.append(parse_item(raw))
            except DatasetError as error:
                problems.append(str(error))
    ids: set[str] = set()
    prompts: dict[str, Item] = {}
    for item in items:
        if item.id in ids:
            problems.append(f"{item.id}: duplicate id")
        ids.add(item.id)
        key = normalize(item.context + "\n" + item.prompt)
        first = prompts.setdefault(key, item)
        if first is not item:
            leak = " across splits" if first.split != item.split else ""
            problems.append(f"{item.id}: same prompt as {first.id}{leak}")
    if problems:
        raise DatasetError("\n".join(problems))
    if not items:
        raise DatasetError("dataset is empty")
    return items


def fingerprint(items: Iterable[Item]) -> str:
    """Content hash that does not depend on file format or item order."""
    lines = sorted(json.dumps(asdict(i), ensure_ascii=False, sort_keys=True) for i in items)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()
