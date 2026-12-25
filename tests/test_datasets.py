import json

import pytest

from arabiceval.datasets import builtin_paths, fingerprint, load
from arabiceval.pipeline import render_prompt
from arabiceval.schema import CATEGORIES, DatasetError, parse_item
from arabiceval.scoring import score
from arabiceval.scoring.choice import LABELS

BASE = {
    "id": "a",
    "category": "msa",
    "split": "dev",
    "prompt": "ما العاصمة؟",
    "scorer": "exact",
    "references": ["الرياض"],
    "source": "t",
    "license": "CC0-1.0",
}


def test_builtin_dataset_covers_every_category_in_both_splits():
    items = load(builtin_paths())
    assert {(i.category, i.split) for i in items} == {(c, s) for c in CATEGORIES for s in ("dev", "test")}
    assert all(i.source and i.license for i in items)


def test_builtin_reference_answers_pass_their_own_scorer():
    for item in load(builtin_paths()):
        if item.answer is not None:
            for response in (LABELS[item.answer], item.choices[item.answer]):
                assert score(item, response).passed, item.id
        elif item.scorer == "json":
            expected = {k: spec["value"] for k, spec in item.params["fields"].items()}
            assert score(item, json.dumps(expected, ensure_ascii=False)).passed, item.id
        elif item.scorer in {"exact", "contains", "number", "token_f1", "chrf"}:
            for reference in item.references:
                assert score(item, reference).passed, (item.id, reference)
        elif item.scorer == "abstain":
            assert score(item, "لا توجد معلومات كافية للإجابة.").passed, item.id


def test_builtin_context_alone_does_not_pass():
    """Copying the prompt must not earn credit for free-text questions."""
    leaked = [
        i.id
        for i in load(builtin_paths())
        if i.scorer in {"number", "abstain", "exact", "json"} and score(i, render_prompt(i)).passed
    ]
    assert leaked == []


def test_formats_are_equivalent(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([BASE]), encoding="utf-8")
    (tmp_path / "a.jsonl").write_text(json.dumps(BASE) + "\n", encoding="utf-8")
    header = "id,category,split,prompt,scorer,references,source,license\n"
    (tmp_path / "a.csv").write_text(header + "a,msa,dev,ما العاصمة؟,exact,الرياض,t,CC0-1.0\n", encoding="utf-8-sig")
    prints = {fingerprint(load([tmp_path / f"a.{ext}"])) for ext in ("json", "jsonl", "csv")}
    assert len(prints) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"category": "nope"}, "unknown category"),
        ({"references": []}, "at least one reference"),
        ({"scorer": "choice", "choices": ["a", "b"], "answer": 2}, "index of a choice"),
        ({"scorer": "choice", "choices": ["a", "b"], "answer": True}, "index of a choice"),
        ({"extra": 1}, "unknown fields"),
        ({"license": ""}, "'license' is required"),
        ({"scorer": "json"}, "params.fields"),
        ({"answer": 1}, "only valid"),
    ],
)
def test_invalid_items(change, message):
    with pytest.raises(DatasetError, match=message):
        parse_item({**BASE, **change})


def test_split_leakage_and_duplicates(tmp_path):
    path = tmp_path / "d.jsonl"
    rows = [BASE, {**BASE, "id": "b", "split": "test"}, {**BASE, "prompt": "غيره"}]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(DatasetError) as error:
        load([path])
    assert "across splits" in str(error.value)
    assert "duplicate id" in str(error.value)


def test_unreadable_files(tmp_path):
    for name, content in [("a.txt", b"x"), ("a.json", b"{}"), ("a.jsonl", b"{"), ("b.jsonl", b"\xff\xfe"), ("c.jsonl", b"")]:
        (tmp_path / name).write_bytes(content)
        with pytest.raises(DatasetError):
            load([tmp_path / name])
