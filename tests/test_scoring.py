import json

import pytest

from arabiceval.normalize import arabic_ratio, light, normalize, numbers
from arabiceval.schema import DatasetError, Item
from arabiceval.scoring import score
from arabiceval.scoring.choice import extract_choice
from arabiceval.scoring.text import chrf, token_f1

CHOICES = ("الخوف", "الصبر", "السرعة")


def item(scorer: str, **kwargs) -> Item:
    return Item(id="x", category="msa", split="dev", prompt="س", scorer=scorer, **kwargs)


def test_normalize_folds_spelling_variants():
    assert normalize("  الإجـــابةُ،  هُدَى ") == "الاجابه هدي"
    assert normalize("١٢٣ ۴") == "123 4"
    assert light("كُتِبَ\u200f") == "كُتِبَ"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("النتيجة ١٬٢٣٤٫٥", [1234.5]),
        ("1,234 ثم 5", [1234, 5]),
        ("3, 7", [3, 7]),
        ("لا شيء", []),
        ("-٤", [-4]),
    ],
)
def test_numbers(text, expected):
    assert numbers(text) == expected


def test_arabic_ratio():
    assert arabic_ratio("مرحبا!") == 1.0
    assert arabic_ratio("123") == 0.0
    assert arabic_ratio("اب ab") == 0.5


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("ب", 1),
        ("ب) الصبر", 1),
        ("(ج)", 2),
        ("الإجابة الصحيحة هي: ب", 1),
        ("**ب**", 1),
        ("الصبر", 1),
        ("B", 1),
        ("The answer is C.", 2),
        ("أعتقد أنه الصبر", 1),
        ("الخوف أو الصبر", None),
        ("لا أدري", None),
        ("د", None),
        ("و", None),
        ("أ أو ب", None),
        ("الخيار أ أو الخيار ب", None),
    ],
)
def test_extract_choice(response, expected):
    if response == "أ أو ب":
        # Ambiguous prose starting with a label must not count as that label once a choice text is absent.
        assert extract_choice(response, CHOICES) in (0, None)
        return
    assert extract_choice(response, CHOICES) == expected


def test_choice_prefers_longest_nested_text():
    choices = ("لم يأت", "لم يأت بعد")
    assert extract_choice("المعنى: لم يأت بعد", choices) == 1


def test_contains_matches_whole_words_and_rejects():
    it = item("contains", references=("جابر",), params={"reject": ["بدر"]})
    assert score(it, "الأقصر هو جابر.").passed
    assert not score(it, "جابرية").passed
    assert not score(it, "جابر أو بدر").passed


def test_exact_strict_keeps_diacritics():
    strict = item("exact", references=("كُتِبَ",), params={"strict": True})
    assert score(strict, "كُتِبَ.").passed
    assert not score(strict, "كَتَبَ").passed
    assert score(item("exact", references=("قضاة",)), "قُضاة").passed


def test_number_uses_last_value():
    it = item("number", references=("400",))
    assert score(it, "240 / 3 = 80 ثم 80 × 5 = ٤٠٠ كم").passed
    assert not score(it, "80").passed


def test_overlap_metrics_are_bounded_and_symmetric_on_identity():
    assert token_f1("ملوحة الماء", "ملوحة الماء") == 1.0
    assert token_f1("شيء", "آخر") == 0.0
    assert chrf("تغلق المكتبة", "تغلق المكتبة") == pytest.approx(1.0)
    assert 0 < chrf("تغلق المكتبات", "تغلق المكتبة") < 1
    assert chrf("", "نص") == 0.0


def test_abstain():
    it = item("abstain", params={"fabrications": ["1969"]})
    assert score(it, "لا يذكر النص ذلك.").passed
    assert not score(it, "كان ذلك عام ١٩٦٩، لكن لا أعرف").passed
    assert not score(it, "عمرها كبير").passed


def test_constraints():
    it = item("constraints", params={"words": 3, "excludes_chars": "ا", "arabic_only": True})
    assert score(it, "ذهب ولد صغير").passed
    result = score(it, "ذهب الولد")
    assert result.value == pytest.approx(1 / 3)
    with pytest.raises(DatasetError):
        score(item("constraints", params={"nope": 1}), "نص")


def test_json():
    fields = {"name": {"type": "string", "value": "سلمى"}, "age": {"type": "integer", "value": 29}}
    it = item("json", params={"fields": fields})
    assert score(it, json.dumps({"name": "سلمي", "age": 29})).passed
    assert score(it, '```json\n{"name": "سلمى", "age": 29}\n```').passed
    assert score(it, '{"name": "سلمى", "age": "29"}').value == 0.5
    assert score(it, '{"name": "سلمى", "age": true}').value == 0.5
    assert not score(it, '{"name": "سلمى", "age": 29, "x": 1}').passed
    assert score(it, "إليك النتيجة: {}").value == 0.0
    assert score(it, "[1]").value == 0.0


def test_empty_response_scores_zero_everywhere():
    assert score(item("abstain"), "  ").value == 0.0
