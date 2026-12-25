import pytest

from arabiceval.stats import bootstrap_mean, holm, paired_permutation, weighted_kappa, wilson


def test_wilson_matches_published_value():
    # Newcombe (1998), 81 of 263: 0.2553 to 0.3662.
    interval = wilson(81, 263)
    assert interval.low == pytest.approx(0.2553, abs=1e-4)
    assert interval.high == pytest.approx(0.3662, abs=1e-4)
    assert wilson(0, 10).low == 0.0
    with pytest.raises(ValueError):
        wilson(3, 2)


def test_bootstrap_is_reproducible_and_ordered():
    values = [0, 1, 1, 0, 1, 1, 1, 0.5]
    first = bootstrap_mean(values)
    assert first == bootstrap_mean(values)
    assert first.low < first.estimate < first.high
    constant = bootstrap_mean([1.0] * 5)
    assert (constant.low, constant.high) == (1.0, 1.0)


def test_permutation_exact():
    # Five differences with one sign: 2 of 32 sign patterns are as extreme.
    assert paired_permutation([0] * 5, [1] * 5) == pytest.approx(2 / 32)
    assert paired_permutation([1, 0], [1, 0]) == 1.0
    assert paired_permutation([0] * 40, [1] * 40) < 0.001


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_kappa():
    assert weighted_kappa([1, 3, 5], [1, 3, 5], categories=5) == 1.0
    assert weighted_kappa([1, 5], [5, 1], categories=5) == pytest.approx(-1.0)
    assert weighted_kappa([3, 3], [3, 3], categories=5) is None
