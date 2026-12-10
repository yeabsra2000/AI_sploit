"""Tests for deterministic confidence-interval helpers."""

from __future__ import annotations

import pytest

from eval import (
    DEFAULT_CONFIDENCE,
    bootstrap_mean_ci,
    samples_for_margin,
    wilson_interval,
    z_for_confidence,
)


def test_wilson_interval_matches_known_values() -> None:
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-3)

    low, high = wilson_interval(10, 10)
    assert high == 1.0
    assert low == pytest.approx(0.7225, abs=1e-3)


def test_wilson_interval_contains_proportion() -> None:
    for successes, trials in ((0, 1), (1, 3), (5, 10), (99, 100)):
        low, high = wilson_interval(successes, trials)
        assert 0.0 <= low <= successes / trials <= high <= 1.0


def test_wilson_interval_handles_domain_edges() -> None:
    assert wilson_interval(0, 0) == (0.0, 0.0)
    with pytest.raises(ValueError):
        wilson_interval(2, 1)
    with pytest.raises(ValueError):
        wilson_interval(0, -1)
    with pytest.raises(ValueError):
        wilson_interval(0, 10, z=0)


def test_z_for_confidence_matches_normal_quantiles() -> None:
    assert z_for_confidence(0.95) == pytest.approx(1.959964, abs=1e-5)
    assert z_for_confidence(0.99) == pytest.approx(2.575829, abs=1e-5)
    with pytest.raises(ValueError):
        z_for_confidence(1.0)


def test_wilson_interval_widens_with_confidence() -> None:
    narrow = wilson_interval(5, 10, z=z_for_confidence(0.90))
    wide = wilson_interval(5, 10, z=z_for_confidence(0.99))
    assert wide[1] - wide[0] > narrow[1] - narrow[0]


def test_bootstrap_is_deterministic() -> None:
    values = [1, 4, 4, 5, 6, 9, 12]
    first = bootstrap_mean_ci(values, seed=7)
    second = bootstrap_mean_ci(values, seed=7)
    assert first == second


def test_bootstrap_interval_brackets_the_mean() -> None:
    values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    low, high = bootstrap_mean_ci(values, seed=3)
    mean = sum(values) / len(values)
    assert low <= mean <= high
    assert high - low > 0


def test_wider_confidence_is_wider() -> None:
    values = [2, 5, 5, 6, 9, 11, 14, 15, 22]
    assert DEFAULT_CONFIDENCE == 0.95
    low90, high90 = bootstrap_mean_ci(values, seed=1, confidence=0.90)
    low99, high99 = bootstrap_mean_ci(values, seed=1, confidence=0.99)
    assert low99 <= low90
    assert high99 >= high90


def test_bootstrap_handles_small_samples() -> None:
    assert bootstrap_mean_ci([]) == (0.0, 0.0)
    assert bootstrap_mean_ci([4.5]) == (4.5, 4.5)
    with pytest.raises(ValueError):
        bootstrap_mean_ci([1, 2], iterations=0)
    with pytest.raises(ValueError):
        bootstrap_mean_ci([1, 2], confidence=1.0)


def test_samples_for_margin_scales_with_noise() -> None:
    steady = samples_for_margin([5.0] * 10, 1.0)
    noisy = samples_for_margin([0.0, 20.0] * 5, 1.0)
    assert steady == 1
    assert noisy > steady

    loose = samples_for_margin([0.0, 20.0] * 5, 5.0)
    tight = samples_for_margin([0.0, 20.0] * 5, 1.0)
    assert loose <= tight

    with pytest.raises(ValueError):
        samples_for_margin([1.0, 2.0], 0.0)
    assert samples_for_margin([1.0], 1.0) == 1
