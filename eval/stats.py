"""Deterministic confidence intervals for ArenaSynth evaluation metrics.

All helpers are seeded or closed-form, so a report built from the same match
records always produces the same intervals. They describe uncertainty from the
finite match sample; they are not a significance test.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Sequence

DEFAULT_CONFIDENCE = 0.95
DEFAULT_ITERATIONS = 2000


def z_for_confidence(confidence: float) -> float:
    """Two-sided normal critical value for ``confidence``."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    return statistics.NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)


def wilson_interval(
    successes: int,
    trials: int,
    *,
    z: float = 1.96,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation for small samples and proportions
    near 0 or 1, which is common early in a tournament.
    """
    if trials < 0:
        raise ValueError("trials must not be negative")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    if z <= 0:
        raise ValueError("z must be positive")
    if trials == 0:
        return (0.0, 0.0)

    proportion = successes / trials
    denominator = 1.0 + (z * z) / trials
    centre = (proportion + (z * z) / (2.0 * trials)) / denominator
    spread = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + (z * z) / (4.0 * trials * trials)
        )
        / denominator
    )
    return (max(0.0, centre - spread), min(1.0, centre + spread))


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    seed: int = 0,
    iterations: int = DEFAULT_ITERATIONS,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``.

    Deterministic for a given ``seed``, ``iterations``, and input order.
    Returns ``(0.0, 0.0)`` for an empty sample.
    """
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    data = [float(value) for value in values]
    if not data:
        return (0.0, 0.0)
    if len(data) == 1:
        return (data[0], data[0])

    rng = random.Random(seed)
    size = len(data)
    means: list[float] = []
    for _ in range(iterations):
        sample = rng.choices(data, k=size)
        means.append(sum(sample) / size)
    means.sort()

    alpha = (1.0 - confidence) / 2.0
    last = iterations - 1
    low = means[max(0, min(last, int(math.floor(alpha * last))))]
    high = means[max(0, min(last, int(math.ceil((1.0 - alpha) * last))))]
    return (low, high)


def samples_for_margin(
    values: Sequence[float],
    margin: float,
    *,
    z: float = 1.96,
) -> int:
    """Estimate samples needed to pin the mean within ``margin`` points.

    Uses the observed sample standard deviation and a normal approximation.
    This is a planning aid, not a guarantee.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    if z <= 0:
        raise ValueError("z must be positive")
    if len(values) < 2:
        return 1

    deviation = statistics.stdev(float(value) for value in values)
    if deviation == 0.0:
        return 1
    return max(1, math.ceil((z * deviation / margin) ** 2))
