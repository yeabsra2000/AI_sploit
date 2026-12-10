"""Deterministic canary for spawn-to-spawn advantage.

This is not a significance test. The engine is deterministic, so the seeds are
pinned and the observed mean must stay inside a generous bound. A future map
change that systematically favors one spawn will trip this check.
"""

from __future__ import annotations

from contenders.greedy_gatherer import decide
from engine import generate_world, run_match

SEEDS = range(1, 13)
MAX_TICKS = 40
MEAN_BOUND = 12.0


def _wait(obs: dict, meta: dict) -> dict:
    return {"type": "wait"}


def _seat_scores(seed: int) -> tuple[int, int]:
    seat0 = run_match(
        generate_world(seed, max_ticks=MAX_TICKS),
        {0: decide, 1: _wait},
    ).state.agent(0).score
    seat1 = run_match(
        generate_world(seed, max_ticks=MAX_TICKS),
        {0: _wait, 1: decide},
    ).state.agent(1).score
    return seat0, seat1


def test_map_generation_has_no_large_systematic_seat_bias() -> None:
    differences = []
    for seed in SEEDS:
        seat0, seat1 = _seat_scores(seed)
        differences.append(seat0 - seat1)

    assert any(differences), "the probe bot should score on at least one map"
    mean_difference = sum(differences) / len(differences)
    assert abs(mean_difference) <= MEAN_BOUND
