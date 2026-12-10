"""Tests for the baseline contenders, run through the sandboxed runner."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from engine import generate_world, is_terminal, match_status, run_match, world_from_ascii
from runner import SandboxedPolicy, validate_policy_file

CONTENDERS = Path(__file__).parents[1] / "contenders"

BOTS = ("random_bot.py", "greedy_gatherer.py", "aggressive_bot.py")

GATHER_ROWS = [
    "########",
    "#1R..2.#",
    "########",
]

MOVE_TO_RESOURCE_ROWS = [
    "########",
    "#1..R2.#",
    "########",
]

ADJACENT_ROWS = [
    "########",
    "#12....#",
    "########",
]

WAIT = {"type": "wait"}


def _wait(obs: dict, meta: dict) -> dict:
    return WAIT


@contextmanager
def _sandbox(path: Path, **kwargs):
    kwargs.setdefault("timeout_ms", 500)
    policy = SandboxedPolicy(path, **kwargs)
    try:
        yield policy
    finally:
        policy.close()


@pytest.mark.parametrize("name", BOTS)
def test_contender_passes_static_validation(name: str) -> None:
    validate_policy_file(CONTENDERS / name)


@pytest.mark.parametrize("name", BOTS)
def test_contender_runs_without_violations(name: str) -> None:
    with _sandbox(CONTENDERS / name) as contender:
        result = run_match(
            generate_world(11, max_ticks=30),
            {0: contender, 1: _wait},
        )

        assert is_terminal(result.state)
        assert result.state.tick <= 30
        assert result.violations == ()
        assert contender.violations == ()


def test_random_bot_is_deterministic() -> None:
    def play():
        with _sandbox(CONTENDERS / "random_bot.py") as bot:
            return run_match(
                generate_world(21, max_ticks=40),
                {0: bot, 1: _wait},
            )

    first = play()
    second = play()

    assert first.state == second.state
    assert first.frames == second.frames
    assert first.violations == second.violations


def test_greedy_gatherer_harvests_adjacent_resource() -> None:
    state = replace(world_from_ascii(GATHER_ROWS), max_ticks=5)
    with _sandbox(CONTENDERS / "greedy_gatherer.py") as bot:
        result = run_match(state, {0: bot, 1: _wait})

    assert result.steps == 5
    assert result.state.agent(0).score == 5
    assert result.state.resource_amount(2, 1) == 0
    assert bot.violations == ()


def test_greedy_gatherer_walks_to_visible_resource() -> None:
    state = replace(world_from_ascii(MOVE_TO_RESOURCE_ROWS), max_ticks=3)
    with _sandbox(CONTENDERS / "greedy_gatherer.py") as bot:
        result = run_match(state, {0: bot, 1: _wait})

    assert result.state.agent(0).position == (3, 1)
    assert result.state.agent(0).score == 1
    assert bot.violations == ()


def test_aggressive_bot_eliminates_adjacent_enemy() -> None:
    with _sandbox(CONTENDERS / "aggressive_bot.py") as bot:
        result = run_match(world_from_ascii(ADJACENT_ROWS), {0: bot, 1: _wait})

    assert result.steps == 5
    assert is_terminal(result.state)
    done, winner = match_status(result.state)
    assert done is True
    assert winner == 0
    assert result.state.agent(1).alive is False
    assert bot.violations == ()
