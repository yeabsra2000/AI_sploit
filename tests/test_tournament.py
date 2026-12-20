"""Tests for the round-robin tournament and metrics layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import Contender, run_tournament

FIXTURES = Path(__file__).parent / "fixtures"
WAIT = FIXTURES / "wait_bot.py"
GATHER = FIXTURES / "gather_bot.py"
BAD_IMPORT = FIXTURES / "bad_import_bot.py"
SLOW = FIXTURES / "slow_bot.py"


def test_tournament_plays_both_seats() -> None:
    report = run_tournament([GATHER, WAIT], [1], max_ticks=5)

    assert len(report.matches) == 2
    seats = {(match.agent0, match.agent1) for match in report.matches}
    assert seats == {
        ("gather_bot", "wait_bot"),
        ("wait_bot", "gather_bot"),
    }

    for name in ("gather_bot", "wait_bot"):
        stats = report.stats[name]
        assert stats.matches == 2
        assert stats.wins + stats.losses + stats.draws == 2
        assert stats.ticks == 10
        assert stats.violations == 0
        assert stats.violation_rate == 0.0
        assert stats.clean_matches == 2
        assert stats.clean_match_rate == 1.0
        assert stats.static_valid is True
        assert stats.code_valid is True
        assert stats.load_error is None


def test_report_is_deterministic_and_json_safe() -> None:
    first = run_tournament([GATHER, WAIT], [3], max_ticks=8)
    second = run_tournament([GATHER, WAIT], [3], max_ticks=8)

    assert first.to_dict() == second.to_dict()
    encoded = json.dumps(first.to_dict())
    assert '"stats"' in encoded


def test_tournament_carries_shift_interval() -> None:
    report = run_tournament([GATHER, WAIT], [2], max_ticks=3, shift_interval=1)

    assert report.shift_interval == 1
    assert report.to_dict()["shift_interval"] == 1
    assert all(match.ticks <= 3 for match in report.matches)


def test_tournament_rejects_negative_shift_interval() -> None:
    with pytest.raises(ValueError):
        run_tournament([GATHER, WAIT], [1], max_ticks=2, shift_interval=-1)


def test_report_includes_confidence_intervals() -> None:
    report = run_tournament([GATHER, WAIT], [1, 2], max_ticks=8)

    assert report.confidence == 0.95
    assert report.bootstrap_iterations > 0

    for stats in report.stats.values():
        low, high = stats.win_rate_ci
        assert 0.0 <= low <= stats.win_rate <= high <= 1.0

        score_low, score_high = stats.avg_score_ci
        assert score_low <= stats.avg_score <= score_high

        diff_low, diff_high = stats.avg_score_diff_ci
        assert diff_low <= stats.avg_score_diff <= diff_high
        assert stats.recommended_seeds >= 1

        payload = stats.to_dict()
        assert len(payload["win_rate_ci"]) == 2
        assert payload["confidence"] == 0.95


def test_confidence_intervals_are_deterministic() -> None:
    first = run_tournament([GATHER, WAIT], [4], max_ticks=6, bootstrap_seed=9)
    second = run_tournament([GATHER, WAIT], [4], max_ticks=6, bootstrap_seed=9)

    for name in first.stats:
        assert first.stats[name].win_rate_ci == second.stats[name].win_rate_ci
        assert first.stats[name].avg_score_ci == second.stats[name].avg_score_ci
        assert (
            first.stats[name].avg_score_diff_ci
            == second.stats[name].avg_score_diff_ci
        )


def test_invalid_code_is_counted() -> None:
    report = run_tournament([BAD_IMPORT, WAIT], [1], max_ticks=2)

    bad = report.stats["bad_import_bot"]
    assert bad.static_valid is False
    assert bad.code_valid is False
    assert bad.load_error
    assert bad.matches == 2
    assert bad.violations == 2  # one load violation per match
    assert bad.clean_matches == 0
    assert bad.runtime_load_errors == 0

    assert report.stats["wait_bot"].violations == 0


def test_timeout_is_counted_per_match() -> None:
    report = run_tournament([SLOW, WAIT], [1], max_ticks=2)

    slow = report.stats["slow_bot"]
    assert slow.matches == 2
    assert slow.ticks == 4
    assert slow.violations == 2  # one timeout per match at tick 0
    assert slow.violation_rate == 0.5
    assert slow.clean_matches == 0
    assert slow.static_valid is True
    assert slow.runtime_load_errors == 0
    assert slow.code_valid is True

    assert report.stats["wait_bot"].violations == 0


def test_progress_callback_reports_every_match() -> None:
    seen: list[tuple[int, int]] = []
    report = run_tournament(
        [WAIT, GATHER],
        [1, 2],
        max_ticks=2,
        progress=lambda done, total, record: seen.append((done, total)),
    )

    assert [done for done, _ in seen] == list(range(1, len(report.matches) + 1))
    assert all(total == len(report.matches) for _, total in seen)
    assert len(report.matches) == 4


def test_tournament_rejects_bad_configuration() -> None:
    with pytest.raises(ValueError):
        run_tournament([WAIT], [1])
    with pytest.raises(ValueError):
        run_tournament(
            [Contender("duplicate", WAIT), Contender("duplicate", GATHER)],
            [1],
        )
    with pytest.raises(ValueError):
        run_tournament([WAIT, GATHER], [])
    with pytest.raises(ValueError):
        run_tournament([WAIT, GATHER], [1], max_ticks=0)
    with pytest.raises(ValueError):
        run_tournament([WAIT, GATHER], [1], confidence=1.0)
    with pytest.raises(ValueError):
        run_tournament([WAIT, GATHER], [1], bootstrap_iterations=0)
    with pytest.raises(ValueError):
        run_tournament([WAIT, GATHER], [1], bootstrap_seed=-1)
    with pytest.raises(ValueError):
        run_tournament([WAIT, GATHER], [1], score_margin=0.0)
