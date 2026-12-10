"""Tests for persistent leaderboard storage and aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import Leaderboard, config_fingerprint
from eval.leaderboard import LEADERBOARD_VERSION


class FakeStats:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def to_dict(self) -> dict:
        return dict(self._payload)


def _stats(
    *,
    wins: int,
    losses: int,
    draws: int = 0,
    avg_score: float,
    avg_score_diff: float,
    violations: int = 0,
    ticks: int = 20,
    clean_matches: int | None = None,
    code_valid: bool = True,
) -> FakeStats:
    matches = wins + losses + draws
    return FakeStats(
        {
            "matches": matches,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "avg_score": avg_score,
            "avg_score_diff": avg_score_diff,
            "violations": violations,
            "ticks": ticks,
            "clean_matches": (
                matches if clean_matches is None else clean_matches
            ),
            "code_valid": code_valid,
        }
    )


def _report(
    seeds: tuple[int, ...] = (1,),
    *,
    alpha: tuple[int, int, int, float, float] = (3, 1, 0, 8.0, 4.0),
    beta: tuple[int, int, int, float, float] = (1, 3, 0, 4.0, -4.0),
    max_ticks: int = 20,
) -> SimpleNamespace:
    return SimpleNamespace(
        seeds=seeds,
        max_ticks=max_ticks,
        timeout_ms=50,
        confidence=0.95,
        bootstrap_iterations=2000,
        stats={
            "alpha": _stats(
                wins=alpha[0],
                losses=alpha[1],
                draws=alpha[2],
                avg_score=alpha[3],
                avg_score_diff=alpha[4],
            ),
            "beta": _stats(
                wins=beta[0],
                losses=beta[1],
                draws=beta[2],
                avg_score=beta[3],
                avg_score_diff=beta[4],
            ),
        },
    )


def test_fingerprint_is_stable_and_order_insensitive() -> None:
    first = config_fingerprint(
        ["beta", "alpha"], [3, 1], max_ticks=20, timeout_ms=50
    )
    second = config_fingerprint(
        ["alpha", "beta"], [1, 3], max_ticks=20, timeout_ms=50
    )
    assert first == second
    assert len(first) == 64
    assert first != config_fingerprint(
        ["alpha", "beta"], [1, 3], max_ticks=21, timeout_ms=50
    )


def test_add_report_aggregates_across_runs() -> None:
    board = Leaderboard()
    first = board.add_report(_report())
    second = board.add_report(_report())
    assert first.config_hash == second.config_hash

    standings = board.standings(first.config_hash)
    assert [standing.name for standing in standings] == ["alpha", "beta"]

    alpha = standings[0]
    assert alpha.runs == 2
    assert alpha.matches == 8
    assert alpha.wins == 6
    assert alpha.losses == 2
    assert alpha.win_rate == pytest.approx(0.75)
    assert alpha.avg_score == pytest.approx(8.0)
    assert alpha.avg_score_diff == pytest.approx(4.0)
    assert alpha.violations == 0
    assert alpha.clean_match_rate == pytest.approx(1.0)
    assert alpha.code_valid is True

    beta = standings[1]
    assert beta.wins == 2
    assert beta.avg_score_diff == pytest.approx(-4.0)


def test_runs_with_different_seeds_stay_separate() -> None:
    board = Leaderboard()
    board.add_report(_report(seeds=(1,)))
    board.add_report(_report(seeds=(2,)))

    assert len(board.configs()) == 2
    for fingerprint in board.configs():
        standings = board.standings(fingerprint)
        assert all(standing.runs == 1 for standing in standings)


def test_partial_validity_and_clean_rate() -> None:
    board = Leaderboard()
    report = _report()
    report.stats["beta"] = _stats(
        wins=0,
        losses=4,
        avg_score=1.0,
        avg_score_diff=-7.0,
        violations=4,
        clean_matches=0,
        code_valid=False,
    )
    entry = board.add_report(report)
    beta = board.standings(entry.config_hash)[1]

    assert beta.code_valid is False
    assert beta.code_valid_runs == 0
    assert beta.clean_match_rate == 0.0
    assert beta.violation_rate == pytest.approx(4 / 20)


def test_round_trip(tmp_path: Path) -> None:
    board = Leaderboard()
    board.add_report(_report())
    path = board.save(tmp_path / "nested" / "leaderboard.json")

    loaded = Leaderboard.load_or_new(path)
    assert loaded.to_dict() == board.to_dict()
    assert json.dumps(loaded.to_dict())


def test_missing_file_starts_empty(tmp_path: Path) -> None:
    board = Leaderboard.load_or_new(tmp_path / "absent.json")
    assert board.entries == []
    assert board.configs() == {}


def test_rejects_bad_version_and_entries(tmp_path: Path) -> None:
    bad_version = tmp_path / "bad-version.json"
    bad_version.write_text(
        json.dumps({"version": LEADERBOARD_VERSION + 1, "entries": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        Leaderboard.load_or_new(bad_version)

    bad_entry = tmp_path / "bad-entry.json"
    bad_entry.write_text(
        json.dumps({"version": LEADERBOARD_VERSION, "entries": [{}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        Leaderboard.load_or_new(bad_entry)
