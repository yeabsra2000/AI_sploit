"""Tests for persistent leaderboard storage and aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import DEFAULT_ELO, DEFAULT_ELO_K, Leaderboard, config_fingerprint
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
    shift_interval: int = 0,
    matches: tuple = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        seeds=seeds,
        max_ticks=max_ticks,
        timeout_ms=50,
        confidence=0.95,
        bootstrap_iterations=2000,
        shift_interval=shift_interval,
        matches=matches,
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


def _custom_report(
    records: dict[str, dict],
    *,
    seeds: tuple[int, ...] = (1,),
    shift_interval: int = 0,
    matches: tuple = (),
) -> SimpleNamespace:
    stats = {}
    for name, values in records.items():
        stats[name] = _stats(
            wins=values.get("wins", 0),
            losses=values.get("losses", 0),
            draws=values.get("draws", 0),
            avg_score=values.get("avg_score", 0.0),
            avg_score_diff=values.get("avg_score_diff", 0.0),
            violations=values.get("violations", 0),
            ticks=values.get("ticks", 20),
            clean_matches=values.get("clean_matches"),
            code_valid=values.get("code_valid", True),
        )
    return SimpleNamespace(
        seeds=seeds,
        max_ticks=20,
        timeout_ms=50,
        confidence=0.95,
        bootstrap_iterations=2000,
        shift_interval=shift_interval,
        matches=matches,
        stats=stats,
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


def test_add_report_tracks_violation_kinds_per_contender() -> None:
    report = _report(
        matches=(
            SimpleNamespace(
                agent0="alpha",
                agent1="beta",
                violations=(
                    SimpleNamespace(agent_id=0, kind="policy_error"),
                    {"agent_id": 1, "kind": "timeout"},
                    SimpleNamespace(agent_id=0, kind="policy_error"),
                    SimpleNamespace(agent_id=1, kind=None),
                    SimpleNamespace(agent_id=7, kind="ignored"),
                ),
            ),
            SimpleNamespace(
                agent0="beta",
                agent1="alpha",
                violations=(
                    {"agent_id": 0, "kind": "timeout"},
                    SimpleNamespace(agent_id=1, kind="invalid_action"),
                ),
            ),
        )
    )
    board = Leaderboard()
    entry = board.add_report(report)
    assert entry.stats["alpha"]["violation_kinds"] == {
        "policy_error": 2,
        "invalid_action": 1,
    }
    assert entry.stats["beta"]["violation_kinds"] == {"timeout": 2}

    loaded = Leaderboard.from_dict(board.to_dict())
    assert loaded.entries[0].stats == board.entries[0].stats
    assert loaded.to_dict() == board.to_dict()


def test_missing_matches_attr_and_old_entries_are_supported() -> None:
    report = _report()
    del report.matches
    board = Leaderboard()
    entry = board.add_report(report)
    assert entry.stats["alpha"]["violation_kinds"] == {}
    assert entry.stats["beta"]["violation_kinds"] == {}

    payload = board.to_dict()
    for values in payload["entries"][0]["stats"].values():
        values.pop("violation_kinds")
    loaded = Leaderboard.from_dict(payload)
    records = loaded.robustness()
    assert [record.name for record in records] == ["alpha", "beta"]
    assert all(record.violation_kinds == {} for record in records)
    assert loaded.ratings()["alpha"].rating == pytest.approx(1532.0)


def test_elo_ratings_update_simultaneously_across_entries() -> None:
    board = Leaderboard()
    board.add_report(_report())
    board.add_report(
        _report(
            seeds=(2,),
            alpha=(1, 3, 0, 4.0, -4.0),
            beta=(3, 1, 0, 8.0, 4.0),
        )
    )

    ratings = board.ratings()
    assert set(ratings) == {"alpha", "beta"}
    alpha_first = 1500.0 + 32.0 * (3.0 - 2.0)
    beta_first = 1500.0 + 32.0 * (1.0 - 2.0)
    expected_alpha = 4.0 / (
        1.0 + 10.0 ** ((beta_first - alpha_first) / 400.0)
    )
    expected_beta = 4.0 / (
        1.0 + 10.0 ** ((alpha_first - beta_first) / 400.0)
    )
    alpha_final = alpha_first + 32.0 * (1.0 - expected_alpha)
    beta_final = beta_first + 32.0 * (3.0 - expected_beta)

    alpha = ratings["alpha"]
    assert alpha.rating == pytest.approx(alpha_final)
    assert alpha.peak == pytest.approx(alpha_first)
    assert alpha.games == 8
    assert alpha.wins == 4
    assert alpha.losses == 4
    assert alpha.draws == 0

    beta = ratings["beta"]
    assert beta.rating == pytest.approx(beta_final)
    assert beta.peak == pytest.approx(beta_final)
    assert beta.games == 8
    assert alpha.rating + beta.rating == pytest.approx(3000.0)
    assert alpha.to_dict()["rating"] == pytest.approx(alpha_final)

    custom = board.ratings(k_factor=16.0, initial=1200.0)
    alpha_custom_first = 1200.0 + 16.0
    beta_custom_first = 1200.0 - 16.0
    expected_custom_alpha = 4.0 / (
        1.0 + 10.0 ** ((beta_custom_first - alpha_custom_first) / 400.0)
    )
    assert custom["alpha"].rating == pytest.approx(
        alpha_custom_first + 16.0 * (1.0 - expected_custom_alpha)
    )
    assert custom["alpha"].peak == pytest.approx(alpha_custom_first)
    assert custom["alpha"].rating + custom["beta"].rating == pytest.approx(2400.0)
    assert DEFAULT_ELO == 1500.0
    assert DEFAULT_ELO_K == 32.0

    assert Leaderboard().ratings() == {}
    for bad_k in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            board.ratings(k_factor=bad_k)
    for bad_initial in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            board.ratings(initial=bad_initial)


def test_elo_ratings_handle_draws_and_multiple_contenders() -> None:
    board = Leaderboard()
    entry = board.add_report(
        _custom_report(
            {
                "alpha": {"wins": 3, "losses": 0, "draws": 1},
                "beta": {"wins": 2, "losses": 1, "draws": 1},
                "gamma": {"wins": 0, "losses": 4, "draws": 0},
            }
        )
    )
    ratings = board.ratings()
    assert ratings["alpha"].rating == pytest.approx(1548.0)
    assert ratings["alpha"].peak == pytest.approx(1548.0)
    assert ratings["beta"].rating == pytest.approx(1516.0)
    assert ratings["gamma"].rating == pytest.approx(1436.0)
    assert ratings["gamma"].peak == pytest.approx(1500.0)
    assert sum(rating.rating for rating in ratings.values()) == pytest.approx(4500.0)
    assert ratings["alpha"].games == 4
    assert ratings["alpha"].draws == 1

    standings = board.standings(entry.config_hash)
    assert [standing.name for standing in standings] == ["alpha", "beta", "gamma"]
    for standing in standings:
        assert standing.elo == pytest.approx(ratings[standing.name].rating)
        assert standing.elo_peak == pytest.approx(ratings[standing.name].peak)
        payload = standing.to_dict()
        assert payload["elo"] == pytest.approx(standing.elo)
        assert payload["elo_peak"] == pytest.approx(standing.elo_peak)

    solo = Leaderboard()
    solo.add_report(_custom_report({"solo": {"wins": 0, "losses": 0}}))
    only = solo.ratings()["solo"]
    assert only.rating == 1500.0
    assert only.peak == 1500.0
    assert only.games == 0


def test_robustness_aggregates_clean_and_shift_metrics() -> None:
    standard = _custom_report(
        {
            "alpha": {
                "wins": 4,
                "losses": 0,
                "violations": 1,
                "clean_matches": 3,
            },
            "beta": {
                "wins": 0,
                "losses": 4,
                "violations": 4,
                "clean_matches": 0,
                "code_valid": False,
            },
        },
        seeds=(1,),
        matches=(
            SimpleNamespace(
                agent0="alpha",
                agent1="beta",
                violations=(
                    SimpleNamespace(agent_id=0, kind="policy_error"),
                    SimpleNamespace(agent_id=1, kind="policy_error"),
                    SimpleNamespace(agent_id=1, kind="policy_error"),
                    SimpleNamespace(agent_id=1, kind="timeout"),
                    SimpleNamespace(agent_id=1, kind="timeout"),
                ),
            ),
        ),
    )
    shift = _custom_report(
        {
            "alpha": {"wins": 0, "losses": 4, "clean_matches": 4},
            "beta": {"wins": 4, "losses": 0, "clean_matches": 4},
        },
        seeds=(2,),
        shift_interval=5,
    )
    board = Leaderboard()
    board.add_report(standard)
    board.add_report(shift)

    records = board.robustness()
    assert [record.name for record in records] == ["alpha", "beta"]
    alpha, beta = records

    assert alpha.runs == 2
    assert alpha.matches == 8
    assert alpha.clean_matches == 7
    assert alpha.clean_match_rate == pytest.approx(0.875)
    assert alpha.violations == 1
    assert alpha.ticks == 40
    assert alpha.violation_rate == pytest.approx(1 / 40)
    assert alpha.code_valid_runs == 2
    assert alpha.code_valid is True
    assert alpha.violation_kinds == {"policy_error": 1}
    assert alpha.shift_runs == 1
    assert alpha.shift_matches == 4
    assert alpha.shift_win_rate == pytest.approx(0.0)
    assert alpha.standard_runs == 1
    assert alpha.standard_matches == 4
    assert alpha.standard_win_rate == pytest.approx(1.0)
    assert alpha.shift_delta == pytest.approx(-1.0)

    assert beta.clean_match_rate == pytest.approx(0.5)
    assert beta.violations == 4
    assert beta.violation_rate == pytest.approx(4 / 40)
    assert beta.code_valid_runs == 1
    assert beta.code_valid is False
    assert beta.violation_kinds == {"policy_error": 2, "timeout": 2}
    assert beta.shift_win_rate == pytest.approx(1.0)
    assert beta.standard_win_rate == pytest.approx(0.0)
    assert beta.shift_delta == pytest.approx(1.0)
    payload = alpha.to_dict()
    assert payload["violation_kinds"] == {"policy_error": 1}
    assert payload["shift_delta"] == pytest.approx(-1.0)
    assert json.dumps([record.to_dict() for record in records])
    assert Leaderboard().robustness() == []


def test_robustness_ranks_clean_rate_then_shift_delta_then_name() -> None:
    clean_first = Leaderboard()
    clean_first.add_report(
        _custom_report(
            {"alpha": {"wins": 1, "losses": 3}, "beta": {"wins": 3, "losses": 1}}
        )
    )
    clean_first.add_report(
        _custom_report(
            {
                "alpha": {
                    "wins": 3,
                    "losses": 1,
                    "violations": 2,
                    "clean_matches": 2,
                },
                "beta": {"wins": 1, "losses": 3},
            },
            seeds=(2,),
            shift_interval=5,
        )
    )
    clean_records = clean_first.robustness()
    assert [record.name for record in clean_records] == ["beta", "alpha"]
    assert clean_records[0].code_valid and clean_records[1].code_valid
    assert clean_records[0].clean_match_rate == pytest.approx(1.0)
    assert clean_records[1].clean_match_rate == pytest.approx(0.75)
    assert clean_records[1].shift_delta == pytest.approx(0.5)
    assert clean_records[0].shift_delta == pytest.approx(-0.5)

    delta_first = Leaderboard()
    delta_first.add_report(
        _custom_report(
            {"alpha": {"wins": 4, "losses": 0}, "beta": {"wins": 0, "losses": 4}}
        )
    )
    delta_first.add_report(
        _custom_report(
            {"alpha": {"wins": 1, "losses": 3}, "beta": {"wins": 3, "losses": 1}},
            seeds=(2,),
            shift_interval=5,
        )
    )
    delta_records = delta_first.robustness()
    assert [record.name for record in delta_records] == ["beta", "alpha"]
    assert delta_records[0].clean_match_rate == pytest.approx(1.0)
    assert delta_records[1].clean_match_rate == pytest.approx(1.0)
    assert delta_records[0].shift_delta == pytest.approx(0.75)
    assert delta_records[1].shift_delta == pytest.approx(-0.75)

    tie = Leaderboard()
    tie.add_report(_report())
    assert [record.name for record in tie.robustness()] == ["alpha", "beta"]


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
