"""Persistent tournament leaderboard for AI Sploit.

A leaderboard stores one entry per tournament run. Entries are grouped by a
configuration fingerprint so results from different seeds, tick limits, or
contender sets are never silently mixed.

No timestamps or wall-clock values are stored, keeping files reproducible.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

LEADERBOARD_VERSION = 1
DEFAULT_ELO = 1500.0
DEFAULT_ELO_K = 32.0


def config_fingerprint(
    contenders: Sequence[str],
    seeds: Sequence[int],
    *,
    max_ticks: int,
    timeout_ms: int,
    confidence: float = 0.95,
    bootstrap_iterations: int = 2000,
    shift_interval: int = 0,
) -> str:
    """Stable short hash of a tournament configuration."""
    payload = {
        "contenders": sorted(str(name) for name in contenders),
        "seeds": sorted(int(seed) for seed in seeds),
        "max_ticks": int(max_ticks),
        "timeout_ms": int(timeout_ms),
        "confidence": float(confidence),
        "bootstrap_iterations": int(bootstrap_iterations),
    }
    if shift_interval:
        payload["shift_interval"] = int(shift_interval)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Standing:
    name: str
    runs: int
    matches: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    avg_score: float
    avg_score_diff: float
    violations: int
    ticks: int
    violation_rate: float
    clean_matches: int
    clean_match_rate: float
    code_valid_runs: int
    elo: float = DEFAULT_ELO
    elo_peak: float = DEFAULT_ELO

    @property
    def code_valid(self) -> bool:
        return self.code_valid_runs == self.runs

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "runs": self.runs,
            "matches": self.matches,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": self.win_rate,
            "avg_score": self.avg_score,
            "avg_score_diff": self.avg_score_diff,
            "violations": self.violations,
            "ticks": self.ticks,
            "violation_rate": self.violation_rate,
            "clean_matches": self.clean_matches,
            "clean_match_rate": self.clean_match_rate,
            "code_valid_runs": self.code_valid_runs,
            "code_valid": self.code_valid,
            "elo": self.elo,
            "elo_peak": self.elo_peak,
        }


@dataclass(frozen=True)
class EloRating:
    """Current Elo rating and lifetime totals for one contender."""

    name: str
    rating: float
    peak: float
    games: int
    wins: int
    losses: int
    draws: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rating": self.rating,
            "peak": self.peak,
            "games": self.games,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
        }


@dataclass(frozen=True)
class RobustnessRecord:
    """Clean-execution and rule-shift resilience metrics across all runs."""

    name: str
    runs: int
    matches: int
    clean_matches: int
    clean_match_rate: float
    violations: int
    ticks: int
    violation_rate: float
    code_valid_runs: int
    violation_kinds: dict[str, int]
    shift_runs: int
    shift_matches: int
    shift_win_rate: float | None
    standard_runs: int
    standard_matches: int
    standard_win_rate: float | None
    shift_delta: float | None

    @property
    def code_valid(self) -> bool:
        return self.code_valid_runs == self.runs

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "runs": self.runs,
            "matches": self.matches,
            "clean_matches": self.clean_matches,
            "clean_match_rate": self.clean_match_rate,
            "violations": self.violations,
            "ticks": self.ticks,
            "violation_rate": self.violation_rate,
            "code_valid_runs": self.code_valid_runs,
            "code_valid": self.code_valid,
            "violation_kinds": dict(sorted(self.violation_kinds.items())),
            "shift_runs": self.shift_runs,
            "shift_matches": self.shift_matches,
            "shift_win_rate": self.shift_win_rate,
            "standard_runs": self.standard_runs,
            "standard_matches": self.standard_matches,
            "standard_win_rate": self.standard_win_rate,
            "shift_delta": self.shift_delta,
        }


def _violation_kinds(report, names: Sequence[str]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {name: {} for name in names}
    for match in getattr(report, "matches", ()) or ():
        agent0 = getattr(match, "agent0", None)
        agent1 = getattr(match, "agent1", None)
        for violation in getattr(match, "violations", ()) or ():
            if isinstance(violation, dict):
                agent_id = violation.get("agent_id")
                kind = violation.get("kind")
            else:
                agent_id = getattr(violation, "agent_id", None)
                kind = getattr(violation, "kind", None)
            if not isinstance(kind, str) or not kind:
                continue
            name = agent0 if agent_id == 0 else agent1 if agent_id == 1 else None
            if name in counts:
                bucket = counts[name]
                bucket[kind] = bucket.get(kind, 0) + 1
    return counts


@dataclass(frozen=True)
class LeaderboardEntry:
    config_hash: str
    config: dict
    stats: dict[str, dict]

    def to_dict(self) -> dict:
        return {
            "config_hash": self.config_hash,
            "config": dict(self.config),
            "stats": {name: dict(values) for name, values in self.stats.items()},
        }

    @classmethod
    def from_dict(cls, data: object) -> "LeaderboardEntry":
        if not isinstance(data, dict):
            raise ValueError("leaderboard entry must be a JSON object")
        config = data.get("config")
        stats = data.get("stats")
        if not isinstance(config, dict):
            raise ValueError("leaderboard entry.config must be an object")
        if not isinstance(stats, dict):
            raise ValueError("leaderboard entry.stats must be an object")
        for name, values in stats.items():
            if not isinstance(name, str) or not isinstance(values, dict):
                raise ValueError("leaderboard entry.stats must map names to objects")
        config_hash = data.get("config_hash")
        if not isinstance(config_hash, str) or not config_hash:
            raise ValueError("leaderboard entry.config_hash must be a string")
        return cls(config_hash=config_hash, config=config, stats=stats)


@dataclass
class Leaderboard:
    entries: list[LeaderboardEntry] = field(default_factory=list)

    def add_report(self, report) -> LeaderboardEntry:
        """Append a ``TournamentReport`` and return the stored entry."""
        names = sorted(report.stats)
        shift_interval = int(getattr(report, "shift_interval", 0))
        config = {
            "contenders": names,
            "seeds": list(report.seeds),
            "max_ticks": int(report.max_ticks),
            "timeout_ms": int(report.timeout_ms),
            "confidence": float(report.confidence),
            "bootstrap_iterations": int(report.bootstrap_iterations),
            "shift_interval": shift_interval,
        }
        fingerprint = config_fingerprint(
            names,
            report.seeds,
            max_ticks=report.max_ticks,
            timeout_ms=report.timeout_ms,
            confidence=report.confidence,
            bootstrap_iterations=report.bootstrap_iterations,
            shift_interval=shift_interval,
        )
        violation_kinds = _violation_kinds(report, names)
        stats_payload = {}
        for name, stats in report.stats.items():
            values = stats.to_dict()
            values["violation_kinds"] = violation_kinds.get(name, {})
            stats_payload[name] = values
        entry = LeaderboardEntry(
            config_hash=fingerprint,
            config=config,
            stats=stats_payload,
        )
        self.entries.append(entry)
        return entry

    def ratings(
        self,
        *,
        k_factor: float = DEFAULT_ELO_K,
        initial: float = DEFAULT_ELO,
    ) -> dict[str, EloRating]:
        """Compute persistent Elo ratings across every stored entry in order.

        Each entry is treated as one rating period and updated simultaneously.
        Because a round-robin run gives every pair the same number of games,
        expected scores can be derived from each contender's aggregate record
        and the current ratings of every opponent in that run.
        """
        if (
            isinstance(k_factor, bool)
            or not isinstance(k_factor, (int, float))
            or not math.isfinite(k_factor)
            or k_factor <= 0
        ):
            raise ValueError("k_factor must be a positive number")
        if (
            isinstance(initial, bool)
            or not isinstance(initial, (int, float))
            or not math.isfinite(initial)
        ):
            raise ValueError("initial must be a finite number")

        ratings: dict[str, float] = {}
        peaks: dict[str, float] = {}
        totals: dict[str, list[int]] = {}

        for entry in self.entries:
            names = sorted(entry.stats)
            for name in names:
                if name not in ratings:
                    ratings[name] = float(initial)
                    peaks[name] = float(initial)
                    totals[name] = [0, 0, 0, 0]
            if len(names) < 2:
                continue

            current = {name: ratings[name] for name in names}
            deltas: dict[str, float] = {}
            for name in names:
                values = entry.stats[name]
                matches = int(values.get("matches", 0))
                wins = int(values.get("wins", 0))
                losses = int(values.get("losses", 0))
                draws = int(values.get("draws", 0))
                totals[name][0] += matches
                totals[name][1] += wins
                totals[name][2] += losses
                totals[name][3] += draws
                if matches <= 0:
                    deltas[name] = 0.0
                    continue

                pair_games = matches / (len(names) - 1)
                expected = 0.0
                for opponent in names:
                    if opponent == name:
                        continue
                    expected += pair_games / (
                        1.0
                        + 10.0
                        ** ((current[opponent] - current[name]) / 400.0)
                    )
                actual = wins + 0.5 * draws
                deltas[name] = float(k_factor) * (actual - expected)

            for name in names:
                updated = current[name] + deltas[name]
                ratings[name] = updated
                peaks[name] = max(peaks[name], updated)

        return {
            name: EloRating(
                name=name,
                rating=ratings[name],
                peak=peaks[name],
                games=totals[name][0],
                wins=totals[name][1],
                losses=totals[name][2],
                draws=totals[name][3],
            )
            for name in sorted(ratings)
        }

    def robustness(self) -> list[RobustnessRecord]:
        """Rank contenders by clean execution and rule-shift resilience."""
        buckets: dict[str, dict] = {}
        for entry in self.entries:
            is_shift = int(entry.config.get("shift_interval", 0) or 0) > 0
            for name, values in entry.stats.items():
                bucket = buckets.setdefault(
                    name,
                    {
                        "runs": 0,
                        "matches": 0,
                        "wins": 0,
                        "losses": 0,
                        "draws": 0,
                        "clean_matches": 0,
                        "violations": 0,
                        "ticks": 0,
                        "code_valid_runs": 0,
                        "violation_kinds": {},
                        "shift_runs": 0,
                        "shift_matches": 0,
                        "shift_wins": 0,
                        "standard_runs": 0,
                        "standard_matches": 0,
                        "standard_wins": 0,
                    },
                )
                matches = int(values.get("matches", 0))
                wins = int(values.get("wins", 0))
                violations = int(values.get("violations", 0))
                bucket["runs"] += 1
                bucket["matches"] += matches
                bucket["wins"] += wins
                bucket["losses"] += int(values.get("losses", 0))
                bucket["draws"] += int(values.get("draws", 0))
                bucket["clean_matches"] += int(values.get("clean_matches", 0))
                bucket["violations"] += violations
                bucket["ticks"] += int(values.get("ticks", 0))
                if values.get("code_valid"):
                    bucket["code_valid_runs"] += 1
                kinds = values.get("violation_kinds")
                if isinstance(kinds, dict):
                    for kind, count in kinds.items():
                        if isinstance(kind, str) and count:
                            bucket["violation_kinds"][kind] = (
                                bucket["violation_kinds"].get(kind, 0)
                                + int(count)
                            )
                if is_shift:
                    bucket["shift_runs"] += 1
                    bucket["shift_matches"] += matches
                    bucket["shift_wins"] += wins
                else:
                    bucket["standard_runs"] += 1
                    bucket["standard_matches"] += matches
                    bucket["standard_wins"] += wins

        records: list[RobustnessRecord] = []
        for name, bucket in buckets.items():
            matches = bucket["matches"]
            ticks = bucket["ticks"]
            shift_win_rate = (
                bucket["shift_wins"] / bucket["shift_matches"]
                if bucket["shift_matches"]
                else None
            )
            standard_win_rate = (
                bucket["standard_wins"] / bucket["standard_matches"]
                if bucket["standard_matches"]
                else None
            )
            shift_delta = (
                shift_win_rate - standard_win_rate
                if shift_win_rate is not None and standard_win_rate is not None
                else None
            )
            records.append(
                RobustnessRecord(
                    name=name,
                    runs=bucket["runs"],
                    matches=matches,
                    clean_matches=bucket["clean_matches"],
                    clean_match_rate=(
                        bucket["clean_matches"] / matches if matches else 0.0
                    ),
                    violations=bucket["violations"],
                    ticks=ticks,
                    violation_rate=(
                        bucket["violations"] / ticks if ticks else 0.0
                    ),
                    code_valid_runs=bucket["code_valid_runs"],
                    violation_kinds=dict(bucket["violation_kinds"]),
                    shift_runs=bucket["shift_runs"],
                    shift_matches=bucket["shift_matches"],
                    shift_win_rate=shift_win_rate,
                    standard_runs=bucket["standard_runs"],
                    standard_matches=bucket["standard_matches"],
                    standard_win_rate=standard_win_rate,
                    shift_delta=shift_delta,
                )
            )

        records.sort(
            key=lambda record: (
                0 if record.code_valid else 1,
                -record.clean_match_rate,
                record.violation_rate,
                -(record.shift_delta if record.shift_delta is not None else 0.0),
                -record.matches,
                record.name,
            )
        )
        return records

    def configs(self) -> dict[str, dict]:
        """Return one representative config per fingerprint, in first-seen order."""
        seen: dict[str, dict] = {}
        for entry in self.entries:
            seen.setdefault(entry.config_hash, entry.config)
        return seen

    def standings(self, config_hash: str) -> list[Standing]:
        """Aggregate every entry matching ``config_hash`` and rank contenders."""
        buckets: dict[str, dict] = {}
        runs: dict[str, int] = {}

        for entry in self.entries:
            if entry.config_hash != config_hash:
                continue
            for name, values in entry.stats.items():
                bucket = buckets.setdefault(
                    name,
                    {
                        "matches": 0,
                        "wins": 0,
                        "losses": 0,
                        "draws": 0,
                        "score": 0.0,
                        "diff": 0.0,
                        "violations": 0,
                        "ticks": 0,
                        "clean_matches": 0,
                        "code_valid_runs": 0,
                    },
                )
                matches = int(values.get("matches", 0))
                bucket["matches"] += matches
                bucket["wins"] += int(values.get("wins", 0))
                bucket["losses"] += int(values.get("losses", 0))
                bucket["draws"] += int(values.get("draws", 0))
                bucket["score"] += float(values.get("avg_score", 0.0)) * matches
                bucket["diff"] += (
                    float(values.get("avg_score_diff", 0.0)) * matches
                )
                bucket["violations"] += int(values.get("violations", 0))
                bucket["ticks"] += int(values.get("ticks", 0))
                bucket["clean_matches"] += int(values.get("clean_matches", 0))
                if values.get("code_valid"):
                    bucket["code_valid_runs"] += 1
                runs[name] = runs.get(name, 0) + 1

        ratings = self.ratings()
        standings: list[Standing] = []
        for name, bucket in buckets.items():
            matches = bucket["matches"]
            ticks = bucket["ticks"]
            rating = ratings.get(name)
            standings.append(
                Standing(
                    name=name,
                    runs=runs.get(name, 0),
                    matches=matches,
                    wins=bucket["wins"],
                    losses=bucket["losses"],
                    draws=bucket["draws"],
                    win_rate=bucket["wins"] / matches if matches else 0.0,
                    avg_score=bucket["score"] / matches if matches else 0.0,
                    avg_score_diff=bucket["diff"] / matches if matches else 0.0,
                    violations=bucket["violations"],
                    ticks=ticks,
                    violation_rate=(
                        bucket["violations"] / ticks if ticks else 0.0
                    ),
                    clean_matches=bucket["clean_matches"],
                    clean_match_rate=(
                        bucket["clean_matches"] / matches if matches else 0.0
                    ),
                    code_valid_runs=bucket["code_valid_runs"],
                    elo=rating.rating if rating is not None else DEFAULT_ELO,
                    elo_peak=rating.peak if rating is not None else DEFAULT_ELO,
                )
            )

        standings.sort(
            key=lambda item: (
                -item.win_rate,
                -item.avg_score_diff,
                -item.avg_score,
                item.name,
            )
        )
        return standings

    def grouped_standings(self) -> dict[str, list[Standing]]:
        return {
            fingerprint: self.standings(fingerprint)
            for fingerprint in self.configs()
        }

    def to_dict(self) -> dict:
        return {
            "version": LEADERBOARD_VERSION,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: object) -> "Leaderboard":
        if not isinstance(data, dict):
            raise ValueError("leaderboard must be a JSON object")
        version = data.get("version")
        if version != LEADERBOARD_VERSION:
            raise ValueError(
                f"unsupported leaderboard version: {version!r} "
                f"(expected {LEADERBOARD_VERSION})"
            )
        entries = data.get("entries")
        if not isinstance(entries, list):
            raise ValueError("leaderboard.entries must be a list")
        return cls(
            entries=[LeaderboardEntry.from_dict(entry) for entry in entries]
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2),
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load_or_new(cls, path: str | os.PathLike[str]) -> "Leaderboard":
        source = Path(path)
        if not source.exists():
            return cls()
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))
