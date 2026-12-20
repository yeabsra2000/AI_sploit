"""Persistent tournament leaderboard for AI Sploit.

A leaderboard stores one entry per tournament run. Entries are grouped by a
configuration fingerprint so results from different seeds, tick limits, or
contender sets are never silently mixed.

No timestamps or wall-clock values are stored, keeping files reproducible.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

LEADERBOARD_VERSION = 1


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
        }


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
        entry = LeaderboardEntry(
            config_hash=fingerprint,
            config=config,
            stats={
                name: stats.to_dict() for name, stats in report.stats.items()
            },
        )
        self.entries.append(entry)
        return entry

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

        standings: list[Standing] = []
        for name, bucket in buckets.items():
            matches = bucket["matches"]
            ticks = bucket["ticks"]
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
