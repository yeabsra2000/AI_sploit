"""Round-robin tournaments and metrics for AI Sploit v0.1."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable, Sequence

from engine import generate_world, match_status, run_match
from engine.sim import Violation
from .stats import (
    DEFAULT_CONFIDENCE,
    DEFAULT_ITERATIONS,
    bootstrap_mean_ci,
    samples_for_margin,
    wilson_interval,
    z_for_confidence,
)
from runner import (
    DEFAULT_STARTUP_TIMEOUT,
    DEFAULT_TIMEOUT_MS,
    PolicyValidationError,
    SandboxedPolicy,
    validate_policy_file,
)

ProgressCallback = Callable[[int, int, "MatchRecord"], None]


@dataclass(frozen=True)
class Contender:
    name: str
    path: Path

    def to_dict(self) -> dict:
        return {"name": self.name, "path": str(self.path)}


@dataclass(frozen=True)
class MatchRecord:
    seed: int
    agent0: str
    agent1: str
    winner: str | None
    ticks: int
    scores: dict[str, int]
    violations: tuple[Violation, ...]

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "agent0": self.agent0,
            "agent1": self.agent1,
            "winner": self.winner,
            "ticks": self.ticks,
            "scores": dict(self.scores),
            "violations": [violation.to_dict() for violation in self.violations],
        }


@dataclass(frozen=True)
class ContenderStats:
    name: str
    path: str
    matches: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    avg_score: float
    avg_opponent_score: float
    avg_score_diff: float
    violations: int
    ticks: int
    violation_rate: float
    clean_matches: int
    clean_match_rate: float
    runtime_load_errors: int
    static_valid: bool
    load_error: str | None
    confidence: float
    win_rate_ci: tuple[float, float]
    avg_score_ci: tuple[float, float]
    avg_score_diff_ci: tuple[float, float]
    recommended_seeds: int

    @property
    def code_valid(self) -> bool:
        return self.static_valid and self.runtime_load_errors == 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "matches": self.matches,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": self.win_rate,
            "avg_score": self.avg_score,
            "avg_opponent_score": self.avg_opponent_score,
            "avg_score_diff": self.avg_score_diff,
            "violations": self.violations,
            "ticks": self.ticks,
            "violation_rate": self.violation_rate,
            "clean_matches": self.clean_matches,
            "clean_match_rate": self.clean_match_rate,
            "runtime_load_errors": self.runtime_load_errors,
            "static_valid": self.static_valid,
            "code_valid": self.code_valid,
            "load_error": self.load_error,
            "confidence": self.confidence,
            "win_rate_ci": list(self.win_rate_ci),
            "avg_score_ci": list(self.avg_score_ci),
            "avg_score_diff_ci": list(self.avg_score_diff_ci),
            "recommended_seeds": self.recommended_seeds,
        }


@dataclass(frozen=True)
class TournamentReport:
    seeds: tuple[int, ...]
    max_ticks: int
    timeout_ms: int
    matches: tuple[MatchRecord, ...]
    stats: dict[str, ContenderStats]
    confidence: float
    bootstrap_iterations: int
    shift_interval: int = 0

    def to_dict(self) -> dict:
        return {
            "seeds": list(self.seeds),
            "max_ticks": self.max_ticks,
            "timeout_ms": self.timeout_ms,
            "shift_interval": self.shift_interval,
            "matches": [match.to_dict() for match in self.matches],
            "stats": {name: stats.to_dict() for name, stats in self.stats.items()},
            "confidence": self.confidence,
            "bootstrap_iterations": self.bootstrap_iterations,
        }


def _normalize_contenders(
    contenders: Sequence[Contender | str | os.PathLike[str]],
) -> list[Contender]:
    normalized: list[Contender] = []
    seen: set[str] = set()

    for item in contenders:
        if isinstance(item, Contender):
            name = item.name
            path = Path(item.path)
        else:
            path = Path(item)
            name = path.stem

        if not name:
            raise ValueError("contender name must not be empty")
        if name in seen:
            raise ValueError(f"duplicate contender name: {name!r}")
        seen.add(name)
        normalized.append(Contender(name=name, path=path))

    if len(normalized) < 2:
        raise ValueError("a tournament needs at least two contenders")
    return normalized


def _normalize_seeds(seeds: Sequence[int]) -> list[int]:
    normalized = sorted({int(seed) for seed in seeds})
    if not normalized:
        raise ValueError("a tournament needs at least one seed")
    return normalized


def _play_match(
    seed: int,
    first: Contender,
    second: Contender,
    *,
    max_ticks: int,
    timeout_ms: int,
    startup_timeout: float,
    shift_interval: int = 0,
) -> MatchRecord:
    state = generate_world(
        seed,
        max_ticks=max_ticks,
        shift_interval=shift_interval,
    )

    with SandboxedPolicy(
        first.path,
        timeout_ms=timeout_ms,
        startup_timeout=startup_timeout,
    ) as policy0, SandboxedPolicy(
        second.path,
        timeout_ms=timeout_ms,
        startup_timeout=startup_timeout,
    ) as policy1:
        result = run_match(state, {0: policy0, 1: policy1})
        violations = (
            tuple(result.violations)
            + tuple(policy0.violations)
            + tuple(policy1.violations)
        )

    _, winner_id = match_status(result.state)
    if winner_id is None:
        winner = None
    elif winner_id == 0:
        winner = first.name
    else:
        winner = second.name

    return MatchRecord(
        seed=seed,
        agent0=first.name,
        agent1=second.name,
        winner=winner,
        ticks=result.steps,
        scores={
            first.name: result.state.agent(0).score,
            second.name: result.state.agent(1).score,
        },
        violations=violations,
    )


def play_match(
    first: Contender | str | os.PathLike[str],
    second: Contender | str | os.PathLike[str],
    *,
    seed: int,
    max_ticks: int = 200,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    shift_interval: int = 0,
) -> MatchRecord:
    """Run one sandboxed match between two contenders."""
    if max_ticks <= 0:
        raise ValueError("max_ticks must be positive")
    if timeout_ms <= 0:
        raise ValueError("timeout_ms must be positive")
    if startup_timeout <= 0:
        raise ValueError("startup_timeout must be positive")
    if shift_interval < 0:
        raise ValueError("shift_interval must not be negative")

    first_player, second_player = _normalize_contenders([first, second])
    return _play_match(
        int(seed),
        first_player,
        second_player,
        max_ticks=max_ticks,
        timeout_ms=timeout_ms,
        startup_timeout=startup_timeout,
        shift_interval=shift_interval,
    )


def _aggregate(
    contenders: Sequence[Contender],
    records: Sequence[MatchRecord],
    static_errors: dict[str, str | None],
    *,
    confidence: float,
    bootstrap_iterations: int,
    bootstrap_seed: int,
    score_margin: float,
) -> dict[str, ContenderStats]:
    buckets = {
        contender.name: {
            "matches": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "score": 0,
            "opponent_score": 0,
            "score_values": [],
            "diff_values": [],
            "violations": 0,
            "ticks": 0,
            "clean_matches": 0,
            "runtime_load_errors": 0,
        }
        for contender in contenders
    }

    for record in records:
        seats = ((0, record.agent0), (1, record.agent1))
        for seat, name in seats:
            opponent = record.agent1 if seat == 0 else record.agent0
            bucket = buckets[name]

            own_score = record.scores[name]
            opponent_score = record.scores[opponent]

            bucket["matches"] += 1
            bucket["ticks"] += record.ticks
            bucket["score"] += own_score
            bucket["opponent_score"] += opponent_score
            bucket["score_values"].append(own_score)
            bucket["diff_values"].append(own_score - opponent_score)

            if record.winner is None:
                bucket["draws"] += 1
            elif record.winner == name:
                bucket["wins"] += 1
            else:
                bucket["losses"] += 1

            own_violations = [
                violation for violation in record.violations if violation.agent_id == seat
            ]
            bucket["violations"] += len(own_violations)
            if not own_violations:
                bucket["clean_matches"] += 1

            if static_errors[name] is None:
                bucket["runtime_load_errors"] += sum(
                    1 for violation in own_violations if violation.kind == "policy_load_error"
                )

    stats: dict[str, ContenderStats] = {}
    matches_per_seed = 2 * (len(contenders) - 1)
    z = z_for_confidence(confidence)
    for contender in contenders:
        bucket = buckets[contender.name]
        matches = bucket["matches"]
        ticks = bucket["ticks"]
        avg_score = bucket["score"] / matches if matches else 0.0
        avg_opponent_score = bucket["opponent_score"] / matches if matches else 0.0
        avg_score_diff = (
            sum(bucket["diff_values"]) / matches if matches else 0.0
        )
        required_matches = samples_for_margin(
            bucket["diff_values"], score_margin, z=z
        )

        stats[contender.name] = ContenderStats(
            name=contender.name,
            path=str(contender.path),
            matches=matches,
            wins=bucket["wins"],
            losses=bucket["losses"],
            draws=bucket["draws"],
            win_rate=bucket["wins"] / matches if matches else 0.0,
            avg_score=avg_score,
            avg_opponent_score=avg_opponent_score,
            avg_score_diff=avg_score_diff,
            violations=bucket["violations"],
            ticks=ticks,
            violation_rate=bucket["violations"] / ticks if ticks else 0.0,
            clean_matches=bucket["clean_matches"],
            clean_match_rate=(
                bucket["clean_matches"] / matches if matches else 0.0
            ),
            runtime_load_errors=bucket["runtime_load_errors"],
            static_valid=static_errors[contender.name] is None,
            load_error=static_errors[contender.name],
            confidence=confidence,
            win_rate_ci=wilson_interval(bucket["wins"], matches, z=z),
            avg_score_ci=bootstrap_mean_ci(
                bucket["score_values"],
                seed=bootstrap_seed,
                iterations=bootstrap_iterations,
                confidence=confidence,
            ),
            avg_score_diff_ci=bootstrap_mean_ci(
                bucket["diff_values"],
                seed=bootstrap_seed,
                iterations=bootstrap_iterations,
                confidence=confidence,
            ),
            recommended_seeds=(
                max(1, math.ceil(required_matches / matches_per_seed))
                if matches_per_seed > 0
                else 1
            ),
        )

    return stats


def run_tournament(
    contenders: Sequence[Contender | str | os.PathLike[str]],
    seeds: Sequence[int],
    *,
    max_ticks: int = 200,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    progress: ProgressCallback | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
    bootstrap_iterations: int = DEFAULT_ITERATIONS,
    bootstrap_seed: int = 1,
    score_margin: float = 2.0,
    shift_interval: int = 0,
) -> TournamentReport:
    """Run a round-robin tournament with both seats played for every pair.

    Each match gets fresh worker processes. Metrics are aggregated per
    contender. Static code validity is checked once up front; runtime load
    failures are counted separately.

    Win-rate, average-score, and score-difference intervals are reported at
    ``confidence``. Bootstrap resampling is deterministic for a given
    ``bootstrap_seed``. ``recommended_seeds`` estimates how many seeds would
    pin the mean score difference within ``score_margin`` points.
    """
    if max_ticks <= 0:
        raise ValueError("max_ticks must be positive")
    if timeout_ms <= 0:
        raise ValueError("timeout_ms must be positive")
    if startup_timeout <= 0:
        raise ValueError("startup_timeout must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if bootstrap_iterations <= 0:
        raise ValueError("bootstrap_iterations must be positive")
    if bootstrap_seed < 0:
        raise ValueError("bootstrap_seed must not be negative")
    if score_margin <= 0:
        raise ValueError("score_margin must be positive")
    if shift_interval < 0:
        raise ValueError("shift_interval must not be negative")

    players = _normalize_contenders(contenders)
    seed_list = _normalize_seeds(seeds)

    static_errors: dict[str, str | None] = {}
    for player in players:
        try:
            validate_policy_file(player.path)
            static_errors[player.name] = None
        except PolicyValidationError as exc:
            static_errors[player.name] = str(exc)

    pairings = list(combinations(players, 2))
    total = len(pairings) * len(seed_list) * 2
    records: list[MatchRecord] = []
    completed = 0

    for seed in seed_list:
        for left, right in pairings:
            for first, second in ((left, right), (right, left)):
                record = _play_match(
                    seed,
                    first,
                    second,
                    max_ticks=max_ticks,
                    timeout_ms=timeout_ms,
                    startup_timeout=startup_timeout,
                    shift_interval=shift_interval,
                )
                records.append(record)
                completed += 1
                if progress is not None:
                    progress(completed, total, record)

    stats = _aggregate(
        players,
        records,
        static_errors,
        confidence=confidence,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
        score_margin=score_margin,
    )
    return TournamentReport(
        seeds=tuple(seed_list),
        max_ticks=max_ticks,
        timeout_ms=timeout_ms,
        matches=tuple(records),
        stats=stats,
        confidence=confidence,
        bootstrap_iterations=bootstrap_iterations,
        shift_interval=shift_interval,
    )
