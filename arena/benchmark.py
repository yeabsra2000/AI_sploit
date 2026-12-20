"""Batch benchmarks: generate contenders, run a tournament, persist results.

A benchmark plan is a small JSON file describing either existing policy files
or model-generated contenders. Generation failures can be isolated so one bad
model does not discard the whole batch.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from eval import (
    DEFAULT_CONFIDENCE,
    DEFAULT_ITERATIONS,
    Contender,
    Leaderboard,
    TournamentReport,
    run_tournament,
)
from runner import DEFAULT_TIMEOUT_MS, PolicyValidationError

from .generate import (
    DEFAULT_OPPONENT,
    DEFAULT_OUT_DIR,
    GenerationError,
    OpenAICompatibleClient,
    generate_contender,
    sanitize_name,
)

ClientFactory = Callable[["ContenderPlan"], object]


class BenchmarkError(ValueError):
    """Raised when a benchmark plan is invalid or cannot run."""


@dataclass(frozen=True)
class ContenderPlan:
    name: str
    path: Path | None = None
    strategy: str = ""
    model: str | None = None

    def to_dict(self) -> dict:
        payload = {"name": self.name}
        if self.path is not None:
            payload["path"] = str(self.path)
        else:
            payload["strategy"] = self.strategy
            if self.model is not None:
                payload["model"] = self.model
        return payload


@dataclass(frozen=True)
class BenchmarkPlan:
    contenders: tuple[ContenderPlan, ...]
    seeds: tuple[int, ...] = (1,)
    max_ticks: int = 200
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    shift_interval: int = 0
    out_dir: Path = DEFAULT_OUT_DIR / "generated"
    opponent: Path = DEFAULT_OPPONENT
    smoke: bool = True
    smoke_seed: int = 1
    smoke_max_ticks: int = 60
    require_clean: bool = False
    force: bool = False
    continue_on_error: bool = True
    base_url: str | None = None
    model: str | None = None
    confidence: float = DEFAULT_CONFIDENCE
    bootstrap_iterations: int = DEFAULT_ITERATIONS
    bootstrap_seed: int = 1
    score_margin: float = 2.0

    def to_dict(self) -> dict:
        payload = {
            "contenders": [entry.to_dict() for entry in self.contenders],
            "seeds": list(self.seeds),
            "max_ticks": self.max_ticks,
            "timeout_ms": self.timeout_ms,
            "shift_interval": self.shift_interval,
            "out_dir": str(self.out_dir),
            "opponent": str(self.opponent),
            "smoke": self.smoke,
            "smoke_seed": self.smoke_seed,
            "smoke_max_ticks": self.smoke_max_ticks,
            "require_clean": self.require_clean,
            "force": self.force,
            "continue_on_error": self.continue_on_error,
            "base_url": self.base_url,
            "model": self.model,
            "confidence": self.confidence,
            "bootstrap_iterations": self.bootstrap_iterations,
            "bootstrap_seed": self.bootstrap_seed,
            "score_margin": self.score_margin,
        }
        return payload

    @classmethod
    def from_dict(
        cls,
        data: object,
        *,
        base_dir: str | os.PathLike[str] = ".",
    ) -> "BenchmarkPlan":
        if not isinstance(data, dict):
            raise BenchmarkError("benchmark plan must be a JSON object")

        entries = data.get("contenders")
        if not isinstance(entries, list) or not entries:
            raise BenchmarkError("plan.contenders must be a non-empty list")

        root = Path(base_dir)
        contenders: list[ContenderPlan] = []
        seen: set[str] = set()

        for item in entries:
            if not isinstance(item, dict):
                raise BenchmarkError("each contender must be a JSON object")
            name = item.get("name")
            if not isinstance(name, str):
                raise BenchmarkError("each contender needs a string name")
            try:
                sanitize_name(name)
            except GenerationError as exc:
                raise BenchmarkError(f"invalid contender name {name!r}: {exc}") from exc
            if name in seen:
                raise BenchmarkError(f"duplicate contender name: {name!r}")
            seen.add(name)

            raw_path = item.get("path")
            strategy = item.get("strategy", "")
            model = item.get("model")

            if not isinstance(strategy, str):
                raise BenchmarkError(f"contender {name!r} strategy must be a string")
            if model is not None and not isinstance(model, str):
                raise BenchmarkError(f"contender {name!r} model must be a string")

            if raw_path is not None:
                if not isinstance(raw_path, str) or not raw_path:
                    raise BenchmarkError(
                        f"contender {name!r} path must be a non-empty string"
                    )
                if strategy or model:
                    raise BenchmarkError(
                        f"contender {name!r} has both a path and generation options"
                    )
                path = Path(raw_path)
                if not path.is_absolute():
                    path = root / path
                contenders.append(ContenderPlan(name=name, path=path))
            else:
                contenders.append(
                    ContenderPlan(
                        name=name,
                        strategy=strategy,
                        model=model,
                    )
                )

        seeds = _seeds(data.get("seeds", [1]))
        max_ticks = _positive_int(data.get("max_ticks", 200), "max_ticks")
        timeout_ms = _positive_int(
            data.get("timeout_ms", DEFAULT_TIMEOUT_MS), "timeout_ms"
        )
        shift_interval = _nonnegative_int(
            data.get("shift_interval", 0), "shift_interval"
        )

        out_dir = Path(data.get("out_dir", DEFAULT_OUT_DIR / "generated"))
        if not out_dir.is_absolute():
            out_dir = root / out_dir

        opponent = Path(data.get("opponent", DEFAULT_OPPONENT))
        if not opponent.is_absolute():
            opponent = root / opponent

        confidence = float(data.get("confidence", DEFAULT_CONFIDENCE))
        if not 0.0 < confidence < 1.0:
            raise BenchmarkError("confidence must be between 0 and 1")

        return cls(
            contenders=tuple(contenders),
            seeds=seeds,
            max_ticks=max_ticks,
            timeout_ms=timeout_ms,
            shift_interval=shift_interval,
            out_dir=out_dir,
            opponent=opponent,
            smoke=_boolean(data.get("smoke", True), "smoke"),
            smoke_seed=int(data.get("smoke_seed", 1)),
            smoke_max_ticks=_positive_int(
                data.get("smoke_max_ticks", 60), "smoke_max_ticks"
            ),
            require_clean=_boolean(
                data.get("require_clean", False), "require_clean"
            ),
            force=_boolean(data.get("force", False), "force"),
            continue_on_error=_boolean(
                data.get("continue_on_error", True), "continue_on_error"
            ),
            base_url=_optional_string(data.get("base_url"), "base_url"),
            model=_optional_string(data.get("model"), "model"),
            confidence=confidence,
            bootstrap_iterations=_positive_int(
                data.get("bootstrap_iterations", DEFAULT_ITERATIONS),
                "bootstrap_iterations",
            ),
            bootstrap_seed=int(data.get("bootstrap_seed", 1)),
            score_margin=float(data.get("score_margin", 2.0)),
        )


def _positive_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise BenchmarkError(f"{field} must be a positive integer")
    return value


def _nonnegative_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise BenchmarkError(f"{field} must be a non-negative integer")
    return value


def _boolean(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise BenchmarkError(f"{field} must be a boolean")
    return value


def _optional_string(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise BenchmarkError(f"{field} must be a non-empty string")
    return value


def _seeds(value: object) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise BenchmarkError("seeds must be a non-empty list")
    seeds: set[int] = set()
    for seed in value:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise BenchmarkError("seeds must be non-negative integers")
        seeds.add(seed)
    return tuple(sorted(seeds))


@dataclass(frozen=True)
class BenchmarkResult:
    plan: dict
    generations: tuple[dict, ...]
    failures: tuple[dict, ...]
    report: TournamentReport
    leaderboard: str | None

    def to_dict(self) -> dict:
        return {
            "plan": dict(self.plan),
            "generations": [dict(item) for item in self.generations],
            "failures": [dict(item) for item in self.failures],
            "report": self.report.to_dict(),
            "leaderboard": self.leaderboard,
        }


def load_plan(path: str | os.PathLike[str]) -> BenchmarkPlan:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise BenchmarkError(f"plan not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"plan is not valid JSON: {exc}") from exc
    return BenchmarkPlan.from_dict(data, base_dir=source.parent)


def _generate(
    entry: ContenderPlan,
    plan: BenchmarkPlan,
    client_factory: ClientFactory | None,
) -> dict:
    if client_factory is None:
        client = OpenAICompatibleClient.from_env(
            model=entry.model or plan.model,
            base_url=plan.base_url,
        )
    else:
        client = client_factory(entry)

    result = generate_contender(
        entry.name,
        strategy=entry.strategy,
        client=client,
        out_dir=plan.out_dir,
        force=plan.force,
        seed=plan.smoke_seed,
        opponent=plan.opponent,
        max_ticks=plan.smoke_max_ticks,
        timeout_ms=plan.timeout_ms,
        shift_interval=plan.shift_interval,
        run_smoke=plan.smoke,
        require_clean=plan.require_clean,
    )
    payload = result.to_dict()
    payload["status"] = "generated"
    return payload


def run_benchmark(
    plan: BenchmarkPlan,
    *,
    client_factory: ClientFactory | None = None,
    leaderboard_path: str | os.PathLike[str] | None = None,
) -> BenchmarkResult:
    """Resolve or generate every contender, then run a tournament."""
    if not plan.contenders:
        raise BenchmarkError("a benchmark needs at least one contender")

    players: list[Contender] = []
    generations: list[dict] = []
    failures: list[dict] = []

    for entry in plan.contenders:
        try:
            if entry.path is not None:
                if not entry.path.is_file():
                    raise GenerationError(f"policy not found: {entry.path}")
                players.append(Contender(name=entry.name, path=entry.path))
                generations.append(
                    {
                        "name": entry.name,
                        "status": "existing",
                        "path": str(entry.path),
                    }
                )
            else:
                payload = _generate(entry, plan, client_factory)
                players.append(Contender(name=entry.name, path=Path(payload["path"])))
                generations.append(payload)
        except (BenchmarkError, GenerationError, PolicyValidationError, OSError) as exc:
            failure = {"name": entry.name, "error": str(exc)}
            failures.append(failure)
            if not plan.continue_on_error:
                raise BenchmarkError(
                    f"contender {entry.name!r} failed: {exc}"
                ) from exc

    if len(players) < 2:
        raise BenchmarkError(
            f"need at least two usable contenders, got {len(players)}"
        )

    report = run_tournament(
        players,
        plan.seeds,
        max_ticks=plan.max_ticks,
        timeout_ms=plan.timeout_ms,
        shift_interval=plan.shift_interval,
        confidence=plan.confidence,
        bootstrap_iterations=plan.bootstrap_iterations,
        bootstrap_seed=plan.bootstrap_seed,
        score_margin=plan.score_margin,
    )

    saved: str | None = None
    if leaderboard_path is not None:
        board = Leaderboard.load_or_new(leaderboard_path)
        board.add_report(report)
        destination = board.save(leaderboard_path)
        saved = str(destination)

    return BenchmarkResult(
        plan=plan.to_dict(),
        generations=tuple(generations),
        failures=tuple(failures),
        report=report,
        leaderboard=saved,
    )
