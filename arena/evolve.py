"""Evolutionary contender improvement built on batch benchmarks."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

from eval import Contender, Leaderboard, TournamentReport, run_tournament
from eval.tournament import ContenderStats, MatchRecord

from .benchmark import BenchmarkPlan, ClientFactory, ContenderPlan
from .generate import (
    GenerationError,
    OpenAICompatibleClient,
    build_prompt,
    extract_policy,
    generate_contender,
    sanitize_name,
)

MAX_REVISION_MATCHES = 8
MAX_REVISION_VIOLATIONS = 24
MAX_VIOLATION_DETAIL_CHARS = 500

REVISION_INSTRUCTIONS = """\
REVISION MODE

You are revising an existing policy after a deterministic tournament. Use the
match outcomes, score differentials, losses, opponents, violations, and current
policy below. Produce a complete replacement policy, not a patch. Preserve the
required contract. Make targeted changes that address observed weaknesses;
do not claim results you cannot verify. Every revision will be independently
validated, smoke-tested when enabled, and evaluated on exactly the same seeds,
contenders, maps, and tick limits.
"""


class EvolutionError(ValueError):
    """Raised when an evolutionary benchmark cannot run."""


@dataclass(frozen=True)
class EvolutionGeneration:
    generation: int
    report: TournamentReport
    champion: str
    revisions: tuple[dict, ...] = ()
    failures: tuple[dict, ...] = ()

    def to_dict(self) -> dict:
        return {
            "generation": self.generation,
            "report": self.report.to_dict(),
            "champion": self.champion,
            "revisions": [dict(item) for item in self.revisions],
            "failures": [dict(item) for item in self.failures],
        }


@dataclass(frozen=True)
class EvolutionResult:
    plan: dict
    generations: tuple[EvolutionGeneration, ...]
    champion_name: str
    champion_generation: int
    champion_path: str | None
    leaderboard: str | None

    @property
    def champion(self) -> ContenderStats:
        snapshot = self.generations[self.champion_generation]
        return snapshot.report.stats[self.champion_name]

    @property
    def failures(self) -> tuple[dict, ...]:
        return tuple(
            failure
            for generation in self.generations
            for failure in generation.failures
        )

    def to_dict(self) -> dict:
        return {
            "plan": dict(self.plan),
            "generations": [generation.to_dict() for generation in self.generations],
            "champion_name": self.champion_name,
            "champion_generation": self.champion_generation,
            "champion": self.champion.to_dict(),
            "champion_path": self.champion_path,
            "leaderboard": self.leaderboard,
            "failures": [dict(item) for item in self.failures],
        }


@dataclass(frozen=True)
class _Snapshot:
    public: EvolutionGeneration
    sources: dict[str, str]


def _clip(text: object, limit: int) -> str:
    value = str(text)
    if len(value) <= limit:
        return value
    return value[:limit] + "...[truncated]"


def _performance_key(stats: ContenderStats) -> tuple[float, float, float]:
    return (
        -float(stats.win_rate),
        -float(stats.avg_score_diff),
        -float(stats.avg_score),
    )


def _rank_key(stats: ContenderStats) -> tuple[float, float, float, str]:
    return (*_performance_key(stats), stats.name)


def rank_stats(stats: Iterable[ContenderStats]) -> list[ContenderStats]:
    """Rank contenders with the same ordering used by tournament reports."""
    return sorted(stats, key=_rank_key)


def _champion_stats(stats: Iterable[ContenderStats]) -> ContenderStats:
    ordered = rank_stats(stats)
    if not ordered:
        raise EvolutionError("cannot choose a champion from an empty report")
    valid = [stats for stats in ordered if stats.code_valid]
    return (valid or ordered)[0]


def _revision_accepted(
    before: ContenderStats,
    after: ContenderStats,
    *,
    require_improvement: bool = False,
) -> bool:
    """Return whether a revised contender may replace its previous version."""
    if before.code_valid and not after.code_valid:
        return False

    before_key = _performance_key(before)
    after_key = _performance_key(after)
    if require_improvement:
        return after_key < before_key
    return after_key <= before_key


def _stats_summary(stats: ContenderStats) -> dict:
    return {
        "win_rate": stats.win_rate,
        "avg_score": stats.avg_score,
        "avg_score_diff": stats.avg_score_diff,
        "violations": stats.violations,
        "clean_match_rate": stats.clean_match_rate,
        "code_valid": stats.code_valid,
    }


def _match_result(match: MatchRecord, name: str) -> str:
    if match.winner is None:
        return "draw"
    return "win" if match.winner == name else "loss"


def _opponent(match: MatchRecord, name: str) -> str:
    return match.agent1 if match.agent0 == name else match.agent0


def _seat(match: MatchRecord, name: str) -> int:
    return 0 if match.agent0 == name else 1


def contender_feedback(report: TournamentReport, name: str) -> dict:
    """Return bounded, JSON-serializable match feedback for one contender."""
    stats = report.stats.get(name)
    matches = [
        match
        for match in report.matches
        if name == match.agent0 or name == match.agent1
    ]

    summaries: list[dict] = []
    violations: list[dict] = []
    opponent_results: dict[str, dict] = {}

    for match in matches:
        result = _match_result(match, name)
        opponent = _opponent(match, name)
        own_score = int(match.scores.get(name, 0))
        opponent_score = int(match.scores.get(opponent, 0))
        score_diff = own_score - opponent_score
        seat = _seat(match, name)

        bucket = opponent_results.setdefault(
            opponent,
            {
                "opponent": opponent,
                "matches": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "total_score_diff": 0,
                "average_score_diff": 0.0,
            },
        )
        bucket["matches"] += 1
        result_key = {"win": "wins", "loss": "losses", "draw": "draws"}[result]
        bucket[result_key] += 1
        bucket["total_score_diff"] += score_diff

        own_violations = [
            violation
            for violation in match.violations
            if violation.agent_id == seat
        ]
        for violation in own_violations:
            violations.append(
                {
                    "seed": match.seed,
                    "tick": violation.tick,
                    "kind": violation.kind,
                    "detail": _clip(violation.detail, MAX_VIOLATION_DETAIL_CHARS),
                    "opponent": opponent,
                    "result": result,
                }
            )

        summaries.append(
            {
                "seed": match.seed,
                "result": result,
                "opponent": opponent,
                "seat": seat,
                "own_score": own_score,
                "opponent_score": opponent_score,
                "score_diff": score_diff,
                "ticks": match.ticks,
                "own_violations": len(own_violations),
                "opponent_violations": len(match.violations) - len(own_violations),
            }
        )

    losses = [item for item in summaries if item["result"] == "loss"]
    draws = [item for item in summaries if item["result"] == "draw"]
    wins = [item for item in summaries if item["result"] == "win"]
    relevant_matches = (losses + draws + wins)[:MAX_REVISION_MATCHES]

    for bucket in opponent_results.values():
        bucket["average_score_diff"] = (
            bucket["total_score_diff"] / bucket["matches"]
            if bucket["matches"]
            else 0.0
        )

    stats_payload = stats.to_dict() if stats is not None else {"name": name}
    return {
        "name": name,
        "stats": stats_payload,
        "matches_reviewed": len(matches),
        "matches_included": len(relevant_matches),
        "matches": relevant_matches,
        "losses": losses[:MAX_REVISION_MATCHES],
        "violations": violations[:MAX_REVISION_VIOLATIONS],
        "violations_observed": len(violations),
        "opponent_results": sorted(
            opponent_results.values(), key=lambda item: item["opponent"]
        ),
    }


def build_revision_messages(
    name: str,
    current_source: str,
    feedback: dict,
    *,
    strategy: str = "",
) -> list[dict]:
    """Build an OpenAI-compatible revision request with bounded feedback."""
    safe_name = sanitize_name(name)
    contract = build_prompt(safe_name, strategy)
    feedback_json = json.dumps(feedback, indent=2, sort_keys=True)
    if len(feedback_json) > 16_000:
        feedback_json = _clip(feedback_json, 16_000)

    return [
        {
            "role": "system",
            "content": contract + "\n\n" + REVISION_INSTRUCTIONS,
        },
        {
            "role": "user",
            "content": (
                f"Revise the complete policy for contender {safe_name!r}.\n\n"
                "CURRENT POLICY (validated Python):\n"
                "```python\n"
                f"{current_source.strip()}\n"
                "```\n\n"
                "TOURNAMENT FEEDBACK (JSON; possibly truncated):\n"
                f"{feedback_json}\n\n"
                "Return one fenced ```python code block containing the complete "
                "replacement file. No prose outside the code block."
            ),
        },
    ]


def _atomic_write_text(
    destination: Path,
    text: str,
    *,
    overwrite: bool = True,
) -> Path:
    if destination.exists() and not overwrite:
        raise EvolutionError(
            f"{destination} already exists (pass force to overwrite)"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    handle, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.stem}-",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _read_source(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise EvolutionError(f"cannot read policy {path}: {exc}") from exc


def _capture_sources(players: Sequence[Contender]) -> dict[str, str]:
    return {player.name: _read_source(player.path) for player in players}


def _restore_stats_paths(
    report: TournamentReport,
    paths: dict[str, Path],
) -> TournamentReport:
    stats = {
        name: replace(values, path=str(paths[name])) if name in paths else values
        for name, values in report.stats.items()
    }
    return replace(report, stats=stats)


def _failure(name: str, exc: Exception, generation: int | None = None) -> dict:
    payload = {"name": name, "error": _clip(exc, MAX_VIOLATION_DETAIL_CHARS)}
    if generation is not None:
        payload["generation"] = generation
    return payload


def _model_client(
    entry: ContenderPlan,
    plan: BenchmarkPlan,
    client_factory: ClientFactory | None,
):
    if client_factory is not None:
        return client_factory(entry)
    return OpenAICompatibleClient.from_env(
        model=entry.model or plan.model,
        base_url=plan.base_url,
    )


def _snapshot(
    generation: int,
    report: TournamentReport,
    sources: dict[str, str],
    *,
    revisions: Sequence[dict] = (),
    failures: Sequence[dict] = (),
) -> _Snapshot:
    champion = _champion_stats(report.stats.values()).name
    return _Snapshot(
        public=EvolutionGeneration(
            generation=generation,
            report=report,
            champion=champion,
            revisions=tuple(revisions),
            failures=tuple(failures),
        ),
        sources=sources,
    )


def run_evolution(
    plan: BenchmarkPlan,
    *,
    generations: int = 3,
    keep_top: int = 1,
    client_factory: ClientFactory | None = None,
    leaderboard_path: str | os.PathLike[str] | None = None,
    report_dir: str | os.PathLike[str] | None = None,
    champion_path: str | os.PathLike[str] | None = None,
    require_improvement: bool = False,
) -> EvolutionResult:
    """Evolve generated contenders over repeated fair tournaments."""
    if not isinstance(generations, int) or isinstance(generations, bool) or generations < 1:
        raise EvolutionError("generations must be a positive integer")
    if not isinstance(keep_top, int) or isinstance(keep_top, bool) or keep_top < 0:
        raise EvolutionError("keep_top must be a non-negative integer")
    if not isinstance(require_improvement, bool):
        raise EvolutionError("require_improvement must be a boolean")
    if not plan.contenders:
        raise EvolutionError("evolution needs at least one contender")

    entries = list(plan.contenders)
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        raise EvolutionError("duplicate contender name")
    for name in names:
        sanitize_name(name)

    current_players: list[Contender] = []
    generated_names: set[str] = set()
    generated_entries: dict[str, ContenderPlan] = {}
    generated_paths: dict[str, Path] = {}
    failures: list[dict] = []

    def continue_or_raise(entry_name: str, exc: Exception, stage: str) -> None:
        if not plan.continue_on_error:
            raise EvolutionError(
                f"contender {entry_name!r} {stage} failed: {exc}"
            ) from exc
        failures.append(_failure(entry_name, exc))

    for entry in entries:
        if entry.path is not None:
            if not entry.path.is_file():
                exc = GenerationError(f"policy not found: {entry.path}")
                continue_or_raise(entry.name, exc, "loading")
                continue
            current_players.append(Contender(name=entry.name, path=entry.path))
            continue

        generated_names.add(entry.name)
        generated_entries[entry.name] = entry
        destination = plan.out_dir / f"{sanitize_name(entry.name)}.py"
        generated_paths[entry.name] = destination
        try:
            result = generate_contender(
                entry.name,
                strategy=entry.strategy,
                client=_model_client(entry, plan, client_factory),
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
            current_players.append(Contender(name=entry.name, path=result.path))
            generated_paths[entry.name] = result.path
        except Exception as exc:  # isolate one bad model/policy
            continue_or_raise(entry.name, exc, "generation")

    if len(current_players) < 2:
        raise EvolutionError(
            f"need at least two usable contenders, got {len(current_players)}"
        )

    tournament_options = {
        "max_ticks": plan.max_ticks,
        "timeout_ms": plan.timeout_ms,
        "shift_interval": plan.shift_interval,
        "confidence": plan.confidence,
        "bootstrap_iterations": plan.bootstrap_iterations,
        "bootstrap_seed": plan.bootstrap_seed,
        "score_margin": plan.score_margin,
    }

    def run(current: Sequence[Contender]) -> TournamentReport:
        return run_tournament(current, plan.seeds, **tournament_options)

    current_report = run(current_players)
    current_sources = _capture_sources(current_players)
    snapshots: list[_Snapshot] = []
    initial_failures = list(failures)
    failures = []
    snapshots.append(
        _snapshot(0, current_report, current_sources, failures=initial_failures)
    )

    for generation in range(1, generations):
        revisions: list[dict] = []
        generation_failures: list[dict] = []
        protected_names = {
            stats.name
            for stats in rank_stats(
                current_report.stats[name]
                for name in generated_names
                if name in current_report.stats
            )[:keep_top]
        }
        active_generated_names = generated_names.intersection(
            player.name for player in current_players
        )
        targets = sorted(active_generated_names - protected_names)

        trial_players = list(current_players)
        pending_sources: dict[str, str] = {}

        with tempfile.TemporaryDirectory(prefix="ai-sploit-evolve-") as temporary:
            temp_root = Path(temporary)
            player_by_name = {player.name: player for player in current_players}

            for name in targets:
                entry = generated_entries[name]
                player = player_by_name[name]
                try:
                    current_source = _read_source(player.path)
                    feedback = contender_feedback(current_report, name)
                    messages = build_revision_messages(
                        name,
                        current_source,
                        feedback,
                        strategy=entry.strategy,
                    )
                    client = _model_client(entry, plan, client_factory)
                    revised_source = extract_policy(client.generate(messages))

                    revision_dir = temp_root / name
                    revision_dir.mkdir(parents=True, exist_ok=True)
                    revision_result = generate_contender(
                        name,
                        source=revised_source,
                        out_dir=revision_dir,
                        seed=plan.smoke_seed,
                        opponent=plan.opponent,
                        max_ticks=plan.smoke_max_ticks,
                        timeout_ms=plan.timeout_ms,
                        shift_interval=plan.shift_interval,
                        run_smoke=plan.smoke,
                        require_clean=plan.require_clean,
                    )
                    revised_path = revision_result.path
                    pending_sources[name] = _read_source(revised_path)
                    replacement = Contender(name=name, path=revised_path)
                    trial_players = [
                        replacement if candidate.name == name else candidate
                        for candidate in trial_players
                    ]
                    revisions.append(
                        {
                            "name": name,
                            "status": "candidate",
                            "strategy": entry.strategy,
                            "feedback_matches": feedback["matches_reviewed"],
                            "violations_reviewed": feedback["violations_observed"],
                        }
                    )
                except Exception as exc:
                    if not plan.continue_on_error:
                        raise EvolutionError(
                            f"contender {name!r} revision failed: {exc}"
                        ) from exc
                    generation_failures.append(_failure(name, exc, generation))
                    pending_sources.pop(name, None)
                    trial_players = [
                        player_by_name[name] if candidate.name == name else candidate
                        for candidate in trial_players
                    ]

            try:
                trial_report = run(trial_players)

                revision_records = {record["name"]: record for record in revisions}
                accepted_names = set(pending_sources)

                # Backward elimination: reverting rejected contenders can change
                # the result for retained revisions. Re-run after each revert
                # and re-check until every remaining revision is non-regressing.
                while accepted_names:
                    rejected_now: set[str] = set()
                    for name in sorted(accepted_names):
                        before = current_report.stats[name]
                        after = trial_report.stats[name]
                        record = revision_records[name]
                        record["before"] = _stats_summary(before)
                        record["after_all_revisions"] = _stats_summary(after)

                        if _revision_accepted(
                            before,
                            after,
                            require_improvement=require_improvement,
                        ):
                            record["status"] = "revised"
                            if _performance_key(after) < _performance_key(before):
                                record["reason"] = "improved"
                            elif _performance_key(after) == _performance_key(before):
                                record["reason"] = "not_worse_equal"
                            else:
                                record["reason"] = "not_worse"
                        else:
                            rejected_now.add(name)
                            record["status"] = "rejected"
                            if before.code_valid and not after.code_valid:
                                record["reason"] = "code_validity_regression"
                            elif require_improvement:
                                record["reason"] = "not_strictly_improved"
                            else:
                                record["reason"] = "score_regression"

                    if not rejected_now:
                        break

                    for name in rejected_now:
                        accepted_names.remove(name)
                        trial_players = [
                            player_by_name[name] if candidate.name == name else candidate
                            for candidate in trial_players
                        ]
                    trial_report = run(trial_players)
            except Exception as exc:
                if not plan.continue_on_error:
                    raise EvolutionError(
                        f"generation {generation} tournament failed: {exc}"
                    ) from exc
                for record in revisions:
                    record["status"] = "rejected"
                    record["reason"] = "tournament_failed"
                generation_failures.append(
                    {
                        "name": "*",
                        "generation": generation,
                        "error": _clip(exc, MAX_VIOLATION_DETAIL_CHARS),
                    }
                )
                current_snapshot = _snapshot(
                    generation,
                    current_report,
                    current_sources,
                    revisions=revisions,
                    failures=generation_failures,
                )
                snapshots.append(current_snapshot)
                continue

            # Promote only non-regressing revisions after complete trial runs.
            # Existing working versions remain in place on every failure above.
            promoted_paths: dict[str, Path] = {}
            for name in accepted_names:
                revised_source = pending_sources[name]
                destination = generated_paths.get(name, plan.out_dir / f"{name}.py")
                _atomic_write_text(destination, revised_source, overwrite=True)
                promoted_paths[name] = destination

            restored_players: list[Contender] = []
            for candidate in trial_players:
                if candidate.name in accepted_names:
                    restored_players.append(
                        Contender(
                            name=candidate.name,
                            path=promoted_paths[candidate.name],
                        )
                    )
                else:
                    restored_players.append(candidate)
            current_players = restored_players
            current_report = _restore_stats_paths(
                trial_report,
                promoted_paths,
            )
            current_sources = _capture_sources(current_players)

        snapshots.append(
            _snapshot(
                generation,
                current_report,
                current_sources,
                revisions=revisions,
                failures=generation_failures,
            )
        )

    champion_candidates = [
        (snapshot.public.generation, _champion_stats(snapshot.public.report.stats.values()))
        for snapshot in snapshots
    ]
    valid_candidates = [
        item for item in champion_candidates if item[1].code_valid
    ]
    best_generation, best_stats = min(
        valid_candidates or champion_candidates,
        key=lambda item: _rank_key(item[1]),
    )
    best_name = best_stats.name

    saved_champion: str | None = None
    if champion_path is not None:
        destination = Path(champion_path)
        if destination.exists() and not plan.force:
            raise EvolutionError(
                f"{destination} already exists (pass force to overwrite)"
            )
        champion_source = snapshots[best_generation].sources[best_name]
        _atomic_write_text(destination, champion_source, overwrite=plan.force)
        saved_champion = str(destination)

    if report_dir is not None:
        destination_dir = Path(report_dir)
        destination_dir.mkdir(parents=True, exist_ok=True)
        for snapshot in snapshots:
            public = snapshot.public
            _atomic_write_text(
                destination_dir / f"generation-{public.generation:03d}.json",
                json.dumps(public.to_dict(), indent=2, sort_keys=True) + "\n",
                overwrite=True,
            )

    saved_leaderboard: str | None = None
    if leaderboard_path is not None:
        board = Leaderboard.load_or_new(leaderboard_path)
        for snapshot in snapshots:
            board.add_report(snapshot.public.report)
        saved_leaderboard = str(board.save(leaderboard_path))

    return EvolutionResult(
        plan={
            **plan.to_dict(),
            "generations": generations,
            "keep_top": keep_top,
            "require_improvement": require_improvement,
        },
        generations=tuple(snapshot.public for snapshot in snapshots),
        champion_name=best_name,
        champion_generation=best_generation,
        champion_path=saved_champion,
        leaderboard=saved_leaderboard,
    )


__all__ = [
    "EvolutionError",
    "EvolutionGeneration",
    "EvolutionResult",
    "build_revision_messages",
    "contender_feedback",
    "rank_stats",
    "run_evolution",
]
