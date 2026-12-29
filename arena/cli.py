"""Command-line interface for AI Sploit.

Examples:
    python -m arena validate contenders/*.py
    python -m arena run contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
    python -m arena tournament contenders/*.py --seeds 1-20 --out reports/run.json
    python -m arena record contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
    python -m arena watch contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
    python -m arena spectate contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
    python -m arena view replays/match-7.json --gif replays/match-7.gif
    python -m arena highlights reports/run.json --top 5 --gif --open
    python -m arena leaderboard leaderboard.json
    python -m arena evolve plan.json --generations 3 --leaderboard leaderboard.json
    python -m arena generate my_bot --prompt-only
    python -m arena generate my_bot --from my_policy.py
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import webbrowser
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from eval import (
    DEFAULT_CONFIDENCE,
    DEFAULT_ITERATIONS,
    Contender,
    Leaderboard,
    play_match,
    run_tournament,
)
from runner import (
    DEFAULT_STARTUP_TIMEOUT,
    DEFAULT_TIMEOUT_MS,
    PolicyValidationError,
    validate_policy_file,
)
from viewer import (
    load_replay,
    record_match,
    render_gif,
    save_replay,
    save_standalone,
)
from .benchmark import load_plan, run_benchmark
from .evolve import EvolutionError, run_evolution
from .highlights import SORT_CHOICES, HighlightError, build_highlight_reel
from .spectate import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_TICK_MS,
    SpectateError,
    SpectatorSession,
    serve_spectator,
)
from .tournament_spectate import (
    TournamentSpectatorSession,
    serve_tournament_spectator,
)
from .generate import (
    DEFAULT_OPPONENT,
    DEFAULT_OUT_DIR,
    PROVIDER_NAMES,
    GenerationError,
    OpenAICompatibleClient,
    build_prompt,
    generate_contender,
)

MAX_SEEDS = 10_000


def parse_seeds(spec: str) -> list[int]:
    """Parse ``"1-3,7,10-12"`` into a sorted, de-duplicated seed list."""
    seeds: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low_text, high_text = part.split("-", 1)
            low = int(low_text)
            high = int(high_text)
            if high < low:
                raise ValueError(f"invalid seed range: {part!r}")
            if high - low + 1 > MAX_SEEDS:
                raise ValueError(f"seed range too large: {part!r}")
            seeds.update(range(low, high + 1))
        else:
            seeds.add(int(part))

    if not seeds:
        raise ValueError("no seeds given")
    if any(seed < 0 for seed in seeds):
        raise ValueError("seeds must not be negative")
    return sorted(seeds)


def _format_seeds(seeds: Sequence[int]) -> str:
    ordered = sorted(int(seed) for seed in seeds)
    if not ordered:
        return "[]"

    parts: list[str] = []
    start = previous = ordered[0]
    for seed in ordered[1:]:
        if seed == previous + 1:
            previous = seed
            continue
        parts.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = seed
    parts.append(str(start) if start == previous else f"{start}-{previous}")
    return "[" + ",".join(parts) + "]"


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [
        max([len(str(header))] + [len(str(row[index])) for row in rows])
        for index, header in enumerate(headers)
    ]
    print("  ".join(str(header).ljust(width) for header, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(
            "  ".join(
                str(value).ljust(width)
                for value, width in zip(row, widths)
            )
        )


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _nonnegative_float(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _add_match_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-ticks", type=_positive_int, default=200)
    parser.add_argument(
        "--timeout-ms",
        type=_positive_int,
        default=DEFAULT_TIMEOUT_MS,
        help="per-tick policy timeout in milliseconds",
    )
    parser.add_argument(
        "--shift-interval",
        type=_nonnegative_int,
        default=0,
        help="ticks between rule shifts (0 disables rule shifts)",
    )


def _match_args_to_players(
    first: str,
    second: str,
    names: Sequence[str] | None,
) -> list[Contender | str]:
    if names is None:
        return [first, second]
    if len(names) != 2:
        raise ValueError("--names requires exactly two values")
    return [
        Contender(name=names[0], path=Path(first)),
        Contender(name=names[1], path=Path(second)),
    ]


def _expand_paths(paths: Sequence[Path]) -> list[Path]:
    """Expand shell-style globs so the CLI works the same in every shell."""
    expanded: list[Path] = []
    for path in paths:
        text = str(path)
        if any(character in text for character in "*?["):
            matches = sorted(glob.glob(text))
            if not matches:
                raise ValueError(f"no files match: {text}")
            expanded.extend(Path(match) for match in matches)
        else:
            expanded.append(path)
    return expanded


def _require_files(paths: Sequence[Path | str]) -> None:
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise ValueError("policy file not found: " + ", ".join(missing))


def _paths(players: Sequence[Contender | str]) -> list[str]:
    return [
        str(player.path) if isinstance(player, Contender) else str(player)
        for player in players
    ]


def _cmd_validate(args: argparse.Namespace) -> int:
    results = []
    failed = False
    for path in _expand_paths(args.paths):
        try:
            validate_policy_file(path)
            results.append({"path": str(path), "valid": True, "error": None})
        except PolicyValidationError as exc:
            failed = True
            results.append({"path": str(path), "valid": False, "error": str(exc)})

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            status = "ok" if result["valid"] else "INVALID"
            detail = f" - {result['error']}" if result["error"] else ""
            print(f"{status:8} {result['path']}{detail}")
    return 1 if failed else 0


def _cmd_run(args: argparse.Namespace) -> int:
    players = _match_args_to_players(args.first, args.second, args.names)
    _require_files(_paths(players))
    record = play_match(
        players[0],
        players[1],
        seed=args.seed,
        max_ticks=args.max_ticks,
        timeout_ms=args.timeout_ms,
        shift_interval=args.shift_interval,
    )

    if args.json:
        print(json.dumps(record.to_dict(), indent=2))
    else:
        winner = record.winner if record.winner is not None else "draw"
        print(
            f"seed {record.seed} | winner {winner} | "
            f"{record.ticks} ticks | {len(record.violations)} violations"
        )
        for seat, name in ((0, record.agent0), (1, record.agent1)):
            outcome = "draw"
            if record.winner == name:
                outcome = "win"
            elif record.winner is not None:
                outcome = "loss"
            print(f"  {name:20} {record.scores[name]:4}  {outcome}")
        for violation in record.violations:
            print(
                f"  ! tick {violation.tick} agent {violation.agent_id} "
                f"{violation.kind}: {violation.detail}"
            )

    if args.strict and record.violations:
        return 1
    return 0


def _print_report(report) -> None:
    print(
        f"seeds {_format_seeds(report.seeds)} | max_ticks {report.max_ticks} | "
        f"timeout {report.timeout_ms}ms | "
        f"confidence {report.confidence:.0%} | "
        f"{len(report.matches)} matches"
    )
    rows = []
    for stats in sorted(
        report.stats.values(),
        key=lambda item: (-item.win_rate, -item.avg_score_diff, item.name),
    ):
        low, high = stats.win_rate_ci
        rows.append(
            [
                stats.name,
                str(stats.wins),
                str(stats.losses),
                str(stats.draws),
                f"{stats.win_rate:.0%}",
                f"{low:.0%}-{high:.0%}",
                f"{stats.avg_score:.1f}",
                f"{stats.avg_score_diff:+.1f}",
                str(stats.violations),
                f"{stats.clean_match_rate:.0%}",
                str(stats.recommended_seeds),
            ]
        )
    _print_table(
        [
            "name",
            "W",
            "L",
            "D",
            "win%",
            f"{report.confidence:.0%} CI",
            "avg",
            "diff",
            "viol",
            "clean%",
            "seeds~",
        ],
        rows,
    )


def _cmd_tournament(args: argparse.Namespace) -> int:
    seeds = parse_seeds(args.seeds)
    contenders = _expand_paths(args.contenders)
    _require_files(contenders)
    report = run_tournament(
        contenders,
        seeds,
        max_ticks=args.max_ticks,
        timeout_ms=args.timeout_ms,
        startup_timeout=DEFAULT_STARTUP_TIMEOUT,
        confidence=args.confidence,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
        score_margin=args.score_margin,
        shift_interval=args.shift_interval,
    )

    saved: Path | None = None
    if args.out is not None:
        saved = Path(args.out)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(
            json.dumps(report.to_dict(), indent=2),
            encoding="utf-8",
        )

    if args.leaderboard is not None:
        board = Leaderboard.load_or_new(args.leaderboard)
        board.add_report(report)
        board.save(args.leaderboard)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        _print_report(report)
        if saved is not None:
            print(f"report: {saved}")
        if args.leaderboard is not None:
            print(f"leaderboard: {args.leaderboard}")

    if args.strict:
        dirty = any(record.violations for record in report.matches)
        invalid = any(not stats.code_valid for stats in report.stats.values())
        if dirty or invalid:
            return 1
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    players = _match_args_to_players(args.first, args.second, args.names)
    _require_files(_paths(players))
    names = None if args.names is None else list(args.names)
    replay = record_match(
        args.seed,
        _paths(players),
        names=names,
        max_ticks=args.max_ticks,
        timeout_ms=args.timeout_ms,
        shift_interval=args.shift_interval,
    )

    destination = Path(args.out or f"replays/match-{args.seed}.json")
    saved = save_replay(replay, destination)

    if args.json:
        print(
            json.dumps(
                {"path": str(saved), "replay": replay.to_dict()},
                indent=2,
            )
        )
    else:
        winner = replay.winner if replay.winner is not None else "draw"
        print(
            f"seed {replay.seed} | winner {winner} | "
            f"{len(replay.frames)} frames | "
            f"{len(replay.violations)} violations"
        )
        print(f"replay: {saved}")

    if args.strict and replay.violations:
        return 1
    return 0


def _open_replay_in_browser(path: Path) -> bool:
    try:
        return bool(webbrowser.open(path.resolve().as_uri()))
    except Exception:  # no browser on headless machines
        return False


def _export_viewer_outputs(
    replay,
    *,
    html_path: Path,
    gif_path: Path | None,
) -> tuple[Path, Path | None]:
    saved = save_standalone(replay, html_path)
    exported_gif = None if gif_path is None else render_gif(replay, gif_path)
    return saved, exported_gif


def _report_viewer_outputs(
    args: argparse.Namespace,
    replay,
    saved: Path,
    exported_gif: Path | None,
    opened: bool,
) -> None:
    if args.json:
        print(
            json.dumps(
                {
                    "path": str(saved),
                    "gif": None if exported_gif is None else str(exported_gif),
                    "opened": opened,
                    "replay": replay.to_dict(),
                },
                indent=2,
            )
        )
        return

    winner = replay.winner if replay.winner is not None else "draw"
    print(
        f"seed {replay.seed} | winner {winner} | "
        f"{len(replay.frames)} frames | "
        f"{len(replay.violations)} violations"
    )
    print(f"viewer: {saved}")
    if exported_gif is not None:
        print(f"gif: {exported_gif}")
    if opened:
        print("opened in your browser")
    elif args.no_open:
        print("browser not opened (--no-open)")
    else:
        print(f"could not open a browser; open this file: {saved}")


def _cmd_watch(args: argparse.Namespace) -> int:
    players = _match_args_to_players(args.first, args.second, args.names)
    _require_files(_paths(players))
    names = None if args.names is None else list(args.names)
    replay = record_match(
        args.seed,
        _paths(players),
        names=names,
        max_ticks=args.max_ticks,
        timeout_ms=args.timeout_ms,
        shift_interval=args.shift_interval,
    )

    saved, exported_gif = _export_viewer_outputs(
        replay,
        html_path=Path(args.out or f"replays/match-{args.seed}.html"),
        gif_path=args.gif,
    )
    opened = False if args.no_open else _open_replay_in_browser(saved)
    _report_viewer_outputs(args, replay, saved, exported_gif, opened)

    if args.strict and replay.violations:
        return 1
    return 0


def _cmd_spectate(args: argparse.Namespace) -> int:
    contenders = _expand_paths(args.contenders)
    _require_files(contenders)
    if args.seeds is not None:
        if args.seed is not None:
            raise ValueError(
                "use either --seed (one match) or --seeds (tournament), not both"
            )
        if args.names is not None:
            raise ValueError(
                "--names applies to a single match; pass --seeds only with contender names"
            )
        seeds = parse_seeds(args.seeds)
        tournament_mode = True
    else:
        if len(contenders) != 2:
            raise ValueError(
                "single-match spectating needs two contenders; "
                "pass --seeds to run a tournament"
            )
        if args.seed is None:
            raise ValueError(
                "--seed is required for a single match "
                "(or pass --seeds for a tournament)"
            )
        tournament_mode = False

    replay = None
    session: SpectatorSession | TournamentSpectatorSession
    try:
        if tournament_mode:
            tournament_session = TournamentSpectatorSession.record(
                contenders,
                seeds,
                max_ticks=args.max_ticks,
                timeout_ms=args.timeout_ms,
                shift_interval=args.shift_interval,
                tick_ms=args.tick_ms,
            )

            def announce(url: str) -> None:
                if not args.json:
                    print(f"spectating tournament: {url}")
                    print(
                        f"{tournament_session.total_matches} matches | "
                        f"{len(tournament_session.contenders)} contenders | "
                        f"seeds {_format_seeds(tournament_session.seeds)}"
                    )
                    if args.duration is not None:
                        print(f"stopping after {args.duration:g}s")
                    else:
                        print("press Ctrl+C to stop")

            result = serve_tournament_spectator(
                tournament_session,
                host=args.host,
                port=args.port,
                open_browser=not args.no_open,
                duration=args.duration,
                on_ready=announce,
            )
            result.update(
                {
                    "mode": "tournament",
                    "contenders": list(tournament_session.contenders),
                    "seeds": list(tournament_session.seeds),
                    "violations": sum(
                        len(match.replay.violations)
                        for match in tournament_session.matches
                    ),
                    "standings": tournament_session.standings(),
                }
            )
        else:
            players = _match_args_to_players(
                str(contenders[0]), str(contenders[1]), args.names
            )
            _require_files(_paths(players))
            names = None if args.names is None else list(args.names)
            replay = record_match(
                args.seed,
                _paths(players),
                names=names,
                max_ticks=args.max_ticks,
                timeout_ms=args.timeout_ms,
                shift_interval=args.shift_interval,
            )
            session = SpectatorSession(replay, tick_ms=args.tick_ms)

            def announce(url: str) -> None:
                if not args.json:
                    print(f"spectating: {url}")
                    if args.duration is not None:
                        print(f"stopping after {args.duration:g}s")
                    else:
                        print("press Ctrl+C to stop")

            result = serve_spectator(
                session,
                host=args.host,
                port=args.port,
                open_browser=not args.no_open,
                duration=args.duration,
                on_ready=announce,
            )
            result.update(
                {
                    "mode": "single",
                    "seed": replay.seed,
                    "winner": replay.winner,
                    "violations": len(replay.violations),
                }
            )
    except (SpectateError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if result["opened"]:
            print("opened in your browser")
        elif args.no_open:
            print("browser not opened (--no-open)")
        else:
            print(f"open this URL in your browser: {result['url']}")

    if args.strict and result["violations"]:
        return 1
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    replay = load_replay(args.replay)
    default_html = Path(args.replay).with_suffix(".html")
    saved, exported_gif = _export_viewer_outputs(
        replay,
        html_path=Path(args.out or default_html),
        gif_path=args.gif,
    )
    opened = False if args.no_open else _open_replay_in_browser(saved)
    _report_viewer_outputs(args, replay, saved, exported_gif, opened)
    return 0


def _cmd_highlights(args: argparse.Namespace) -> int:
    try:
        result = build_highlight_reel(
            args.report,
            out_dir=args.out_dir,
            top=args.top,
            sort=args.sort,
            gif=args.gif,
        )
    except (HighlightError, ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    opened = False
    if args.open:
        opened = _open_replay_in_browser(Path(result.gallery_path))

    if args.json:
        payload = result.to_dict()
        payload["opened"] = opened
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"highlights: {result.matches_considered} matches considered | "
        f"{len(result.entries)} selected ({result.sort})"
    )
    for entry in result.entries:
        winner = entry.winner if entry.winner is not None else "draw"
        stale = " | POLICY CHANGED SINCE REPORT" if entry.stale else ""
        score0 = entry.scores.get(entry.agent0, 0)
        score1 = entry.scores.get(entry.agent1, 0)
        print(
            f"  {entry.rank:02d}. seed {entry.seed} | {entry.agent0} "
            f"{score0}-{score1} {entry.agent1} | winner {winner} | "
            f"{entry.ticks} ticks{stale}"
        )
    print(f"gallery: {result.gallery_path}")
    if args.open:
        if opened:
            print("opened in your browser")
        else:
            print(
                "could not open a browser; open this file: " + result.gallery_path
            )
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    board = Leaderboard.load_or_new(args.path)
    if not board.entries:
        if args.json:
            print(
                json.dumps(
                    {
                        "configs": [],
                        "standings": {},
                        "ratings": {},
                        "robustness": [],
                    }
                )
            )
        else:
            print(f"no entries in {args.path}")
        return 0

    ratings = board.ratings()
    robustness = board.robustness()
    if args.config is not None:
        if args.config not in board.configs():
            raise ValueError(f"unknown config hash: {args.config}")
        groups = {args.config: board.standings(args.config)}
    else:
        groups = board.grouped_standings()

    if args.json:
        payload = {
            "configs": {
                fingerprint: board.configs()[fingerprint]
                for fingerprint in groups
            },
            "standings": {
                fingerprint: [standing.to_dict() for standing in standings]
                for fingerprint, standings in groups.items()
            },
            "ratings": {
                name: rating.to_dict() for name, rating in ratings.items()
            },
            "robustness": [record.to_dict() for record in robustness],
        }
        print(json.dumps(payload, indent=2))
        return 0

    for fingerprint, standings in groups.items():
        config = board.configs()[fingerprint]
        runs = max((standing.runs for standing in standings), default=0)
        print(
            f"config {fingerprint[:12]} | "
            f"seeds {_format_seeds(config.get('seeds', []))} | "
            f"max_ticks {config.get('max_ticks')} | "
            f"timeout {config.get('timeout_ms')}ms | runs {runs}"
        )
        rows = [
            [
                standing.name,
                str(standing.runs),
                str(standing.wins),
                str(standing.losses),
                str(standing.draws),
                f"{standing.win_rate:.0%}",
                f"{standing.avg_score:.1f}",
                f"{standing.avg_score_diff:+.1f}",
                f"{standing.elo:.0f}",
                str(standing.violations),
                f"{standing.clean_match_rate:.0%}",
                "yes" if standing.code_valid else "no",
            ]
            for standing in standings
        ]
        _print_table(
            [
                "name",
                "runs",
                "W",
                "L",
                "D",
                "win%",
                "avg",
                "diff",
                "elo",
                "viol",
                "clean%",
                "valid",
            ],
            rows,
        )
        print()

    if args.robustness:
        print("robustness (all runs)")
        rows = [
            [
                record.name,
                "yes" if record.code_valid else "no",
                f"{record.clean_match_rate:.0%}",
                str(record.violations),
                f"{record.violation_rate:.4f}",
                ", ".join(
                    f"{kind}:{count}"
                    for kind, count in sorted(record.violation_kinds.items())
                )
                or "-",
                (
                    "n/a"
                    if record.shift_delta is None
                    else f"{record.shift_delta:+.0%}"
                ),
                (
                    "n/a"
                    if record.shift_win_rate is None
                    else f"{record.shift_win_rate:.0%}"
                ),
                str(record.matches),
            ]
            for record in robustness
        ]
        _print_table(
            [
                "name",
                "valid",
                "clean%",
                "viol",
                "viol/tick",
                "kinds",
                "shift delta",
                "shift win%",
                "matches",
            ],
            rows,
        )
        print()

    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    plan = load_plan(args.plan)

    updates: dict = {}
    if args.seeds is not None:
        updates["seeds"] = tuple(parse_seeds(args.seeds))
    if args.max_ticks is not None:
        updates["max_ticks"] = args.max_ticks
    if args.timeout_ms is not None:
        updates["timeout_ms"] = args.timeout_ms
    if args.shift_interval is not None:
        updates["shift_interval"] = args.shift_interval
    if args.out_dir is not None:
        updates["out_dir"] = args.out_dir
    if args.no_smoke:
        updates["smoke"] = False
    if args.fail_fast:
        updates["continue_on_error"] = False
    if args.force:
        updates["force"] = True
    if updates:
        plan = replace(plan, **updates)

    try:
        result = run_evolution(
            plan,
            generations=args.generations,
            keep_top=args.keep_top,
            leaderboard_path=args.leaderboard,
            report_dir=args.report_dir,
            champion_path=args.champion,
            require_improvement=args.require_improvement,
        )
    except (GenerationError, PolicyValidationError, EvolutionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out is not None:
        saved = Path(args.out)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(
            json.dumps(result.to_dict(), indent=2),
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        for generation in result.generations:
            print(f"\nGeneration {generation.generation} | champion {generation.champion}")
            _print_report(generation.report)
            for revision in generation.revisions:
                status = revision.get("status", "revised")
                reason = revision.get("reason", "")
                suffix = f" ({reason})" if reason else ""
                if status == "rejected":
                    print(f"  rejected {revision['name']}{suffix}")
                else:
                    print(f"  revised {revision['name']}{suffix}")
            for failure in generation.failures:
                print(f"  FAILED  {failure['name']}: {failure['error']}")

        print(
            f"\nchampion {result.champion_name} "
            f"(generation {result.champion_generation})"
        )
        print(
            f"champion score {result.champion.avg_score:.1f} | "
            f"win rate {result.champion.win_rate:.0%} | "
            f"diff {result.champion.avg_score_diff:+.1f} | "
            f"violations {result.champion.violations}"
        )
        if args.out is not None:
            print(f"report: {args.out}")
        if result.champion_path is not None:
            print(f"champion policy: {result.champion_path}")
        if result.leaderboard is not None:
            print(f"leaderboard: {result.leaderboard}")

    if args.strict:
        dirty = any(
            record.violations
            for generation in result.generations
            for record in generation.report.matches
        )
        invalid = any(
            not stats.code_valid
            for generation in result.generations
            for stats in generation.report.stats.values()
        )
        if result.failures or dirty or invalid:
            return 1
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    if args.prompt_only:
        print(build_prompt(args.name, args.strategy))
        return 0

    if args.provider is not None and args.from_path is not None:
        raise GenerationError("use either --provider or --from, not both")

    source = None
    client = None
    if args.provider is not None:
        client = OpenAICompatibleClient.from_env(
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )
    elif args.from_path is not None:
        if str(args.from_path) == "-":
            source = sys.stdin.read()
        else:
            source = Path(args.from_path).read_text(encoding="utf-8-sig")
    else:
        if sys.stdin.isatty():
            raise GenerationError(
                "provide --from PATH, --from -, or --provider openai"
            )
        source = sys.stdin.read()

    try:
        result = generate_contender(
            args.name,
            strategy=args.strategy,
            source=source,
            client=client,
            out_dir=args.out_dir,
            force=args.force,
            seed=args.seed,
            opponent=args.opponent,
            max_ticks=args.max_ticks,
            timeout_ms=args.timeout_ms,
            shift_interval=args.shift_interval,
            run_smoke=not args.no_smoke,
            require_clean=args.require_clean,
        )
    except (GenerationError, PolicyValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"wrote {result.path}")
        if result.smoke is not None:
            smoke = result.smoke
            winner = smoke["winner"] if smoke["winner"] is not None else "draw"
            print(
                f"smoke: seed {smoke['seed']} vs {smoke['agent1']} -> "
                f"{winner} in {smoke['ticks']} ticks, "
                f"{len(smoke['violations'])} violations"
            )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    plan = load_plan(args.plan)

    updates: dict = {}
    if args.seeds is not None:
        updates["seeds"] = tuple(parse_seeds(args.seeds))
    if args.max_ticks is not None:
        updates["max_ticks"] = args.max_ticks
    if args.timeout_ms is not None:
        updates["timeout_ms"] = args.timeout_ms
    if args.shift_interval is not None:
        updates["shift_interval"] = args.shift_interval
    if args.no_smoke:
        updates["smoke"] = False
    if args.fail_fast:
        updates["continue_on_error"] = False
    if updates:
        plan = replace(plan, **updates)

    try:
        result = run_benchmark(plan, leaderboard_path=args.leaderboard)
    except (GenerationError, PolicyValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    saved: Path | None = None
    if args.out is not None:
        saved = Path(args.out)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(
            json.dumps(result.to_dict(), indent=2),
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        for item in result.generations:
            if item["status"] == "generated":
                smoke = item.get("smoke")
                detail = ""
                if smoke is not None:
                    detail = f" | smoke {len(smoke['violations'])} violations"
                print(f"generated {item['name']} -> {item['path']}{detail}")
            else:
                print(f"existing  {item['name']} -> {item['path']}")
        for failure in result.failures:
            print(f"FAILED    {failure['name']}: {failure['error']}")

        _print_report(result.report)
        if saved is not None:
            print(f"report: {saved}")
        if result.leaderboard is not None:
            print(f"leaderboard: {result.leaderboard}")

    if args.strict:
        dirty = any(record.violations for record in result.report.matches)
        invalid = any(
            not stats.code_valid for stats in result.report.stats.values()
        )
        if result.failures or dirty or invalid:
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arena",
        description="Run deterministic AI Sploit matches and tournaments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="statically check policy files")
    validate.add_argument("paths", nargs="+", type=Path)
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(func=_cmd_validate)

    run = subparsers.add_parser("run", help="play one match")
    run.add_argument("first", type=Path)
    run.add_argument("second", type=Path)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--names", nargs=2, metavar=("NAME0", "NAME1"))
    run.add_argument("--json", action="store_true")
    run.add_argument("--strict", action="store_true", help="exit 1 on any violation")
    _add_match_options(run)
    run.set_defaults(func=_cmd_run)

    tournament = subparsers.add_parser(
        "tournament", help="run a round-robin tournament"
    )
    tournament.add_argument("contenders", nargs="+", type=Path)
    tournament.add_argument("--seeds", default="1", help="e.g. 1-20,42")
    tournament.add_argument("--out", type=Path, help="write the report JSON here")
    tournament.add_argument(
        "--leaderboard",
        type=Path,
        help="append the run to this leaderboard file",
    )
    tournament.add_argument("--json", action="store_true")
    tournament.add_argument("--strict", action="store_true")
    tournament.add_argument(
        "--confidence", type=float, default=DEFAULT_CONFIDENCE
    )
    tournament.add_argument(
        "--bootstrap-iterations", type=_positive_int, default=DEFAULT_ITERATIONS
    )
    tournament.add_argument("--bootstrap-seed", type=int, default=1)
    tournament.add_argument("--score-margin", type=float, default=2.0)
    _add_match_options(tournament)
    tournament.set_defaults(func=_cmd_tournament)

    record = subparsers.add_parser("record", help="record a replay JSON")
    record.add_argument("first", type=Path)
    record.add_argument("second", type=Path)
    record.add_argument("--seed", type=int, required=True)
    record.add_argument("--names", nargs=2, metavar=("NAME0", "NAME1"))
    record.add_argument("--out", type=Path)
    record.add_argument("--json", action="store_true")
    record.add_argument("--strict", action="store_true")
    _add_match_options(record)
    record.set_defaults(func=_cmd_record)

    watch = subparsers.add_parser(
        "watch", help="record a match and open the animated replay"
    )
    watch.add_argument("first", type=Path)
    watch.add_argument("second", type=Path)
    watch.add_argument("--seed", type=int, required=True)
    watch.add_argument("--names", nargs=2, metavar=("NAME0", "NAME1"))
    watch.add_argument(
        "--out", type=Path, help="standalone HTML output (default replays/match-SEED.html)"
    )
    watch.add_argument("--gif", type=Path, help="also export an animated GIF")
    watch.add_argument("--no-open", action="store_true")
    watch.add_argument("--json", action="store_true")
    watch.add_argument("--strict", action="store_true")
    _add_match_options(watch)
    watch.set_defaults(func=_cmd_watch)

    view = subparsers.add_parser(
        "view", help="open an existing replay JSON in the browser"
    )
    view.add_argument("replay", type=Path)
    view.add_argument("--out", type=Path, help="standalone HTML output")
    view.add_argument("--gif", type=Path, help="also export an animated GIF")
    view.add_argument("--no-open", action="store_true")
    view.add_argument("--json", action="store_true")
    view.set_defaults(func=_cmd_view)

    spectate = subparsers.add_parser(
        "spectate",
        help="serve a live match or tournament viewer over a local web server",
    )
    spectate.add_argument(
        "contenders",
        nargs="+",
        type=Path,
        help="two policy files for one match, or 2+ with --seeds for a tournament",
    )
    spectate.add_argument("--seed", type=int, help="seed for a single match")
    spectate.add_argument(
        "--seeds",
        help="run a tournament with these seeds, e.g. 1-3 (plays both seats)",
    )
    spectate.add_argument("--names", nargs=2, metavar=("NAME0", "NAME1"))
    spectate.add_argument("--host", default=DEFAULT_HOST)
    spectate.add_argument(
        "--port",
        type=_nonnegative_int,
        default=DEFAULT_PORT,
        help="local port (0 picks a free port)",
    )
    spectate.add_argument(
        "--tick-ms",
        type=_positive_int,
        default=DEFAULT_TICK_MS,
        help="milliseconds between ticks at 1x speed",
    )
    spectate.add_argument(
        "--duration",
        type=_nonnegative_float,
        help="stop automatically after this many seconds",
    )
    spectate.add_argument("--no-open", action="store_true")
    spectate.add_argument("--json", action="store_true")
    spectate.add_argument("--strict", action="store_true")
    _add_match_options(spectate)
    spectate.set_defaults(func=_cmd_spectate)

    highlights = subparsers.add_parser(
        "highlights", help="export replay reels from a saved tournament report"
    )
    highlights.add_argument(
        "report",
        type=Path,
        help="tournament, benchmark, or evolution result JSON",
    )
    highlights.add_argument(
        "--out-dir",
        type=Path,
        default=Path("replays/highlights"),
        help="directory for gallery, standalone HTML, JSON, and GIF files",
    )
    highlights.add_argument(
        "--top",
        type=_nonnegative_int,
        default=5,
        help="number of matches to export (0 selects all)",
    )
    highlights.add_argument(
        "--sort",
        choices=SORT_CHOICES,
        default="closest",
        help="how to pick the most interesting matches",
    )
    highlights.add_argument(
        "--gif", action="store_true", help="also export an animated GIF per match"
    )
    highlights.add_argument(
        "--open", action="store_true", help="open the gallery in the browser"
    )
    highlights.add_argument("--json", action="store_true")
    highlights.set_defaults(func=_cmd_highlights)

    leaderboard = subparsers.add_parser(
        "leaderboard", help="show persisted standings, Elo, and robustness"
    )
    leaderboard.add_argument("path", nargs="?", default="leaderboard.json")
    leaderboard.add_argument("--config", help="only show this config hash")
    leaderboard.add_argument(
        "--robustness",
        action="store_true",
        help="also show clean-execution and rule-shift resilience across all runs",
    )
    leaderboard.add_argument("--json", action="store_true")
    leaderboard.set_defaults(func=_cmd_leaderboard)

    benchmark = subparsers.add_parser(
        "benchmark",
        help="generate or load a batch, then run a tournament",
    )
    benchmark.add_argument("plan", type=Path, help="benchmark plan JSON")
    benchmark.add_argument("--seeds", help="override plan seeds, e.g. 1-20")
    benchmark.add_argument("--max-ticks", type=_positive_int)
    benchmark.add_argument("--timeout-ms", type=_positive_int)
    benchmark.add_argument(
        "--shift-interval",
        type=_nonnegative_int,
        help="override plan rule-shift interval (0 disables shifts)",
    )
    benchmark.add_argument("--out", type=Path, help="write the full result JSON")
    benchmark.add_argument(
        "--leaderboard", type=Path, help="append the tournament to this file"
    )
    benchmark.add_argument("--no-smoke", action="store_true")
    benchmark.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop instead of isolating a failed contender",
    )
    benchmark.add_argument("--json", action="store_true")
    benchmark.add_argument("--strict", action="store_true")
    benchmark.set_defaults(func=_cmd_benchmark)

    evolve = subparsers.add_parser(
        "evolve",
        help="iteratively revise generated contenders from tournament feedback",
    )
    evolve.add_argument("plan", type=Path, help="benchmark plan JSON")
    evolve.add_argument("--generations", type=_positive_int, default=3)
    evolve.add_argument(
        "--keep-top",
        type=_nonnegative_int,
        default=1,
        help="number of current generated contenders left unchanged each round",
    )
    evolve.add_argument("--seeds", help="override plan seeds, e.g. 1-20")
    evolve.add_argument("--max-ticks", type=_positive_int)
    evolve.add_argument("--timeout-ms", type=_positive_int)
    evolve.add_argument(
        "--shift-interval",
        type=_nonnegative_int,
        help="override plan rule-shift interval (0 disables shifts)",
    )
    evolve.add_argument("--out-dir", type=Path, help="generated policy directory")
    evolve.add_argument("--report-dir", type=Path, help="per-generation JSON reports")
    evolve.add_argument("--out", type=Path, help="write full evolution JSON")
    evolve.add_argument("--champion", type=Path, help="write champion policy here")
    evolve.add_argument("--leaderboard", type=Path, help="append every generation")
    evolve.add_argument("--no-smoke", action="store_true")
    evolve.add_argument("--fail-fast", action="store_true")
    evolve.add_argument(
        "--require-improvement",
        action="store_true",
        help="replace contenders only when ranking strictly improves",
    )
    evolve.add_argument("--force", action="store_true", help="allow overwrites")
    evolve.add_argument("--json", action="store_true")
    evolve.add_argument("--strict", action="store_true")
    evolve.set_defaults(func=_cmd_evolve)

    generate = subparsers.add_parser(
        "generate", help="generate, validate, and install a contender"
    )
    generate.add_argument("name", help="file stem for contenders/<name>.py")
    generate.add_argument("--strategy", default="", help="strategy focus")
    generate.add_argument(
        "--from",
        dest="from_path",
        type=Path,
        help="policy file to install, or - for stdin",
    )
    generate.add_argument(
        "--provider",
        choices=list(PROVIDER_NAMES),
        help=(
            "call a built-in OpenAI-compatible provider preset "
            "(openai, gemini, groq, openrouter, or local ollama)"
        ),
    )
    generate.add_argument("--model", help="model id for --provider")
    generate.add_argument("--base-url", help="override the provider base URL")
    generate.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    generate.add_argument("--force", action="store_true")
    generate.add_argument("--seed", type=int, default=1)
    generate.add_argument("--opponent", type=Path, default=DEFAULT_OPPONENT)
    generate.add_argument("--max-ticks", type=_positive_int, default=60)
    generate.add_argument(
        "--timeout-ms", type=_positive_int, default=DEFAULT_TIMEOUT_MS
    )
    generate.add_argument(
        "--shift-interval",
        type=_nonnegative_int,
        default=0,
        help="ticks between rule shifts in the smoke match (0 disables shifts)",
    )
    generate.add_argument("--no-smoke", action="store_true")
    generate.add_argument(
        "--require-clean",
        action="store_true",
        help="reject the policy if the smoke match has any violation",
    )
    generate.add_argument(
        "--prompt-only", action="store_true", help="print the prompt and exit"
    )
    generate.add_argument("--json", action="store_true")
    generate.set_defaults(func=_cmd_generate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
