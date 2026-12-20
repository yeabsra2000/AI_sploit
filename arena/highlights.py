"""Build highlight reels from saved tournament reports.

A highlight reel selects the most interesting matches of a report, replays
them deterministically with the same seeds and policies, and writes a
standalone auto-playing HTML page (plus optional GIF) for each match along
with a gallery page linking them together.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence

from runner import DEFAULT_STARTUP_TIMEOUT, DEFAULT_TIMEOUT_MS
from viewer import (
    record_match,
    render_gif,
    save_replay,
    save_standalone,
)

SORT_CHOICES = ("closest", "high", "upsets", "chronological")

_REASON_BY_SORT = {
    "closest": "closest score",
    "high": "highest combined score",
    "upsets": "upset by win rate",
    "chronological": "report order",
}


class HighlightError(ValueError):
    """Raised when a highlight reel cannot be built."""


@dataclass(frozen=True)
class HighlightEntry:
    rank: int
    seed: int
    agent0: str
    agent1: str
    winner: str | None
    ticks: int
    scores: dict[str, int]
    reason: str
    stale: bool
    replay_path: str
    viewer_path: str
    gif_path: str | None = None

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "seed": self.seed,
            "agent0": self.agent0,
            "agent1": self.agent1,
            "winner": self.winner,
            "ticks": self.ticks,
            "scores": dict(self.scores),
            "reason": self.reason,
            "stale": self.stale,
            "replay_path": self.replay_path,
            "viewer_path": self.viewer_path,
            "gif_path": self.gif_path,
        }


@dataclass(frozen=True)
class HighlightResult:
    source: str
    out_dir: str
    sort: str
    matches_considered: int
    entries: tuple[HighlightEntry, ...]
    gallery_path: str

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "out_dir": self.out_dir,
            "sort": self.sort,
            "matches_considered": self.matches_considered,
            "entries": [entry.to_dict() for entry in self.entries],
            "gallery_path": self.gallery_path,
        }


def _load_json(path: str | os.PathLike[str]) -> dict:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise HighlightError(f"report not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise HighlightError(f"report is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise HighlightError("report must be a JSON object")
    return data


def _looks_like_report(value: object) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("matches"), list)
        and isinstance(value.get("stats"), dict)
    )


def extract_tournament_report(data: Mapping[str, Any]) -> dict:
    """Return the tournament report embedded in a report/benchmark/evolution JSON."""
    if _looks_like_report(data):
        return dict(data)

    report = data.get("report")
    if _looks_like_report(report):
        return dict(report)

    generations = data.get("generations")
    if isinstance(generations, list) and generations:
        last = generations[-1]
        if isinstance(last, dict) and _looks_like_report(last.get("report")):
            return dict(last["report"])

    raise HighlightError(
        "no tournament report found (expected matches/stats, report, or generations)"
    )


def _match_scores(match: Mapping[str, Any]) -> tuple[int, int]:
    agent0 = str(match.get("agent0", ""))
    agent1 = str(match.get("agent1", ""))
    scores = match.get("scores")
    if not isinstance(scores, dict) or agent0 not in scores or agent1 not in scores:
        raise HighlightError("match record is missing contender scores")
    try:
        return int(scores[agent0]), int(scores[agent1])
    except (TypeError, ValueError) as exc:
        raise HighlightError("match scores must be integers") from exc


def _win_rate(stats: Mapping[str, Any], name: str) -> float | None:
    entry = stats.get(name)
    if not isinstance(entry, dict):
        return None
    value = entry.get("win_rate")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _base_key(match: Mapping[str, Any]) -> tuple[int, str, str, int]:
    return (
        int(match.get("seed", 0)),
        str(match.get("agent0", "")),
        str(match.get("agent1", "")),
        int(match.get("ticks", 0)),
    )


def select_matches(
    matches: Sequence[Mapping[str, Any]],
    stats: Mapping[str, Any] | None = None,
    *,
    top: int = 5,
    sort: str = "closest",
) -> list[dict]:
    """Select at most ``top`` matches (0 means all) in the requested order."""
    if sort not in SORT_CHOICES:
        raise HighlightError(
            f"unknown highlight sort {sort!r}; choose from {', '.join(SORT_CHOICES)}"
        )
    if isinstance(top, bool) or not isinstance(top, int) or top < 0:
        raise HighlightError("top must be a non-negative integer")

    normalized = [dict(match) for match in matches]
    stats = stats or {}

    if sort == "chronological":
        ranked = normalized
    elif sort == "closest":
        def closest_key(match: Mapping[str, Any]) -> tuple:
            score0, score1 = _match_scores(match)
            return (
                abs(score0 - score1),
                -(score0 + score1),
                -int(match.get("ticks", 0)),
                *_base_key(match),
            )

        ranked = sorted(normalized, key=closest_key)
    elif sort == "high":
        def high_key(match: Mapping[str, Any]) -> tuple:
            score0, score1 = _match_scores(match)
            return (
                -(score0 + score1),
                abs(score0 - score1),
                -int(match.get("ticks", 0)),
                *_base_key(match),
            )

        ranked = sorted(normalized, key=high_key)
    else:  # upsets
        upsets: list[tuple[tuple, dict]] = []
        for match in normalized:
            winner = match.get("winner")
            agent0 = str(match.get("agent0", ""))
            agent1 = str(match.get("agent1", ""))
            if winner not in (agent0, agent1):
                continue
            loser = agent1 if winner == agent0 else agent0
            winner_rate = _win_rate(stats, winner)
            loser_rate = _win_rate(stats, loser)
            if winner_rate is None or loser_rate is None:
                continue
            if winner_rate >= loser_rate:
                continue
            score0, score1 = _match_scores(match)
            key = (
                -(loser_rate - winner_rate),
                abs(score0 - score1),
                -int(match.get("ticks", 0)),
                *_base_key(match),
            )
            upsets.append((key, match))
        ranked = [match for _, match in sorted(upsets, key=lambda pair: pair[0])]

    if top == 0:
        return ranked
    return ranked[:top]


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned or "contender"


def _resolve_policy_path(raw: object, report_path: Path) -> Path:
    if not isinstance(raw, str) or not raw:
        raise HighlightError("report stats entry is missing a policy path")
    path = Path(raw)
    if path.is_file():
        return path
    relative = report_path.parent / path
    if relative.is_file():
        return relative
    raise HighlightError(f"policy file not found: {raw}")


def _replay_outcome(replay: Any, names: tuple[str, str]) -> tuple[dict[str, int], str | None, int]:
    last = replay.frames[-1]
    scores = {
        names[int(agent["id"])]: int(agent["score"])
        for agent in last.get("agents", [])
        if int(agent.get("id", -1)) in (0, 1)
    }
    return scores, replay.winner, int(last.get("tick", 0))


def build_gallery_html(
    entries: Sequence[HighlightEntry],
    *,
    source: str,
    sort: str,
    matches_considered: int,
) -> str:
    """Render the highlight gallery page linking every exported replay."""
    cards: list[str] = []
    for entry in entries:
        winner = escape(entry.winner) if entry.winner else "Draw"
        score0 = entry.scores.get(entry.agent0, 0)
        score1 = entry.scores.get(entry.agent1, 0)
        links = [
            f'<a class="watch" href="{escape(Path(entry.viewer_path).name)}">Watch replay</a>'
        ]
        if entry.gif_path:
            links.append(
                f'<a href="{escape(Path(entry.gif_path).name)}">GIF</a>'
            )
        links.append(
            f'<a href="{escape(Path(entry.replay_path).name)}">JSON</a>'
        )
        stale = (
            '<span class="stale">policy changed since report</span>'
            if entry.stale
            else ""
        )
        cards.append(
            '<article class="card">'
            f'<div class="rank">#{entry.rank:02d}</div>'
            f'<h2>{escape(entry.agent0)} <span class="score">{score0}</span>'
            f' <span class="vs">vs</span> '
            f'<span class="score">{score1}</span> {escape(entry.agent1)}</h2>'
            f'<p class="meta">seed {entry.seed} &middot; {entry.ticks} ticks &middot; '
            f'winner: <b>{winner}</b> &middot; {escape(entry.reason)}</p>'
            f'{stale}'
            f'<div class="links">{"".join(links)}</div>'
            '</article>'
        )

    if not cards:
        cards.append(
            '<p class="empty">No matches matched this highlight selection.</p>'
        )

    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>AI Sploit Highlight Reel</title>\n"
        "<style>\n"
        ":root { color-scheme: dark; }\n"
        "body { margin: 0; padding: 32px; background: #060b16; color: #e5edf9; "
        'font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif; }\n'
        "header { max-width: 920px; margin: 0 auto 24px; }\n"
        "h1 { margin: 0 0 8px; font-size: 26px; letter-spacing: 0.03em; }\n"
        "h1 span { color: #38bdf8; }\n"
        ".sub { color: #8ea3c0; font-size: 13px; }\n"
        "main { max-width: 920px; margin: 0 auto; display: grid; gap: 14px; }\n"
        ".card { background: #0d1628; border: 1px solid #22314d; "
        "border-radius: 12px; padding: 16px 18px; }\n"
        ".rank { color: #38bdf8; font-size: 12px; font-weight: 700; "
        "letter-spacing: 0.08em; }\n"
        "h2 { margin: 6px 0 8px; font-size: 18px; }\n"
        ".score { color: #34d399; }\n"
        ".vs { color: #8ea3c0; font-weight: 500; font-size: 14px; }\n"
        ".meta { margin: 0 0 12px; color: #8ea3c0; font-size: 13px; }\n"
        ".links { display: flex; gap: 10px; flex-wrap: wrap; }\n"
        ".links a { color: #e5edf9; text-decoration: none; border: 1px solid #22314d; "
        "border-radius: 8px; padding: 7px 12px; font-size: 13px; }\n"
        ".links a.watch { background: #38bdf8; color: #04121f; font-weight: 700; "
        "border-color: #38bdf8; }\n"
        ".stale { display: inline-block; margin-bottom: 10px; color: #fbbf24; "
        "font-size: 12px; }\n"
        ".empty { color: #8ea3c0; }\n"
        "</style>\n</head>\n<body>\n"
        "<header>\n"
        '<h1>AI <span>SPLOIT</span> &middot; Highlight Reel</h1>\n'
        f'<div class="sub">{matches_considered} matches considered &middot; '
        f'sorted by {escape(sort)} &middot; source: {escape(source)}</div>\n'
        "</header>\n"
        f'<main>\n{"".join(cards)}\n</main>\n'
        "</body>\n</html>\n"
    )


def build_highlight_reel(
    report_path: str | os.PathLike[str],
    *,
    out_dir: str | os.PathLike[str],
    top: int = 5,
    sort: str = "closest",
    gif: bool = False,
    cell: int = 24,
    delay_ms: int = 160,
) -> HighlightResult:
    """Select matches from a saved report and export replay viewers for them."""
    source_path = Path(report_path)
    data = _load_json(source_path)
    report = extract_tournament_report(data)

    matches = report["matches"]
    stats = report["stats"]
    selected = select_matches(matches, stats, top=top, sort=sort)
    max_ticks = int(report.get("max_ticks", 200))
    timeout_ms = int(report.get("timeout_ms", DEFAULT_TIMEOUT_MS))
    shift_interval = int(report.get("shift_interval", 0))

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)

    entries: list[HighlightEntry] = []
    for rank, match in enumerate(selected, start=1):
        seed = int(match["seed"])
        agent0 = str(match["agent0"])
        agent1 = str(match["agent1"])
        score0, score1 = _match_scores(match)
        recorded_scores = {agent0: score0, agent1: score1}
        recorded_winner = match.get("winner")
        recorded_ticks = int(match.get("ticks", 0))

        stats0 = stats.get(agent0)
        stats1 = stats.get(agent1)
        if not isinstance(stats0, dict) or not isinstance(stats1, dict):
            raise HighlightError(f"report stats missing contender: {agent0} or {agent1}")
        path0 = _resolve_policy_path(stats0.get("path"), source_path)
        path1 = _resolve_policy_path(stats1.get("path"), source_path)

        replay = record_match(
            seed,
            [path0, path1],
            names=(agent0, agent1),
            max_ticks=max_ticks,
            timeout_ms=timeout_ms,
            startup_timeout=DEFAULT_STARTUP_TIMEOUT,
            shift_interval=shift_interval,
        )
        replay_scores, replay_winner, replay_tick = _replay_outcome(
            replay, (agent0, agent1)
        )
        stale = (
            replay_scores != recorded_scores
            or replay_winner != recorded_winner
            or replay_tick != recorded_ticks
        )

        stem = f"{rank:02d}-seed{seed}-{_slug(agent0)}-vs-{_slug(agent1)}"
        replay_path = save_replay(replay, destination / f"{stem}.json")
        viewer_path = save_standalone(replay, destination / f"{stem}.html")
        gif_path = (
            render_gif(replay, destination / f"{stem}.gif", cell=cell, delay_ms=delay_ms)
            if gif
            else None
        )

        entries.append(
            HighlightEntry(
                rank=rank,
                seed=seed,
                agent0=agent0,
                agent1=agent1,
                winner=recorded_winner,
                ticks=recorded_ticks,
                scores=recorded_scores,
                reason=_REASON_BY_SORT[sort],
                stale=stale,
                replay_path=str(replay_path),
                viewer_path=str(viewer_path),
                gif_path=None if gif_path is None else str(gif_path),
            )
        )

    gallery_path = destination / "index.html"
    gallery_path.write_text(
        build_gallery_html(
            entries,
            source=source_path.name,
            sort=sort,
            matches_considered=len(matches),
        ),
        encoding="utf-8",
    )

    return HighlightResult(
        source=str(source_path),
        out_dir=str(destination),
        sort=sort,
        matches_considered=len(matches),
        entries=tuple(entries),
        gallery_path=str(gallery_path),
    )
