"""Live local web spectating for a small tournament.

The tournament is recorded deterministically first (every pair plays both
seats for every seed), then a local HTTP server lets the browser walk through
the matches one at a time. Standings are derived from the matches that have
finished in the viewing order, so the table fills in as the tournament plays.

Endpoints:
- ``GET /``                          self-contained tournament viewer
- ``GET /api/tournament``            overview and match queue
- ``GET /api/match/<n>/meta``        metadata for match ``n``
- ``GET /api/match/<n>/frame?index=N`` one frame of match ``n``
- ``GET /api/match/<n>/replay``      full replay JSON for match ``n``
- ``GET /api/standings?through=N``   standings after matches ``0..N``
"""

from __future__ import annotations

import json
import os
import threading
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import parse_qs, urlparse

from eval import Contender
from runner import DEFAULT_STARTUP_TIMEOUT, DEFAULT_TIMEOUT_MS
from viewer import Replay, record_match

from .spectate import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_TICK_MS,
    SPECTATE_HTML,
    SpectateError,
)

DEFAULT_MAX_TICKS = 200


@dataclass(frozen=True)
class TournamentMatch:
    """One recorded match in the tournament queue."""

    index: int
    seed: int
    agent0: str
    agent1: str
    replay: Replay

    @property
    def last_index(self) -> int:
        return len(self.replay.frames) - 1

    @property
    def ticks(self) -> int:
        return int(self.replay.frames[-1].get("tick", 0))

    @property
    def winner_id(self) -> int | None:
        return self.replay.frames[-1].get("winner")

    @property
    def scores(self) -> dict[str, int]:
        last = self.replay.frames[-1]
        scores: dict[str, int] = {}
        for agent in last.get("agents", []):
            agent_id = int(agent["id"])
            if 0 <= agent_id < len(self.replay.contenders):
                scores[self.replay.contenders[agent_id]] = int(agent["score"])
        for name in self.replay.contenders:
            scores.setdefault(name, 0)
        return scores

    def summary(self) -> dict:
        return {
            "index": self.index,
            "seed": self.seed,
            "contenders": [self.agent0, self.agent1],
            "winner": self.replay.winner,
            "winner_id": self.winner_id,
            "scores": self.scores,
            "ticks": self.ticks,
            "violations": len(self.replay.violations),
        }


def _normalize_contenders(
    contenders: Sequence[Contender | str | os.PathLike[str]],
) -> list[Contender]:
    normalized: list[Contender] = []
    seen: set[str] = set()
    for item in contenders:
        if isinstance(item, Contender):
            name = item.name
            path = item.path
        else:
            path = Path(item)
            name = path.stem
        if not name:
            raise SpectateError("contender name must not be empty")
        if name in seen:
            raise SpectateError(f"duplicate contender name: {name!r}")
        seen.add(name)
        normalized.append(Contender(name=name, path=path))

    if len(normalized) < 2:
        raise SpectateError("a tournament needs at least two contenders")
    return normalized


def _normalize_seeds(seeds: Sequence[int]) -> list[int]:
    normalized = sorted({int(seed) for seed in seeds})
    if not normalized:
        raise SpectateError("a tournament needs at least one seed")
    return normalized


@dataclass
class TournamentSpectatorSession:
    """Serve a recorded tournament match by match, with incremental standings."""

    matches: tuple[TournamentMatch, ...]
    contenders: tuple[str, ...]
    seeds: tuple[int, ...]
    max_ticks: int = DEFAULT_MAX_TICKS
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    shift_interval: int = 0
    tick_ms: int = DEFAULT_TICK_MS

    def __post_init__(self) -> None:
        if (
            isinstance(self.tick_ms, bool)
            or not isinstance(self.tick_ms, int)
            or self.tick_ms <= 0
        ):
            raise SpectateError("tick_ms must be a positive integer")
        if not self.matches:
            raise SpectateError("tournament has no matches")
        if len(self.contenders) < 2:
            raise SpectateError("a tournament needs at least two contenders")
        if not self.seeds:
            raise SpectateError("a tournament needs at least one seed")
        for match in self.matches:
            if not match.replay.frames:
                raise SpectateError("replay has no frames")

    @classmethod
    def record(
        cls,
        contenders: Sequence[Contender | str | os.PathLike[str]],
        seeds: Sequence[int],
        *,
        max_ticks: int = DEFAULT_MAX_TICKS,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        shift_interval: int = 0,
        tick_ms: int = DEFAULT_TICK_MS,
        progress: Callable[[int, int, TournamentMatch], None] | None = None,
    ) -> "TournamentSpectatorSession":
        """Record the full round-robin queue deterministically."""
        if isinstance(max_ticks, bool) or not isinstance(max_ticks, int) or max_ticks <= 0:
            raise SpectateError("max_ticks must be a positive integer")
        if (
            isinstance(timeout_ms, bool)
            or not isinstance(timeout_ms, int)
            or timeout_ms <= 0
        ):
            raise SpectateError("timeout_ms must be a positive integer")
        if startup_timeout <= 0:
            raise SpectateError("startup_timeout must be positive")
        if (
            isinstance(shift_interval, bool)
            or not isinstance(shift_interval, int)
            or shift_interval < 0
        ):
            raise SpectateError("shift_interval must not be negative")
        if isinstance(tick_ms, bool) or not isinstance(tick_ms, int) or tick_ms <= 0:
            raise SpectateError("tick_ms must be a positive integer")

        players = _normalize_contenders(contenders)
        seed_list = _normalize_seeds(seeds)
        pairings = list(combinations(players, 2))
        total = len(pairings) * len(seed_list) * 2
        matches: list[TournamentMatch] = []

        for seed in seed_list:
            for left, right in pairings:
                for first, second in ((left, right), (right, left)):
                    replay = record_match(
                        seed,
                        [first.path, second.path],
                        names=(first.name, second.name),
                        max_ticks=max_ticks,
                        timeout_ms=timeout_ms,
                        startup_timeout=startup_timeout,
                        shift_interval=shift_interval,
                    )
                    match = TournamentMatch(
                        index=len(matches),
                        seed=seed,
                        agent0=first.name,
                        agent1=second.name,
                        replay=replay,
                    )
                    matches.append(match)
                    if progress is not None:
                        progress(len(matches), total, match)

        return cls(
            matches=tuple(matches),
            contenders=tuple(player.name for player in players),
            seeds=tuple(seed_list),
            max_ticks=max_ticks,
            timeout_ms=timeout_ms,
            shift_interval=shift_interval,
            tick_ms=tick_ms,
        )

    @property
    def total_matches(self) -> int:
        return len(self.matches)

    @property
    def total_frames(self) -> int:
        return sum(len(match.replay.frames) for match in self.matches)

    def _match(self, match_index: int) -> TournamentMatch:
        if isinstance(match_index, bool) or not isinstance(match_index, int):
            raise SpectateError("match index must be an integer")
        if match_index < 0 or match_index >= self.total_matches:
            raise SpectateError(
                f"match index {match_index} is outside 0..{self.total_matches - 1}"
            )
        return self.matches[match_index]

    def match_meta(self, match_index: int) -> dict:
        match = self._match(match_index)
        return {
            "match_index": match.index,
            "match_count": self.total_matches,
            "seed": match.replay.seed,
            "max_ticks": match.replay.max_ticks,
            "width": match.replay.width,
            "height": match.replay.height,
            "shift_interval": match.replay.shift_interval,
            "contenders": list(match.replay.contenders),
            "total_frames": len(match.replay.frames),
            "last_index": match.last_index,
            "tick_ms": self.tick_ms,
            "winner": match.replay.winner,
            "winner_id": match.winner_id,
            "violations": len(match.replay.violations),
            "ticks": match.ticks,
            "scores": match.scores,
        }

    def match_frame(self, match_index: int, index: int) -> dict:
        match = self._match(match_index)
        if isinstance(index, bool) or not isinstance(index, int):
            raise SpectateError("frame index must be an integer")
        if index < 0 or index > match.last_index:
            raise SpectateError(
                f"frame index {index} is outside 0..{match.last_index}"
            )
        frame = dict(match.replay.frames[index])
        return {
            "index": index,
            "last_index": match.last_index,
            "frame": frame,
            "done": bool(frame.get("done")),
        }

    def match_replay(self, match_index: int) -> dict:
        return self._match(match_index).replay.to_dict()

    def overview(self) -> dict:
        return {
            "seeds": list(self.seeds),
            "contenders": list(self.contenders),
            "max_ticks": self.max_ticks,
            "timeout_ms": self.timeout_ms,
            "shift_interval": self.shift_interval,
            "tick_ms": self.tick_ms,
            "match_count": self.total_matches,
            "total_frames": self.total_frames,
            "matches": [match.summary() for match in self.matches],
        }

    def standings(self, through: int | None = None) -> list[dict]:
        """Standings after matches ``0..through`` (inclusive)."""
        if through is None:
            through = self.total_matches - 1
        if isinstance(through, bool) or not isinstance(through, int):
            raise SpectateError("through must be an integer")
        if through < -1 or through >= self.total_matches:
            raise SpectateError(
                f"through {through} is outside -1..{self.total_matches - 1}"
            )

        buckets = {
            name: {
                "matches": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "score": 0,
                "score_diff": 0,
                "violations": 0,
            }
            for name in self.contenders
        }

        for match in self.matches[: through + 1]:
            replay = match.replay
            name0, name1 = replay.contenders
            scores = match.scores
            winner = replay.winner
            violations0 = sum(
                1 for violation in replay.violations if violation.get("agent_id") == 0
            )
            violations1 = sum(
                1 for violation in replay.violations if violation.get("agent_id") == 1
            )
            seats = (
                (name0, scores[name0], scores[name1], violations0),
                (name1, scores[name1], scores[name0], violations1),
            )
            for name, own_score, opponent_score, violations in seats:
                bucket = buckets.setdefault(
                    name,
                    {
                        "matches": 0,
                        "wins": 0,
                        "losses": 0,
                        "draws": 0,
                        "score": 0,
                        "score_diff": 0,
                        "violations": 0,
                    },
                )
                bucket["matches"] += 1
                bucket["score"] += own_score
                bucket["score_diff"] += own_score - opponent_score
                bucket["violations"] += violations
                if winner is None:
                    bucket["draws"] += 1
                elif winner == name:
                    bucket["wins"] += 1
                else:
                    bucket["losses"] += 1

        rows = []
        for name, bucket in buckets.items():
            matches = bucket["matches"]
            rows.append(
                {
                    "name": name,
                    "matches": matches,
                    "wins": bucket["wins"],
                    "losses": bucket["losses"],
                    "draws": bucket["draws"],
                    "score": bucket["score"],
                    "score_diff": bucket["score_diff"],
                    "win_rate": bucket["wins"] / matches if matches else 0.0,
                    "violations": bucket["violations"],
                }
            )
        rows.sort(
            key=lambda row: (
                -row["wins"],
                -row["score_diff"],
                -row["score"],
                row["name"],
            )
        )
        return rows

    def page_html(self) -> str:
        return SPECTATE_HTML


def _display_host(host: str) -> str:
    return "127.0.0.1" if host in ("0.0.0.0", "::") else host


def create_tournament_spectator_server(
    session: TournamentSpectatorSession,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Create (but do not start) the tournament HTTP server for ``session``."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(
                    200,
                    session.page_html().encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return
            if parsed.path == "/api/tournament":
                self._send_json(200, session.overview())
                return
            if parsed.path == "/api/standings":
                raw = parse_qs(parsed.query).get(
                    "through", [str(session.total_matches - 1)]
                )
                try:
                    through = int(raw[0])
                except (TypeError, ValueError):
                    self._send_json(400, {"error": "through must be an integer"})
                    return
                try:
                    rows = session.standings(through)
                except SpectateError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, {"through": through, "standings": rows})
                return
            if parsed.path.startswith("/api/match/"):
                parts = parsed.path.strip("/").split("/")
                if len(parts) != 4:
                    self._send_json(404, {"error": "not found"})
                    return
                try:
                    match_index = int(parts[2])
                except ValueError:
                    self._send_json(400, {"error": "match index must be an integer"})
                    return
                action = parts[3]
                if action == "meta":
                    try:
                        payload = session.match_meta(match_index)
                    except SpectateError as exc:
                        self._send_json(404, {"error": str(exc)})
                        return
                    self._send_json(200, payload)
                    return
                if action == "replay":
                    try:
                        payload = session.match_replay(match_index)
                    except SpectateError as exc:
                        self._send_json(404, {"error": str(exc)})
                        return
                    self._send_json(200, payload)
                    return
                if action == "frame":
                    values = parse_qs(parsed.query).get("index", ["0"])
                    try:
                        index = int(values[0])
                    except (TypeError, ValueError):
                        self._send_json(400, {"error": "index must be an integer"})
                        return
                    try:
                        payload = session.match_frame(match_index, index)
                    except SpectateError as exc:
                        self._send_json(404, {"error": str(exc)})
                        return
                    self._send_json(200, payload)
                    return
            self._send_json(404, {"error": "not found"})

        def log_message(self, format: str, *args: object) -> None:
            return

    try:
        return ThreadingHTTPServer((host, int(port)), Handler)
    except OSError as exc:
        raise SpectateError(f"could not bind {host}:{port}: {exc}") from exc


def serve_tournament_spectator(
    session: TournamentSpectatorSession,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser: bool = False,
    duration: float | None = None,
    on_ready: Callable[[str], None] | None = None,
) -> dict:
    """Serve a tournament queue until interrupted or ``duration`` elapses."""
    if duration is not None and duration < 0:
        raise SpectateError("duration must not be negative")

    server = create_tournament_spectator_server(session, host=host, port=port)
    actual_port = int(server.server_address[1])
    url = f"http://{_display_host(host)}:{actual_port}/"
    timer: threading.Timer | None = None
    opened = False

    try:
        if on_ready is not None:
            on_ready(url)
        if open_browser:
            try:
                opened = bool(webbrowser.open(url))
            except Exception:  # no browser on headless machines
                opened = False
        if duration is not None:
            timer = threading.Timer(duration, server.shutdown)
            timer.daemon = True
            timer.start()
        try:
            server.serve_forever(poll_interval=0.05)
        except KeyboardInterrupt:
            pass
    finally:
        if timer is not None:
            timer.cancel()
        server.server_close()

    return {
        "url": url,
        "host": host,
        "port": actual_port,
        "opened": opened,
        "matches": session.total_matches,
        "frames": session.total_frames,
    }


__all__ = [
    "TournamentMatch",
    "TournamentSpectatorSession",
    "create_tournament_spectator_server",
    "serve_tournament_spectator",
]
