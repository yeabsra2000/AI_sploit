"""Tests for live tournament spectating."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from arena.tournament_spectate import (
    TournamentSpectatorSession,
    create_tournament_spectator_server,
    serve_tournament_spectator,
)
from arena.spectate import SpectateError

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).parents[1]
GATHER = FIXTURES / "gather_bot.py"
WAIT = FIXTURES / "wait_bot.py"
SLOW = FIXTURES / "slow_bot.py"
RANDOM = ROOT / "contenders" / "random_bot.py"
CONTENDERS = [GATHER, WAIT, RANDOM]

NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@pytest.fixture(scope="module")
def three_session() -> TournamentSpectatorSession:
    return TournamentSpectatorSession.record(
        CONTENDERS,
        [1, 2],
        max_ticks=2,
        tick_ms=60,
    )


def _get(url: str) -> tuple[int, bytes]:
    try:
        with NO_PROXY.open(url, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_records_full_round_robin_deterministically(
    three_session: TournamentSpectatorSession,
) -> None:
    session = three_session
    assert session.total_matches == 12
    assert session.total_frames == 36
    assert session.contenders == ("gather_bot", "wait_bot", "random_bot")
    assert session.seeds == (1, 2)

    overview = session.overview()
    assert overview["seeds"] == [1, 2]
    assert overview["contenders"] == ["gather_bot", "wait_bot", "random_bot"]
    assert overview["match_count"] == 12
    assert overview["max_ticks"] == 2
    assert overview["tick_ms"] == 60
    assert overview["shift_interval"] == 0

    order = [
        (match["seed"], match["contenders"][0], match["contenders"][1])
        for match in overview["matches"]
    ]
    assert order[:6] == [
        (1, "gather_bot", "wait_bot"),
        (1, "wait_bot", "gather_bot"),
        (1, "gather_bot", "random_bot"),
        (1, "random_bot", "gather_bot"),
        (1, "wait_bot", "random_bot"),
        (1, "random_bot", "wait_bot"),
    ]
    assert order[6:] == [(seed + 1, first, second) for seed, first, second in order[:6]]

    names = {match["contenders"][0] for match in overview["matches"]} | {
        match["contenders"][1] for match in overview["matches"]
    }
    assert names == {"gather_bot", "wait_bot", "random_bot"}

    again = TournamentSpectatorSession.record(
        CONTENDERS,
        [2, 1, 2],
        max_ticks=2,
        tick_ms=60,
    )
    assert again.overview() == overview
    assert again.match_replay(0) == session.match_replay(0)


def test_match_meta_frames_and_replay() -> None:
    session = TournamentSpectatorSession.record(
        CONTENDERS, [1], max_ticks=2, tick_ms=45
    )
    meta = session.match_meta(0)
    assert meta["match_index"] == 0
    assert meta["match_count"] == 6
    assert meta["seed"] == 1
    assert meta["contenders"] == ["gather_bot", "wait_bot"]
    assert meta["max_ticks"] == 2
    assert meta["tick_ms"] == 45
    assert meta["last_index"] == 2
    assert meta["total_frames"] == 3
    assert meta["winner"] in (None, "gather_bot", "wait_bot")
    assert set(meta["scores"]) == {"gather_bot", "wait_bot"}

    first = session.match_frame(0, 0)
    assert first["index"] == 0
    assert first["last_index"] == 2
    assert first["frame"]["tick"] == 0
    assert first["done"] is False

    last = session.match_frame(0, 2)
    assert last["index"] == 2
    assert last["frame"]["tick"] == 2
    assert last["done"] is True

    replay = session.match_replay(0)
    assert replay["version"] == 1
    assert replay["seed"] == 1
    assert replay["contenders"] == ["gather_bot", "wait_bot"]

    for bad in (-1, 6, True):
        with pytest.raises(SpectateError):
            session.match_meta(bad)
        with pytest.raises(SpectateError):
            session.match_frame(bad, 0)
    for bad_index in (-1, 3, True):
        with pytest.raises(SpectateError):
            session.match_frame(0, bad_index)


def test_standings_fill_in_match_by_match(
    three_session: TournamentSpectatorSession,
) -> None:
    session = three_session
    before = session.standings(-1)
    assert [row["name"] for row in before] == [
        "gather_bot",
        "random_bot",
        "wait_bot",
    ]
    assert all(row["matches"] == 0 for row in before)
    assert all(row["wins"] == 0 and row["score"] == 0 for row in before)

    after_first = session.standings(0)
    assert len(after_first) == 3
    assert sum(row["matches"] for row in after_first) == 2
    played = {
        row["name"]: row
        for row in after_first
        if row["name"] in {"gather_bot", "wait_bot"}
    }
    assert all(row["matches"] == 1 for row in played.values())
    assert sum(row["wins"] for row in played.values()) + sum(
        row["draws"] for row in played.values()
    ) == 1
    assert sum(row["losses"] for row in played.values()) + sum(
        row["draws"] for row in played.values()
    ) == 1

    final = session.standings()
    assert all(row["matches"] == 8 for row in final)
    assert all(
        row["wins"] + row["losses"] + row["draws"] == row["matches"]
        for row in final
    )
    assert sum(row["wins"] for row in final) == sum(
        row["losses"] for row in final
    )
    assert sum(row["matches"] for row in final) == 24
    expected_order = sorted(
        final,
        key=lambda row: (
            -row["wins"],
            -row["score_diff"],
            -row["score"],
            row["name"],
        ),
    )
    assert [row["name"] for row in final] == [
        row["name"] for row in expected_order
    ]

    for bad in (-2, 12, True):
        with pytest.raises(SpectateError):
            session.standings(bad)


def test_standings_attribute_violations_to_the_right_seat() -> None:
    session = TournamentSpectatorSession.record(
        [SLOW, WAIT],
        [1],
        max_ticks=1,
        timeout_ms=20,
    )
    rows = {row["name"]: row for row in session.standings()}
    assert rows["slow_bot"]["matches"] == 2
    assert rows["wait_bot"]["matches"] == 2
    assert rows["slow_bot"]["violations"] > 0
    assert rows["wait_bot"]["violations"] == 0


def test_rule_shifts_propagate_to_tournament_matches() -> None:
    session = TournamentSpectatorSession.record(
        [GATHER, WAIT],
        [2],
        max_ticks=2,
        shift_interval=1,
    )
    assert session.shift_interval == 1
    assert session.match_meta(0)["shift_interval"] == 1
    last = session.match_frame(0, 2)
    assert last["frame"]["active_rule"] == "gold_rush"
    assert last["frame"]["shift_interval"] == 1


def test_record_and_session_validation() -> None:
    with pytest.raises(SpectateError):
        TournamentSpectatorSession.record([GATHER], [1])
    with pytest.raises(SpectateError):
        TournamentSpectatorSession.record([GATHER, GATHER], [1])
    with pytest.raises(SpectateError):
        TournamentSpectatorSession.record([GATHER, WAIT], [])
    with pytest.raises(SpectateError):
        TournamentSpectatorSession.record([GATHER, WAIT], [1], max_ticks=0)
    with pytest.raises(SpectateError):
        TournamentSpectatorSession.record([GATHER, WAIT], [1], timeout_ms=True)
    with pytest.raises(SpectateError):
        TournamentSpectatorSession.record([GATHER, WAIT], [1], shift_interval=-1)
    with pytest.raises(SpectateError):
        TournamentSpectatorSession.record([GATHER, WAIT], [1], tick_ms=0)
    with pytest.raises(SpectateError):
        TournamentSpectatorSession(matches=(), contenders=("a", "b"), seeds=(1,))


def test_page_is_self_contained_and_supports_tournament_mode() -> None:
    html = TournamentSpectatorSession.record(
        [GATHER, WAIT], [1], max_ticks=1
    ).page_html()
    assert "AI Sploit" in html
    assert "<canvas" in html
    assert "/api/tournament" in html
    assert "/api/standings" in html
    assert "/api/match/" in html
    assert "Live Tournament" in html
    assert "http://" not in html
    assert "https://" not in html


def test_http_server_serves_tournament_endpoints() -> None:
    session = TournamentSpectatorSession.record(
        CONTENDERS, [1], max_ticks=2, tick_ms=40
    )
    server = create_tournament_spectator_server(session, port=0)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, body = _get(base + "/")
        assert status == 200
        assert b"Live Tournament" in body

        status, body = _get(base + "/api/tournament")
        assert status == 200
        overview = json.loads(body)
        assert overview["match_count"] == 6
        assert overview["tick_ms"] == 40

        status, body = _get(base + "/api/match/0/meta")
        assert status == 200
        assert json.loads(body)["match_index"] == 0

        status, body = _get(base + "/api/match/0/frame?index=1")
        assert status == 200
        payload = json.loads(body)
        assert payload["frame"]["tick"] == 1
        assert payload["index"] == 1

        status, body = _get(base + "/api/match/0/replay")
        assert status == 200
        assert json.loads(body)["version"] == 1

        status, body = _get(base + "/api/standings?through=-1")
        assert status == 200
        assert all(row["matches"] == 0 for row in json.loads(body)["standings"])

        status, body = _get(base + "/api/standings?through=5")
        assert status == 200
        final = json.loads(body)
        assert final["through"] == 5
        assert all(row["matches"] == 4 for row in final["standings"])

        status, body = _get(base + "/api/standings")
        assert status == 200
        assert json.loads(body)["through"] == 5

        for path in (
            "/api/standings?through=6",
            "/api/standings?through=nope",
            "/api/match/nope/meta",
            "/api/match/0/frame?index=nope",
        ):
            status, _ = _get(base + path)
            assert status == 400, path

        for path in (
            "/api/match/99/meta",
            "/api/match/0/frame?index=99",
            "/api/match/0/unknown",
            "/api/match/0/frame/extra",
            "/missing",
        ):
            status, _ = _get(base + path)
            assert status == 404, path
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_serve_tournament_spectator_reports_summary_and_stops() -> None:
    session = TournamentSpectatorSession.record(
        [GATHER, WAIT], [1], max_ticks=2
    )
    seen: list[str] = []
    result = serve_tournament_spectator(
        session,
        port=0,
        duration=0.05,
        open_browser=False,
        on_ready=seen.append,
    )

    assert seen and seen[0].startswith("http://127.0.0.1:")
    assert result["url"] == seen[0]
    assert result["matches"] == 2
    assert result["frames"] == 6
    assert result["opened"] is False

    with pytest.raises(SpectateError):
        serve_tournament_spectator(session, port=0, duration=-1)
