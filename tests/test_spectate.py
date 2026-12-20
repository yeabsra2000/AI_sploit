"""Tests for the live local web spectator."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from arena.spectate import (
    SpectateError,
    SpectatorSession,
    create_spectator_server,
    serve_spectator,
)
from viewer import record_match

FIXTURES = Path(__file__).parent / "fixtures"
GATHER = FIXTURES / "gather_bot.py"
WAIT = FIXTURES / "wait_bot.py"

NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _session() -> SpectatorSession:
    replay = record_match(2, [GATHER, WAIT], max_ticks=2, shift_interval=1)
    return SpectatorSession(replay, tick_ms=120)


def _get(url: str) -> tuple[int, bytes]:
    try:
        with NO_PROXY.open(url, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_session_exposes_metadata_and_frames() -> None:
    session = _session()
    meta = session.meta()

    assert meta["seed"] == 2
    assert meta["max_ticks"] == 2
    assert meta["width"] == 16
    assert meta["height"] == 16
    assert meta["shift_interval"] == 1
    assert meta["contenders"] == ["gather_bot", "wait_bot"]
    assert meta["total_frames"] == 3
    assert meta["last_index"] == 2
    assert meta["tick_ms"] == 120
    assert meta["violations"] == 0

    first = session.frame_at(0)
    assert first["index"] == 0
    assert first["done"] is False
    assert first["frame"]["tick"] == 0

    last = session.frame_at(2)
    assert last["index"] == 2
    assert last["done"] is True
    assert last["frame"]["tick"] == 2
    assert "active_rule" in last["frame"]


def test_session_validates_tick_rate_and_index() -> None:
    with pytest.raises(SpectateError):
        SpectatorSession(_session().replay, tick_ms=0)
    with pytest.raises(SpectateError):
        SpectatorSession(_session().replay, tick_ms=True)

    session = _session()
    with pytest.raises(SpectateError):
        session.frame_at(-1)
    with pytest.raises(SpectateError):
        session.frame_at(3)
    with pytest.raises(SpectateError):
        session.frame_at(True)


def test_page_is_self_contained_and_polls_the_server() -> None:
    html = _session().page_html()

    assert "AI Sploit" in html
    assert "<canvas" in html
    assert "/api/meta" in html
    assert "/api/frame" in html
    assert "http://" not in html
    assert "https://" not in html


def test_http_server_serves_page_meta_and_frames() -> None:
    session = _session()
    server = create_spectator_server(session, port=0)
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
        assert b"Live Spectate" in body

        status, body = _get(base + "/api/meta")
        assert status == 200
        assert json.loads(body)["seed"] == 2

        status, body = _get(base + "/api/frame?index=1")
        assert status == 200
        payload = json.loads(body)
        assert payload["index"] == 1
        assert payload["frame"]["tick"] == 1

        status, body = _get(base + "/api/frame?index=99")
        assert status == 404
        assert "error" in json.loads(body)

        status, body = _get(base + "/api/frame?index=nope")
        assert status == 400

        status, _ = _get(base + "/missing")
        assert status == 404
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_serve_spectator_reports_url_and_stops_after_duration() -> None:
    seen: list[str] = []
    result = serve_spectator(
        _session(),
        port=0,
        duration=0.05,
        open_browser=False,
        on_ready=seen.append,
    )

    assert seen and seen[0].startswith("http://127.0.0.1:")
    assert result["url"] == seen[0]
    assert result["frames"] == 3
    assert result["opened"] is False


def test_serve_spectator_rejects_negative_duration() -> None:
    with pytest.raises(SpectateError):
        serve_spectator(_session(), port=0, duration=-1, open_browser=False)
