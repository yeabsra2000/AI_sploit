"""Tests for replay recording, JSON export, and the browser player."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from viewer import (
    build_standalone_html,
    load_replay,
    record_match,
    render_gif,
    save_replay,
    save_standalone,
)
from viewer.replay import REPLAY_VERSION

FIXTURES = Path(__file__).parent / "fixtures"
GATHER = FIXTURES / "gather_bot.py"
WAIT = FIXTURES / "wait_bot.py"
SLOW = FIXTURES / "slow_bot.py"
PLAYER = Path(__file__).parents[1] / "viewer" / "player.html"


def test_record_match_captures_every_frame(tmp_path: Path) -> None:
    replay = record_match(5, [GATHER, WAIT], max_ticks=5)

    assert replay.seed == 5
    assert replay.max_ticks == 5
    assert replay.width == 16
    assert replay.height == 16
    assert replay.contenders == ("gather_bot", "wait_bot")
    assert replay.winner in (None, "gather_bot", "wait_bot")
    assert len(replay.frames) == 6
    assert replay.frames[0]["tick"] == 0
    assert replay.frames[-1]["tick"] == 5

    payload = replay.to_dict()
    json.dumps(payload)

    path = save_replay(replay, tmp_path / "logs" / "match.json")
    assert path.exists()
    loaded = load_replay(path)
    assert loaded.to_dict() == payload


def test_record_match_is_deterministic() -> None:
    first = record_match(7, [GATHER, WAIT], max_ticks=6)
    second = record_match(7, [GATHER, WAIT], max_ticks=6)

    assert first.to_dict() == second.to_dict()


def test_record_match_carries_rule_shifts(tmp_path: Path) -> None:
    replay = record_match(2, [GATHER, WAIT], max_ticks=3, shift_interval=1)

    assert replay.shift_interval == 1
    assert replay.frames[0]["active_rule"] == "standard"
    assert replay.frames[2]["active_rule"] == "gold_rush"
    assert replay.frames[-1]["shift_interval"] == 1

    destination = save_replay(replay, tmp_path / "shift.json")
    assert load_replay(destination).to_dict() == replay.to_dict()

    with pytest.raises(ValueError):
        record_match(2, [GATHER, WAIT], max_ticks=2, shift_interval=-1)


def test_replay_includes_runner_violations() -> None:
    replay = record_match(1, [SLOW, WAIT], max_ticks=2)
    assert any(violation["kind"] == "timeout" for violation in replay.violations)


def test_record_match_uses_custom_names() -> None:
    replay = record_match(
        2,
        [GATHER, WAIT],
        names=("Gatherer", "Sleeper"),
        max_ticks=2,
    )

    assert replay.contenders == ("Gatherer", "Sleeper")
    assert replay.winner in (None, "Gatherer", "Sleeper")


def test_replay_schema_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        record_match(1, [GATHER], max_ticks=2)
    with pytest.raises(ValueError):
        record_match(1, [GATHER, WAIT], names=("same", "same"), max_ticks=2)

    wrong_version = tmp_path / "wrong-version.json"
    wrong_version.write_text(
        json.dumps({"version": 99, "frames": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_replay(wrong_version)

    empty_frames = tmp_path / "empty-frames.json"
    empty_frames.write_text(
        json.dumps(
            {
                "version": REPLAY_VERSION,
                "frames": [],
                "contenders": ["a", "b"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_replay(empty_frames)


def test_player_is_self_contained() -> None:
    html = PLAYER.read_text(encoding="utf-8")

    assert "AI Sploit" in html
    assert "<canvas" in html
    assert "data.frames" in html
    assert "__AI_SPLOIT_REPLAY__" in html
    assert "ARENASYNTH" not in html
    assert "http://" not in html
    assert "https://" not in html


def test_standalone_html_embeds_replay(tmp_path: Path) -> None:
    replay = record_match(3, [GATHER, WAIT], max_ticks=2)
    html = build_standalone_html(replay)

    assert "window.__AI_SPLOIT_REPLAY__" in html
    assert '"seed": 3' in html
    assert '"gather_bot"' in html
    assert "data.frames" in html

    destination = save_standalone(replay, tmp_path / "nested" / "match.html")
    assert destination.is_file()
    assert destination.read_text(encoding="utf-8") == html


def test_render_gif_exports_every_frame(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from PIL import Image

    replay = record_match(3, [GATHER, WAIT], max_ticks=2)
    path = render_gif(replay, tmp_path / "match.gif", cell=12, delay_ms=100)

    assert path.is_file()
    with Image.open(path) as image:
        assert image.format == "GIF"
        assert image.n_frames == len(replay.frames)
        assert image.size == (replay.width * 12, replay.height * 12 + 34)
