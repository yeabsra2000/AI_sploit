"""Tests for replay recording, JSON export, and the browser player."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from viewer import load_replay, record_match, save_replay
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

    assert "ArenaSynth" in html
    assert "<canvas" in html
    assert "data.frames" in html
    assert "http://" not in html
    assert "https://" not in html
