"""Tests for tournament highlight reel selection and export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arena.cli import main
from arena.highlights import (
    HighlightError,
    build_highlight_reel,
    extract_tournament_report,
    select_matches,
)
from eval import run_tournament
from viewer import load_replay

FIXTURES = Path(__file__).parent / "fixtures"
GATHER = FIXTURES / "gather_bot.py"
WAIT = FIXTURES / "wait_bot.py"


def _match(
    seed: int,
    agent0: str,
    agent1: str,
    winner: str | None,
    ticks: int,
    score0: int,
    score1: int,
) -> dict:
    return {
        "seed": seed,
        "agent0": agent0,
        "agent1": agent1,
        "winner": winner,
        "ticks": ticks,
        "scores": {agent0: score0, agent1: score1},
        "violations": [],
    }


def test_select_matches_closest_prefers_tight_high_scoring_games() -> None:
    matches = [
        _match(1, "a", "b", "a", 20, 5, 1),
        _match(2, "a", "b", None, 15, 2, 2),
        _match(3, "a", "b", "b", 30, 4, 5),
    ]

    closest = select_matches(matches, {}, top=2, sort="closest")
    assert [match["seed"] for match in closest] == [2, 3]
    assert [match["seed"] for match in select_matches(matches, {}, top=0)] == [2, 3, 1]
    assert [match["seed"] for match in select_matches(matches, {}, top=1, sort="high")] == [3]
    assert [
        match["seed"]
        for match in select_matches(matches, {}, top=0, sort="chronological")
    ] == [1, 2, 3]


def test_select_matches_upsets_uses_win_rates() -> None:
    stats = {
        "strong": {"win_rate": 0.8},
        "weak": {"win_rate": 0.2},
    }
    matches = [
        _match(1, "strong", "weak", "strong", 10, 5, 1),
        _match(2, "weak", "strong", "weak", 12, 4, 3),
        _match(3, "weak", "strong", None, 12, 2, 2),
        _match(4, "weak", "strong", "weak", 20, 7, 1),
    ]

    upsets = select_matches(matches, stats, top=0, sort="upsets")
    assert [match["seed"] for match in upsets] == [2, 4]
    assert [
        match["seed"]
        for match in select_matches(
            matches,
            {"weak": {"win_rate": 0.9}, "strong": {"win_rate": 0.1}},
            top=5,
            sort="upsets",
        )
    ] == [1]

    with pytest.raises(HighlightError):
        select_matches(matches, stats, sort="unknown")
    with pytest.raises(HighlightError):
        select_matches(matches, stats, top=-1)


def test_extract_tournament_report_from_plain_benchmark_and_evolution() -> None:
    report = {"matches": [], "stats": {}}
    assert extract_tournament_report(report) == report
    assert extract_tournament_report({"report": report}) == report
    assert extract_tournament_report(
        {"generations": [{"report": {"matches": [1], "stats": {}}}, {"report": report}]}
    ) == report

    with pytest.raises(HighlightError):
        extract_tournament_report({"contenders": []})


def _saved_report(tmp_path: Path) -> tuple[Path, object]:
    report = run_tournament([GATHER, WAIT], [1, 2], max_ticks=4)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path, report


def test_build_highlight_reel_exports_viewer_gallery_and_json(tmp_path: Path) -> None:
    report_path, report = _saved_report(tmp_path)
    out_dir = tmp_path / "reel"

    result = build_highlight_reel(
        report_path,
        out_dir=out_dir,
        top=2,
        sort="closest",
    )

    assert result.matches_considered == len(report.matches)
    assert len(result.entries) == 2
    gallery = Path(result.gallery_path)
    assert gallery.is_file()
    gallery_html = gallery.read_text(encoding="utf-8")
    assert "AI <span>SPLOIT</span>" in gallery_html
    assert "gather_bot" in gallery_html
    assert "wait_bot" in gallery_html
    assert gallery_html.count("Watch replay") == 2

    for entry in result.entries:
        assert entry.stale is False
        viewer = Path(entry.viewer_path)
        replay_path = Path(entry.replay_path)
        assert viewer.is_file()
        assert replay_path.is_file()
        assert "window.__AI_SPLOIT_REPLAY__" in viewer.read_text(encoding="utf-8")
        assert Path(entry.viewer_path).name in gallery_html
        replay = load_replay(replay_path)
        assert replay.seed == entry.seed
        assert replay.contenders == (entry.agent0, entry.agent1)


def test_build_highlight_reel_preserves_shift_interval(tmp_path: Path) -> None:
    report = run_tournament([GATHER, WAIT], [2], max_ticks=4, shift_interval=1)
    report_path = tmp_path / "shift-report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    result = build_highlight_reel(
        report_path,
        out_dir=tmp_path / "shift-reel",
        top=1,
        sort="chronological",
    )

    replay = load_replay(result.entries[0].replay_path)
    assert replay.shift_interval == 1
    assert replay.frames[-1]["shift_interval"] == 1


def test_build_highlight_reel_marks_stale_when_report_differs(tmp_path: Path) -> None:
    report_path, report = _saved_report(tmp_path)
    data = report.to_dict()
    first = data["matches"][0]
    first["scores"][first["agent0"]] += 99
    report_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    result = build_highlight_reel(
        report_path,
        out_dir=tmp_path / "stale",
        top=1,
        sort="chronological",
    )

    assert result.entries[0].stale is True
    assert "policy changed since report" in Path(result.gallery_path).read_text(
        encoding="utf-8"
    )


def test_highlights_cli_writes_outputs_and_json(
    capsys, tmp_path: Path
) -> None:
    report_path, _ = _saved_report(tmp_path)
    out_dir = tmp_path / "cli-reel"

    code = main(
        [
            "highlights",
            str(report_path),
            "--out-dir",
            str(out_dir),
            "--top",
            "1",
            "--sort",
            "chronological",
            "--json",
        ]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["matches_considered"] == 4
    assert len(payload["entries"]) == 1
    assert payload["opened"] is False
    assert Path(payload["gallery_path"]).is_file()
    assert Path(payload["entries"][0]["viewer_path"]).is_file()
    assert Path(payload["entries"][0]["replay_path"]).is_file()


def test_highlights_cli_reports_missing_report(capsys, tmp_path: Path) -> None:
    code = main(
        ["highlights", str(tmp_path / "missing.json"), "--out-dir", str(tmp_path / "x")]
    )

    assert code == 1
    assert "report not found" in capsys.readouterr().err


def test_highlights_cli_gif_export(capsys, tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    report_path, _ = _saved_report(tmp_path)
    out_dir = tmp_path / "gif-reel"

    code = main(
        [
            "highlights",
            str(report_path),
            "--out-dir",
            str(out_dir),
            "--top",
            "1",
            "--sort",
            "chronological",
            "--gif",
        ]
    )

    assert code == 0
    gifs = list(out_dir.glob("*.gif"))
    assert len(gifs) == 1
    assert gifs[0].is_file() and gifs[0].stat().st_size > 0
    assert "gallery:" in capsys.readouterr().out
