"""Tests for the ``python -m arena`` command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arena.cli import main, parse_seeds
from eval import Leaderboard
from viewer import load_replay, record_match, save_replay

FIXTURES = Path(__file__).parent / "fixtures"
GATHER = FIXTURES / "gather_bot.py"
WAIT = FIXTURES / "wait_bot.py"
RANDOM = Path(__file__).parents[1] / "contenders" / "random_bot.py"
RAISE = FIXTURES / "raise_bot.py"
BAD_IMPORT = FIXTURES / "bad_import_bot.py"

VALID_SOURCE = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    return {\"type\": \"wait\"}\n"
)

INVALID_SOURCE = "import os\n\n\ndef decide(obs, meta):\n    return {\"type\": \"wait\"}\n"

RAISING_SOURCE = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    raise ValueError(\"boom\")\n"
)


def test_parse_seeds() -> None:
    assert parse_seeds("1-3,7,2") == [1, 2, 3, 7]
    assert parse_seeds(" 4 , 4 ") == [4]
    assert parse_seeds("5-5") == [5]

    with pytest.raises(ValueError):
        parse_seeds("")
    with pytest.raises(ValueError):
        parse_seeds("3-1")
    with pytest.raises(ValueError):
        parse_seeds("-1")
    with pytest.raises(ValueError):
        parse_seeds("1-10001")


def test_validate_reports_valid_and_invalid(capsys) -> None:
    assert main(["validate", str(GATHER)]) == 0
    assert main(["validate", str(BAD_IMPORT)]) == 1

    output = capsys.readouterr().out
    assert "ok" in output
    assert "INVALID" in output
    assert "not allowed" in output


def test_validate_json_and_glob(capsys) -> None:
    pattern = str(FIXTURES / "gather*.py")
    assert main(["validate", "--json", pattern]) == 0
    results = json.loads(capsys.readouterr().out)
    assert results == [
        {"path": str(GATHER), "valid": True, "error": None}
    ]


def test_run_json(capsys) -> None:
    code = main(
        [
            "run",
            str(GATHER),
            str(WAIT),
            "--seed",
            "2",
            "--max-ticks",
            "3",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["seed"] == 2
    assert payload["ticks"] <= 3
    assert set(payload["scores"]) == {"gather_bot", "wait_bot"}
    assert payload["violations"] == []


def test_run_strict_exits_on_violation(capsys) -> None:
    code = main(
        [
            "run",
            str(RAISE),
            str(WAIT),
            "--seed",
            "1",
            "--max-ticks",
            "2",
            "--strict",
        ]
    )
    assert code == 1
    assert "policy_error" in capsys.readouterr().out


def test_missing_policy_exits_two(capsys, tmp_path: Path) -> None:
    missing = tmp_path / "nope.py"
    assert main(["run", str(missing), str(WAIT), "--max-ticks", "1"]) == 2
    assert "not found" in capsys.readouterr().err


def test_self_play_needs_distinct_names(capsys) -> None:
    assert main(["run", str(GATHER), str(GATHER), "--max-ticks", "1"]) == 2
    capsys.readouterr()

    code = main(
        [
            "run",
            str(GATHER),
            str(GATHER),
            "--names",
            "One",
            "Two",
            "--max-ticks",
            "1",
        ]
    )
    assert code == 0
    assert "One" in capsys.readouterr().out


def test_tournament_persists_report_and_leaderboard(
    capsys, tmp_path: Path
) -> None:
    report = tmp_path / "reports" / "run.json"
    board = tmp_path / "leaderboard.json"

    def play() -> int:
        return main(
            [
                "tournament",
                str(GATHER),
                str(WAIT),
                "--seeds",
                "1-2",
                "--max-ticks",
                "2",
                "--out",
                str(report),
                "--leaderboard",
                str(board),
            ]
        )

    assert play() == 0
    capsys.readouterr()

    report_data = json.loads(report.read_text(encoding="utf-8"))
    assert len(report_data["matches"]) == 4
    assert report_data["confidence"] == 0.95

    first_board = json.loads(board.read_text(encoding="utf-8"))
    assert len(first_board["entries"]) == 1

    assert play() == 0
    capsys.readouterr()
    second_board = json.loads(board.read_text(encoding="utf-8"))
    assert len(second_board["entries"]) == 2

    assert main(["leaderboard", str(board), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["configs"]) == 1
    standings = next(iter(payload["standings"].values()))
    assert {standing["name"] for standing in standings} == {
        "gather_bot",
        "wait_bot",
    }
    assert all(standing["runs"] == 2 for standing in standings)
    assert all("elo" in standing and "elo_peak" in standing for standing in standings)

    assert set(payload["ratings"]) == {"gather_bot", "wait_bot"}
    assert all(
        rating["games"] == 8 and rating["rating"] > 0
        for rating in payload["ratings"].values()
    )
    assert [record["name"] for record in payload["robustness"]] == [
        "gather_bot",
        "wait_bot",
    ]
    assert all(
        record["runs"] == 2
        and record["standard_runs"] == 2
        and record["shift_runs"] == 0
        and record["shift_delta"] is None
        and record["code_valid"] is True
        for record in payload["robustness"]
    )


def test_leaderboard_cli_shows_ratings_and_robustness(
    capsys, tmp_path: Path
) -> None:
    board = tmp_path / "leaderboard.json"
    for seeds, shift_interval in (("1", "0"), ("2", "5")):
        assert (
            main(
                [
                    "tournament",
                    str(GATHER),
                    str(WAIT),
                    "--seeds",
                    seeds,
                    "--max-ticks",
                    "1",
                    "--shift-interval",
                    shift_interval,
                    "--leaderboard",
                    str(board),
                ]
            )
            == 0
        )
        capsys.readouterr()

    assert main(["leaderboard", str(board), "--robustness"]) == 0
    text = capsys.readouterr().out
    assert "elo" in text
    assert "robustness (all runs)" in text
    assert "shift delta" in text
    assert "gather_bot" in text
    assert "wait_bot" in text

    assert main(["leaderboard", str(board), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["configs"]) == 2
    assert set(payload["ratings"]) == {"gather_bot", "wait_bot"}
    robustness = {record["name"]: record for record in payload["robustness"]}
    assert set(robustness) == {"gather_bot", "wait_bot"}
    for record in robustness.values():
        assert record["runs"] == 2
        assert record["standard_runs"] == 1
        assert record["shift_runs"] == 1
        assert record["matches"] == 4
        assert record["violations"] == 0
        assert record["shift_delta"] is not None
        assert isinstance(record["violation_kinds"], dict)


def test_record_writes_replay(capsys, tmp_path: Path) -> None:
    destination = tmp_path / "match.json"
    code = main(
        [
            "record",
            str(GATHER),
            str(WAIT),
            "--seed",
            "1",
            "--max-ticks",
            "2",
            "--out",
            str(destination),
        ]
    )
    assert code == 0
    assert "replay:" in capsys.readouterr().out

    replay = load_replay(destination)
    assert replay.seed == 1
    assert len(replay.frames) == 3
    assert replay.contenders == ("gather_bot", "wait_bot")


def test_record_passes_shift_interval(capsys, tmp_path: Path) -> None:
    destination = tmp_path / "shift.json"
    code = main(
        [
            "record",
            str(GATHER),
            str(WAIT),
            "--seed",
            "2",
            "--max-ticks",
            "3",
            "--shift-interval",
            "1",
            "--out",
            str(destination),
        ]
    )
    assert code == 0
    capsys.readouterr()

    replay = load_replay(destination)
    assert replay.shift_interval == 1
    assert replay.frames[-1]["shift_interval"] == 1


def test_spectate_cli_serves_live_frames(capsys) -> None:
    code = main(
        [
            "spectate",
            str(GATHER),
            str(WAIT),
            "--seed",
            "2",
            "--max-ticks",
            "1",
            "--shift-interval",
            "1",
            "--port",
            "0",
            "--tick-ms",
            "10",
            "--duration",
            "0.05",
            "--no-open",
            "--json",
        ]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["url"].startswith("http://127.0.0.1:")
    assert payload["port"] > 0
    assert payload["seed"] == 2
    assert payload["frames"] == 2
    assert payload["opened"] is False
    assert payload["violations"] == 0
    assert payload["mode"] == "single"


def test_spectate_cli_serves_live_tournament(capsys) -> None:
    code = main(
        [
            "spectate",
            str(GATHER),
            str(WAIT),
            str(RANDOM),
            "--seeds",
            "1",
            "--max-ticks",
            "1",
            "--port",
            "0",
            "--tick-ms",
            "10",
            "--duration",
            "0.05",
            "--no-open",
            "--json",
        ]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "tournament"
    assert payload["url"].startswith("http://127.0.0.1:")
    assert payload["contenders"] == ["gather_bot", "wait_bot", "random_bot"]
    assert payload["seeds"] == [1]
    assert payload["matches"] == 6
    assert payload["frames"] == 12
    assert payload["opened"] is False
    assert payload["violations"] == 0
    assert len(payload["standings"]) == 3
    assert all(row["matches"] == 4 for row in payload["standings"])


def test_spectate_cli_validates_mode_options(capsys) -> None:
    code = main(
        [
            "spectate",
            str(GATHER),
            str(WAIT),
            str(RANDOM),
            "--max-ticks",
            "1",
        ]
    )
    assert code == 2
    assert "single-match spectating needs two contenders" in capsys.readouterr().err

    code = main(
        [
            "spectate",
            str(GATHER),
            str(WAIT),
            "--seed",
            "1",
            "--seeds",
            "1",
        ]
    )
    assert code == 2
    assert "use either --seed" in capsys.readouterr().err

    code = main(
        [
            "spectate",
            str(GATHER),
            str(WAIT),
            "--seeds",
            "1",
            "--names",
            "One",
            "Two",
        ]
    )
    assert code == 2
    assert "--names applies to a single match" in capsys.readouterr().err


def test_watch_writes_standalone_replay_and_opens_it(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(
        "arena.cli.webbrowser.open", lambda url: opened.append(url) or True
    )
    destination = tmp_path / "match.html"

    code = main(
        [
            "watch",
            str(GATHER),
            str(WAIT),
            "--seed",
            "1",
            "--max-ticks",
            "2",
            "--out",
            str(destination),
        ]
    )

    assert code == 0
    html = destination.read_text(encoding="utf-8")
    assert "window.__AI_SPLOIT_REPLAY__" in html
    assert '"gather_bot"' in html
    assert '"wait_bot"' in html
    assert opened and opened[0].endswith("match.html")
    output = capsys.readouterr().out
    assert "viewer:" in output
    assert "opened in your browser" in output


def test_watch_no_open_still_writes_viewer(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(
        "arena.cli.webbrowser.open", lambda url: opened.append(url) or True
    )
    destination = tmp_path / "match.html"

    code = main(
        [
            "watch",
            str(GATHER),
            str(WAIT),
            "--seed",
            "1",
            "--max-ticks",
            "2",
            "--out",
            str(destination),
            "--no-open",
        ]
    )

    assert code == 0
    assert opened == []
    assert destination.is_file()
    assert "browser not opened" in capsys.readouterr().out


def test_view_exports_standalone_html_and_gif(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    replay = record_match(1, [GATHER, WAIT], max_ticks=2)
    source = save_replay(replay, tmp_path / "match.json")
    gif = tmp_path / "match.gif"

    code = main(
        ["view", str(source), "--gif", str(gif), "--no-open"]
    )

    assert code == 0
    assert (tmp_path / "match.html").is_file()
    assert gif.is_file()


def test_generate_prompt_only(capsys) -> None:
    assert main(["generate", "demo_bot", "--prompt-only"]) == 0
    output = capsys.readouterr().out
    assert "Contender name: demo_bot" in output
    assert "Observation and metadata contract" in output


def test_generate_from_file_installs_and_smokes(capsys, tmp_path: Path) -> None:
    source = tmp_path / "policy.py"
    source.write_text(VALID_SOURCE, encoding="utf-8")
    out_dir = tmp_path / "contenders"

    code = main(
        [
            "generate",
            "demo_bot",
            "--from",
            str(source),
            "--out-dir",
            str(out_dir),
            "--seed",
            "1",
            "--max-ticks",
            "2",
            "--opponent",
            str(WAIT),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "wrote" in output
    assert "smoke:" in output
    assert (out_dir / "demo_bot.py").exists()


def test_generate_cli_passes_provider_preset(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path
) -> None:
    captured: dict = {}

    class FakeClient:
        model = "fake-gemini"

        def generate(self, messages):
            return f"```python\n{VALID_SOURCE}```"

    def fake_from_env(*, provider="openai", model=None, base_url=None):
        captured.update(provider=provider, model=model, base_url=base_url)
        return FakeClient()

    monkeypatch.setattr(
        "arena.cli.OpenAICompatibleClient.from_env",
        staticmethod(fake_from_env),
    )
    out_dir = tmp_path / "contenders"
    code = main(
        [
            "generate",
            "gemini_bot",
            "--provider",
            "gemini",
            "--strategy",
            "gather safely",
            "--model",
            "gemini-test-model",
            "--base-url",
            "https://gemini.test/v1",
            "--out-dir",
            str(out_dir),
            "--opponent",
            str(WAIT),
            "--max-ticks",
            "1",
        ]
    )

    assert code == 0
    assert captured == {
        "provider": "gemini",
        "model": "gemini-test-model",
        "base_url": "https://gemini.test/v1",
    }
    assert (out_dir / "gemini_bot.py").is_file()
    assert "wrote" in capsys.readouterr().out


def test_generate_rejects_invalid_policy(capsys, tmp_path: Path) -> None:
    source = tmp_path / "policy.py"
    source.write_text(INVALID_SOURCE, encoding="utf-8")
    out_dir = tmp_path / "contenders"

    code = main(
        [
            "generate",
            "bad_bot",
            "--from",
            str(source),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert code == 1
    assert "not allowed" in capsys.readouterr().err
    assert not (out_dir / "bad_bot.py").exists()


def test_generate_require_clean_rejects_violations(
    capsys, tmp_path: Path
) -> None:
    source = tmp_path / "policy.py"
    source.write_text(RAISING_SOURCE, encoding="utf-8")
    out_dir = tmp_path / "contenders"

    code = main(
        [
            "generate",
            "bad_bot",
            "--from",
            str(source),
            "--out-dir",
            str(out_dir),
            "--opponent",
            str(WAIT),
            "--max-ticks",
            "2",
            "--require-clean",
        ]
    )
    assert code == 1
    assert "violation" in capsys.readouterr().err
    assert not (out_dir / "bad_bot.py").exists()


def test_benchmark_runs_plan_and_overrides_seeds(
    capsys, tmp_path: Path
) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "contenders": [
                    {"name": "gather", "path": str(GATHER)},
                    {"name": "wait", "path": str(WAIT)},
                ],
                "seeds": [1],
                "max_ticks": 1,
                "out_dir": str(tmp_path / "generated"),
            }
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    board = tmp_path / "leaderboard.json"

    code = main(
        [
            "benchmark",
            str(plan),
            "--seeds",
            "2-3",
            "--out",
            str(report),
            "--leaderboard",
            str(board),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "existing" in output

    data = json.loads(report.read_text(encoding="utf-8"))
    assert len(data["generations"]) == 2
    assert len(data["report"]["matches"]) == 4
    assert len(Leaderboard.load_or_new(board).entries) == 1


def test_evolve_cli_reports_champion_and_persists_outputs(
    capsys, tmp_path: Path
) -> None:
    plan = tmp_path / "evolve-plan.json"
    plan.write_text(
        json.dumps(
            {
                "contenders": [
                    {"name": "gather", "path": str(GATHER)},
                    {"name": "wait", "path": str(WAIT)},
                ],
                "seeds": [1],
                "max_ticks": 1,
                "out_dir": str(tmp_path / "generated"),
                "bootstrap_iterations": 1,
                "force": True,
            }
        ),
        encoding="utf-8",
    )
    report = tmp_path / "evolve-report.json"
    report_dir = tmp_path / "generation-reports"
    champion = tmp_path / "champion.py"
    board = tmp_path / "evolution-leaderboard.json"

    code = main(
        [
            "evolve",
            str(plan),
            "--generations",
            "1",
            "--keep-top",
            "0",
            "--seeds",
            "2-3",
            "--max-ticks",
            "1",
            "--timeout-ms",
            "500",
            "--no-smoke",
            "--fail-fast",
            "--require-improvement",
            "--force",
            "--out",
            str(report),
            "--report-dir",
            str(report_dir),
            "--champion",
            str(champion),
            "--leaderboard",
            str(board),
            "--json",
        ]
    )

    assert code == 0
    output = json.loads(capsys.readouterr().out)
    assert len(output["generations"]) == 1
    assert len(output["generations"][0]["report"]["matches"]) == 4
    assert output["generations"][0]["report"]["seeds"] == [2, 3]
    assert output["champion_name"]
    assert output["champion_path"] == str(champion)
    assert output["leaderboard"] == str(board)
    assert output["plan"]["require_improvement"] is True
    assert champion.is_file()
    assert json.loads(report.read_text(encoding="utf-8"))["champion_name"]
    assert (report_dir / "generation-000.json").is_file()
    assert len(Leaderboard.load_or_new(board).entries) == 1
