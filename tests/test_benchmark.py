"""Tests for batch benchmark plans, generation, and tournaments."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from arena.benchmark import (
    BenchmarkError,
    BenchmarkPlan,
    ContenderPlan,
    load_plan,
    run_benchmark,
)
from eval import Leaderboard

FIXTURES = Path(__file__).parent / "fixtures"
GATHER = FIXTURES / "gather_bot.py"
WAIT = FIXTURES / "wait_bot.py"

VALID = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    return {\"type\": \"wait\"}\n"
)


class FakeClient:
    model = "fake-model"

    def generate(self, messages: list[dict]) -> str:
        return f"```python\n{VALID}```"


def test_plan_resolves_relative_paths(tmp_path: Path) -> None:
    plan = BenchmarkPlan.from_dict(
        {
            "contenders": [
                {"name": "first", "path": "first.py"},
                {"name": "second", "path": "second.py"},
            ],
            "seeds": [3, 1, 3],
            "max_ticks": 5,
            "out_dir": "generated",
            "opponent": "opponent.py",
        },
        base_dir=tmp_path,
    )

    assert plan.seeds == (1, 3)
    assert plan.contenders[0].path == tmp_path / "first.py"
    assert plan.out_dir == tmp_path / "generated"
    assert plan.opponent == tmp_path / "opponent.py"


def test_plan_round_trip() -> None:
    plan = BenchmarkPlan(
        contenders=(
            ContenderPlan("local", path=GATHER),
            ContenderPlan("model", strategy="gather", model="m"),
        ),
        seeds=(1, 2),
        max_ticks=10,
        shift_interval=5,
        out_dir=Path("generated"),
    )
    assert BenchmarkPlan.from_dict(plan.to_dict()).to_dict() == plan.to_dict()


def test_plan_shift_interval_validation() -> None:
    base = {
        "contenders": [
            {"name": "first", "path": "first.py"},
            {"name": "second", "path": "second.py"},
        ]
    }
    with pytest.raises(BenchmarkError):
        BenchmarkPlan.from_dict({**base, "shift_interval": -1})
    with pytest.raises(BenchmarkError):
        BenchmarkPlan.from_dict({**base, "shift_interval": "5"})

    plan = BenchmarkPlan.from_dict({**base, "shift_interval": 3})
    assert plan.shift_interval == 3


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"contenders": []},
        {"contenders": [{"name": "a", "path": "a.py"}, {"name": "a", "path": "b.py"}]},
        {"contenders": [{"name": "Bad Name", "path": "a.py"}]},
        {"contenders": [{"name": "a", "path": "a.py", "strategy": "x"}]},
        {"contenders": [{"name": "a", "path": "a.py"}], "seeds": []},
        {"contenders": [{"name": "a", "path": "a.py"}], "seeds": [-1]},
        {"contenders": [{"name": "a", "path": "a.py"}], "max_ticks": 0},
        {"contenders": [{"name": "a", "path": "a.py"}], "smoke": "yes"},
    ],
)
def test_plan_rejects_invalid_payloads(payload: object) -> None:
    with pytest.raises(BenchmarkError):
        BenchmarkPlan.from_dict(payload)


def test_run_benchmark_with_existing_contenders() -> None:
    plan = BenchmarkPlan(
        contenders=(
            ContenderPlan("gather", path=GATHER),
            ContenderPlan("wait", path=WAIT),
        ),
        seeds=(1,),
        max_ticks=2,
        smoke=False,
    )
    result = run_benchmark(plan)

    assert result.failures == ()
    assert {item["status"] for item in result.generations} == {"existing"}
    assert set(result.report.stats) == {"gather", "wait"}
    assert len(result.report.matches) == 2


def test_run_benchmark_passes_shift_interval_to_tournament() -> None:
    plan = BenchmarkPlan(
        contenders=(
            ContenderPlan("gather", path=GATHER),
            ContenderPlan("wait", path=WAIT),
        ),
        seeds=(2,),
        max_ticks=3,
        shift_interval=1,
        smoke=False,
    )
    result = run_benchmark(plan)

    assert result.report.shift_interval == 1
    assert result.plan["shift_interval"] == 1


def test_run_benchmark_generates_and_persists(tmp_path: Path) -> None:
    out_dir = tmp_path / "generated"
    board = tmp_path / "leaderboard.json"
    plan = BenchmarkPlan(
        contenders=(
            ContenderPlan("model_bot", strategy="gather"),
            ContenderPlan("wait", path=WAIT),
        ),
        seeds=(1,),
        max_ticks=1,
        out_dir=out_dir,
        opponent=WAIT,
        smoke=True,
        smoke_max_ticks=1,
    )

    result = run_benchmark(
        plan,
        client_factory=lambda entry: FakeClient(),
        leaderboard_path=board,
    )

    assert (out_dir / "model_bot.py").exists()
    assert result.failures == ()
    assert result.generations[0]["status"] == "generated"
    assert result.generations[0]["provider"] == "model"
    assert result.generations[0]["smoke"] is not None
    assert result.leaderboard == str(board)
    assert len(Leaderboard.load_or_new(board).entries) == 1
    assert set(result.report.stats) == {"model_bot", "wait"}


def test_generation_failure_is_isolated(tmp_path: Path) -> None:
    plan = BenchmarkPlan(
        contenders=(
            ContenderPlan("missing", path=tmp_path / "missing.py"),
            ContenderPlan("gather", path=GATHER),
            ContenderPlan("wait", path=WAIT),
        ),
        seeds=(1,),
        max_ticks=1,
        smoke=False,
    )
    result = run_benchmark(plan)

    assert len(result.failures) == 1
    assert result.failures[0]["name"] == "missing"
    assert set(result.report.stats) == {"gather", "wait"}


def test_failure_stops_when_configured(tmp_path: Path) -> None:
    plan = BenchmarkPlan(
        contenders=(
            ContenderPlan("missing", path=tmp_path / "missing.py"),
            ContenderPlan("gather", path=GATHER),
        ),
        seeds=(1,),
        max_ticks=1,
        smoke=False,
        continue_on_error=False,
    )
    with pytest.raises(BenchmarkError):
        run_benchmark(plan)


def test_needs_two_usable_contenders(tmp_path: Path) -> None:
    plan = BenchmarkPlan(
        contenders=(
            ContenderPlan("gather", path=GATHER),
            ContenderPlan("missing", path=tmp_path / "missing.py"),
        ),
        seeds=(1,),
        max_ticks=1,
        smoke=False,
    )
    with pytest.raises(BenchmarkError):
        run_benchmark(plan)


def test_load_plan_errors(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkError):
        load_plan(tmp_path / "absent.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(BenchmarkError):
        load_plan(broken)

    valid = tmp_path / "valid.json"
    valid.write_text(
        json.dumps(
            {
                "contenders": [
                    {"name": "gather", "path": str(GATHER)},
                    {"name": "wait", "path": str(WAIT)},
                ]
            }
        ),
        encoding="utf-8",
    )
    plan = load_plan(valid)
    assert len(plan.contenders) == 2
