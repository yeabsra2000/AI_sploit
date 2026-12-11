"""Tests for evolutionary contender improvement."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from engine.sim import Violation
from eval import Leaderboard
from eval.tournament import ContenderStats, MatchRecord, TournamentReport

from arena.benchmark import BenchmarkPlan, ContenderPlan
from arena.evolve import (
    EvolutionError,
    build_revision_messages,
    contender_feedback,
    rank_stats,
    run_evolution,
)

FIXTURES = Path(__file__).parent / "fixtures"
WAIT = FIXTURES / "wait_bot.py"
GATHER = FIXTURES / "gather_bot.py"

VALID = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    return {\"type\": \"wait\"}\n"
)
REVISED = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    return {\"type\": \"gather\"}\n"
)
RAISING = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    raise ValueError('boom')\n"
)
INVALID = "import os\n\n\ndef decide(obs, meta):\n    return {'type': 'wait'}\n"


class SequenceClient:
    model = "fake-model"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.messages: list[list[dict]] = []

    def generate(self, messages: list[dict]) -> str:
        self.messages.append(messages)
        if not self.responses:
            raise RuntimeError("no fake response left")
        return self.responses.pop(0)


def _stats(
    name: str,
    *,
    win_rate: float = 0.0,
    avg_score: float = 0.0,
    avg_score_diff: float = 0.0,
    violations: int = 0,
) -> ContenderStats:
    return ContenderStats(
        name=name,
        path=f"{name}.py",
        matches=2,
        wins=int(win_rate * 2),
        losses=int((1.0 - win_rate) * 2),
        draws=0,
        win_rate=win_rate,
        avg_score=avg_score,
        avg_opponent_score=avg_score - avg_score_diff,
        avg_score_diff=avg_score_diff,
        violations=violations,
        ticks=10,
        violation_rate=violations / 10,
        clean_matches=0 if violations else 2,
        clean_match_rate=0.0 if violations else 1.0,
        runtime_load_errors=0,
        static_valid=True,
        load_error=None,
        confidence=0.95,
        win_rate_ci=(0.0, 1.0),
        avg_score_ci=(0.0, 1.0),
        avg_score_diff_ci=(-1.0, 1.0),
        recommended_seeds=1,
    )


def _report(match: MatchRecord, name: str = "revise") -> TournamentReport:
    return TournamentReport(
        seeds=(1,),
        max_ticks=4,
        timeout_ms=50,
        matches=(match,),
        stats={name: _stats(name)},
        confidence=0.95,
        bootstrap_iterations=1,
    )


def test_contender_feedback_includes_losses_scores_violations_and_opponents() -> None:
    match = MatchRecord(
        seed=7,
        agent0="revise",
        agent1="wait",
        winner="wait",
        ticks=4,
        scores={"revise": 1, "wait": 3},
        violations=(
            Violation(agent_id=0, tick=2, kind="timeout", detail="slow tick"),
            Violation(agent_id=1, tick=3, kind="policy_error", detail="opponent"),
        ),
    )
    report = _report(match)
    report.stats["revise"] = _stats(
        "revise", win_rate=0.25, avg_score=1.5, avg_score_diff=-2.0, violations=3
    )

    feedback = contender_feedback(report, "revise")

    assert feedback["stats"]["win_rate"] == 0.25
    assert feedback["stats"]["avg_score"] == 1.5
    assert feedback["stats"]["avg_score_diff"] == -2.0
    loss = feedback["matches"][0]
    assert loss["result"] == "loss"
    assert loss["own_score"] == 1
    assert loss["opponent_score"] == 3
    assert loss["score_diff"] == -2
    assert loss["opponent"] == "wait"
    assert feedback["losses"][0]["seed"] == 7
    assert feedback["violations"] == [
        {
            "seed": 7,
            "tick": 2,
            "kind": "timeout",
            "detail": "slow tick",
            "opponent": "wait",
            "result": "loss",
        }
    ]
    opponent = feedback["opponent_results"][0]
    assert opponent["opponent"] == "wait"
    assert opponent["losses"] == 1
    assert opponent["average_score_diff"] == -2.0


def test_build_revision_messages_reuses_contract_and_includes_feedback() -> None:
    feedback = {
        "matches": [{"result": "loss", "score_diff": -4}],
        "violations": [{"kind": "invalid_action"}],
        "opponent_results": [{"opponent": "wait", "losses": 1}],
    }
    messages = build_revision_messages(
        "revise", VALID, feedback, strategy="contest resources"
    )

    assert len(messages) == 2
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "def decide(obs: dict, meta: dict) -> dict:" in system
    assert "contest resources" in system
    assert "REVISION MODE" in system
    assert "CURRENT POLICY" in user
    assert VALID.strip() in user
    assert "TOURNAMENT FEEDBACK" in user
    assert '"result": "loss"' in user
    assert '"score_diff": -4' in user
    assert '"kind": "invalid_action"' in user
    assert '"opponent": "wait"' in user
    assert "complete replacement file" in user


def test_rank_stats_uses_win_rate_then_score_difference_then_score() -> None:
    ranked = rank_stats(
        [
            _stats("c", win_rate=0.5, avg_score_diff=2, avg_score=4),
            _stats("a", win_rate=0.5, avg_score_diff=2, avg_score=4),
            _stats("higher_diff", win_rate=0.5, avg_score_diff=3),
            _stats("winner", win_rate=0.75),
        ]
    )
    assert [stats.name for stats in ranked] == ["winner", "higher_diff", "a", "c"]


def test_champion_prefers_valid_contender() -> None:
    from dataclasses import replace

    import arena.evolve as evolve_module

    invalid_winner = replace(
        _stats("invalid", win_rate=1.0, avg_score_diff=100),
        static_valid=False,
        load_error="bad code",
    )
    valid_lower = _stats("valid", win_rate=0.5)
    assert evolve_module._champion_stats([invalid_winner, valid_lower]).name == "valid"
    assert evolve_module._champion_stats([invalid_winner]).name == "invalid"


def test_revision_acceptance_requires_not_worse_or_strict_improvement() -> None:
    from arena.evolve import _revision_accepted

    before = _stats("revise", win_rate=0.5, avg_score=2, avg_score_diff=1)
    worse = _stats("revise", win_rate=0.25, avg_score=1, avg_score_diff=0)
    equal = _stats("revise", win_rate=0.5, avg_score=2, avg_score_diff=1)
    better = _stats("revise", win_rate=0.75, avg_score=3, avg_score_diff=2)

    assert not _revision_accepted(before, worse)
    assert _revision_accepted(before, equal)
    assert _revision_accepted(before, better)
    assert not _revision_accepted(before, equal, require_improvement=True)
    assert _revision_accepted(before, better, require_improvement=True)

    from dataclasses import replace

    invalid = replace(better, static_valid=False, load_error="bad code")
    assert not _revision_accepted(before, invalid)


def _plan(tmp_path: Path, *, contenders=None) -> BenchmarkPlan:
    return BenchmarkPlan(
        contenders=contenders
        or (
            ContenderPlan("revise", strategy="improve losses", model="fake-model"),
            ContenderPlan("wait", path=WAIT),
        ),
        seeds=(1,),
        max_ticks=1,
        timeout_ms=500,
        out_dir=tmp_path / "generated",
        opponent=WAIT,
        smoke=False,
        force=True,
        confidence=0.95,
        bootstrap_iterations=1,
    )


def test_valid_but_worse_revision_is_reverted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arena.evolve as evolve_module

    def synthetic_report(revise: ContenderStats) -> TournamentReport:
        return TournamentReport(
            seeds=(1,),
            max_ticks=1,
            timeout_ms=500,
            matches=(),
            stats={"revise": revise, "wait": _stats("wait")},
            confidence=0.95,
            bootstrap_iterations=1,
        )

    current_report = synthetic_report(
        _stats("revise", win_rate=0.75, avg_score=3, avg_score_diff=2)
    )
    worse_report = synthetic_report(
        _stats("revise", win_rate=0.25, avg_score=1, avg_score_diff=-1)
    )
    responses = [current_report, worse_report, current_report]

    def fake_run(*args, **kwargs):
        return responses.pop(0)

    monkeypatch.setattr(evolve_module, "run_tournament", fake_run)
    client = SequenceClient([VALID, REVISED])
    generated = tmp_path / "generated" / "revise.py"

    result = run_evolution(
        _plan(tmp_path),
        generations=2,
        keep_top=0,
        client_factory=lambda entry: client,
    )

    assert generated.read_text(encoding="utf-8") == VALID
    assert responses == []
    revision = next(
        item
        for item in result.generations[1].revisions
        if item["name"] == "revise"
    )
    assert revision["status"] == "rejected"
    assert revision["reason"] == "score_regression"
    assert revision["before"]["win_rate"] == 0.75
    assert revision["after_all_revisions"]["win_rate"] == 0.25
    assert result.generations[1].report.stats["revise"].win_rate == 0.75


def test_mixed_regressions_revert_only_rejected_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arena.evolve as evolve_module
    from dataclasses import replace

    def synthetic_report(revise_stats, second_stats) -> TournamentReport:
        return TournamentReport(
            seeds=(1,),
            max_ticks=1,
            timeout_ms=500,
            matches=(),
            stats={
                "revise": revise_stats,
                "second": second_stats,
                "wait": _stats("wait"),
            },
            confidence=0.95,
            bootstrap_iterations=1,
        )

    current_revise = _stats("revise", win_rate=0.5, avg_score_diff=0)
    current_second = _stats("second", win_rate=0.5, avg_score_diff=0)
    better_revise = _stats("revise", win_rate=0.75, avg_score_diff=1)
    worse_second = _stats("second", win_rate=0.25, avg_score_diff=-1)
    current_report = synthetic_report(current_revise, current_second)
    trial_report = synthetic_report(better_revise, worse_second)
    final_report = synthetic_report(better_revise, current_second)
    responses = [current_report, trial_report, final_report]

    monkeypatch.setattr(
        evolve_module, "run_tournament", lambda *args, **kwargs: responses.pop(0)
    )

    plan = replace(
        _plan(tmp_path),
        contenders=(
            ContenderPlan("revise", strategy="improve"),
            ContenderPlan("second", strategy="also try"),
            ContenderPlan("wait", path=WAIT),
        ),
    )

    client = SequenceClient([VALID, VALID, REVISED, REVISED])
    result = run_evolution(
        plan,
        generations=2,
        keep_top=0,
        client_factory=lambda entry: client,
    )

    assert responses == []
    generated = tmp_path / "generated"
    assert (generated / "revise.py").read_text(encoding="utf-8") == REVISED
    assert (generated / "second.py").read_text(encoding="utf-8") == VALID
    revision_status = {
        item["name"]: item["status"] for item in result.generations[1].revisions
    }
    assert revision_status == {"revise": "revised", "second": "rejected"}


def test_valid_revision_is_installed_and_outputs_champion_reports(
    tmp_path: Path,
) -> None:
    client = SequenceClient([VALID, REVISED])
    report_dir = tmp_path / "reports"
    champion_path = tmp_path / "champion.py"
    leaderboard_path = tmp_path / "leaderboard.json"

    result = run_evolution(
        _plan(tmp_path),
        generations=2,
        keep_top=0,
        client_factory=lambda entry: client,
        report_dir=report_dir,
        champion_path=champion_path,
        leaderboard_path=leaderboard_path,
    )

    generated = tmp_path / "generated" / "revise.py"
    assert result.failures == ()
    assert len(result.generations) == 2
    assert result.generations[1].revisions[0]["name"] == "revise"
    assert result.generations[1].revisions[0]["feedback_matches"] >= 1
    assert generated.read_text(encoding="utf-8") == REVISED
    assert len(client.messages) == 2

    revision_request = client.messages[1][1]["content"]
    assert "CURRENT POLICY" in revision_request
    assert VALID.strip() in revision_request
    assert "TOURNAMENT FEEDBACK" in revision_request
    assert "score_diff" in revision_request
    assert "violations" in revision_request
    assert "opponent_results" in revision_request

    assert result.champion_name
    assert result.champion_generation in {0, 1}
    assert result.champion_path == str(champion_path)
    champion_source = champion_path.read_text(encoding="utf-8")
    assert champion_source in {VALID, REVISED}

    per_generation = sorted(report_dir.glob("generation-*.json"))
    assert [path.name for path in per_generation] == [
        "generation-000.json",
        "generation-001.json",
    ]
    saved = json.loads(per_generation[1].read_text(encoding="utf-8"))
    assert saved["generation"] == 1
    assert saved["report"]["matches"]

    board = Leaderboard.load_or_new(leaderboard_path)
    assert len(board.entries) == len(result.generations)
    assert result.leaderboard == str(leaderboard_path)


def test_invalid_revision_does_not_erase_last_working_policy(tmp_path: Path) -> None:
    client = SequenceClient([VALID, INVALID])
    generated = tmp_path / "generated" / "revise.py"

    result = run_evolution(
        _plan(tmp_path),
        generations=2,
        keep_top=0,
        client_factory=lambda entry: client,
    )

    assert generated.read_text(encoding="utf-8") == VALID
    failure = result.generations[1].failures[0]
    assert failure["name"] == "revise"
    assert failure["generation"] == 1
    assert "not allowed" in failure["error"]
    assert result.generations[1].revisions == ()


def test_require_clean_rejects_smoke_violation_and_preserves_policy(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    client = SequenceClient([VALID, RAISING])
    plan = replace(_plan(tmp_path), smoke=True, require_clean=True, smoke_max_ticks=2)
    generated = tmp_path / "generated" / "revise.py"

    result = run_evolution(
        plan,
        generations=2,
        keep_top=0,
        client_factory=lambda entry: client,
    )

    assert generated.read_text(encoding="utf-8") == VALID
    failure = result.generations[1].failures[0]
    assert failure["name"] == "revise"
    assert "smoke match produced" in failure["error"]
    assert "violation" in failure["error"]


def test_failed_trial_tournament_does_not_promote_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = SequenceClient([VALID, REVISED])
    generated = tmp_path / "generated" / "revise.py"

    import arena.evolve as evolve_module

    real_run_tournament = evolve_module.run_tournament
    calls = 0

    def flaky_run(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_run_tournament(*args, **kwargs)
        raise RuntimeError("tournament exploded")

    monkeypatch.setattr(evolve_module, "run_tournament", flaky_run)

    result = run_evolution(
        _plan(tmp_path),
        generations=2,
        keep_top=0,
        client_factory=lambda entry: client,
    )

    assert generated.read_text(encoding="utf-8") == VALID
    assert result.generations[1].failures[0]["name"] == "*"
    assert "tournament exploded" in result.generations[1].failures[0]["error"]


def test_fail_fast_and_validation(tmp_path: Path) -> None:
    from dataclasses import replace

    client = SequenceClient([VALID, INVALID])
    plan = replace(_plan(tmp_path), continue_on_error=False)
    with pytest.raises(EvolutionError, match="revision failed"):
        run_evolution(
            plan,
            generations=2,
            keep_top=0,
            client_factory=lambda entry: client,
        )

    generated = tmp_path / "generated" / "revise.py"
    assert generated.read_text(encoding="utf-8") == VALID

    with pytest.raises(EvolutionError, match="generations"):
        run_evolution(plan, generations=0, client_factory=lambda entry: client)


def test_existing_only_evolution_needs_no_model(tmp_path: Path) -> None:
    result = run_evolution(
        _plan(
            tmp_path,
            contenders=(
                ContenderPlan("gather", path=GATHER),
                ContenderPlan("wait", path=WAIT),
            ),
        ),
        generations=2,
    )
    assert result.failures == ()
    assert len(result.generations) == 2
