"""Unit and integration tests for the sandboxed policy runner."""

from __future__ import annotations

import io
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from engine import generate_world, run_match
from runner import (
    PolicyValidationError,
    SandboxedPolicy,
    validate_policy_file,
    validate_policy_source,
)
from runner.sandbox import (
    MAX_ERROR_DETAIL_CHARS,
    MAX_POLICY_SOURCE_BYTES,
    MAX_WORKER_RESPONSE_BYTES,
    _LineReader,
    _WorkerOutputTooLarge,
    _resolve_python_executable,
)

FIXTURES = Path(__file__).parent / "fixtures"
WAIT = {"type": "wait"}


def _meta(tick: int = 0, agent_id: int = 0) -> dict:
    return {
        "tick": tick,
        "agent_id": agent_id,
        "seed": 0,
        "max_ticks": 200,
        "width": 16,
        "height": 16,
        "vision_radius": 4,
        "agent_count": 2,
        "alive_agents": [0, 1],
    }


@contextmanager
def _sandbox(name: str, **kwargs):
    kwargs.setdefault("timeout_ms", 500)
    policy = SandboxedPolicy(FIXTURES / name, **kwargs)
    try:
        yield policy
    finally:
        policy.close()


def test_validate_accepts_contract_policy() -> None:
    tree = validate_policy_source(
        "from __future__ import annotations\n"
        "import math, random, heapq\n"
        "from collections import deque\n"
        "\n"
        "def decide(obs: dict, meta: dict) -> dict:\n"
        "    queue = deque()\n"
        "    queue.append('wait')\n"
        "    return {'type': queue.popleft()}\n"
    )
    assert tree is not None


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef decide(obs, meta):\n    return {'type': 'wait'}\n",
        "from subprocess import run\ndef decide(obs, meta):\n    return {'type': 'wait'}\n",
        "from . import helper\ndef decide(obs, meta):\n    return {'type': 'wait'}\n",
        "def decide(obs):\n    return {'type': 'wait'}\n",
        "def decide(obs, meta, extra):\n    return {'type': 'wait'}\n",
        "def decide(obs, meta, *args):\n    return {'type': 'wait'}\n",
        "def decide(obs, meta, **kwargs):\n    return {'type': 'wait'}\n",
        "async def decide(obs, meta):\n    return {'type': 'wait'}\n",
        "def helper():\n    return 1\n",
        "def decide(obs, meta):\n    return eval('1')\n",
        "def decide(obs, meta):\n    return globals()\n",
        "def decide(obs, meta):\n    return (1).__class__\n",
        "def decide(obs, meta)\n    return {'type': 'wait'}\n",
    ],
)
def test_validate_rejects_bad_policies(source: str) -> None:
    with pytest.raises(PolicyValidationError):
        validate_policy_source(source)


def test_valid_policy_runs_in_worker() -> None:
    with _sandbox("wait_bot.py") as policy:
        assert policy.valid is True
        assert policy.starts == 0
        assert policy({}, _meta()) == WAIT
        assert policy.starts == 1
        assert policy.violations == ()


def test_allowed_runtime_import_works_under_guard() -> None:
    with _sandbox("deque_bot.py") as policy:
        assert policy({}, _meta()) == WAIT
        assert policy.violations == ()


def test_invalid_action_falls_back_to_wait() -> None:
    with _sandbox("invalid_bot.py") as policy:
        assert policy({}, _meta(tick=4, agent_id=1)) == WAIT
        violation = policy.violations[0]
        assert violation.kind == "invalid_action"
        assert violation.tick == 4
        assert violation.agent_id == 1


def test_policy_exception_falls_back_to_wait() -> None:
    with _sandbox("raise_bot.py") as policy:
        assert policy({}, _meta()) == WAIT
        assert policy.violations[0].kind == "policy_error"
        assert "contender exploded" in policy.violations[0].detail


def test_policy_stdout_does_not_corrupt_protocol() -> None:
    with _sandbox("print_bot.py") as policy:
        for tick in range(3):
            assert policy({}, _meta(tick)) == WAIT
        assert policy.violations == ()


def test_module_level_print_does_not_corrupt_handshake() -> None:
    with _sandbox("noisy_module_bot.py") as policy:
        assert policy({}, _meta()) == WAIT
        assert policy.violations == ()


def test_unserializable_action_falls_back_to_wait() -> None:
    with _sandbox("unserializable_bot.py") as policy:
        assert policy({}, _meta()) == WAIT
        violation = policy.violations[0]
        assert violation.kind == "policy_error"
        assert "serializable" in violation.detail.lower()


def test_timeout_falls_back_and_restarts_worker() -> None:
    with _sandbox("slow_bot.py", timeout_ms=50) as policy:
        assert policy({}, _meta(tick=0)) == WAIT
        assert policy.violations[0].kind == "timeout"
        assert policy.starts == 1

        assert policy({}, _meta(tick=1)) == WAIT
        assert policy.starts == 2
        assert len(policy.violations) == 1


def test_module_error_is_reported_once() -> None:
    with _sandbox("module_error_bot.py") as policy:
        assert policy.valid is True
        assert policy({}, _meta()) == WAIT

        violation = policy.violations[0]
        assert violation.kind == "policy_load_error"
        assert "module exploded" in violation.detail
        assert policy.starts == 1
        assert policy.valid is False

        assert policy({}, _meta(tick=1)) == WAIT
        assert policy.starts == 1
        assert len(policy.violations) == 1


def test_statically_invalid_policy_never_starts_worker() -> None:
    with _sandbox("bad_import_bot.py") as policy:
        assert policy.valid is False
        assert policy.load_error
        assert policy({}, _meta()) == WAIT
        assert policy.violations[0].kind == "policy_load_error"
        assert policy.starts == 0


def test_missing_policy_file_is_invalid() -> None:
    policy = SandboxedPolicy(FIXTURES / "does_not_exist.py")
    try:
        assert policy.valid is False
        assert "cannot read policy" in (policy.load_error or "")
        assert policy({}, _meta()) == WAIT
        assert policy.violations[0].kind == "policy_load_error"
    finally:
        policy.close()


def test_run_match_with_sandboxed_policies() -> None:
    with _sandbox("gather_bot.py") as first, _sandbox("wait_bot.py") as second:
        result = run_match(
            generate_world(3, max_ticks=5),
            {0: first, 1: second},
        )

        assert result.steps == 5
        assert result.state.tick == 5
        assert result.violations == ()
        assert first.violations == ()
        assert second.violations == ()
        assert first.starts == 1
        assert second.starts == 1


def test_timeout_falls_back_inside_a_match() -> None:
    with _sandbox("slow_bot.py", timeout_ms=50) as slow, _sandbox("wait_bot.py") as steady:
        result = run_match(
            generate_world(1, max_ticks=2),
            {0: slow, 1: steady},
        )

        assert result.steps == 2
        assert result.state.tick == 2
        assert [violation.kind for violation in slow.violations] == ["timeout"]
        assert steady.violations == ()


@pytest.mark.skipif(os.name != "nt", reason="Windows app-execution aliases")
def test_windows_apps_alias_resolves_to_real_python(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_python = tmp_path / "python.exe"
    real_python.touch()
    monkeypatch.setattr(
        sys,
        "executable",
        str(tmp_path / "WindowsApps" / "python.exe"),
    )
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path))

    assert _resolve_python_executable() == str(real_python)


def test_oversized_policy_source_is_rejected_before_parsing(
    tmp_path: Path,
) -> None:
    valid_decide = "def decide(obs, meta):\n    return {'type': 'wait'}\n"
    source = ("#" + "x" * MAX_POLICY_SOURCE_BYTES + "\n" + valid_decide)

    with pytest.raises(PolicyValidationError, match="policy source exceeds"):
        validate_policy_source(source)

    policy_path = tmp_path / "oversized.py"
    policy_path.write_text(source, encoding="utf-8")
    with pytest.raises(PolicyValidationError, match="policy source exceeds"):
        validate_policy_file(policy_path)


def test_line_reader_rejects_oversized_protocol_lines() -> None:
    stream = io.StringIO("x" * (MAX_WORKER_RESPONSE_BYTES + 1) + "\n")
    reader = _LineReader(stream)
    try:
        with pytest.raises(_WorkerOutputTooLarge, match="worker response exceeds"):
            reader.read(1.0)
    finally:
        stream.close()
        reader._thread.join(timeout=1.0)


def test_oversized_worker_action_is_bounded_and_worker_recovers(
    tmp_path: Path,
) -> None:
    policy_path = tmp_path / "oversized_output.py"
    policy_path.write_text(
        "def decide(obs, meta):\n"
        "    if obs.get('tick', 0) == 0:\n"
        "        return {'type': 'wait', "
        f"'padding': 'x' * {MAX_WORKER_RESPONSE_BYTES + 1}}}\n"
        "    return {'type': 'wait'}\n",
        encoding="utf-8",
    )

    policy = SandboxedPolicy(policy_path, timeout_ms=500)
    try:
        assert policy({"tick": 0}, _meta(tick=0)) == WAIT
        violation = policy.violations[0]
        assert violation.kind == "policy_error"
        assert "serialized response exceeds" in violation.detail
        assert len(violation.detail) <= MAX_ERROR_DETAIL_CHARS + len("...[truncated]")
        assert policy.starts == 1

        assert policy({"tick": 1}, _meta(tick=1)) == WAIT
        assert len(policy.violations) == 1
    finally:
        policy.close()


def test_huge_exception_detail_is_truncated_and_worker_recovers(
    tmp_path: Path,
) -> None:
    policy_path = tmp_path / "huge_exception.py"
    policy_path.write_text(
        "def decide(obs, meta):\n"
        "    if obs.get('tick', 0) == 0:\n"
        f"        raise ValueError('x' * {MAX_ERROR_DETAIL_CHARS * 4})\n"
        "    return {'type': 'wait'}\n",
        encoding="utf-8",
    )

    policy = SandboxedPolicy(policy_path, timeout_ms=500)
    try:
        assert policy({"tick": 0}, _meta(tick=0)) == WAIT
        violation = policy.violations[0]
        assert violation.kind == "policy_error"
        assert violation.detail.endswith("...[truncated]")
        assert len(violation.detail) <= MAX_ERROR_DETAIL_CHARS + len("...[truncated]")

        assert policy({"tick": 1}, _meta(tick=1)) == WAIT
        assert len(policy.violations) == 1
    finally:
        policy.close()


def test_systemexit_is_isolated_and_worker_recovers(tmp_path: Path) -> None:
    policy_path = tmp_path / "system_exit.py"
    policy_path.write_text(
        "def decide(obs, meta):\n"
        "    if obs.get('tick', 0) == 0:\n"
        "        raise SystemExit('policy requested exit')\n"
        "    return {'type': 'wait'}\n",
        encoding="utf-8",
    )

    policy = SandboxedPolicy(policy_path, timeout_ms=500)
    try:
        assert policy({"tick": 0}, _meta(tick=0)) == WAIT
        assert policy.violations[0].kind == "policy_error"
        assert policy({"tick": 1}, _meta(tick=1)) == WAIT
        assert len(policy.violations) == 1
        assert policy.starts == 1
    finally:
        policy.close()


def test_recursion_error_is_isolated_and_worker_recovers(tmp_path: Path) -> None:
    policy_path = tmp_path / "recursion.py"
    policy_path.write_text(
        "def decide(obs, meta):\n"
        "    if obs.get('tick', 0) == 0:\n"
        "        return decide(obs, meta)\n"
        "    return {'type': 'wait'}\n",
        encoding="utf-8",
    )

    policy = SandboxedPolicy(policy_path, timeout_ms=500)
    try:
        assert policy({"tick": 0}, _meta(tick=0)) == WAIT
        assert policy.violations[0].kind == "policy_error"
        assert policy({"tick": 1}, _meta(tick=1)) == WAIT
        assert len(policy.violations) == 1
    finally:
        policy.close()


def test_memory_error_is_isolated_and_worker_recovers(tmp_path: Path) -> None:
    policy_path = tmp_path / "memory_error.py"
    policy_path.write_text(
        "def decide(obs, meta):\n"
        "    if obs.get('tick', 0) == 0:\n"
        "        raise MemoryError('simulated memory pressure')\n"
        "    return {'type': 'wait'}\n",
        encoding="utf-8",
    )

    policy = SandboxedPolicy(policy_path, timeout_ms=500)
    try:
        assert policy({"tick": 0}, _meta(tick=0)) == WAIT
        assert policy.violations[0].kind == "policy_error"
        assert policy({"tick": 1}, _meta(tick=1)) == WAIT
        assert len(policy.violations) == 1
    finally:
        policy.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
def test_windows_job_object_applies_hard_memory_limit(tmp_path: Path) -> None:
    policy_path = tmp_path / "windows_memory_bomb.py"
    policy_path.write_text(
        "def decide(obs, meta):\n"
        "    if obs.get('tick', 0) == 0:\n"
        "        payload = bytearray(128 * 1024 * 1024)\n"
        "    return {'type': 'wait'}\n",
        encoding="utf-8",
    )

    policy = SandboxedPolicy(
        policy_path,
        timeout_ms=1000,
        memory_limit_mb=32,
    )
    try:
        assert policy({"tick": 0}, _meta(tick=0)) == WAIT
        violation = policy.violations[0]
        assert violation.kind == "policy_error"
        assert "MemoryError" in violation.detail
        assert policy.starts == 1

        assert policy({"tick": 1}, _meta(tick=1)) == WAIT
        assert len(policy.violations) == 1
        assert policy.starts == 1
    finally:
        policy.close()


def test_policy_output_flooding_does_not_corrupt_or_block_protocol(
    tmp_path: Path,
) -> None:
    policy_path = tmp_path / "output_flood.py"
    policy_path.write_text(
        "def decide(obs, meta):\n"
        "    print('x' * 100_000)\n"
        "    print('noise')\n"
        "    return {'type': 'wait'}\n",
        encoding="utf-8",
    )

    policy = SandboxedPolicy(policy_path, timeout_ms=500)
    try:
        for tick in range(3):
            assert policy({"tick": tick}, _meta(tick=tick)) == WAIT
        assert policy.violations == ()
        assert policy.starts == 1
    finally:
        policy.close()
