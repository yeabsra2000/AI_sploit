"""Sandboxed subprocess policy execution for ArenaSynth v0.1.

Each contender runs in its own long-lived Python worker process. The parent
enforces a per-tick wall-clock timeout, validates every action with
``engine.sim.normalize_action``, and substitutes ``{"type": "wait"}`` on any
failure.

Isolation layers:
- ``python -I`` (no user site, environment-based path injection, or script dir)
- AST validation of imports, signatures, and dangerous builtins
- runtime import allowlist inside the worker
- minimal environment (no API keys or tokens)
- per-process memory limit (POSIX ``RLIMIT_AS``; Windows Job Object quota)
- process-tree termination on timeout, oversized output, and shutdown
- temp working directory
- bounded policy source, protocol messages, and error details

This is a best-effort sandbox, not an OS security boundary. Resource limits
and process isolation reduce blast radius; they do not make running untrusted
policy code equivalent to OS-level sandboxing.
"""

from __future__ import annotations

import ast
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from engine.sim import Violation, normalize_action

DEFAULT_TIMEOUT_MS = 50
DEFAULT_STARTUP_TIMEOUT = 5.0
DEFAULT_MEMORY_LIMIT_MB = 256

MAX_POLICY_SOURCE_BYTES = 256 * 1024
MAX_WORKER_RESPONSE_BYTES = 1024 * 1024
MAX_ERROR_DETAIL_CHARS = 2000

# Keep in sync with runner/_worker.py.
ALLOWED_MODULES = frozenset({"math", "random", "heapq", "collections", "__future__"})

BANNED_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "open",
        "eval",
        "exec",
        "compile",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "help",
        "exit",
        "quit",
        "memoryview",
    }
)

_ENV_KEYS = (
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "PATH",
    "PATHEXT",
    "COMSPEC",
    "LOCALAPPDATA",
    "APPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMDATA",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "HOME",
    "LANG",
    "LC_ALL",
)

_WAIT = {"type": "wait"}


def _resolve_python_executable() -> str:
    """Return an interpreter path that ``subprocess`` can actually launch.

    Microsoft Store Python exposes ``sys.executable`` as an app-execution
    alias under ``WindowsApps``; ``CreateProcess`` cannot launch that alias.
    The real interpreter ships inside the installed package at ``sys.prefix``.
    """
    executable = sys.executable or "python"
    if os.name != "nt":
        return executable
    if "windowsapps" in executable.lower():
        candidates = (
            Path(sys.prefix) / "python.exe",
            Path(sys.base_prefix) / "python.exe",
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return executable


class PolicyValidationError(ValueError):
    """Raised when a policy script violates the static contract."""


class _WorkerTimeout(Exception):
    pass


class _WorkerEOF(Exception):
    pass


class _WorkerOutputTooLarge(Exception):
    pass


_OVERSIZE = object()


def _readline_bounded(stream, limit: int) -> str | object:
    """Read one line, returning ``_OVERSIZE`` before it exceeds ``limit``."""
    pieces: list[str] = []
    total_bytes = 0
    while True:
        character = stream.read(1)
        if character == "":
            return "".join(pieces) if pieces else ""
        pieces.append(character)
        total_bytes += len(character.encode("utf-8"))
        if total_bytes > limit:
            return _OVERSIZE
        if character == "\n":
            return "".join(pieces)


class _LineReader:
    """Read bounded lines from a pipe with a timeout, without blocking."""

    def __init__(self, stream) -> None:
        self._lines: queue.Queue = queue.Queue()
        self._thread = threading.Thread(
            target=self._pump,
            args=(stream, self._lines),
            daemon=True,
            name="arena-policy-reader",
        )
        self._thread.start()

    @staticmethod
    def _pump(stream, lines: queue.Queue) -> None:
        try:
            while True:
                line = _readline_bounded(stream, MAX_WORKER_RESPONSE_BYTES)
                if line is _OVERSIZE:
                    lines.put(_OVERSIZE)
                    return
                if line == "":
                    break
                lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            lines.put(None)

    def read(self, timeout: float) -> str:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise _WorkerTimeout(f"no response within {timeout:.3f}s") from exc
        if line is None:
            raise _WorkerEOF("worker closed its output stream")
        if line is _OVERSIZE:
            raise _WorkerOutputTooLarge(
                f"worker response exceeds {MAX_WORKER_RESPONSE_BYTES} bytes"
            )
        return line


def validate_policy_source(source: str, filename: str = "<policy>") -> ast.Module:
    """Validate policy source against the ArenaSynth contract.

    Returns the parsed AST. Raises ``PolicyValidationError`` on syntax errors,
    disallowed imports, a missing/malformed ``decide`` signature, or use of
    banned builtins and dunder attributes.
    """
    if not isinstance(source, str):
        raise PolicyValidationError("policy source must be a string")
    try:
        source_bytes = len(source.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise PolicyValidationError("policy source is not valid UTF-8") from exc
    if source_bytes > MAX_POLICY_SOURCE_BYTES:
        raise PolicyValidationError(
            f"policy source exceeds {MAX_POLICY_SOURCE_BYTES} bytes"
        )

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise PolicyValidationError(
            f"syntax error: {exc.msg} (line {exc.lineno})"
        ) from exc

    decide_defs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "decide"
    ]
    if not decide_defs:
        raise PolicyValidationError("policy must define a top-level sync decide(obs, meta)")
    if len(decide_defs) > 1:
        raise PolicyValidationError("policy defines decide more than once")

    decide = decide_defs[0]
    args = decide.args
    positional = [argument.arg for argument in [*args.posonlyargs, *args.args]]
    if positional != ["obs", "meta"]:
        raise PolicyValidationError(
            "decide must have exactly two positional parameters named obs and meta"
        )
    if args.vararg is not None or args.kwonlyargs or args.kwarg is not None:
        raise PolicyValidationError("decide must not accept *args, **kwargs, or keyword-only args")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_MODULES:
                    raise PolicyValidationError(
                        f"import of {alias.name!r} is not allowed "
                        f"(allowed: {', '.join(sorted(ALLOWED_MODULES))})"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise PolicyValidationError("relative imports are not allowed")
            top = (node.module or "").split(".")[0]
            if top not in ALLOWED_MODULES:
                raise PolicyValidationError(
                    f"import from {node.module!r} is not allowed "
                    f"(allowed: {', '.join(sorted(ALLOWED_MODULES))})"
                )
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES:
                raise PolicyValidationError(f"use of {node.id!r} is not allowed")
            if node.id.startswith("__") and node.id.endswith("__"):
                raise PolicyValidationError(f"use of dunder name {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise PolicyValidationError(
                    f"access to dunder attribute {node.attr!r} is not allowed"
                )

    return tree


def validate_policy_file(script_path: str | os.PathLike[str]) -> ast.Module:
    path = Path(script_path)
    try:
        if path.stat().st_size > MAX_POLICY_SOURCE_BYTES:
            raise PolicyValidationError(
                f"policy source exceeds {MAX_POLICY_SOURCE_BYTES} bytes"
            )
        source = path.read_text(encoding="utf-8-sig")
    except PolicyValidationError:
        raise
    except (OSError, UnicodeError) as exc:
        raise PolicyValidationError(f"cannot read policy: {exc}") from exc
    return validate_policy_source(source, filename=str(path))


def _kill_process_tree(process: subprocess.Popen) -> None:
    """Force-stop a worker and any children it created."""
    if os.name == "nt" and process.pid is not None:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            completed = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=2.0,
                creationflags=creationflags,
            )
            if completed.returncode == 0 or process.poll() is not None:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass

    try:
        process.kill()
    except OSError:
        pass


class SandboxedPolicy:
    """Engine-compatible policy callable backed by an isolated worker.

    ``decide`` never raises; it returns a canonical action or ``{"type":
    "wait"}`` and appends a ``Violation`` describing the failure.

    A timed-out or crashed worker is killed. The next tick starts a fresh
    worker, so any state the policy kept in module globals is lost.
    """

    def __init__(
        self,
        script_path: str | os.PathLike[str],
        *,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        memory_limit_mb: int | None = DEFAULT_MEMORY_LIMIT_MB,
        python_executable: str | None = None,
    ) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        if startup_timeout <= 0:
            raise ValueError("startup_timeout must be positive")

        self.script_path = Path(script_path).resolve()
        self.timeout_ms = int(timeout_ms)
        self.startup_timeout = float(startup_timeout)
        self.memory_limit_mb = memory_limit_mb
        self.python_executable = python_executable or _resolve_python_executable()

        self._process: subprocess.Popen | None = None
        self._reader: _LineReader | None = None
        self._temp_dir: tempfile.TemporaryDirectory | None = None
        self._starts = 0
        self._violations: list[Violation] = []
        self._load_error: str | None = None
        self._invalid = False
        self._permanent_failure = False
        self._reported_load_error = False

        try:
            validate_policy_file(self.script_path)
        except PolicyValidationError as exc:
            self._invalid = True
            self._load_error = str(exc)

    @property
    def valid(self) -> bool:
        """True when the script passed static validation and has not failed to load."""
        return not self._invalid and self._load_error is None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def violations(self) -> tuple[Violation, ...]:
        return tuple(self._violations)

    @property
    def starts(self) -> int:
        """Number of worker processes started (restarts included)."""
        return self._starts

    def reset_violations(self) -> None:
        self._violations.clear()

    def __call__(self, obs: dict, meta: dict) -> dict:
        return self.decide(obs, meta)

    def decide(self, obs: dict, meta: dict) -> dict:
        if not self._ensure_worker(meta):
            return dict(_WAIT)

        try:
            request = json.dumps({"obs": obs, "meta": meta}, allow_nan=False) + "\n"
        except (TypeError, ValueError) as exc:
            self._record("protocol_error", f"observation is not JSON-safe: {exc}", meta)
            return dict(_WAIT)

        process = self._process
        reader = self._reader
        if process is None or process.stdin is None or reader is None:
            self._record("protocol_error", "worker is not available", meta)
            self._stop()
            return dict(_WAIT)
        try:
            process.stdin.write(request)
            process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self._record("worker_exit", f"could not send tick: {exc}", meta)
            self._stop()
            return dict(_WAIT)

        try:
            line = reader.read(self.timeout_ms / 1000.0)
        except _WorkerTimeout:
            self._record(
                "timeout",
                f"decide exceeded {self.timeout_ms} ms",
                meta,
            )
            self._stop()
            return dict(_WAIT)
        except _WorkerOutputTooLarge as exc:
            self._record("protocol_error", str(exc), meta)
            self._stop()
            return dict(_WAIT)
        except _WorkerEOF:
            self._record("worker_exit", "worker closed stdout during decide", meta)
            self._stop()
            return dict(_WAIT)

        try:
            payload = json.loads(line)
        except ValueError as exc:
            self._record("protocol_error", f"invalid worker response: {exc}", meta)
            self._stop()
            return dict(_WAIT)
        if not isinstance(payload, dict):
            self._record("protocol_error", "worker response must be a JSON object", meta)
            self._stop()
            return dict(_WAIT)
        if "error" in payload:
            self._record("policy_error", str(payload["error"]), meta)
            return dict(_WAIT)

        action, error = normalize_action(payload.get("action"))
        if action is None:
            self._record("invalid_action", error or "invalid action", meta)
            return dict(_WAIT)
        return action

    def close(self) -> None:
        self._stop()
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except OSError:
                pass
            self._temp_dir = None

    def __enter__(self) -> "SandboxedPolicy":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _ensure_worker(self, meta: dict) -> bool:
        if self._invalid or self._permanent_failure:
            self._report_load_error_once(meta)
            return False

        process = self._process
        if process is not None:
            if process.poll() is None:
                return True
            code = process.returncode
            self._record("worker_exit", f"worker exited with code {code}", meta)
            self._stop()

        return self._start(meta)

    def _start(self, meta: dict) -> bool:
        try:
            if self._temp_dir is None:
                self._temp_dir = tempfile.TemporaryDirectory(prefix="arenasynth-policy-")
            command = [
                self.python_executable,
                "-I",
                "-u",
                str(Path(__file__).with_name("_worker.py")),
                "--policy",
                str(self.script_path),
            ]
            if self.memory_limit_mb:
                command.extend(["--memory-limit-mb", str(int(self.memory_limit_mb))])

            creationflags = 0
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
                cwd=self._temp_dir.name,
                env=self._child_env(),
                creationflags=creationflags,
            )
        except (OSError, ValueError) as exc:
            self._fail_load(f"could not start worker: {exc}", meta)
            return False

        self._starts += 1
        stdout = self._process.stdout
        if stdout is None:
            self._fail_load("worker stdout is unavailable", meta)
            return False
        self._reader = _LineReader(stdout)

        try:
            line = self._reader.read(self.startup_timeout)
        except _WorkerTimeout:
            self._fail_load(
                f"worker startup exceeded {self.startup_timeout:g}s",
                meta,
            )
            return False
        except _WorkerOutputTooLarge as exc:
            self._fail_load(str(exc), meta)
            return False
        except _WorkerEOF:
            self._fail_load("worker exited during startup", meta)
            return False

        try:
            handshake = json.loads(line)
        except ValueError as exc:
            self._fail_load(f"invalid startup response: {exc}", meta)
            return False

        if not isinstance(handshake, dict) or not handshake.get("ready"):
            detail = "worker failed to initialise"
            if isinstance(handshake, dict):
                detail = str(handshake.get("error", detail))
            self._fail_load(detail, meta)
            return False

        return True

    def _fail_load(self, detail: str, meta: dict) -> None:
        self._load_error = detail
        self._permanent_failure = True
        self._report_load_error_once(meta)
        self._stop()

    def _report_load_error_once(self, meta: dict) -> None:
        if self._reported_load_error:
            return
        self._reported_load_error = True
        self._record("policy_load_error", self._load_error or "policy failed to load", meta)

    def _record(self, kind: str, detail: str, meta: dict) -> None:
        try:
            tick = int(meta.get("tick", 0))
        except (TypeError, ValueError):
            tick = 0
        try:
            agent_id = int(meta.get("agent_id", -1))
        except (TypeError, ValueError):
            agent_id = -1
        detail_text = str(detail)
        if len(detail_text) > MAX_ERROR_DETAIL_CHARS:
            detail_text = detail_text[:MAX_ERROR_DETAIL_CHARS] + "...[truncated]"
        self._violations.append(
            Violation(
                agent_id=agent_id,
                tick=tick,
                kind=kind,
                detail=detail_text,
            )
        )

    def _stop(self) -> None:
        process = self._process
        self._process = None
        self._reader = None
        if process is None:
            return

        try:
            if process.stdin is not None:
                process.stdin.close()
        except (OSError, ValueError):
            pass

        try:
            process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            _kill_process_tree(process)
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                    process.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass

        try:
            if process.stdout is not None:
                process.stdout.close()
        except (OSError, ValueError):
            pass

    def _child_env(self) -> dict[str, str]:
        environment = {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}
        environment["PYTHONIOENCODING"] = "utf-8"
        return environment
