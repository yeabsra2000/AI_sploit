"""Standalone policy worker for ArenaSynth's sandboxed runner.

Launched as::

    python -I -u _worker.py --policy PATH [--memory-limit-mb N]

Speaks one JSON object per line on stdout. Policy output is redirected to
stderr so prints cannot corrupt the protocol.
"""

from __future__ import annotations

import builtins
import json
import os
import sys

ALLOWED_MODULES = frozenset({"math", "random", "heapq", "collections", "__future__"})

# Keep in sync with runner/sandbox.py.
MAX_WORKER_RESPONSE_BYTES = 1024 * 1024
MAX_ERROR_DETAIL_CHARS = 2000

_WINDOWS_JOB_HANDLE = None


def _set_windows_memory_limit(megabytes: int) -> None:
    """Assign this worker to a Job Object with a hard process-memory quota."""
    import ctypes
    from ctypes import wintypes

    global _WINDOWS_JOB_HANDLE

    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    def error(action: str) -> OSError:
        code = ctypes.get_last_error()
        return OSError(code, f"{action}: {ctypes.FormatError(code)}")

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise error("CreateJobObjectW failed")

    try:
        information = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        information.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        information.BasicLimitInformation.ActiveProcessLimit = 1
        information.ProcessMemoryLimit = int(megabytes) * 1024 * 1024

        if not kernel32.SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ):
            raise error("SetInformationJobObject failed")

        if not kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()):
            raise error("AssignProcessToJobObject failed")
    except BaseException:
        kernel32.CloseHandle(job)
        raise

    # Keep the handle open for the lifetime of the worker. With
    # KILL_ON_JOB_CLOSE, closing it would terminate every remaining job member.
    _WINDOWS_JOB_HANDLE = job


def _set_memory_limit(megabytes: int | None) -> None:
    if not megabytes:
        return

    megabytes = int(megabytes)
    if os.name == "nt":
        _set_windows_memory_limit(megabytes)
        return

    try:
        import resource  # POSIX only
    except ImportError:
        return
    limit = megabytes * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _preload_allowed_modules() -> None:
    # Load these before installing the import guard so their internal helper
    # imports do not trip the allowlist.
    import collections  # noqa: F401
    import collections.abc  # noqa: F401
    import heapq  # noqa: F401
    import math  # noqa: F401
    import random  # noqa: F401


def _guard_imports() -> None:
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if level != 0 or top not in ALLOWED_MODULES:
            raise ImportError(f"import of {name!r} is blocked by ArenaSynth")
        return real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = guarded


def _load_policy(path: str):
    # Read and compile first; execution below runs under the import guard so
    # every policy import is checked at runtime.
    with open(path, "r", encoding="utf-8") as handle:
        source = handle.read()
    if source.startswith("\ufeff"):
        source = source[1:]
    code = compile(source, path, "exec")
    namespace = {
        "__name__": "arena_contender",
        "__file__": path,
        "__builtins__": builtins,
    }
    exec(code, namespace)
    decide = namespace.get("decide")
    if not callable(decide):
        raise AttributeError("policy does not define a callable decide(obs, meta)")
    return decide


def _detail(exc: BaseException) -> str:
    try:
        message = str(exc)
    except BaseException:  # policy-controlled exception rendering
        message = "<unprintable exception>"
    detail = f"{type(exc).__name__}: {message}"
    if len(detail) > MAX_ERROR_DETAIL_CHARS:
        detail = detail[:MAX_ERROR_DETAIL_CHARS] + "...[truncated]"
    return detail


def _write(stream, payload: dict) -> None:
    stream.write(json.dumps(payload, allow_nan=False) + "\n")
    stream.flush()


def _encode_action_response(action: object) -> str:
    encoded = json.dumps({"action": action}, allow_nan=False)
    if len(encoded.encode("utf-8")) > MAX_WORKER_RESPONSE_BYTES:
        raise ValueError(
            f"serialized response exceeds {MAX_WORKER_RESPONSE_BYTES} bytes"
        )
    return encoded


def _parse_args(argv: list[str]) -> tuple[str | None, int | None]:
    policy_path = None
    memory_limit = None
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--policy" and index + 1 < len(argv):
            policy_path = argv[index + 1]
            index += 2
        elif argument == "--memory-limit-mb" and index + 1 < len(argv):
            try:
                memory_limit = int(argv[index + 1])
            except ValueError:
                memory_limit = None
            index += 2
        else:
            index += 1
    return policy_path, memory_limit


def main(argv: list[str]) -> int:
    policy_path, memory_limit = _parse_args(argv)
    protocol = sys.stdout

    if not policy_path:
        _write(protocol, {"ready": False, "error": "missing --policy path"})
        return 2

    # Keep the protocol stream private; module-level policy prints go to stderr.
    sys.stdout = sys.stderr

    try:
        _set_memory_limit(memory_limit)
        _preload_allowed_modules()
    except BaseException as exc:  # sandbox setup must fail closed
        _write(protocol, {"ready": False, "error": _detail(exc)})
        return 1

    _guard_imports()

    try:
        decide = _load_policy(policy_path)
    except BaseException as exc:  # policy module code is untrusted
        _write(protocol, {"ready": False, "error": _detail(exc)})
        return 1

    _write(protocol, {"ready": True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise TypeError("request must be a JSON object")
            action = decide(request["obs"], request["meta"])
            encoded = _encode_action_response(action)
        except BaseException as exc:  # includes SystemExit and MemoryError
            encoded = json.dumps({"error": _detail(exc)})
        protocol.write(encoded + "\n")
        protocol.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
