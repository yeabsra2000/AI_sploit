"""Replay recording, JSON export, and loading for AI Sploit v0.1."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from engine import generate_world, match_status, run_match
from runner import (
    DEFAULT_STARTUP_TIMEOUT,
    DEFAULT_TIMEOUT_MS,
    SandboxedPolicy,
)

REPLAY_VERSION = 1


@dataclass(frozen=True)
class Replay:
    """A complete match log ready for JSON export and browser playback."""

    seed: int
    max_ticks: int
    width: int
    height: int
    contenders: tuple[str, str]
    frames: tuple[dict, ...]
    winner: str | None
    violations: tuple[dict, ...]
    shift_interval: int = 0

    def to_dict(self) -> dict:
        return {
            "version": REPLAY_VERSION,
            "seed": self.seed,
            "max_ticks": self.max_ticks,
            "width": self.width,
            "height": self.height,
            "contenders": list(self.contenders),
            "winner": self.winner,
            "shift_interval": self.shift_interval,
            "frames": [dict(frame) for frame in self.frames],
            "violations": [dict(violation) for violation in self.violations],
        }

    @classmethod
    def from_dict(cls, data: object) -> "Replay":
        if not isinstance(data, dict):
            raise ValueError("replay must be a JSON object")
        version = data.get("version")
        if version != REPLAY_VERSION:
            raise ValueError(
                f"unsupported replay version: {version!r} (expected {REPLAY_VERSION})"
            )

        contenders = data.get("contenders")
        if not isinstance(contenders, list) or len(contenders) != 2:
            raise ValueError("replay.contenders must be a list of two names")
        frames = data.get("frames")
        if not isinstance(frames, list) or not frames:
            raise ValueError("replay.frames must be a non-empty list")
        violations = data.get("violations", [])
        if not isinstance(violations, list):
            raise ValueError("replay.violations must be a list")

        return cls(
            seed=int(data["seed"]),
            max_ticks=int(data["max_ticks"]),
            width=int(data["width"]),
            height=int(data["height"]),
            contenders=(str(contenders[0]), str(contenders[1])),
            frames=tuple(frames),
            winner=data.get("winner"),
            violations=tuple(violations),
            shift_interval=int(data.get("shift_interval", 0)),
        )


def record_match(
    seed: int,
    contenders: Sequence[str | os.PathLike[str]],
    *,
    names: Sequence[str] | None = None,
    max_ticks: int = 200,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    shift_interval: int = 0,
) -> Replay:
    """Run one sandboxed match and capture every frame."""
    if max_ticks <= 0:
        raise ValueError("max_ticks must be positive")
    if shift_interval < 0:
        raise ValueError("shift_interval must not be negative")
    if len(contenders) != 2:
        raise ValueError("a replay needs exactly two contenders")

    paths = [Path(contender) for contender in contenders]
    if names is None:
        name_pair = (paths[0].stem, paths[1].stem)
    else:
        if len(names) != 2:
            raise ValueError("names must contain exactly two entries")
        name_pair = (str(names[0]), str(names[1]))
    if name_pair[0] == name_pair[1]:
        raise ValueError("contender names must be distinct")

    state = generate_world(
        int(seed),
        max_ticks=max_ticks,
        shift_interval=shift_interval,
    )
    with SandboxedPolicy(
        paths[0],
        timeout_ms=timeout_ms,
        startup_timeout=startup_timeout,
    ) as policy0, SandboxedPolicy(
        paths[1],
        timeout_ms=timeout_ms,
        startup_timeout=startup_timeout,
    ) as policy1:
        result = run_match(state, {0: policy0, 1: policy1})
        violations = (
            tuple(result.violations)
            + tuple(policy0.violations)
            + tuple(policy1.violations)
        )

    _, winner_id = match_status(result.state)
    winner = None if winner_id is None else name_pair[winner_id]

    return Replay(
        seed=int(seed),
        max_ticks=max_ticks,
        width=state.width,
        height=state.height,
        contenders=name_pair,
        frames=result.frames,
        winner=winner,
        violations=tuple(violation.to_dict() for violation in violations),
        shift_interval=shift_interval,
    )


def save_replay(replay: Replay, path: str | os.PathLike[str]) -> Path:
    """Write a replay as pretty-printed JSON, creating parent directories."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(replay.to_dict(), indent=2),
        encoding="utf-8",
    )
    return destination


def load_replay(path: str | os.PathLike[str]) -> Replay:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Replay.from_dict(data)
