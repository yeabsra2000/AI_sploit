"""Baseline contender: seeded random walk with basic resource gathering."""

from __future__ import annotations

import random

DIRECTIONS = {
    "N": (0, -1),
    "S": (0, 1),
    "E": (1, 0),
    "W": (-1, 0),
}


def _tile(obs: dict, x: int, y: int) -> str:
    grid = obs["grid"]
    gx = x - grid["x0"]
    gy = y - grid["y0"]
    if 0 <= gy < len(grid["rows"]) and 0 <= gx < len(grid["rows"][gy]):
        return grid["rows"][gy][gx]
    return "#"


def _can_move(obs: dict, x: int, y: int) -> bool:
    if _tile(obs, x, y) == "#":
        return False
    for agent in obs["agents"]:
        if agent["x"] == x and agent["y"] == y:
            return False
    return True


def decide(obs: dict, meta: dict) -> dict:
    me = obs["self"]
    rng = random.Random(
        meta["seed"] * 1_000_003 + meta["tick"] * 7_919 + meta["agent_id"] * 104_729
    )

    choices = [{"type": "wait"}]
    for direction, (dx, dy) in DIRECTIONS.items():
        if _can_move(obs, me["x"] + dx, me["y"] + dy):
            choices.append({"type": "move", "dir": direction})

    for resource in obs["resources"]:
        if abs(resource["x"] - me["x"]) + abs(resource["y"] - me["y"]) <= 1:
            choices.append({"type": "gather"})
            break

    return rng.choice(choices)
