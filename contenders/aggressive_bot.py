"""Baseline contender: chase the nearest visible enemy and attack when adjacent."""

from __future__ import annotations

DIRECTIONS = {
    "N": (0, -1),
    "S": (0, 1),
    "E": (1, 0),
    "W": (-1, 0),
}


def _blocked(obs: dict, x: int, y: int) -> bool:
    grid = obs["grid"]
    gx = x - grid["x0"]
    gy = y - grid["y0"]
    if not (0 <= gy < len(grid["rows"]) and 0 <= gx < len(grid["rows"][gy])):
        return True
    if grid["rows"][gy][gx] == "#":
        return True
    for agent in obs["agents"]:
        if agent["x"] == x and agent["y"] == y:
            return True
    return False


def _step_toward(obs: dict, target: dict) -> dict:
    me = obs["self"]
    dx = target["x"] - me["x"]
    dy = target["y"] - me["y"]

    horizontal = "E" if dx > 0 else "W" if dx < 0 else None
    vertical = "S" if dy > 0 else "N" if dy < 0 else None
    if abs(dx) >= abs(dy):
        order = [horizontal, vertical]
    else:
        order = [vertical, horizontal]

    for direction in order:
        if direction is None:
            continue
        step_x, step_y = DIRECTIONS[direction]
        if not _blocked(obs, me["x"] + step_x, me["y"] + step_y):
            return {"type": "move", "dir": direction}

    for direction, (step_x, step_y) in DIRECTIONS.items():
        if not _blocked(obs, me["x"] + step_x, me["y"] + step_y):
            return {"type": "move", "dir": direction}
    return {"type": "wait"}


def _explore(obs: dict, meta: dict) -> dict:
    me = obs["self"]
    directions = ("N", "E", "S", "W")
    start = meta["tick"] % len(directions)
    for offset in range(len(directions)):
        direction = directions[(start + offset) % len(directions)]
        dx, dy = DIRECTIONS[direction]
        if not _blocked(obs, me["x"] + dx, me["y"] + dy):
            return {"type": "move", "dir": direction}
    return {"type": "wait"}


def decide(obs: dict, meta: dict) -> dict:
    me = obs["self"]

    adjacent = []
    for enemy in obs["agents"]:
        dx = enemy["x"] - me["x"]
        dy = enemy["y"] - me["y"]
        if abs(dx) + abs(dy) == 1:
            adjacent.append((enemy, dx, dy))

    if adjacent:
        if me["energy"] >= 1:
            _, dx, dy = min(adjacent, key=lambda item: item[0]["health"])
            direction = "E" if dx > 0 else "W" if dx < 0 else "S" if dy > 0 else "N"
            return {"type": "attack", "dir": direction}
        for resource in obs["resources"]:
            if abs(resource["x"] - me["x"]) + abs(resource["y"] - me["y"]) <= 1:
                return {"type": "gather"}
        return {"type": "wait"}

    if obs["agents"]:
        target = min(
            obs["agents"],
            key=lambda enemy: (
                abs(enemy["x"] - me["x"]) + abs(enemy["y"] - me["y"]),
                enemy["health"],
            ),
        )
        return _step_toward(obs, target)

    for resource in obs["resources"]:
        if abs(resource["x"] - me["x"]) + abs(resource["y"] - me["y"]) <= 1:
            return {"type": "gather"}

    return _explore(obs, meta)
