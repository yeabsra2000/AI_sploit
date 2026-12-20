"""Deterministic world state and map generation for AI Sploit v0.1.

This module is pure: no file I/O, network access, subprocesses, or global
mutable state. Every random choice is derived from an explicit integer seed.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

# Tile characters.
FLOOR = "."
WALL = "#"
RESOURCE = "R"
SPAWN_TILES = ("1", "2")
PASSABLE = frozenset({FLOOR, RESOURCE, *SPAWN_TILES})

# SPEC.md leaves exact numbers open; these are the v0.1 defaults.
DEFAULT_WIDTH = 16
DEFAULT_HEIGHT = 16
DEFAULT_VISION_RADIUS = 4
DEFAULT_MAX_TICKS = 200
DEFAULT_WALL_DENSITY = 0.12
DEFAULT_RESOURCE_COUNT = 12

START_HEALTH = 10
START_ENERGY = 10
RESOURCE_START_AMOUNT = 5
BLOOM_RESOURCE_COUNT = 3
DEFAULT_SHIFT_INTERVAL = 0

# Rule shifts rotate through these; segment 0 is always "standard".
SHIFT_RULES = ("standard", "gold_rush", "frenzy", "famine", "bloom")

# Resolution rules shared by the engine and the tests.
GATHER_YIELD = 1
GATHER_SCORE = 1
GATHER_ENERGY = 1
ATTACK_DAMAGE = 2
ATTACK_COST = 1

_MASK64 = (1 << 64) - 1
_NEIGHBOR_DELTAS = ((0, -1), (0, 1), (1, 0), (-1, 0))


def derive_seed(seed: int, *parts: int) -> int:
    """Derive a stable 64-bit sub-seed without hashing or wall-clock time."""
    value = int(seed) & _MASK64
    for part in parts:
        value = (value * 1_000_003 + (int(part) & _MASK64)) & _MASK64
    return value


def rule_for_segment(seed: int, segment: int) -> str:
    """Return the active rule for a rule-shift segment.

    Segment ``0`` is always ``"standard"``. Later segments choose
    deterministically from ``SHIFT_RULES`` and never repeat the previous rule.
    """
    if segment <= 0:
        return "standard"
    previous = "standard"
    for index in range(1, segment + 1):
        choices = [rule for rule in SHIFT_RULES if rule != previous]
        rng = random.Random(derive_seed(seed, 41, index))
        previous = choices[rng.randrange(len(choices))]
    return previous


@dataclass(frozen=True)
class RuleEffects:
    """Concrete modifiers applied while a rule is active."""

    gather_yield: int = GATHER_YIELD
    gather_score: int = GATHER_SCORE
    gather_energy: int = GATHER_ENERGY
    gather_drain: int = GATHER_YIELD
    attack_damage: int = ATTACK_DAMAGE
    attack_cost: int = ATTACK_COST
    bloom_resources: int = 0

    def to_dict(self) -> dict:
        return {
            "gather_yield": self.gather_yield,
            "gather_score": self.gather_score,
            "gather_energy": self.gather_energy,
            "gather_drain": self.gather_drain,
            "attack_damage": self.attack_damage,
            "attack_cost": self.attack_cost,
            "bloom_resources": self.bloom_resources,
        }


RULE_EFFECTS: dict[str, RuleEffects] = {
    "standard": RuleEffects(),
    "gold_rush": RuleEffects(gather_score=3),
    "frenzy": RuleEffects(attack_damage=4),
    "famine": RuleEffects(gather_drain=2),
    "bloom": RuleEffects(bloom_resources=BLOOM_RESOURCE_COUNT),
}


def rule_effects(rule: str) -> RuleEffects:
    """Return the modifiers for ``rule`` (unknown rules behave as standard)."""
    return RULE_EFFECTS.get(rule, RULE_EFFECTS["standard"])


def active_rule_for(seed: int, tick: int, shift_interval: int) -> str:
    """Return the rule that applies while resolving ``tick``."""
    if shift_interval <= 0:
        return "standard"
    return rule_for_segment(seed, tick // shift_interval)


@dataclass(frozen=True)
class Agent:
    """One contender inside the arena."""

    id: int
    x: int
    y: int
    health: int = START_HEALTH
    energy: int = START_ENERGY
    score: int = 0
    alive: bool = True

    @property
    def position(self) -> tuple[int, int]:
        return (self.x, self.y)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "health": self.health,
            "energy": self.energy,
            "score": self.score,
            "alive": self.alive,
        }


@dataclass(frozen=True)
class WorldState:
    """Immutable snapshot of the arena at a single tick."""

    width: int
    height: int
    seed: int
    tick: int
    max_ticks: int
    vision_radius: int
    tiles: tuple[tuple[str, ...], ...]
    resources: tuple[tuple[int, int, int], ...]
    agents: tuple[Agent, ...]
    shift_interval: int = 0
    active_rule: str = "standard"

    def agent(self, agent_id: int) -> Agent:
        for candidate in self.agents:
            if candidate.id == agent_id:
                return candidate
        raise KeyError(f"unknown agent id: {agent_id}")

    @property
    def alive_agents(self) -> tuple[Agent, ...]:
        return tuple(agent for agent in self.agents if agent.alive)

    def is_inside(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def tile_at(self, x: int, y: int) -> str:
        if not self.is_inside(x, y):
            raise IndexError(f"tile ({x}, {y}) is outside the arena")
        return self.tiles[y][x]

    def is_wall(self, x: int, y: int) -> bool:
        return self.is_inside(x, y) and self.tiles[y][x] == WALL

    def is_passable(self, x: int, y: int) -> bool:
        return self.is_inside(x, y) and self.tiles[y][x] in PASSABLE

    def agent_at(self, x: int, y: int, *, alive_only: bool = True) -> Agent | None:
        for agent in self.agents:
            if agent.x == x and agent.y == y and (agent.alive or not alive_only):
                return agent
        return None

    def resource_amount(self, x: int, y: int) -> int:
        for rx, ry, amount in self.resources:
            if rx == x and ry == y:
                return amount
        return 0

    @property
    def spawns(self) -> tuple[tuple[int, int], ...]:
        found = []
        for marker in SPAWN_TILES:
            for y, row in enumerate(self.tiles):
                for x, tile in enumerate(row):
                    if tile == marker:
                        found.append((x, y))
        return tuple(found)

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "tick": self.tick,
            "max_ticks": self.max_ticks,
            "vision_radius": self.vision_radius,
            "tiles": ["".join(row) for row in self.tiles],
            "resources": [{"x": x, "y": y, "amount": amount} for x, y, amount in self.resources],
            "agents": [agent.to_dict() for agent in self.agents],
            "shift_interval": self.shift_interval,
            "active_rule": self.active_rule,
        }


def _connected(rows: Sequence[str], start: tuple[int, int], end: tuple[int, int]) -> bool:
    """Return True when two passable cells are connected through passable cells."""
    height = len(rows)
    width = len(rows[0])
    if start == end:
        return True
    seen = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in _NEIGHBOR_DELTAS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if (nx, ny) in seen or rows[ny][nx] not in PASSABLE:
                continue
            if (nx, ny) == end:
                return True
            seen.add((nx, ny))
            queue.append((nx, ny))
    return False


def path_exists(state: WorldState, start: tuple[int, int], end: tuple[int, int]) -> bool:
    """Public connectivity helper used by tests and map validation."""
    if not (state.is_passable(*start) and state.is_passable(*end)):
        return False
    rows = ["".join(row) for row in state.tiles]
    return _connected(rows, start, end)


def world_from_ascii(
    rows: Sequence[str],
    *,
    seed: int = 0,
    max_ticks: int = DEFAULT_MAX_TICKS,
    vision_radius: int = DEFAULT_VISION_RADIUS,
    resource_amounts: Mapping[tuple[int, int], int] | None = None,
    shift_interval: int = DEFAULT_SHIFT_INTERVAL,
) -> WorldState:
    """Build a state from ASCII rows.

    Symbols: ``.`` floor, ``#`` wall, ``R`` resource, ``1``/``2`` spawns.
    Exactly one of each spawn marker is required.
    """
    if (
        isinstance(shift_interval, bool)
        or not isinstance(shift_interval, int)
        or shift_interval < 0
    ):
        raise ValueError("shift_interval must be a non-negative integer")
    if not rows:
        raise ValueError("layout must contain at least one row")
    height = len(rows)
    width = len(rows[0])
    if width == 0:
        raise ValueError("layout rows must not be empty")
    if any(len(row) != width for row in rows):
        raise ValueError("all layout rows must have the same width")

    allowed = {FLOOR, WALL, RESOURCE, *SPAWN_TILES}
    spawn_positions: dict[str, tuple[int, int]] = {}
    resources: list[tuple[int, int, int]] = []
    for y, row in enumerate(rows):
        for x, tile in enumerate(row):
            if tile not in allowed:
                raise ValueError(f"unknown tile {tile!r} at ({x}, {y})")
            if tile in SPAWN_TILES:
                if tile in spawn_positions:
                    raise ValueError(f"duplicate spawn tile {tile!r}")
                spawn_positions[tile] = (x, y)
            elif tile == RESOURCE:
                amount = RESOURCE_START_AMOUNT
                if resource_amounts is not None:
                    amount = int(resource_amounts.get((x, y), amount))
                if amount <= 0:
                    raise ValueError(f"resource at ({x}, {y}) must have a positive amount")
                resources.append((x, y, amount))

    for marker in SPAWN_TILES:
        if marker not in spawn_positions:
            raise ValueError(f"layout must contain spawn tile {marker!r}")

    agents = tuple(
        Agent(id=int(marker) - 1, x=spawn_positions[marker][0], y=spawn_positions[marker][1])
        for marker in SPAWN_TILES
    )
    resources.sort(key=lambda item: (item[1], item[0]))
    return WorldState(
        width=width,
        height=height,
        seed=seed,
        tick=0,
        max_ticks=max_ticks,
        vision_radius=vision_radius,
        tiles=tuple(tuple(row) for row in rows),
        resources=tuple(resources),
        agents=agents,
        shift_interval=shift_interval,
    )


def generate_world(
    seed: int,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    wall_density: float = DEFAULT_WALL_DENSITY,
    resource_count: int = DEFAULT_RESOURCE_COUNT,
    max_ticks: int = DEFAULT_MAX_TICKS,
    vision_radius: int = DEFAULT_VISION_RADIUS,
    shift_interval: int = DEFAULT_SHIFT_INTERVAL,
) -> WorldState:
    """Generate a deterministic arena for the given seed.

    The border is always wall, agents spawn in opposite interior corners, and
    the generator retries until a path connects both spawns. Resources are
    passable nodes placed on open floor tiles.
    """
    if (
        isinstance(shift_interval, bool)
        or not isinstance(shift_interval, int)
        or shift_interval < 0
    ):
        raise ValueError("shift_interval must be a non-negative integer")
    if width < 5 or height < 5:
        raise ValueError("arena must be at least 5x5")
    if not 0.0 <= wall_density < 1.0:
        raise ValueError("wall_density must be in [0.0, 1.0)")
    if resource_count < 0:
        raise ValueError("resource_count must be non-negative")

    spawns = ((1, 1), (width - 2, height - 2))
    interior = [
        (x, y)
        for y in range(1, height - 1)
        for x in range(1, width - 1)
        if (x, y) not in spawns
    ]
    wall_target = int(round(wall_density * len(interior)))

    grid: list[list[str]] | None = None
    for attempt in range(64):
        rng = random.Random(derive_seed(seed, 17, attempt))
        candidate = [[FLOOR for _ in range(width)] for _ in range(height)]
        for x in range(width):
            candidate[0][x] = WALL
            candidate[height - 1][x] = WALL
        for y in range(height):
            candidate[y][0] = WALL
            candidate[y][width - 1] = WALL

        for x, y in rng.sample(interior, min(wall_target, len(interior))):
            candidate[y][x] = WALL

        candidate[spawns[0][1]][spawns[0][0]] = SPAWN_TILES[0]
        candidate[spawns[1][1]][spawns[1][0]] = SPAWN_TILES[1]
        joined = ["".join(row) for row in candidate]
        if _connected(joined, spawns[0], spawns[1]):
            grid = candidate
            break

    if grid is None:
        # Deterministic fallback: an open interior always connects the spawns.
        grid = [[FLOOR for _ in range(width)] for _ in range(height)]
        for x in range(width):
            grid[0][x] = WALL
            grid[height - 1][x] = WALL
        for y in range(height):
            grid[y][0] = WALL
            grid[y][width - 1] = WALL
        grid[spawns[0][1]][spawns[0][0]] = SPAWN_TILES[0]
        grid[spawns[1][1]][spawns[1][0]] = SPAWN_TILES[1]

    resource_rng = random.Random(derive_seed(seed, 23))
    candidates = [
        (x, y)
        for y in range(1, height - 1)
        for x in range(1, width - 1)
        if grid[y][x] == FLOOR
    ]
    for x, y in resource_rng.sample(candidates, min(resource_count, len(candidates))):
        grid[y][x] = RESOURCE

    rows = ["".join(row) for row in grid]
    return world_from_ascii(
        rows,
        seed=seed,
        max_ticks=max_ticks,
        vision_radius=vision_radius,
        shift_interval=shift_interval,
    )


def build_observation(state: WorldState, agent_id: int) -> dict:
    """Return a sanitized, detached observation for one agent.

    The observation contains only information inside the agent's square
    vision window. Terrain rows exclude dynamic agents; agents are listed
    separately. Callers may mutate the returned dict without touching state.
    """
    agent = state.agent(agent_id)
    radius = state.vision_radius
    x0 = max(0, agent.x - radius)
    y0 = max(0, agent.y - radius)
    x1 = min(state.width - 1, agent.x + radius)
    y1 = min(state.height - 1, agent.y + radius)

    rows = ["".join(state.tiles[y][x] for x in range(x0, x1 + 1)) for y in range(y0, y1 + 1)]

    visible_agents = []
    for other in state.agents:
        if not other.alive or other.id == agent.id:
            continue
        if abs(other.x - agent.x) <= radius and abs(other.y - agent.y) <= radius:
            visible_agents.append(
                {
                    "id": other.id,
                    "x": other.x,
                    "y": other.y,
                    "health": other.health,
                    "energy": other.energy,
                    "score": other.score,
                }
            )

    visible_resources = [
        {"x": x, "y": y, "amount": amount}
        for x, y, amount in state.resources
        if x0 <= x <= x1 and y0 <= y <= y1
    ]

    return {
        "tick": state.tick,
        "agent_id": agent.id,
        "vision_radius": radius,
        "arena": {"width": state.width, "height": state.height},
        "rule": state.active_rule,
        "rule_effects": rule_effects(state.active_rule).to_dict(),
        "shift_interval": state.shift_interval,
        "self": agent.to_dict(),
        "grid": {
            "x0": x0,
            "y0": y0,
            "width": x1 - x0 + 1,
            "height": y1 - y0 + 1,
            "rows": rows,
        },
        "agents": visible_agents,
        "resources": visible_resources,
    }


def iter_free_tiles(state: WorldState) -> Iterable[tuple[int, int]]:
    """Yield passable tiles that are not occupied by a living agent."""
    occupied = {agent.position for agent in state.alive_agents}
    for y, row in enumerate(state.tiles):
        for x, tile in enumerate(row):
            if tile in PASSABLE and (x, y) not in occupied:
                yield (x, y)
