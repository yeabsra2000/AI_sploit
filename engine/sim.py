"""Deterministic tick resolution for AI Sploit v0.1.

Policy scripts implement ``decide(obs, meta) -> action``. This module
validates their output, resolves all actions simultaneously, and advances
the immutable world state by one tick.

Per-tick timeouts are enforced by the sandboxed runner (ROADMAP Step 3);
this in-process engine only catches exceptions and invalid output.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Callable, Mapping

from .state import (
    BLOOM_RESOURCE_COUNT,
    FLOOR,
    RESOURCE,
    RESOURCE_START_AMOUNT,
    Agent,
    WorldState,
    active_rule_for,
    build_observation,
    derive_seed,
    rule_effects,
)

DIRECTIONS: dict[str, tuple[int, int]] = {
    "N": (0, -1),
    "S": (0, 1),
    "E": (1, 0),
    "W": (-1, 0),
}

ACTION_TYPES = frozenset({"move", "gather", "attack", "wait"})
_DIR_ACTIONS = frozenset({"move", "attack"})
_ALLOWED_KEYS = frozenset({"type", "dir"})
_WAIT = {"type": "wait"}

Policy = Callable[[dict, dict], dict]
Policies = Mapping[int, Policy]


@dataclass(frozen=True)
class Violation:
    """A policy mistake that was replaced by a safe wait action."""

    agent_id: int
    tick: int
    kind: str
    detail: str

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "tick": self.tick,
            "kind": self.kind,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class StepResult:
    """Outcome of one tick."""

    state: WorldState
    actions: dict[int, dict]
    violations: tuple[Violation, ...]
    events: tuple[dict, ...]
    done: bool
    winner: int | None


@dataclass(frozen=True)
class MatchResult:
    """Result of running a full match to completion."""

    state: WorldState
    frames: tuple[dict, ...]
    violations: tuple[Violation, ...]
    steps: int


def normalize_action(raw: object) -> tuple[dict | None, str | None]:
    """Validate a raw policy output and return a canonical action dict."""
    if not isinstance(raw, dict):
        return None, f"action must be a dict, got {type(raw).__name__}"

    unknown = set(raw) - _ALLOWED_KEYS
    if unknown:
        return None, f"unknown action keys: {sorted(unknown)}"

    action_type = raw.get("type")
    if action_type not in ACTION_TYPES:
        return None, f"unknown action type: {action_type!r}"

    if action_type in _DIR_ACTIONS:
        direction = raw.get("dir")
        if direction not in DIRECTIONS:
            return None, f"{action_type} requires dir in N/S/E/W, got {direction!r}"
        return {"type": action_type, "dir": direction}, None

    if "dir" in raw:
        return None, f"{action_type} does not accept a direction"
    return {"type": action_type}, None


def build_meta(state: WorldState, agent_id: int) -> dict:
    """Build stable metadata passed to ``decide(obs, meta)``."""
    return {
        "tick": state.tick,
        "max_ticks": state.max_ticks,
        "seed": state.seed,
        "agent_id": agent_id,
        "agent_count": len(state.agents),
        "alive_agents": [agent.id for agent in state.alive_agents],
        "width": state.width,
        "height": state.height,
        "vision_radius": state.vision_radius,
        "active_rule": state.active_rule,
        "shift_interval": state.shift_interval,
        "rule_effects": rule_effects(state.active_rule).to_dict(),
    }


def safe_decide(
    policy: Policy | None,
    observation: dict,
    meta: dict,
    *,
    agent_id: int,
    tick: int,
) -> tuple[dict, Violation | None]:
    """Call a policy and fall back to wait on missing, invalid, or raising output."""
    if policy is None:
        return dict(_WAIT), Violation(agent_id, tick, "missing_policy", "no policy supplied")

    try:
        raw = policy(observation, meta)
    except Exception as exc:  # noqa: BLE001 - policy code is untrusted
        return dict(_WAIT), Violation(
            agent_id,
            tick,
            "exception",
            f"{type(exc).__name__}: {exc}",
        )

    action, error = normalize_action(raw)
    if action is None:
        return dict(_WAIT), Violation(agent_id, tick, "invalid_action", error or "invalid action")
    return action, None


def is_terminal(state: WorldState) -> bool:
    """A match ends at the tick limit or when at most one agent is alive."""
    return len(state.alive_agents) <= 1 or state.tick >= state.max_ticks


def match_status(state: WorldState) -> tuple[bool, int | None]:
    """Return ``(done, winner)`` for a state.

    With multiple survivors at the tick limit, the winner is chosen by score,
    then health, then lowest agent id. A double elimination is a draw.
    """
    alive = state.alive_agents
    if len(alive) == 1:
        return True, alive[0].id
    if not alive:
        return True, None
    if state.tick >= state.max_ticks:
        winner = max(alive, key=lambda agent: (agent.score, agent.health, -agent.id))
        return True, winner.id
    return False, None


def _resolution_order(state: WorldState) -> list[int]:
    order = [agent.id for agent in state.alive_agents]
    rng = random.Random(derive_seed(state.seed, 31, state.tick))
    rng.shuffle(order)
    return order


def _event(tick: int, event_type: str, **fields: object) -> dict:
    return {"tick": tick, "type": event_type, **fields}


def _gather_spot(
    position: tuple[int, int],
    remaining: dict[tuple[int, int], int],
) -> tuple[int, int] | None:
    """Prefer the tile under the agent, then N, S, E, W."""
    x, y = position
    for dx, dy in ((0, 0), (0, -1), (0, 1), (1, 0), (-1, 0)):
        spot = (x + dx, y + dy)
        if remaining.get(spot, 0) > 0:
            return spot
    return None


def _bloom(
    state: WorldState,
    tick: int,
) -> tuple[tuple[tuple[str, ...], ...], tuple[tuple[int, int, int], ...], tuple[tuple[int, int], ...]]:
    """Sprout deterministic resources on free floor tiles for a bloom shift."""
    occupied = {agent.position for agent in state.alive_agents}
    candidates = [
        (x, y)
        for y, row in enumerate(state.tiles)
        for x, tile in enumerate(row)
        if tile == FLOOR and (x, y) not in occupied
    ]
    if not candidates:
        return state.tiles, state.resources, ()

    rng = random.Random(derive_seed(state.seed, 47, tick))
    count = min(BLOOM_RESOURCE_COUNT, len(candidates))
    chosen = tuple(
        sorted(rng.sample(candidates, count), key=lambda position: (position[1], position[0]))
    )
    grid = [list(row) for row in state.tiles]
    for x, y in chosen:
        grid[y][x] = RESOURCE
    resources = tuple(
        sorted(
            [
                *state.resources,
                *((x, y, RESOURCE_START_AMOUNT) for x, y in chosen),
            ],
            key=lambda item: (item[1], item[0]),
        )
    )
    tiles = tuple(tuple(row) for row in grid)
    return tiles, resources, chosen


def step(state: WorldState, policies: Policies) -> StepResult:
    """Advance the world by one deterministic tick."""
    done, winner = match_status(state)
    if done:
        return StepResult(state, {}, (), (), True, winner)

    rule = active_rule_for(state.seed, state.tick, state.shift_interval)
    active_tiles = state.tiles
    active_resources = state.resources
    events: list[dict] = []
    if rule != state.active_rule:
        events.append(
            _event(state.tick, "rule_shift", rule=rule, previous=state.active_rule)
        )
        if rule == "bloom":
            active_tiles, active_resources, bloomed = _bloom(state, state.tick)
            for x, y in bloomed:
                events.append(_event(state.tick, "bloom", x=x, y=y))

    working = replace(
        state,
        tiles=active_tiles,
        resources=active_resources,
        active_rule=rule,
    )
    effects = rule_effects(rule)
    living = {agent.id: agent for agent in working.alive_agents}
    actions: dict[int, dict] = {}
    violations: list[Violation] = []

    for agent_id in sorted(living):
        observation = build_observation(working, agent_id)
        meta = build_meta(working, agent_id)
        action, violation = safe_decide(
            policies.get(agent_id),
            observation,
            meta,
            agent_id=agent_id,
            tick=state.tick,
        )
        actions[agent_id] = action
        if violation is not None:
            violations.append(violation)

    order = _resolution_order(working)
    positions = {agent_id: agent.position for agent_id, agent in living.items()}
    occupied_at_start = set(positions.values())
    new_positions = dict(positions)
    claimed: set[tuple[int, int]] = set()

    # Movement is simultaneous; conflicts are resolved in the seeded order.
    for agent_id in order:
        action = actions[agent_id]
        if action["type"] != "move":
            continue

        dx, dy = DIRECTIONS[action["dir"]]
        x, y = positions[agent_id]
        target = (x + dx, y + dy)
        tx, ty = target

        reason = None
        if not working.is_inside(tx, ty):
            reason = "outside arena"
        elif working.tiles[ty][tx] == "#":
            reason = "wall"
        elif target in occupied_at_start:
            reason = "occupied at start of tick"
        elif target in claimed:
            reason = "contested by another move"

        if reason is not None:
            actions[agent_id] = dict(_WAIT)
            violations.append(
                Violation(
                    agent_id,
                    state.tick,
                    "illegal_move",
                    f"move {action['dir']} to {target} blocked: {reason}",
                )
            )
            events.append(
                _event(state.tick, "blocked", agent=agent_id, x=tx, y=ty, reason=reason)
            )
            continue

        claimed.add(target)
        new_positions[agent_id] = target
        events.append(_event(state.tick, "move", agent=agent_id, x=tx, y=ty))

    remaining = {(x, y): amount for x, y, amount in working.resources}
    updates = {
        agent_id: {
            "health": agent.health,
            "energy": agent.energy,
            "score": agent.score,
        }
        for agent_id, agent in living.items()
    }
    damage: dict[int, int] = {}
    depleted: set[tuple[int, int]] = set()

    # Gather, then attack, in the same deterministic order.
    for agent_id in order:
        action = actions[agent_id]
        action_type = action["type"]

        if action_type == "gather":
            spot = _gather_spot(new_positions[agent_id], remaining)
            if spot is None:
                events.append(_event(state.tick, "gather_empty", agent=agent_id))
                continue
            available = remaining[spot]
            amount = min(effects.gather_yield, available)
            if amount <= 0:
                events.append(_event(state.tick, "gather_empty", agent=agent_id))
                continue
            drain = min(available, max(effects.gather_drain, amount))
            remaining[spot] -= drain
            updates[agent_id]["score"] += effects.gather_score * amount
            updates[agent_id]["energy"] += effects.gather_energy * amount
            if remaining[spot] == 0:
                depleted.add(spot)
            events.append(
                _event(
                    state.tick,
                    "gather",
                    agent=agent_id,
                    x=spot[0],
                    y=spot[1],
                    amount=amount,
                )
            )

        elif action_type == "attack":
            if updates[agent_id]["energy"] < effects.attack_cost:
                actions[agent_id] = dict(_WAIT)
                violations.append(
                    Violation(
                        agent_id,
                        state.tick,
                        "insufficient_energy",
                        f"attack costs {effects.attack_cost} energy, "
                        f"have {updates[agent_id]['energy']}",
                    )
                )
                events.append(_event(state.tick, "attack_skipped", agent=agent_id))
                continue

            updates[agent_id]["energy"] -= effects.attack_cost
            dx, dy = DIRECTIONS[action["dir"]]
            x, y = new_positions[agent_id]
            target = (x + dx, y + dy)
            target_id = next(
                (
                    other_id
                    for other_id, position in new_positions.items()
                    if position == target and other_id != agent_id
                ),
                None,
            )
            if target_id is None:
                events.append(
                    _event(state.tick, "attack_miss", agent=agent_id, x=target[0], y=target[1])
                )
            else:
                damage[target_id] = damage.get(target_id, 0) + effects.attack_damage
                events.append(
                    _event(
                        state.tick,
                        "attack",
                        agent=agent_id,
                        target=target_id,
                        x=target[0],
                        y=target[1],
                        damage=effects.attack_damage,
                    )
                )

    new_agents: list[Agent] = []
    for agent in state.agents:
        if not agent.alive:
            new_agents.append(agent)
            continue

        updated = updates[agent.id]
        health = max(0, updated["health"] - damage.get(agent.id, 0))
        alive = health > 0
        x, y = new_positions[agent.id]
        new_agents.append(
            replace(
                agent,
                x=x,
                y=y,
                health=health,
                energy=updated["energy"],
                score=updated["score"],
                alive=alive,
            )
        )
        if not alive:
            events.append(_event(state.tick, "eliminated", agent=agent.id))

    tiles = working.tiles
    if depleted:
        grid = [list(row) for row in tiles]
        for x, y in depleted:
            grid[y][x] = FLOOR
        tiles = tuple(tuple(row) for row in grid)

    resources = tuple(
        sorted(
            ((x, y, amount) for (x, y), amount in remaining.items() if amount > 0),
            key=lambda item: (item[1], item[0]),
        )
    )

    new_state = replace(
        state,
        tick=state.tick + 1,
        tiles=tiles,
        resources=resources,
        agents=tuple(new_agents),
        active_rule=rule,
    )
    done, winner = match_status(new_state)
    return StepResult(
        state=new_state,
        actions=actions,
        violations=tuple(violations),
        events=tuple(events),
        done=done,
        winner=winner,
    )


def frame(state: WorldState) -> dict:
    """Build a replay frame for the current state."""
    done, winner = match_status(state)
    return {
        "tick": state.tick,
        "width": state.width,
        "height": state.height,
        "tiles": ["".join(row) for row in state.tiles],
        "resources": [
            {"x": x, "y": y, "amount": amount} for x, y, amount in state.resources
        ],
        "agents": [agent.to_dict() for agent in state.agents],
        "active_rule": state.active_rule,
        "shift_interval": state.shift_interval,
        "done": done,
        "winner": winner,
    }


def run_match(
    state: WorldState,
    policies: Policies,
    *,
    record_frames: bool = True,
) -> MatchResult:
    """Run ticks until the match ends and optionally record replay frames."""
    frames = [frame(state)] if record_frames else []
    violations: list[Violation] = []
    steps = 0

    while not is_terminal(state):
        result = step(state, policies)
        state = result.state
        violations.extend(result.violations)
        steps += 1
        if record_frames:
            frames.append(frame(state))

    return MatchResult(
        state=state,
        frames=tuple(frames),
        violations=tuple(violations),
        steps=steps,
    )
