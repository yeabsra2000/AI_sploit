"""Initial unit tests for the AI Sploit deterministic engine."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from engine.sim import (
    DIRECTIONS,
    is_terminal,
    match_status,
    normalize_action,
    run_match,
    step,
)
from engine.state import (
    ATTACK_COST,
    ATTACK_DAMAGE,
    BLOOM_RESOURCE_COUNT,
    FLOOR,
    GATHER_ENERGY,
    GATHER_SCORE,
    RESOURCE_START_AMOUNT,
    START_ENERGY,
    START_HEALTH,
    active_rule_for,
    build_observation,
    generate_world,
    path_exists,
    rule_effects,
    rule_for_segment,
    world_from_ascii,
)

# 8x5 open room: spawns at (1, 1) and (5, 3).
OPEN_ROWS = [
    "########",
    "#1.....#",
    "#......#",
    "#....2.#",
    "########",
]

# Spawns adjacent horizontally: (1, 1) and (2, 1).
ADJACENT_ROWS = [
    "########",
    "#12....#",
    "########",
]

# Spawns two tiles apart: (1, 1) and (3, 1); both can target (2, 1).
CONTEST_ROWS = [
    "########",
    "#1.2...#",
    "########",
]

# Resource at (2, 1), next to spawn 1; spawn 2 is far away at (5, 1).
GATHER_ROWS = [
    "########",
    "#1R..2.#",
    "########",
]

# Spawns 3x2 apart; used for vision-window checks.
VISION_ROWS = [
    "######",
    "#1...#",
    "#....#",
    "#...2#",
    "######",
]


def _policy(action: dict):
    def decide(obs: dict, meta: dict) -> dict:
        return dict(action)

    return decide


def test_generated_world_is_deterministic() -> None:
    first = generate_world(1234)
    second = generate_world(1234)
    other = generate_world(1235)

    assert first == second
    assert first.tiles != other.tiles or first.resources != other.resources


def test_generated_world_defaults_and_borders() -> None:
    state = generate_world(7)

    assert (state.width, state.height) == (16, 16)
    assert state.tick == 0
    assert state.max_ticks == 200
    assert len(state.agents) == 2
    assert state.agent(0).position == (1, 1)
    assert state.agent(1).position == (14, 14)
    assert len(state.resources) == 12

    for x in range(state.width):
        assert state.tiles[0][x] == "#"
        assert state.tiles[state.height - 1][x] == "#"
    for y in range(state.height):
        assert state.tiles[y][0] == "#"
        assert state.tiles[y][state.width - 1] == "#"

    assert state.tiles[1][1] == "1"
    assert state.tiles[14][14] == "2"
    assert path_exists(state, state.agent(0).position, state.agent(1).position)


def test_generate_world_rejects_tiny_arena() -> None:
    with pytest.raises(ValueError):
        generate_world(1, width=4, height=16)


def test_world_from_ascii_requires_both_spawns() -> None:
    with pytest.raises(ValueError):
        world_from_ascii(["#####", "#1..#", "#####"])


def test_world_from_ascii_rejects_ragged_rows() -> None:
    with pytest.raises(ValueError):
        world_from_ascii(["#####", "#1.2#", "####"])


def test_observation_is_detached_from_state() -> None:
    state = world_from_ascii(VISION_ROWS)
    obs = build_observation(state, 0)

    obs["self"]["health"] = 999
    obs["grid"]["rows"].append("hacked")
    obs["agents"].clear()

    assert state.agent(0).health == START_HEALTH
    assert len(state.tiles) == 5
    assert build_observation(state, 0)["agents"]


def test_observation_respects_vision_radius_and_clips_to_border() -> None:
    near = build_observation(world_from_ascii(VISION_ROWS, vision_radius=1), 0)
    assert near["agents"] == []
    assert near["grid"] == {
        "x0": 0,
        "y0": 0,
        "width": 3,
        "height": 3,
        "rows": ["###", "#1.", "#.."],
    }

    far = build_observation(world_from_ascii(VISION_ROWS, vision_radius=3), 0)
    assert [agent["id"] for agent in far["agents"]] == [1]
    assert far["grid"]["width"] == 5
    assert far["grid"]["height"] == 5


def test_observation_hides_resources_outside_vision() -> None:
    hidden = build_observation(world_from_ascii(GATHER_ROWS, vision_radius=0), 0)
    assert hidden["resources"] == []

    visible = build_observation(world_from_ascii(GATHER_ROWS, vision_radius=1), 0)
    assert visible["resources"] == [{"x": 2, "y": 1, "amount": 5}]


def test_normalize_action_accepts_contract_actions() -> None:
    assert normalize_action({"type": "wait"}) == ({"type": "wait"}, None)
    assert normalize_action({"type": "gather"}) == ({"type": "gather"}, None)
    assert normalize_action({"type": "move", "dir": "N"}) == (
        {"type": "move", "dir": "N"},
        None,
    )
    assert set(DIRECTIONS) == {"N", "S", "E", "W"}


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "wait",
        {"type": "teleport"},
        {"type": "move"},
        {"type": "move", "dir": "up"},
        {"type": "wait", "dir": "N"},
        {"type": "gather", "extra": 1},
    ],
)
def test_normalize_action_rejects_invalid_output(raw: object) -> None:
    action, error = normalize_action(raw)
    assert action is None
    assert error


def test_move_updates_position_and_advances_tick() -> None:
    state = world_from_ascii(OPEN_ROWS)
    result = step(state, {0: _policy({"type": "move", "dir": "E"}), 1: _policy({"type": "wait"})})

    assert result.state.tick == 1
    assert result.state.agent(0).position == (2, 1)
    assert result.actions[0] == {"type": "move", "dir": "E"}
    assert result.violations == ()
    assert not result.done


def test_move_into_wall_falls_back_to_wait() -> None:
    state = world_from_ascii(OPEN_ROWS)
    result = step(state, {0: _policy({"type": "move", "dir": "W"}), 1: _policy({"type": "wait"})})

    assert result.state.agent(0).position == (1, 1)
    assert result.actions[0] == {"type": "wait"}
    assert [violation.kind for violation in result.violations] == ["illegal_move"]
    assert result.events[0]["reason"] == "wall"


def test_move_into_occupied_tile_is_blocked() -> None:
    state = world_from_ascii(ADJACENT_ROWS)
    result = step(
        state,
        {
            0: _policy({"type": "move", "dir": "E"}),
            1: _policy({"type": "move", "dir": "E"}),
        },
    )

    assert result.state.agent(0).position == (1, 1)
    assert result.state.agent(1).position == (3, 1)
    assert any(violation.agent_id == 0 for violation in result.violations)


def test_contested_tile_resolves_deterministically() -> None:
    def play():
        state = world_from_ascii(CONTEST_ROWS, seed=9)
        return step(
            state,
            {
                0: _policy({"type": "move", "dir": "E"}),
                1: _policy({"type": "move", "dir": "W"}),
            },
        )

    first = play()
    second = play()

    assert first.state == second.state
    assert [violation.to_dict() for violation in first.violations] == [
        violation.to_dict() for violation in second.violations
    ]
    assert len(first.violations) == 1
    positions = {agent.id: agent.position for agent in first.state.agents}
    assert (2, 1) in positions.values()
    assert positions[0] != positions[1]


def test_gather_depletes_resource_and_rewards_agent() -> None:
    state = world_from_ascii(GATHER_ROWS)
    policies = {0: _policy({"type": "gather"}), 1: _policy({"type": "wait"})}

    for _ in range(5):
        state = step(state, policies).state

    assert state.agent(0).score == 5 * GATHER_SCORE
    assert state.agent(0).energy == START_ENERGY + 5 * GATHER_ENERGY
    assert state.resource_amount(2, 1) == 0
    assert state.tile_at(2, 1) == FLOOR

    result = step(state, policies)
    assert any(event["type"] == "gather_empty" for event in result.events)


def test_attack_damages_opponent_and_spends_energy() -> None:
    state = world_from_ascii(ADJACENT_ROWS)
    result = step(
        state,
        {
            0: _policy({"type": "attack", "dir": "E"}),
            1: _policy({"type": "wait"}),
        },
    )

    assert result.state.agent(1).health == START_HEALTH - ATTACK_DAMAGE
    assert result.state.agent(0).energy == START_ENERGY - ATTACK_COST
    assert result.violations == ()
    assert any(event["type"] == "attack" for event in result.events)


def test_attacks_eliminate_opponent_and_end_match() -> None:
    state = world_from_ascii(ADJACENT_ROWS)
    policies = {0: _policy({"type": "attack", "dir": "E"}), 1: _policy({"type": "wait"})}

    for _ in range(5):
        result = step(state, policies)
        state = result.state

    assert state.agent(1).alive is False
    assert state.agent(1).health == 0
    assert state.tick == 5
    assert result.done is True
    assert result.winner == 0
    assert is_terminal(state)


def test_attack_without_energy_is_a_violation() -> None:
    state = world_from_ascii(ADJACENT_ROWS)
    state = replace(
        state,
        agents=tuple(
            replace(agent, energy=0) if agent.id == 0 else agent for agent in state.agents
        ),
    )
    result = step(
        state,
        {
            0: _policy({"type": "attack", "dir": "E"}),
            1: _policy({"type": "wait"}),
        },
    )

    assert result.state.agent(1).health == START_HEALTH
    assert result.actions[0] == {"type": "wait"}
    assert [violation.kind for violation in result.violations] == ["insufficient_energy"]


def test_attack_into_empty_tile_is_legal_but_wasted() -> None:
    state = world_from_ascii(OPEN_ROWS)
    result = step(
        state,
        {
            0: _policy({"type": "attack", "dir": "N"}),
            1: _policy({"type": "wait"}),
        },
    )

    assert result.violations == ()
    assert result.state.agent(0).energy == START_ENERGY - ATTACK_COST
    assert any(event["type"] == "attack_miss" for event in result.events)


def test_invalid_policy_output_falls_back_to_wait() -> None:
    state = world_from_ascii(OPEN_ROWS)
    result = step(state, {0: _policy({"type": "teleport"}), 1: _policy({"type": "wait"})})

    assert result.actions[0] == {"type": "wait"}
    assert result.state.agent(0).position == (1, 1)
    assert [violation.kind for violation in result.violations] == ["invalid_action"]


def test_raising_policy_falls_back_to_wait() -> None:
    def explode(obs: dict, meta: dict) -> dict:
        raise RuntimeError("boom")

    result = step(
        world_from_ascii(OPEN_ROWS),
        {0: explode, 1: _policy({"type": "wait"})},
    )

    assert result.actions[0] == {"type": "wait"}
    assert result.violations[0].kind == "exception"
    assert "boom" in result.violations[0].detail


def test_missing_policy_falls_back_to_wait() -> None:
    result = step(world_from_ascii(OPEN_ROWS), {})

    assert result.actions == {0: {"type": "wait"}, 1: {"type": "wait"}}
    assert {violation.kind for violation in result.violations} == {"missing_policy"}


def test_step_on_terminal_state_is_a_noop() -> None:
    state = world_from_ascii(OPEN_ROWS, max_ticks=0)
    result = step(state, {0: _policy({"type": "wait"}), 1: _policy({"type": "wait"})})

    assert result.state is state
    assert result.done is True


def test_max_ticks_stops_the_match() -> None:
    state = replace(world_from_ascii(OPEN_ROWS), max_ticks=3)
    policies = {0: _policy({"type": "wait"}), 1: _policy({"type": "wait"})}
    result = run_match(state, policies)

    assert result.steps == 3
    assert result.state.tick == 3
    assert len(result.frames) == 4
    assert is_terminal(result.state)
    done, winner = match_status(result.state)
    assert done is True
    assert winner == 0  # Equal score/health; lowest id breaks the tie.


def test_run_match_is_deterministic_across_seeds_and_frames() -> None:
    def wander(obs: dict, meta: dict) -> dict:
        cycle = ("E", "S", "W", "N")
        return {"type": "move", "dir": cycle[meta["tick"] % len(cycle)]}

    policies = {0: wander, 1: wander}
    first = run_match(generate_world(77), policies)
    second = run_match(generate_world(77), policies)

    assert first.state == second.state
    assert first.frames == second.frames
    assert first.violations == second.violations
    assert first.state.tick == 200


def test_timeout_winner_uses_score() -> None:
    state = replace(world_from_ascii(GATHER_ROWS), max_ticks=1)
    result = step(
        state,
        {0: _policy({"type": "gather"}), 1: _policy({"type": "wait"})},
    )

    assert result.done is True
    assert result.winner == 0
    assert result.state.agent(0).score == GATHER_SCORE
    assert result.state.agent(1).score == 0


def test_double_knockout_is_a_draw() -> None:
    state = world_from_ascii(ADJACENT_ROWS)
    state = replace(
        state,
        agents=tuple(replace(agent, health=ATTACK_DAMAGE) for agent in state.agents),
    )
    result = step(
        state,
        {
            0: _policy({"type": "attack", "dir": "E"}),
            1: _policy({"type": "attack", "dir": "W"}),
        },
    )

    assert result.state.agent(0).alive is False
    assert result.state.agent(1).alive is False
    assert result.done is True
    assert result.winner is None


def test_gather_works_from_tile_under_agent() -> None:
    state = world_from_ascii(GATHER_ROWS)
    state = step(
        state,
        {0: _policy({"type": "move", "dir": "E"}), 1: _policy({"type": "wait"})},
    ).state

    assert state.agent(0).position == (2, 1)
    assert state.tile_at(2, 1) == "R"

    result = step(
        state,
        {0: _policy({"type": "gather"}), 1: _policy({"type": "wait"})},
    )
    assert result.state.agent(0).score == GATHER_SCORE
    assert result.state.resource_amount(2, 1) == 4
    assert result.state.tile_at(2, 1) == "R"


def test_move_outside_arena_is_illegal() -> None:
    state = world_from_ascii(["1.2", "...", "..."])
    result = step(
        state,
        {0: _policy({"type": "move", "dir": "W"}), 1: _policy({"type": "wait"})},
    )

    assert result.state.agent(0).position == (0, 0)
    assert result.violations[0].kind == "illegal_move"
    assert "outside arena" in result.violations[0].detail


def test_replay_frames_are_json_safe() -> None:
    result = run_match(
        generate_world(5, max_ticks=5),
        {0: _policy({"type": "wait"}), 1: _policy({"type": "wait"})},
    )
    encoded = json.dumps(result.frames)
    assert '"tick": 5' in encoded


def test_rule_for_segment_is_deterministic_and_never_repeats() -> None:
    first = [rule_for_segment(7, segment) for segment in range(0, 20)]
    second = [rule_for_segment(7, segment) for segment in range(0, 20)]

    assert first == second
    assert first[0] == "standard"
    for previous, current in zip(first, first[1:]):
        assert current != previous
    assert set(first) <= {"standard", "gold_rush", "frenzy", "famine", "bloom"}


def test_active_rule_for_respects_shift_interval() -> None:
    assert active_rule_for(2, 0, 0) == "standard"
    assert active_rule_for(2, 99, 0) == "standard"
    assert active_rule_for(2, 0, 2) == "standard"
    assert active_rule_for(2, 1, 2) == "standard"
    assert active_rule_for(2, 2, 2) == rule_for_segment(2, 1)
    assert active_rule_for(2, 5, 2) == rule_for_segment(2, 2)


@pytest.mark.parametrize(
    "builder",
    [
        lambda: world_from_ascii(OPEN_ROWS, shift_interval=-1),
        lambda: generate_world(1, shift_interval=-1),
        lambda: world_from_ascii(OPEN_ROWS, shift_interval=True),
    ],
)
def test_shift_interval_must_be_a_non_negative_integer(builder) -> None:
    with pytest.raises(ValueError):
        builder()


def test_gold_rush_triples_gather_score() -> None:
    state = replace(world_from_ascii(GATHER_ROWS, seed=2, shift_interval=1), tick=1)
    result = step(
        state,
        {0: _policy({"type": "gather"}), 1: _policy({"type": "wait"})},
    )

    assert result.state.active_rule == "gold_rush"
    assert result.state.agent(0).score == 3 * GATHER_SCORE
    assert result.state.agent(0).energy == START_ENERGY + GATHER_ENERGY
    assert result.state.resource_amount(2, 1) == 4
    assert any(event["type"] == "rule_shift" for event in result.events)


def test_frenzy_doubles_attack_damage() -> None:
    state = replace(world_from_ascii(ADJACENT_ROWS, seed=3, shift_interval=1), tick=1)
    result = step(
        state,
        {
            0: _policy({"type": "attack", "dir": "E"}),
            1: _policy({"type": "wait"}),
        },
    )

    assert result.state.active_rule == "frenzy"
    assert result.state.agent(1).health == START_HEALTH - 2 * ATTACK_DAMAGE
    assert result.state.agent(0).energy == START_ENERGY - ATTACK_COST
    assert result.events[-1]["damage"] == 2 * ATTACK_DAMAGE


def test_famine_drains_resources_twice_as_fast() -> None:
    state = replace(world_from_ascii(GATHER_ROWS, seed=9, shift_interval=1), tick=1)
    result = step(
        state,
        {0: _policy({"type": "gather"}), 1: _policy({"type": "wait"})},
    )

    assert result.state.active_rule == "famine"
    assert result.state.agent(0).score == GATHER_SCORE
    assert result.state.agent(0).energy == START_ENERGY + GATHER_ENERGY
    assert result.state.resource_amount(2, 1) == 3


def test_bloom_sprouts_resources_once_per_shift() -> None:
    state = replace(world_from_ascii(OPEN_ROWS, seed=1, shift_interval=2), tick=2)
    policies = {0: _policy({"type": "wait"}), 1: _policy({"type": "wait"})}

    first = step(state, policies)
    assert first.state.active_rule == "bloom"
    assert len(first.state.resources) == BLOOM_RESOURCE_COUNT
    assert sum(1 for event in first.events if event["type"] == "bloom") == BLOOM_RESOURCE_COUNT
    for x, y, amount in first.state.resources:
        assert amount == RESOURCE_START_AMOUNT
        assert first.state.tile_at(x, y) == "R"
        assert (x, y) not in {agent.position for agent in first.state.alive_agents}

    second = step(first.state, policies)
    assert second.state.active_rule == "bloom"
    assert len(second.state.resources) == BLOOM_RESOURCE_COUNT
    assert not any(event["type"] == "bloom" for event in second.events)


def test_observation_and_meta_expose_the_active_rule() -> None:
    seen: dict[int, tuple[dict, dict]] = {}

    def spy(obs: dict, meta: dict) -> dict:
        seen[obs["agent_id"]] = (obs, meta)
        return {"type": "wait"}

    state = replace(world_from_ascii(OPEN_ROWS, seed=2, shift_interval=1), tick=1)
    result = step(state, {0: spy, 1: spy})

    assert result.state.active_rule == "gold_rush"
    for obs, meta in seen.values():
        assert obs["rule"] == "gold_rush"
        assert obs["rule_effects"]["gather_score"] == 3
        assert obs["shift_interval"] == 1
        assert meta["active_rule"] == "gold_rush"
        assert meta["shift_interval"] == 1
        assert meta["rule_effects"]["gather_score"] == 3


def test_frames_record_the_active_rule() -> None:
    state = world_from_ascii(OPEN_ROWS, seed=2, shift_interval=1, max_ticks=3)
    result = run_match(
        state,
        {0: _policy({"type": "wait"}), 1: _policy({"type": "wait"})},
    )

    assert result.frames[0]["active_rule"] == "standard"
    assert result.frames[0]["shift_interval"] == 1
    assert result.frames[2]["active_rule"] == "gold_rush"
    assert json.dumps(result.frames)
