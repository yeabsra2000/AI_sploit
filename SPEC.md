# SPEC.md — ArenaSynth v0.1 Specification

## World & Tick Loop
- **Arena:** 2D discrete grid (default `16x16`) with passable tiles, walls (`#`), resource nodes (`R`), and spawn tiles.
- **Agents:** 2 competing agents per match (extendable to N agents).
- **Match length:** `200` ticks maximum, or early stop if an elimination/target condition is met.
- **Tick execution order:**
  1. Build a sanitized `observation` dict for each agent (limited by `vision_radius`, e.g., `4` tiles).
  2. Call `decide(obs, meta)` inside a strict per-tick timeout (default `50ms`).
  3. Validate action; on invalid schema, illegal move, exception, or timeout, substitute `{"type": "wait"}` and record a violation.
  4. Resolve actions deterministically using `seed` and `tick`.
  5. Update positions, health/energy/score, and append frame state to the replay log.

## Policy Contract
Every generated model script must define:
`def decide(obs: dict, meta: dict) -> dict:`
- Allowed actions:
  - `{"type": "move", "dir": "N" | "S" | "E" | "W"}`
  - `{"type": "gather"}`
  - `{"type": "attack", "dir": "N" | "S" | "E" | "W"}`
  - `{"type": "wait"}`
- Allowed imports: standard library safe math/data modules only (`math`, `random`, `heapq`, `collections`). No network, OS, file, or subprocess access.
