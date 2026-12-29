# SPEC.md — AI Sploit v0.1 Specification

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

## Generation Providers
- `generate --provider` supports OpenAI-compatible presets: `openai`,
  `gemini`, `groq`, `openrouter`, and keyless local `ollama`.
- Provider keys come from `GEMINI_API_KEY`/`GOOGLE_API_KEY`, `GROQ_API_KEY`,
  `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or the shared `ARENA_API_KEY`
  override. `ARENA_MODEL` and `ARENA_BASE_URL` override preset defaults.
- The Gemini preset defaults to `gemini-flash-lite-latest` and the Gemini
  OpenAI-compatible endpoint. `ARENA_REQUEST_TIMEOUT` sets the request timeout
  (default `180` seconds). Transient HTTP responses (408, 425, 429, 500, 502,
  503, 504) are retried up to twice with exponential backoff.
- All generated policies still pass static validation, fenced-block
  extraction, smoke testing, and optional clean-match enforcement before
  installation.

## Rule Shifts (optional)
- Matches may set `shift_interval` (default `0`, disabled). When `N > 0`, the
  active rule is derived from `seed` and `tick // N`; segment `0` is always
  `standard`, and consecutive segments never repeat a rule.
- Rules: `standard`, `gold_rush` (gather score `3x`), `frenzy` (attack damage
  `4`), `famine` (gather drains `2` resource units), `bloom` (entering the rule
  sprouts `3` resources with `5` units each on free floor tiles).
- Rule selection and bloom placement are fully deterministic from `seed`.
- Observations expose `rule`, `rule_effects`, and `shift_interval`; metadata
  exposes `active_rule`, `shift_interval`, and `rule_effects`. Replay frames
  record `active_rule` and `shift_interval`.

## Sandbox & Runner
- Each contender runs in a long-lived isolated subprocess (`python -I -u`) with
  a per-tick timeout (default `50ms`); timeouts kill and restart the worker.
- Static AST validation and a runtime import allowlist (`math`, `random`,
  `heapq`, `collections`, `__future__`) apply to every policy.
- Memory and process-tree limits apply on POSIX (`RLIMIT_AS`) and Windows (Job
  Objects). This is a best-effort sandbox, not an OS security boundary.

## Evaluation
- Tournaments play every pair in both seats across explicit seeds and report
  win rate, average score, score differential, code validity, violations per
  tick, clean-match rate, Wilson/bootstrap confidence intervals, and a
  recommended seed count.
- Leaderboards group runs by a deterministic configuration fingerprint
  (contenders, seeds, limits, timeout, confidence settings, and nonzero rule
  shift interval) and store no timestamps.
- Each leaderboard entry records per-contender `violation_kinds` counts when
  match records are available. Standings include a persistent Elo rating
  (`elo`, initial 1500, K=32) and peak (`elo_peak`) computed deterministically
  in entry order as simultaneous rating periods; wins score 1 and draws 0.5.
- Robustness aggregates all runs per contender by code validity, clean-match
  rate, violation rate, rule-shift win-rate delta relative to standard runs,
  and violation kinds. `leaderboard --robustness` shows this table, and
  `--json` includes `ratings` and `robustness` with `standings`.

## Replays, Highlights & Live Spectating
- Replays are versioned JSON frame logs with seed, contenders, winner,
  violations, and optional rule-shift metadata.
- `viewer/` renders standalone auto-playing HTML and optional GIFs.
- `highlights` replays selected matches from saved tournament, benchmark, or
  evolution reports into a gallery, reusing the report's configuration.
- `spectate` records a deterministic match once and serves frames over a local
  HTTP server (`/api/meta`, `/api/frame?index=N`, `/api/replay`) to a
  self-contained browser page.
- Tournament spectating records every round-robin pairing (both seats for each
  seed) once and serves `/api/tournament`, `/api/match/<n>/meta`,
  `/api/match/<n>/frame?index=N`, `/api/match/<n>/replay`, and incremental
  standings at `/api/standings?through=N` (`-1` gives the empty table).
