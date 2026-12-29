# AI Sploit v0.1

AI Sploit is a deterministic 2D grid arena where AI models write a single
policy function, `decide(obs, meta)`, and those policies compete inside a
sandboxed simulation. The engine is pure and seeded; the runner isolates each
contender in its own process; the eval harness measures skill and validity
separately.

All eight roadmap steps are implemented. `python -m pytest` currently runs
**241 tests**.

## Current status

- **Engine:** deterministic 16x16 grid, seeded maps, combat, gathering, scoring,
  replays, and optional rule-shift rounds (`gold_rush`, `frenzy`, `famine`, `bloom`).
- **Sandbox:** isolated subprocess workers, strict 50 ms per-tick timeout,
  static AST validation, import allowlist, and memory limits on POSIX/Windows.
- **Evaluation:** round-robin tournaments with both seats, Wilson/bootstrap
  confidence intervals, clean-match and violation metrics, reproducible
  leaderboards with persistent Elo ratings, and a robustness view that ranks
  clean execution and rule-shift resilience.
- **AI pipeline:** prompt generation and OpenAI-compatible model calls with
  free/local provider presets (Gemini, Ollama, Groq, OpenRouter), static
  validation, smoke testing, batch benchmarks, and non-regression evolutionary
  improvement.
- **Viewing:** JSON replays, standalone auto-playing HTML with polished arena
  visuals (glowing agent orbs, gem resources, beveled walls, trails, and
  health/energy bars), GIF export, tournament highlight galleries, and a live
  local web spectator for both single matches and running tournaments.

## Layout

| Path | Purpose |
|---|---|
| `engine/` | Immutable world state, seeded map generation, observations, `step()` |
| `runner/` | Sandboxed subprocess worker, per-tick timeout, action sanitization |
| `contenders/` | Baseline policies: random, greedy gatherer, aggressive |
| `eval/` | Round-robin tournament, confidence intervals, leaderboard, metrics |
| `viewer/` | Replay JSON, standalone HTML, GIF export, and self-contained browser player |
| `arena/` | `python -m arena` CLI, contender generation, batch benchmarks, evolution, highlights, live match and tournament spectating |
| `tests/` | Engine, runner, contender, eval, CLI, replay, benchmark, evolve, highlight, and spectate tests |
| `prompts/` | Prompt template for generating new contender policies |
| `AGENTS.md` / `SPEC.md` / `ROADMAP.md` | Project rules, contract, checklist |

## Quick start

Requirements: Python 3.12 or newer.

```bat
cd E:\workspace\ArenaSynth
python -m pip install -r requirements-dev.txt
python -m pytest
python -m arena --help
```

## Command line

```bat
python -m arena validate contenders/*.py
python -m arena run contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
python -m arena tournament contenders/*.py --seeds 1-20 --out reports/run.json
python -m arena record contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
python -m arena spectate contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
python -m arena spectate contenders/*.py --seeds 1-3 --shift-interval 25
python -m arena leaderboard leaderboard.json --robustness
```

Add `--json` to any command for machine-readable output. `--strict` makes
`run`, `tournament`, `record`, `watch`, and `spectate` exit with status 1 if
any violation occurred.

## Generate a contender

The generator turns a model response into a validated, smoke-tested policy. It
reuses the same static contract as the sandbox and never overwrites an existing
file without `--force`.

Print the prompt for any model or agent to answer:

```bat
python -m arena generate my_bot --prompt-only
```

Install code produced elsewhere, from a file or stdin:

```bat
python -m arena generate my_bot --from my_policy.py
python -m arena generate my_bot --from -
```

Call a model through a provider preset (no paid key required):

| Provider | Key environment variable | Default base URL | Notes |
|---|---|---|---|
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai` | Free-tier Google AI Studio key; default model `gemini-flash-lite-latest` |
| `ollama` | none | `http://127.0.0.1:11434/v1` | Fully local; set `--model` or `OLLAMA_MODEL` |
| `groq` | `GROQ_API_KEY` | `https://api.groq.com/openai/v1` | Free-tier key; set `--model` or `GROQ_MODEL` |
| `openrouter` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` | Use a current `:free` model id |
| `openai` | `OPENAI_API_KEY` | `https://api.openai.com/v1` | Paid or any compatible endpoint via `--base-url` |

`ARENA_API_KEY`, `ARENA_MODEL`, and `ARENA_BASE_URL` override the selected
preset. `ARENA_REQUEST_TIMEOUT` sets the request timeout in seconds (default
`180`). Transient HTTP responses (408, 425, 429, 500, 502, 503, 504) are
retried twice with exponential backoff.

```bat
python -m arena generate my_bot --provider gemini --strategy "contest resources early"
python -m arena generate local_bot --provider ollama --model qwen2.5-coder:7b --strategy "gather and kite"
python -m arena generate free_bot --provider openrouter --model <current-free-model-id> --strategy "control the center"
```

For `benchmark` and `evolve` plans, point the generic `ARENA_*` variables at
the provider. For example, with the free Gemini key:

```bat
set ARENA_API_KEY=%GEMINI_API_KEY%
set ARENA_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
set ARENA_MODEL=gemini-flash-lite-latest
python -m arena benchmark plan.json
```

Model responses must contain exactly one fenced Python block.

Every policy is static-validated before it is written. The default smoke match
is seed 1 against `contenders/random_bot.py`; override with `--opponent`,
`--seed`, and `--max-ticks`. `--require-clean` refuses to install a policy that
produces any violation, and `--no-smoke` skips the match entirely.

## Batch benchmark

Run a whole batch from a JSON plan. Contenders can reference existing policy
files or request a generated contender; a plan can mix both. Generated
contenders are static-validated, written under `out_dir`, and smoke-tested
(seed `smoke_seed`, `smoke_max_ticks`, against `opponent`; `smoke` or the
`--no-smoke` flag skips it; `require_clean` rejects any violation).
Generation failures are isolated per contender unless `continue_on_error` is
`false` or `--fail-fast` is passed; the rest of the batch still runs.
Contenders are `name` plus either `path`, or `strategy` / `model` (falling
back to plan-level `model`, `base_url`, and `ARENA_MODEL` / `ARENA_API_KEY`
for an OpenAI-compatible endpoint). Relative `path`, `out_dir`, and `opponent` values resolve against the plan's
directory. `path` entries cannot be combined with generation options.

```json
{
  "contenders": [
    {"name": "gather", "path": "contenders/greedy_gatherer.py"},
    {"name": "aggressive", "path": "contenders/aggressive_bot.py"},
    {"name": "scout", "strategy": "scout resources safely", "model": "my-model"}
  ],
  "seeds": [1, 2, 3],
  "max_ticks": 200,
  "timeout_ms": 50,
  "shift_interval": 0,
  "out_dir": "contenders/generated",
  "opponent": "contenders/random_bot.py",
  "smoke": true,
  "smoke_seed": 1,
  "smoke_max_ticks": 60,
  "require_clean": false,
  "force": false,
  "continue_on_error": true
}
```

```bat
python -m arena benchmark plan.json --out reports/benchmark.json
```

Add `--leaderboard leaderboard.json` to append the tournament (same
configuration fingerprint grouping as `tournament`); `--seeds 1-20`,
`--max-ticks`, `--timeout-ms`, `--shift-interval`, `--no-smoke`, `--fail-fast`,
`--json`, and `--strict` override or extend plan settings. `python -m arena
leaderboard leaderboard.json` shows standings and Elo ratings; add
`--robustness` for the all-runs robustness table.

## Evolutionary contender improvement

`evolve` reuses a batch-benchmark plan and runs repeated tournaments on the
same contenders, seeds, maps, and tick limits. Generated contenders receive
revision prompts containing current source, match results, score differentials,
losses, opponents, and observed violations. A revision replaces the working
version only after complete-file extraction, static validation, smoke testing
when enabled, `require_clean` when enabled, successful tournament participation,
and a **non-regression check** on identical matches. Revision performance is
compared on win rate, average score differential, and average score; equal or
better revisions are accepted. Valid previously `code_valid` policies cannot be
replaced by invalid ones. Worse revisions are reverted and the tournament is
re-run without them. Use `--require-improvement` to accept only strictly better
ranking rather than equal-or-better.

Invalid revisions, model errors, smoke-test failures, tournament failures, and
score regressions retain the last working policy. Existing `path` contenders
are fixed baselines and are not overwritten.

```bat
python -m arena evolve plan.json --generations 3 --keep-top 1 --out-dir contenders/generated
```

Add outputs:

```bat
python -m arena evolve plan.json ^
  --generations 3 ^
  --seeds 1-20 ^
  --report-dir reports/evolution ^
  --out reports/evolution.json ^
  --champion contenders/champion.py ^
  --leaderboard leaderboard.json
```

- `--generations` includes generation zero: `1` runs only the initial
  tournament; `3` runs initial + two revision rounds.
- `--keep-top N` leaves the top N currently ranked generated contenders
  unchanged in a round. Revision failures also retain current working policies.
- `--champion PATH` writes the best validated policy across all generations;
  overwriting an existing file requires `--force`.
- `--report-dir` writes `generation-000.json`, `generation-001.json`, …
- `--leaderboard` appends every generation under existing configuration
  fingerprints.
- `--no-smoke`, `--fail-fast`, `--require-improvement`, `--force`, `--json`,
  `--strict`, `--max-ticks`, `--timeout-ms`, `--shift-interval`, `--out-dir`,
  and `--seeds` are supported.
- Revision failures are isolated per contender unless `continue_on_error` is
  `false` in plan JSON or `--fail-fast` is passed.
- Champion prefers `code_valid` contenders; among them, ranking is win rate,
  average score differential, average score, then name, all deterministic.
  Invalid contenders are considered only if no valid champion exists.
  Same-contender, same-seed comparisons are fair.
- `--out` writes full machine-readable evolution output.

Generated contenders use `strategy`, optional per-contender `model`, plan-level
`model`, `base_url`, `out_dir`, `opponent`, `smoke`, `smoke_seed`,
`smoke_max_ticks`, `require_clean`, and `force`. Model-generated revisions need
`ARENA_API_KEY` and `model` or `ARENA_MODEL`, plus an OpenAI-compatible
`base_url` if required. Programmatic callers can inject `client_factory`.

```json
{
  "contenders": [
    {"name": "gather", "path": "contenders/greedy_gatherer.py"},
    {"name": "adaptive", "strategy": "adapt to losses", "model": "my-model"}
  ],
  "seeds": [1, 2, 3],
  "max_ticks": 100,
  "shift_interval": 0,
  "out_dir": "contenders/generated",
  "smoke": true,
  "continue_on_error": true
}
```

## Run a tournament

Every pair plays both seats, across every seed. Metrics include win rate,
average score, score differential, violations per tick, clean-match rate,
static/runtime code validity, and confidence intervals.

```bat
python -m arena tournament contenders/random_bot.py contenders/greedy_gatherer.py contenders/aggressive_bot.py --seeds 1-20 --max-ticks 100 --out reports/run.json
```

For full details, use `python -m arena tournament ... --json`, or the
programmatic `eval.run_tournament()`. Reports are JSON-serializable.

### Leaderboard

Append runs with `--leaderboard leaderboard.json`:

```bat
python -m arena tournament contenders/*.py --seeds 1-20 --leaderboard leaderboard.json
python -m arena leaderboard leaderboard.json --robustness
```

Entries are grouped by a configuration fingerprint over contenders, seeds,
tick limit, timeout, and confidence settings, so different protocols never mix.
Standings aggregate runs with the same fingerprint. No timestamps are stored,
so the file is reproducible.

Each standing also carries a persistent Elo `elo` and peak `elo_peak` (initial
1500, K=32). Elo is recomputed deterministically from the stored entries in
insertion order: each entry is one simultaneous rating period, wins count as
1, draws as 0.5, and every opponent in that entry contributes expected score
based on the current ratings. Because the data is derived from the entries,
reloading a file or re-running the same runs yields identical ratings. Pass
`--json` to get the full `ratings` map alongside `standings`.

`--robustness` adds an all-runs table that ranks contenders by code validity,
clean-match rate, low violation rate, rule-shift win-rate delta (shifted runs
minus standard runs), match count, and name. Per-contender violation kinds
(`policy_error`, `timeout`, `invalid_action`, and so on) are stored in each
entry and summed in the robustness report. Older leaderboard files without
violation kinds still load and report empty kinds. `--json` always includes
`ratings` and `robustness`.

### Reading the uncertainty

- `win_rate_ci` is a Wilson score interval.
- `avg_score_ci` and `avg_score_diff_ci` are percentile bootstrap intervals
  over the match sample. They are deterministic for a fixed `bootstrap_seed`
  (default `1`) and `bootstrap_iterations` (default `2000`).
- `recommended_seeds` estimates how many seeds would pin the mean score
  difference within `score_margin` points (default `2.0`), based on the
  observed spread and the matches each seed contributes.
- Tune with `confidence`, `bootstrap_seed`, `bootstrap_iterations`, and
  `score_margin`.

This matters because single maps are noisy: across seeds 1-20, the same bot in
each seat produced per-seed score differences with a standard deviation around
21 points, even though the mean difference was near zero. The both-seats rule
keeps the tournament fair, and the intervals stop a few lucky maps from looking
like skill. Use at least 20 seeds before trusting a close ranking.

The intervals describe uncertainty from a finite match sample. Contenders are
deterministic, so they do not model run-to-run model variance.

## Record and watch a replay

The fastest way to watch a match:

```bat
python -m arena watch contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
```

`watch` runs one sandboxed match, writes a standalone auto-playing HTML file to
`replays/match-7.html`, and opens it in your default browser. Space plays and
pauses, Left and Right step one tick, and the slider scrubs the match.

Add `--gif replays/match-7.gif` to also export an animated GIF (requires
Pillow: `pip install pillow`), or `--no-open` to skip launching the browser.

To re-open an existing replay JSON or export a GIF from it:

```bat
python -m arena view replays/match-7.json --gif replays/match-7.gif
```

To only write the replay JSON:

```bat
python -m arena record contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
```

The replay is written to `replays/match-7.json` unless `--out` is given. You
can also open `viewer/player.html` in Chrome, click **Open replay**, and choose
that file - or drag the JSON onto the page. Programmatic equivalents are
`viewer.record_match()`, `viewer.save_replay()`, `viewer.save_standalone()`,
and `viewer.render_gif()`.

## Highlight reels

Turn any saved tournament, benchmark, or evolution report into a replay
gallery:

```bat
python -m arena tournament contenders/*.py --seeds 1-20 --out reports/run.json
python -m arena highlights reports/run.json --top 5 --sort closest --gif --open
```

`highlights` selects matches from the report, replays them deterministically
with the recorded seeds and policies, and writes to `replays/highlights/` by
default:

- `index.html` - gallery linking every selected match
- a standalone auto-playing `.html` viewer for each match
- a `.json` replay for each match
- an optional `.gif` for each match with `--gif`

Use `--sort closest|high|upsets|chronological` and `--top N` (`0` selects all).
`upsets` uses the report's win rates to find lower-ranked winners. Reports from
`benchmark` and `evolve --out` are accepted; evolution reports use the final
generation. If a policy file changed after the report was written, the replay
still runs and the gallery marks it **policy changed since report**.

## Live spectating

Serve a match in your browser over a local HTTP server:

```bat
python -m arena spectate contenders/greedy_gatherer.py contenders/aggressive_bot.py --seed 7
```

`spectate` records the deterministic match once, then streams frames one tick
at a time from `http://127.0.0.1:8765/` to a self-contained browser page. Press
Ctrl+C to stop the server.

Pass `--seeds` and two or more contenders to spectate a full tournament:

```bat
python -m arena spectate contenders/*.py --seeds 1-3 --shift-interval 25
```

Tournament mode records every pairing in both seats for each seed, then
auto-advances through the match queue. The page shows the match number,
live standings after each completed match, and a **Next match** button to skip
the 3.2-second pause between matches. The last match leaves the final table on
screen. The same page is used for both modes; it detects tournament mode from
`/api/tournament`.

Options:

- `--seed N` - seed for a single match (requires exactly two contenders)
- `--seeds SPEC` - run a tournament with these seeds, e.g. `1-3`; plays every
  pair in both seats and rejects `--names`
- `--names NAME0 NAME1` - display names for a single match
- `--port N` - local port (`0` picks a free port), default `8765`
- `--host HOST` - bind address, default `127.0.0.1`
- `--tick-ms N` - milliseconds between ticks at 1x speed, default `200`
- `--duration SECONDS` - stop automatically after a fixed time
- `--no-open` - do not launch the browser
- `--shift-interval N` - enable rule shifts in the live match or tournament
- `--json` - print the server summary as JSON after shutdown

The page has play/pause, tick stepping, a timeline slider, speed control, the
same polished arena art as the replay player, and a live rule badge. Single
match frames come from `/api/frame?index=N` and metadata from `/api/meta`.
Tournament endpoints are `/api/tournament` (overview and queue),
`/api/match/<n>/meta`, `/api/match/<n>/frame?index=N`,
`/api/match/<n>/replay`, and `/api/standings?through=N` (standings after
matches `0..N`; `-1` is the empty table). The full single-match replay is at
`/api/replay`.

## Rule-shift rounds

Pass `--shift-interval N` to `run`, `tournament`, `record`, `watch`,
`spectate`, `benchmark`, or `evolve` to make rules change every `N` ticks.
`0` (the default) disables shifts. Segment `0` is always `standard`; later
segments are chosen deterministically from the match seed and never repeat the
previous rule:

- `standard` - normal rules (`+1` score/energy per gather, `2` attack damage)
- `gold_rush` - gathering scores `3x`
- `frenzy` - attacks deal `4` damage
- `famine` - gathering drains `2` resource units per gather
- `bloom` - entering the rule sprouts `3` fresh resources (`5` units each)

Rules are exposed to policies as `obs["rule"]`, `obs["rule_effects"]`, and
`meta["active_rule"]`/`meta["shift_interval"]`, and each replay frame records
`active_rule`. Benchmark and evolution plans accept a `shift_interval` field.
Highlights replay a report with the report's `shift_interval`.

## Policy contract

```python
def decide(obs: dict, meta: dict) -> dict:
    ...
```

Allowed actions:

```python
{"type": "move", "dir": "N" | "S" | "E" | "W"}
{"type": "gather"}
{"type": "attack", "dir": "N" | "S" | "E" | "W"}
{"type": "wait"}
```

Observation shape:

```text
obs = {
  "tick", "agent_id", "vision_radius",
  "arena": {"width", "height"},
  "rule", "rule_effects", "shift_interval",
  "self": {"id", "x", "y", "health", "energy", "score", "alive"},
  "grid": {"x0", "y0", "width", "height", "rows"},   # terrain window only
  "agents": [{"id", "x", "y", "health", "energy", "score"}],  # visible only
  "resources": [{"x", "y", "amount"}],               # visible only
}
```

Metadata includes `tick`, `max_ticks`, `seed`, `agent_id`, arena dimensions,
`vision_radius`, `active_rule`, `shift_interval`, and `rule_effects`. Policies
should derive any randomness from `meta["seed"]` and `meta["tick"]`.

Any invalid schema, illegal move, exception, timeout, or missing policy is
replaced with `{"type": "wait"}` and recorded as a violation.

## Sandbox

- One long-lived worker process per contender, launched with `python -I -u`.
- Per-tick timeout defaults to **50 ms**; a timeout kills the worker and the
  next tick restarts it. Module-level policy state is lost on restart.
- Static AST validation plus a runtime import allowlist:
  `math`, `random`, `heapq`, `collections`, and `__future__`.
- Banned builtins include `open`, `eval`, `exec`, `compile`, and `__import__`;
  dunder attributes and relative imports are rejected.
- Sanitized environment (no API keys or tokens), temp working directory,
  stdout protocol protected from policy prints.
- Policy source is rejected above **256 KiB**; individual worker protocol
  messages are rejected above **1 MiB**; error details are truncated to
  **2000 characters**. Oversized protocol output stops the worker; it restarts
  on the next tick. Policy prints are discarded and cannot corrupt protocol.
- **Memory limits:** POSIX workers get `RLIMIT_AS`. On Windows, each worker
  joins a Job Object with a per-process memory quota, kill-on-close,
  active-process limiting, and process-tree termination. The same memory limit
  applies on both platforms when enabled.
- Timeout, oversized output, and shutdown kill the worker and any child
  processes; a fresh worker starts on the next tick after recoverable failures.
- This is a best-effort sandbox, **not an OS security boundary**.

## Determinism and rules

- 16x16 arena, border walls, spawn tiles `1` and `2`, 200 ticks, vision radius 4.
- 12 resource nodes with 5 units each.
- Health and energy start at 10.
- Gather: +1 score and +1 energy. Attack: 2 damage, 1 energy.
- With `--shift-interval N`, rules rotate through `gold_rush` (3x gather
  score), `frenzy` (4 attack damage), `famine` (2 resource drained per gather),
  and `bloom` (3 fresh resources at rule start). Rule choice is derived only
  from `seed` and the segment index.
- Resources are passable. Gather takes from the tile under the agent, then
  N/S/E/W.
- Moving into a wall, outside the arena, or a tile occupied at the start of the
  tick is illegal. Contested moves are ordered by a seed+tick shuffle.
- At the tick limit, the winner is chosen by score, then health, then lowest
  agent id. A double knockout is a draw.

The engine never reads the wall clock or uses unseeded randomness.
