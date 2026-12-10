# ArenaSynth — Master Project & Expansion Blueprint

## 1. Core Concept (v0.1)
ArenaSynth is a deterministic 2D simulation arena and multi-model benchmarking harness.
Instead of calling LLMs on every tick:
1. Each AI model is prompted once (`prompts/contender_prompt.md`) to write a standalone policy function: `decide(obs, meta) -> dict`.
2. A local, deterministic simulation engine (`engine/`) steps the world forward using an explicit integer `seed`.
3. A sandboxed runner (`runner/`) executes each contender script under strict time/memory/import limits and falls back to `{"type": "wait"}` on errors, timeouts, or illegal actions.
4. An evaluation harness (`eval/`) runs matches across multiple seeds/maps and tracks win rate, code validity, violations, and edge-case exploits.
5. A replay/viewer layer (`viewer/`) records match events so strategies can be inspected visually.

## 2. Key Design Choices & Critique Invariants
- **Python + 2D Discrete Grid:** Fast to test, fewer geometry/math bugs for free models than continuous 2D physics, and easy to inspect.
- **Separate Validity from Skill:** A model that crashes or times out shouldn't be confused with a model that has weak tactics. Track validity/violation rates alongside win rate.
- **Multi-Seed Evaluation:** Prevent hard-coded single-map tricks by testing policies across multiple seeds, spawns, and layouts.
- **Log Exploits as Telemetry:** Treat `NaN`s, infinite loops, and rule loopholes as diagnostic signals to harden `SPEC.md` and `runner/`.

## 3. OpenCode + Free Model Workflow
- Work in small, vertical slices (1-2 files per prompt) and run `pytest` after each step.
- Keep `AGENTS.md` (agent rules), `SPEC.md` (mechanics/contract), and `ROADMAP.md` (checklist) as source-of-truth files.
- Pair strong free reasoning/coding models with fast fallback models when free rate limits hit.
- Save generated contender scripts under `contenders/` so tournaments can be re-run without re-spending free quota.

## 4. Expansion Ideas (v0.2+)
- **Dynamic Rule-Shift & Shock Rounds:** Mid-match changes (resource droughts, fog-of-war spikes, shifting costs/bonuses) to test adaptability over static heuristics.
- **Bayesian & Belief-State Policies:** Noisy observations or hidden enemy states where models write probabilistic belief trackers or estimators inside `decide(obs, meta)`.
- **Self-Improvement / Evolutionary Loops:** Feed match logs, violations, and loss summaries back into a model to synthesize v2/v3 policies and track fitness across generations.
- **Multi-Agent Alliances, Markets & Betrayal:** 3+ agents with shared/tradable resources or non-zero-sum incentives to test cooperation vs. defection.
- **Exploit & Failure-Mode Leaderboard:** Rank models not just on wins, but on robustness, zero-violation execution, and cleverness.
- **AI War / Prompt War Browser Game Mode:**
  - *AI War (Visual Arena):* A browser-based battleground (HTML/Canvas or lightweight web UI) where players or AI models deploy units/strategies and watch live battles, replays, or leaderboards.
  - *Prompt War Mode:* Inspired by classic Core War and LLM prompt-duel games—two prompts or competing strategies clash under shared rules/judges/scorers, with ratings/Elo, replay histories, and daily/boss challenges.

## 5. Landscape Check (Has It Been Done?)
- Similar pieces exist—such as *LLM Skirmish* (code-driven strategy matches), game-based LLM benchmarks (*LLM-Game-Benchmark*, *HeroBench*, *TextArena*), and *Prompt Wars* (prompt-vs.-prompt battles inside LLM outputs).
- Combining deterministic grid simulation, strict policy sandboxing, multi-seed benchmarking, exploit telemetry, and browser/replay modes remains an open, customizable space to build and iterate on.
