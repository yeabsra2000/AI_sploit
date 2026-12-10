# AGENTS.md — Coding Agent Instructions

## Project Goal
Build **ArenaSynth v0.1**, a deterministic 2D grid simulation engine and benchmark harness where AI models generate decision policies that compete inside a sandboxed arena.

## Golden Rules
1. **Small, vertical slices:** Implement one file or module at a time. Do not refactor unrelated code unless requested.
2. **Determinism first:** Every match uses an explicit integer `seed`. Never call unseeded randomness or wall-clock time inside simulation logic.
3. **Strict contracts:** Follow schemas in `SPEC.md`. Validate all policy outputs and fall back to `{"type": "wait"}` on invalid, slow, or erroring responses.
4. **Pure engine:** Keep `engine/` free of file I/O, network calls, subprocesses, and global mutable state.
5. **Fast tests:** Add unit tests in `tests/` for every module and run `pytest` before finishing a step.

## Working Style
- List which files you will create or edit before modifying code.
- Use clear type hints and short, modular functions.
- Flag ambiguities in `SPEC.md` instead of silently guessing.
