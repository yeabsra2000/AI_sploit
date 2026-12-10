# ROADMAP.md — Build Checklist

- [x] **Step 1 — World & Step Engine:** Implement grid map generation, types, and deterministic `step()` in `engine/`.
- [x] **Step 2 — Engine Unit Tests:** Test boundaries, walls, gathering, combat, scoring, and seed determinism in `tests/`.
- [x] **Step 3 — Sandboxed Policy Runner:** Implement isolated subprocess runner with per-tick timeouts and action sanitization in `runner/`.
- [x] **Step 4 - Baseline Agents:** Add `random_bot.py`, `greedy_gatherer.py`, and `aggressive_bot.py` in `contenders/`.
- [x] **Step 5 - Tournament & Metrics:** Run multi-seed matches and compute win rate, validity/violation rate, and score stats in `eval/`.
- [x] **Step 6 — Replay & Viewer:** Export JSON match logs and build a minimal replay inspector in `viewer/`.
