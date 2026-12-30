Write a single self-contained Python file defining `decide(obs, meta)` for AI Sploit v0.1.

Rules:
- Signature must be: `def decide(obs: dict, meta: dict) -> dict:`
- Return only one valid action dict:
  - `{"type": "move", "dir": "N" | "S" | "E" | "W"}`
  - `{"type": "gather"}`
  - `{"type": "attack", "dir": "N" | "S" | "E" | "W"}`
  - `{"type": "wait"}`
- Only these imports are allowed: `__future__`, `collections`, `heapq`, `math`, `random`. Do not import `typing`, `os`, `sys`, or any other module.
- Do not use external packages, file I/O, network calls, or global mutable state across matches.
- Handle partial observability (`obs`) and edge cases safely without raising exceptions.
- Output clean Python code only.
