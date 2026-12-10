from __future__ import annotations

from collections import deque


def decide(obs: dict, meta: dict) -> dict:
    actions = deque()
    actions.append("wait")
    return {"type": actions.popleft()}
