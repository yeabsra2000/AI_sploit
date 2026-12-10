from __future__ import annotations

print("module-level noise")


def decide(obs: dict, meta: dict) -> dict:
    return {"type": "wait"}
