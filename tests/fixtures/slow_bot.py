from __future__ import annotations


def decide(obs: dict, meta: dict) -> dict:
    counter = 0
    while meta["tick"] == 0:
        counter += 1
    return {"type": "wait"}
