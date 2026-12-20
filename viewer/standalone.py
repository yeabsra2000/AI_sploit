"""Self-contained HTML replay export.

A normal replay JSON must be loaded into ``player.html`` by hand. This module
embeds the replay directly into a copy of the player so the match opens and
auto-plays with no file picker and no local web server.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .replay import Replay

PLAYER_PATH = Path(__file__).with_name("player.html")
EMBED_GLOBAL = "__AI_SPLOIT_REPLAY__"


def _embed_script(replay: Replay) -> str:
    # ``</`` is escaped so replay strings can never terminate the script tag.
    payload = json.dumps(replay.to_dict(), ensure_ascii=True).replace("</", "<\\/")
    return f"<script>window.{EMBED_GLOBAL} = {payload};</script>\n"


def build_standalone_html(
    replay: Replay,
    *,
    player_path: str | os.PathLike[str] = PLAYER_PATH,
) -> str:
    """Return the player HTML with ``replay`` embedded for auto-playback."""
    template = Path(player_path).read_text(encoding="utf-8")
    marker = "<script>"
    index = template.find(marker)
    if index < 0:
        raise ValueError(f"{player_path} does not contain a script block")
    return template[:index] + _embed_script(replay) + template[index:]


def save_standalone(
    replay: Replay,
    path: str | os.PathLike[str],
    *,
    player_path: str | os.PathLike[str] = PLAYER_PATH,
) -> Path:
    """Write a standalone, auto-playing HTML replay and return its path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        build_standalone_html(replay, player_path=player_path),
        encoding="utf-8",
    )
    return destination
