"""Animated GIF export for AI Sploit replays.

The browser player is the primary viewer. This module produces a shareable
animated GIF with the same visual language, using Pillow as an optional
dependency (``pip install pillow``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .replay import Replay

TILE_COLORS = {
    "#": (31, 41, 55),
    ".": (11, 21, 38),
    "R": (20, 83, 45),
    "1": (30, 58, 138),
    "2": (76, 29, 149),
}
AGENT_COLORS = ((56, 189, 248), (251, 113, 133))
BACKGROUND = (6, 11, 22)
HEADER_HEIGHT = 34
TEXT_COLOR = (229, 237, 249)
MUTED_TEXT = (142, 163, 192)
RESOURCE_TEXT = (187, 247, 208)


def _agent_health_color(ratio: float) -> tuple[int, int, int]:
    if ratio > 0.5:
        return (52, 211, 153)
    if ratio > 0.2:
        return (251, 191, 36)
    return (248, 113, 113)


def _draw_header(draw: Any, replay: Replay, frame: dict, width: int) -> None:
    scores = {agent["id"]: agent["score"] for agent in frame.get("agents", [])}
    names = replay.contenders
    text = (
        f"tick {frame['tick']:>3}  |  "
        f"{names[0]} {scores.get(0, 0)} - {scores.get(1, 0)} {names[1]}"
    )
    if frame.get("done"):
        winner = frame.get("winner")
        text += "  |  " + ("draw" if winner is None else f"winner: {names[winner]}")
    draw.text((10, 10), text, fill=TEXT_COLOR)
    draw.text((width - 10, 10), "AI SPLOIT", fill=MUTED_TEXT, anchor="ra")


def _draw_frame(
    replay: Replay,
    frame: dict,
    *,
    cell: int,
    image_module: Any,
    draw_module: Any,
) -> Any:
    width = replay.width * cell
    height = replay.height * cell + HEADER_HEIGHT
    image = image_module.new("RGB", (width, height), BACKGROUND)
    draw = draw_module.Draw(image)

    _draw_header(draw, replay, frame, width)

    for y, row in enumerate(frame["tiles"]):
        for x, tile in enumerate(row):
            color = TILE_COLORS.get(tile, TILE_COLORS["."])
            draw.rectangle(
                [
                    x * cell,
                    HEADER_HEIGHT + y * cell,
                    (x + 1) * cell - 1,
                    HEADER_HEIGHT + (y + 1) * cell - 1,
                ],
                fill=color,
            )

    if cell >= 22:
        for resource in frame.get("resources", []):
            draw.text(
                (
                    (resource["x"] + 1) * cell - 3,
                    HEADER_HEIGHT + (resource["y"] + 1) * cell - 2,
                ),
                str(resource["amount"]),
                fill=RESOURCE_TEXT,
                anchor="rb",
            )

    for agent in frame.get("agents", []):
        if not agent.get("alive"):
            continue
        center_x = (agent["x"] + 0.5) * cell
        center_y = HEADER_HEIGHT + (agent["y"] + 0.5) * cell
        radius = max(3, cell * 0.31)

        draw.ellipse(
            [
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
            ],
            fill=AGENT_COLORS[agent["id"] % len(AGENT_COLORS)],
            outline=(226, 232, 240),
            width=max(1, cell // 18),
        )
        draw.text(
            (center_x, center_y),
            str(agent["id"]),
            fill=(6, 16, 31),
            anchor="mm",
        )

        bar_width = cell * 0.68
        bar_height = max(2, cell * 0.09)
        bar_x = center_x - bar_width / 2
        bar_y = center_y - radius - bar_height - 3
        ratio = max(0.0, min(1.0, agent.get("health", 0) / 10))
        draw.rectangle(
            [bar_x, bar_y, bar_x + bar_width, bar_y + bar_height],
            fill=(15, 23, 42),
        )
        if ratio:
            draw.rectangle(
                [bar_x, bar_y, bar_x + bar_width * ratio, bar_y + bar_height],
                fill=_agent_health_color(ratio),
            )

    return image


def render_gif(
    replay: Replay,
    path: str | os.PathLike[str],
    *,
    cell: int = 24,
    delay_ms: int = 160,
) -> Path:
    """Render every replay frame to an animated GIF and return its path."""
    if cell <= 0:
        raise ValueError("cell must be positive")
    if delay_ms <= 0:
        raise ValueError("delay_ms must be positive")
    if not replay.frames:
        raise ValueError("replay has no frames")

    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "GIF export needs Pillow; install it with: pip install pillow"
        ) from exc

    images = [
        _draw_frame(
            replay,
            frame,
            cell=cell,
            image_module=Image,
            draw_module=ImageDraw,
        )
        for frame in replay.frames
    ]

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        destination,
        save_all=True,
        append_images=images[1:],
        duration=delay_ms,
        loop=0,
        disposal=2,
        optimize=False,
    )
    return destination
