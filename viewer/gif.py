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
    "#": (38, 52, 77),
    ".": (10, 22, 40),
    "R": (22, 101, 52),
    "1": (30, 58, 138),
    "2": (76, 29, 149),
}
FLOOR_COLORS = ((10, 22, 40), (12, 25, 44))
AGENT_STYLES = (
    {
        "base": (56, 189, 248),
        "light": (186, 230, 253),
        "dark": (3, 105, 161),
        "glow": (14, 116, 144),
    },
    {
        "base": (251, 113, 133),
        "light": (254, 205, 211),
        "dark": (159, 18, 57),
        "glow": (159, 18, 57),
    },
)
BACKGROUND = (6, 11, 22)
HEADER_HEIGHT = 34
TEXT_COLOR = (229, 237, 249)
MUTED_TEXT = (142, 163, 192)
RESOURCE_TEXT = (209, 250, 229)
WINNER_COLOR = (251, 191, 36)


def _blend(
    first: tuple[int, int, int],
    second: tuple[int, int, int],
    amount: float,
) -> tuple[int, int, int]:
    return tuple(
        int(round(first[index] * (1 - amount) + second[index] * amount))
        for index in range(3)
    )


def _agent_health_color(ratio: float) -> tuple[int, int, int]:
    if ratio > 0.5:
        return (52, 211, 153)
    if ratio > 0.2:
        return (251, 191, 36)
    return (248, 113, 113)


def _rounded_rect(
    draw: Any,
    box: list[float],
    radius: float,
    *,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    if hasattr(draw, "rounded_rectangle"):
        draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)
    else:  # pragma: no cover - old Pillow fallback
        draw.rectangle(box, fill=fill, outline=outline, width=width)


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
    rule = str(frame.get("active_rule", "standard")).replace("_", " ")
    draw.text((width - 10, 10), f"AI SPLOIT  |  {rule}", fill=MUTED_TEXT, anchor="ra")


def _draw_tile(
    draw: Any,
    x: int,
    y: int,
    tile: str,
    cell: int,
) -> None:
    px = x * cell
    py = HEADER_HEIGHT + y * cell
    if tile == "#":
        draw.rectangle([px, py, px + cell - 1, py + cell - 1], fill=TILE_COLORS["#"])
        highlight = max(1, int(cell * 0.08))
        draw.rectangle([px + 1, py + 1, px + cell - 2, py + highlight], fill=(56, 72, 99))
        draw.rectangle(
            [px + 1, py + cell - highlight - 1, px + cell - 2, py + cell - 2],
            fill=(19, 29, 46),
        )
        draw.rectangle([px, py, px + cell - 1, py + cell - 1], outline=(6, 11, 22))
        return

    floor = FLOOR_COLORS[(x + y) % 2]
    draw.rectangle([px, py, px + cell - 1, py + cell - 1], fill=floor)
    if tile in ("1", "2"):
        style = AGENT_STYLES[0 if tile == "1" else 1]
        cx = px + cell / 2
        cy = py + cell / 2
        ring = cell * 0.3
        draw.ellipse(
            [cx - ring, cy - ring, cx + ring, cy + ring],
            outline=style["base"],
            width=max(1, cell // 14),
        )
        inner = cell * 0.18
        draw.ellipse(
            [cx - inner, cy - inner, cx + inner, cy + inner],
            outline=style["dark"],
            width=1,
        )


def _draw_gem(draw: Any, resource: dict, cell: int) -> None:
    cx = (resource["x"] + 0.5) * cell
    cy = HEADER_HEIGHT + (resource["y"] + 0.5) * cell
    r = cell * 0.26
    points = [
        (cx, cy - r),
        (cx + r * 0.8, cy - r * 0.15),
        (cx + r * 0.45, cy + r),
        (cx - r * 0.45, cy + r),
        (cx - r * 0.8, cy - r * 0.15),
    ]
    draw.polygon(points, fill=(22, 163, 74), outline=(187, 247, 208))
    inner = [
        (cx, cy - r * 0.72),
        (cx + r * 0.44, cy - r * 0.12),
        (cx + r * 0.16, cy + r * 0.58),
        (cx - r * 0.16, cy + r * 0.58),
        (cx - r * 0.44, cy - r * 0.12),
    ]
    draw.polygon(inner, fill=(52, 211, 153))
    draw.ellipse(
        [cx - r * 0.35, cy - r * 0.4, cx - r * 0.05, cy - r * 0.16],
        fill=(220, 252, 231),
    )
    if cell >= 22:
        draw.text(
            ((resource["x"] + 1) * cell - 3, HEADER_HEIGHT + (resource["y"] + 1) * cell - 2),
            str(resource["amount"]),
            fill=RESOURCE_TEXT,
            anchor="rb",
        )


def _draw_trails(
    draw: Any,
    agent: dict,
    style: dict[str, tuple[int, int, int]],
    trails: dict[int, list[tuple[int, int, int]]],
    cell: int,
) -> None:
    for x, y, age in trails.get(agent["id"], []):
        if not agent.get("alive"):
            continue
        alpha = 0.24 * (1 - age / 5)
        if alpha <= 0:
            continue
        color = _blend(style["base"], FLOOR_COLORS[0], 1 - alpha)
        radius = max(2.0, cell * 0.18 * (1 - age / 6))
        cx = (x + 0.5) * cell
        cy = HEADER_HEIGHT + (y + 0.5) * cell
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)


def _draw_agent(
    draw: Any,
    agent: dict,
    frame: dict,
    cell: int,
) -> None:
    style = AGENT_STYLES[agent["id"] % len(AGENT_STYLES)]
    alive = bool(agent.get("alive"))
    cx = (agent["x"] + 0.5) * cell
    cy = HEADER_HEIGHT + (agent["y"] + 0.5) * cell
    radius = max(4.0, cell * 0.32)

    if alive:
        draw.ellipse(
            [cx - radius * 0.9, cy + radius * 0.4, cx + radius * 0.9, cy + radius * 1.0],
            fill=(4, 8, 16),
        )
        halo = radius * 1.55
        halo_color = _blend(style["base"], FLOOR_COLORS[0], 0.82)
        draw.ellipse([cx - halo, cy - halo, cx + halo, cy + halo], fill=halo_color)

    if alive:
        base_color = style["base"]
        light_color = style["light"]
        dark_color = style["dark"]
        outline_color = (226, 232, 240)
        eye_color = (6, 18, 31)
    else:
        base_color = _blend(style["base"], FLOOR_COLORS[0], 0.72)
        light_color = _blend(style["light"], FLOOR_COLORS[0], 0.72)
        dark_color = _blend(style["dark"], FLOOR_COLORS[0], 0.68)
        outline_color = (120, 132, 150)
        eye_color = (160, 170, 185)

    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        fill=dark_color,
    )
    inner = radius * 0.9
    draw.ellipse(
        [cx - inner, cy - inner, cx + inner, cy + inner],
        fill=base_color,
    )
    highlight = radius * 0.42
    draw.ellipse(
        [
            cx - radius * 0.5 - highlight,
            cy - radius * 0.52 - highlight,
            cx - radius * 0.5 + highlight,
            cy - radius * 0.52 + highlight,
        ],
        fill=_blend(light_color, base_color, 0.35),
    )

    ring_radius = radius * 1.18
    ring_width = max(1, cell // 22)
    draw.ellipse(
        [cx - ring_radius, cy - ring_radius, cx + ring_radius, cy + ring_radius],
        outline=(52, 65, 85) if alive else (30, 40, 55),
        width=ring_width,
    )
    energy = max(0.0, min(1.0, agent.get("energy", 0) / 10))
    if energy > 0:
        draw.arc(
            [cx - ring_radius, cy - ring_radius, cx + ring_radius, cy + ring_radius],
            start=-90,
            end=-90 + 360 * energy,
            fill=light_color if alive else outline_color,
            width=max(1, cell // 18),
        )

    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        outline=outline_color,
        width=max(1, cell // 22),
    )

    if alive:
        eye_radius = max(1.2, radius * 0.14)
        for dx in (-0.3, 0.3):
            ex = cx + dx * radius
            ey = cy - radius * 0.08
            draw.ellipse(
                [ex - eye_radius, ey - eye_radius, ex + eye_radius, ey + eye_radius],
                fill=eye_color,
            )
            glint = eye_radius * 0.35
            gx = ex - eye_radius * 0.25
            gy = ey - eye_radius * 0.3
            draw.ellipse([gx - glint, gy - glint, gx + glint, gy + glint], fill=(248, 250, 252))
        draw.arc(
            [
                cx - radius * 0.32,
                cy - radius * 0.14,
                cx + radius * 0.32,
                cy + radius * 0.5,
            ],
            start=20,
            end=160,
            fill=(6, 18, 31),
            width=max(1, cell // 30),
        )
    else:
        line_width = max(1, cell // 28)
        for dx in (-0.28, 0.28):
            ex = cx + dx * radius
            ey = cy - radius * 0.05
            size = radius * 0.12
            draw.line([ex - size, ey - size, ex + size, ey + size], fill=outline_color, width=line_width)
            draw.line([ex + size, ey - size, ex - size, ey + size], fill=outline_color, width=line_width)

    badge_radius = max(5.0, radius * 0.34)
    badge_x = cx + radius * 0.72
    badge_y = cy + radius * 0.72
    draw.ellipse(
        [badge_x - badge_radius, badge_y - badge_radius, badge_x + badge_radius, badge_y + badge_radius],
        fill=(6, 18, 31),
        outline=style["base"] if alive else (80, 92, 110),
        width=max(1, cell // 26),
    )
    draw.text(
        (badge_x, badge_y),
        str(agent["id"]),
        fill=TEXT_COLOR if alive else (150, 162, 180),
        anchor="mm",
    )

    if alive:
        bar_width = cell * 0.7
        bar_height = max(3.0, cell * 0.09)
        bar_x = cx - bar_width / 2
        bar_y = cy - radius - bar_height - max(2.0, cell * 0.06)
        ratio = max(0.0, min(1.0, agent.get("health", 0) / 10))
        _rounded_rect(
            draw,
            [bar_x, bar_y, bar_x + bar_width, bar_y + bar_height],
            bar_height / 2,
            fill=(15, 23, 42),
        )
        if ratio:
            _rounded_rect(
                draw,
                [bar_x + 1, bar_y + 1, bar_x + 1 + (bar_width - 2) * ratio, bar_y + bar_height - 1],
                max(1.0, (bar_height - 2) / 2),
                fill=_agent_health_color(ratio),
            )
        _rounded_rect(
            draw,
            [bar_x, bar_y, bar_x + bar_width, bar_y + bar_height],
            bar_height / 2,
            outline=(120, 132, 150),
        )

    if frame.get("done") and frame.get("winner") == agent["id"]:
        winner_radius = radius * 1.32
        draw.ellipse(
            [cx - winner_radius, cy - winner_radius, cx + winner_radius, cy + winner_radius],
            outline=WINNER_COLOR,
            width=max(1, cell // 16),
        )


def _draw_frame(
    replay: Replay,
    frame: dict,
    *,
    cell: int,
    image_module: Any,
    draw_module: Any,
    trails: dict[int, list[tuple[int, int, int]]] | None = None,
) -> Any:
    width = replay.width * cell
    height = replay.height * cell + HEADER_HEIGHT
    image = image_module.new("RGB", (width, height), BACKGROUND)
    draw = draw_module.Draw(image)

    _draw_header(draw, replay, frame, width)

    for y, row in enumerate(frame["tiles"]):
        for x, tile in enumerate(row):
            _draw_tile(draw, x, y, tile, cell)

    active_trails = trails or {}
    for agent in frame.get("agents", []):
        style = AGENT_STYLES[agent["id"] % len(AGENT_STYLES)]
        _draw_trails(draw, agent, style, active_trails, cell)

    for resource in frame.get("resources", []):
        _draw_gem(draw, resource, cell)

    for agent in sorted(frame.get("agents", []), key=lambda item: item["y"]):
        _draw_agent(draw, agent, frame, cell)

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

    images = []
    trails: dict[int, list[tuple[int, int, int]]] = {}
    for frame in replay.frames:
        images.append(
            _draw_frame(
                replay,
                frame,
                cell=cell,
                image_module=Image,
                draw_module=ImageDraw,
                trails=trails,
            )
        )
        next_trails: dict[int, list[tuple[int, int, int]]] = {}
        for agent in frame.get("agents", []):
            if not agent.get("alive"):
                continue
            history = [(int(agent["x"]), int(agent["y"]), 0)]
            for x, y, age in trails.get(agent["id"], []):
                if age + 1 < 5:
                    history.append((x, y, age + 1))
            next_trails[agent["id"]] = history
        trails = next_trails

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
