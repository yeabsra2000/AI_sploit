"""Live local web spectating for a deterministic match.

The match is recorded deterministically first, then a small local HTTP server
streams frames to a self-contained browser page. The browser polls
``/api/frame?index=N`` one tick at a time at the requested pace, so the match
plays out live in the browser without any external dependencies.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlparse

from viewer import Replay

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_TICK_MS = 200


class SpectateError(ValueError):
    """Raised when a spectator session or server cannot be started."""


@dataclass
class SpectatorSession:
    """Serve one recorded replay frame by frame."""

    replay: Replay
    tick_ms: int = DEFAULT_TICK_MS

    def __post_init__(self) -> None:
        if (
            isinstance(self.tick_ms, bool)
            or not isinstance(self.tick_ms, int)
            or self.tick_ms <= 0
        ):
            raise SpectateError("tick_ms must be a positive integer")
        if not self.replay.frames:
            raise SpectateError("replay has no frames")

    @property
    def total_frames(self) -> int:
        return len(self.replay.frames)

    @property
    def last_index(self) -> int:
        return self.total_frames - 1

    def meta(self) -> dict:
        last = self.replay.frames[-1]
        return {
            "seed": self.replay.seed,
            "max_ticks": self.replay.max_ticks,
            "width": self.replay.width,
            "height": self.replay.height,
            "shift_interval": self.replay.shift_interval,
            "contenders": list(self.replay.contenders),
            "total_frames": self.total_frames,
            "last_index": self.last_index,
            "tick_ms": self.tick_ms,
            "winner": self.replay.winner,
            "winner_id": last.get("winner"),
            "violations": len(self.replay.violations),
        }

    def frame_at(self, index: int) -> dict:
        if isinstance(index, bool) or not isinstance(index, int):
            raise SpectateError("frame index must be an integer")
        if index < 0 or index > self.last_index:
            raise SpectateError(
                f"frame index {index} is outside 0..{self.last_index}"
            )
        frame = dict(self.replay.frames[index])
        return {
            "index": index,
            "last_index": self.last_index,
            "frame": frame,
            "done": bool(frame.get("done")),
        }

    def page_html(self) -> str:
        return SPECTATE_HTML


SPECTATE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Sploit Live Spectate</title>
<style>
  :root {
    --bg: #060b16;
    --panel: #0d1628;
    --panel-2: #111d33;
    --line: #22314d;
    --text: #e5edf9;
    --muted: #8ea3c0;
    --accent: #38bdf8;
    --accent-2: #fb7185;
    --good: #34d399;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100%; }
  body {
    background: radial-gradient(circle at 20% -10%, #102344 0, transparent 45%), var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
  }
  header {
    display: flex;
    align-items: center;
    gap: 18px;
    flex-wrap: wrap;
    padding: 16px 24px;
    border-bottom: 1px solid var(--line);
  }
  .brand { font-weight: 800; letter-spacing: 0.04em; font-size: 17px; white-space: nowrap; }
  .brand span { color: var(--accent); }
  .brand em { font-style: normal; color: var(--muted); font-weight: 500; margin-left: 6px; }
  .meta { color: var(--muted); font-size: 13px; }
  .live {
    margin-left: auto;
    color: #04121f;
    background: var(--good);
    border-radius: 999px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.09em;
    padding: 5px 10px;
  }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 380px;
    min-height: 0;
  }
  .stage {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
    min-width: 0;
  }
  #arena {
    width: min(72vh, 100%);
    aspect-ratio: 1 / 1;
    border: 1px solid var(--line);
    border-radius: 14px;
    background: #0b1526;
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.45);
  }
  .side {
    border-left: 1px solid var(--line);
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    overflow: auto;
  }
  .status {
    font-size: 13px;
    color: var(--muted);
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 9px 12px;
  }
  .scoreboard { display: flex; flex-direction: column; gap: 10px; }
  .agent-card {
    border: 1px solid var(--line);
    border-left: 3px solid var(--agent-color);
    background: var(--panel);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .agent-card.dead { opacity: 0.48; }
  .agent-head { display: flex; align-items: center; gap: 8px; font-size: 13px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--agent-color); }
  .stats { display: flex; gap: 12px; margin-top: 7px; color: var(--muted); font-size: 12px; }
  .stats b { color: var(--text); }
  .controls {
    border: 1px solid var(--line);
    background: var(--panel);
    border-radius: 11px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .tickline { display: flex; justify-content: space-between; gap: 10px; font-size: 12px; color: var(--muted); }
  #rule { color: var(--accent); font-weight: 700; }
  #winner { color: var(--good); }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .buttons { display: flex; gap: 8px; align-items: center; }
  button, select {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 8px 10px;
    font: inherit;
    font-size: 13px;
    cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--muted); }
  button.primary { background: var(--accent); color: #04121f; font-weight: 700; min-width: 78px; }
  select { margin-left: auto; }
  .legend {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .legend span { display: flex; align-items: center; gap: 6px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .hint { color: var(--muted); font-size: 11px; margin: 0; line-height: 1.5; }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; }
    .side { border-left: 0; border-top: 1px solid var(--line); }
    #arena { width: min(70vh, 100%); }
  }
</style>
</head>
<body>
<header>
  <div class="brand">AI<span>SPLOIT</span><em>Live Spectate</em></div>
  <div class="meta" id="meta">Connecting to match...</div>
  <div class="live" id="live">LIVE</div>
</header>

<main>
  <section class="stage">
    <canvas id="arena" width="640" height="640" aria-label="Live arena"></canvas>
  </section>

  <aside class="side">
    <div class="status" id="status">Loading live match...</div>
    <div class="scoreboard" id="scoreboard"></div>

    <div class="controls">
      <div class="tickline"><span id="tick">Tick 0 / 0</span><span id="rule">Rule: standard</span></div>
      <input id="slider" type="range" min="0" max="0" value="0" step="1" aria-label="Match timeline">
      <div class="buttons">
        <button id="back" type="button" title="Previous tick">&#9664;</button>
        <button id="play" type="button" class="primary">Play</button>
        <button id="forward" type="button" title="Next tick">&#9654;</button>
        <select id="speed" aria-label="Playback speed">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="4">4x</option>
        </select>
      </div>
    </div>

    <div class="legend">
      <span><i class="swatch" style="background:#1f2937"></i>Wall</span>
      <span><i class="swatch" style="background:#0b1526"></i>Floor</span>
      <span><i class="swatch" style="background:#14532d"></i>Resource</span>
      <span><i class="swatch" style="background:#1e3a8a"></i>Spawn</span>
      <span><i class="swatch" style="background:#38bdf8"></i>Agent 0</span>
      <span><i class="swatch" style="background:#fb7185"></i>Agent 1</span>
    </div>
    <p class="hint">Frames are streamed live from the local match server. Space: play / pause. Left and Right: step one tick.</p>
    <div class="hint" id="winner"></div>
  </aside>
</main>

<script>
(() => {
  "use strict";

  const canvas = document.querySelector("#arena");
  const ctx = canvas.getContext("2d");
  const metaLabel = document.querySelector("#meta");
  const statusLabel = document.querySelector("#status");
  const scoreboard = document.querySelector("#scoreboard");
  const slider = document.querySelector("#slider");
  const tickLabel = document.querySelector("#tick");
  const ruleLabel = document.querySelector("#rule");
  const winnerLabel = document.querySelector("#winner");
  const playButton = document.querySelector("#play");
  const backButton = document.querySelector("#back");
  const forwardButton = document.querySelector("#forward");
  const speedSelect = document.querySelector("#speed");

  const AGENT_COLORS = ["#38bdf8", "#fb7185"];
  const TILE_COLORS = {
    "#": "#1f2937",
    ".": "#0b1526",
    "R": "#14532d",
    "1": "#1e3a8a",
    "2": "#4c1d95"
  };

  const state = {
    meta: null,
    index: 0,
    frame: null,
    playing: false,
    timer: null,
    cache: new Map(),
    token: 0
  };

  async function fetchJson(url) {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error(url + " -> " + response.status);
    return response.json();
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (character) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;"
    }[character]));
  }

  function pause() {
    state.playing = false;
    if (state.timer !== null) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    playButton.textContent = "Play";
  }

  function pace() {
    const speed = Number(speedSelect.value) || 1;
    return Math.max(10, Math.floor(state.meta.tick_ms / speed));
  }

  function schedule() {
    if (!state.playing) return;
    state.timer = setTimeout(async () => {
      if (!state.meta || state.index >= state.meta.last_index) { pause(); return; }
      try {
        await showIndex(state.index + 1);
      } catch (error) {
        statusLabel.textContent = "Stream error: " + error.message;
        pause();
        return;
      }
      schedule();
    }, pace());
  }

  async function play() {
    if (!state.meta || !state.frame) return;
    if (state.index >= state.meta.last_index) await showIndex(0);
    state.playing = true;
    playButton.textContent = "Pause";
    schedule();
  }

  function toggle() {
    if (state.playing) pause(); else play();
  }

  async function showIndex(index) {
    if (!state.meta) return;
    const clamped = Math.max(0, Math.min(state.meta.last_index, index));
    const token = ++state.token;
    let payload = state.cache.get(clamped);
    if (!payload) {
      payload = await fetchJson("/api/frame?index=" + clamped);
      state.cache.set(clamped, payload);
    }
    if (token !== state.token) return;
    state.index = clamped;
    state.frame = payload.frame;
    slider.value = String(clamped);
    render();
  }

  function fitCanvas() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const side = Math.max(1, Math.floor(Math.min(rect.width, rect.height)));
    const pixels = Math.round(side * dpr);
    if (canvas.width !== pixels || canvas.height !== pixels) {
      canvas.width = pixels;
      canvas.height = pixels;
    }
    return { side, dpr };
  }

  function draw(frame) {
    const fitted = fitCanvas();
    const side = fitted.side;
    ctx.setTransform(fitted.dpr, 0, 0, fitted.dpr, 0, 0);
    ctx.clearRect(0, 0, side, side);

    const cell = side / frame.width;
    for (let y = 0; y < frame.height; y += 1) {
      const row = frame.tiles[y];
      for (let x = 0; x < frame.width; x += 1) {
        ctx.fillStyle = TILE_COLORS[row[x]] || TILE_COLORS["."];
        ctx.fillRect(x * cell, y * cell, cell + 0.5, cell + 0.5);
      }
    }

    ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    for (let i = 1; i < frame.width; i += 1) {
      ctx.beginPath();
      ctx.moveTo(i * cell, 0);
      ctx.lineTo(i * cell, side);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i * cell);
      ctx.lineTo(side, i * cell);
      ctx.stroke();
    }

    if (cell >= 22) {
      ctx.fillStyle = "rgba(187, 247, 208, 0.85)";
      ctx.font = Math.floor(cell * 0.3) + "px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      for (const resource of frame.resources) {
        ctx.fillText(String(resource.amount), (resource.x + 1) * cell - 3, (resource.y + 1) * cell - 2);
      }
    }

    for (const agent of frame.agents) {
      if (!agent.alive) continue;
      const centerX = (agent.x + 0.5) * cell;
      const centerY = (agent.y + 0.5) * cell;
      const radius = Math.max(3, cell * 0.31);

      ctx.beginPath();
      ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
      ctx.fillStyle = AGENT_COLORS[agent.id % AGENT_COLORS.length];
      ctx.fill();
      ctx.lineWidth = Math.max(1, cell * 0.05);
      ctx.strokeStyle = "#e2e8f0";
      ctx.stroke();

      ctx.fillStyle = "#06101f";
      ctx.font = "bold " + Math.max(8, Math.floor(cell * 0.32)) + "px ui-sans-serif, system-ui";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(agent.id), centerX, centerY + 0.5);

      const barWidth = cell * 0.68;
      const barHeight = Math.max(2, cell * 0.09);
      const barX = centerX - barWidth / 2;
      const barY = centerY - radius - barHeight - 3;
      const healthRatio = Math.max(0, Math.min(1, agent.health / 10));
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(barX, barY, barWidth, barHeight);
      ctx.fillStyle = healthRatio > 0.5 ? "#34d399" : healthRatio > 0.2 ? "#fbbf24" : "#f87171";
      ctx.fillRect(barX, barY, barWidth * healthRatio, barHeight);
    }
  }

  function renderScoreboard(frame) {
    const names = state.meta.contenders;
    scoreboard.innerHTML = "";
    for (const agent of frame.agents) {
      const card = document.createElement("div");
      card.className = "agent-card" + (agent.alive ? "" : " dead");
      card.style.setProperty("--agent-color", AGENT_COLORS[agent.id % AGENT_COLORS.length]);
      card.innerHTML =
        '<div class="agent-head"><span class="dot"></span><strong>' +
        escapeHtml(names[agent.id] || ("agent " + agent.id)) +
        "</strong></div>" +
        '<div class="stats"><span>HP <b>' + agent.health +
        "</b></span><span>EN <b>" + agent.energy +
        "</b></span><span>Score <b>" + agent.score + "</b></span></div>";
      scoreboard.appendChild(card);
    }
  }

  function render() {
    const frame = state.frame;
    if (!frame || !state.meta) return;
    draw(frame);
    renderScoreboard(frame);

    tickLabel.textContent = "Tick " + frame.tick + " / " + state.meta.max_ticks;
    ruleLabel.textContent = "Rule: " + (frame.active_rule || "standard");
    if (frame.done) {
      winnerLabel.textContent = frame.winner === null
        ? "Result: Draw"
        : "Winner: " + (state.meta.contenders[frame.winner] || ("agent " + frame.winner));
    } else {
      winnerLabel.textContent = "";
    }
    statusLabel.textContent = (frame.done ? "Match complete" : "Live replay") +
      " | " + state.meta.violations + " violation" +
      (state.meta.violations === 1 ? "" : "s");
  }

  async function start() {
    try {
      const meta = await fetchJson("/api/meta");
      state.meta = meta;
      slider.min = "0";
      slider.max = String(meta.last_index);
      slider.value = "0";
      const shiftText = meta.shift_interval
        ? " | rule shift every " + meta.shift_interval + " ticks"
        : "";
      metaLabel.textContent = "seed " + meta.seed + " | max " + meta.max_ticks +
        " ticks" + shiftText + " | " + meta.contenders[0] + " vs " + meta.contenders[1];
      await showIndex(0);
      play();
    } catch (error) {
      statusLabel.textContent = "Could not connect: " + error.message;
      metaLabel.textContent = "Match unavailable";
      pause();
    }
  }

  playButton.addEventListener("click", toggle);
  backButton.addEventListener("click", () => { pause(); showIndex(state.index - 1); });
  forwardButton.addEventListener("click", () => { pause(); showIndex(state.index + 1); });
  slider.addEventListener("input", () => { pause(); showIndex(Number(slider.value)); });
  speedSelect.addEventListener("change", () => { if (state.playing) { pause(); play(); } });

  window.addEventListener("keydown", (event) => {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    if (event.code === "Space") {
      event.preventDefault();
      toggle();
    } else if (event.code === "ArrowRight") {
      event.preventDefault();
      pause();
      showIndex(state.index + 1);
    } else if (event.code === "ArrowLeft") {
      event.preventDefault();
      pause();
      showIndex(state.index - 1);
    }
  });

  window.addEventListener("resize", () => { if (state.frame) draw(state.frame); });

  start();
})();
</script>
</body>
</html>
"""


def _display_host(host: str) -> str:
    return "127.0.0.1" if host in ("0.0.0.0", "::") else host


def create_spectator_server(
    session: SpectatorSession,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Create (but do not start) the local HTTP server for ``session``."""

    class Handler(BaseHTTPRequestHandler):
        def _send(
            self,
            status: int,
            body: bytes,
            content_type: str,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(
                    200,
                    session.page_html().encode("utf-8"),
                    "text/html; charset=utf-8",
                )
                return
            if parsed.path == "/api/meta":
                self._send_json(200, session.meta())
                return
            if parsed.path == "/api/replay":
                self._send_json(200, session.replay.to_dict())
                return
            if parsed.path == "/api/frame":
                values = parse_qs(parsed.query).get("index", ["0"])
                try:
                    index = int(values[0])
                except (TypeError, ValueError):
                    self._send_json(400, {"error": "index must be an integer"})
                    return
                try:
                    payload = session.frame_at(index)
                except SpectateError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self._send_json(200, payload)
                return
            self._send_json(404, {"error": "not found"})

        def log_message(self, format: str, *args: object) -> None:
            return

    try:
        return ThreadingHTTPServer((host, int(port)), Handler)
    except OSError as exc:
        raise SpectateError(f"could not bind {host}:{port}: {exc}") from exc


def serve_spectator(
    session: SpectatorSession,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    open_browser: bool = False,
    duration: float | None = None,
    on_ready: Callable[[str], None] | None = None,
) -> dict:
    """Serve ``session`` until interrupted, optionally auto-opening a browser."""
    if duration is not None and duration < 0:
        raise SpectateError("duration must not be negative")

    server = create_spectator_server(session, host=host, port=port)
    actual_port = int(server.server_address[1])
    url = f"http://{_display_host(host)}:{actual_port}/"
    timer: threading.Timer | None = None
    opened = False

    try:
        if on_ready is not None:
            on_ready(url)
        if open_browser:
            try:
                opened = bool(webbrowser.open(url))
            except Exception:  # no browser on headless machines
                opened = False
        if duration is not None:
            timer = threading.Timer(duration, server.shutdown)
            timer.daemon = True
            timer.start()
        try:
            server.serve_forever(poll_interval=0.05)
        except KeyboardInterrupt:
            pass
    finally:
        if timer is not None:
            timer.cancel()
        server.server_close()

    return {
        "url": url,
        "host": host,
        "port": actual_port,
        "opened": opened,
        "frames": session.total_frames,
    }


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_TICK_MS",
    "SPECTATE_HTML",
    "SpectateError",
    "SpectatorSession",
    "create_spectator_server",
    "serve_spectator",
]
