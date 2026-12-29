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
    --gold: #fbbf24;
    --violet: #c084fc;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100%; }
  body {
    background:
      radial-gradient(circle at 18% -10%, rgba(16, 45, 85, 0.9) 0, transparent 42%),
      radial-gradient(circle at 92% 8%, rgba(76, 29, 149, 0.25) 0, transparent 38%),
      var(--bg);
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
    background: rgba(6, 11, 22, 0.62);
    backdrop-filter: blur(10px);
  }
  .brand { font-weight: 800; letter-spacing: 0.06em; font-size: 17px; white-space: nowrap; }
  .brand span {
    background: linear-gradient(90deg, #38bdf8, #a78bfa 60%, #fb7185);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }
  .brand em { font-style: normal; color: var(--muted); font-weight: 500; margin-left: 8px; letter-spacing: 0.02em; }
  .meta { color: var(--muted); font-size: 13px; }
  .live {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 7px;
    color: var(--good);
    background: rgba(52, 211, 153, 0.1);
    border: 1px solid rgba(52, 211, 153, 0.38);
    border-radius: 999px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.12em;
    padding: 6px 11px;
  }
  .live::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--good);
    box-shadow: 0 0 9px var(--good);
    animation: pulse 1.6s ease-in-out infinite;
  }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 380px;
    min-height: 0;
  }
  .stage {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
    min-width: 0;
    overflow: hidden;
  }
  .stage::before {
    content: "";
    position: absolute;
    width: min(78vh, 92%);
    aspect-ratio: 1 / 1;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.14), transparent 68%);
    filter: blur(26px);
    pointer-events: none;
  }
  #arena {
    position: relative;
    z-index: 1;
    width: min(72vh, 100%);
    aspect-ratio: 1 / 1;
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 16px;
    background: #0b1526;
    box-shadow:
      0 24px 70px rgba(0, 0, 0, 0.5),
      0 0 0 1px rgba(56, 189, 248, 0.06),
      0 0 64px rgba(56, 189, 248, 0.1);
  }
  .side {
    border-left: 1px solid var(--line);
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 16px;
    overflow: auto;
    background: rgba(8, 15, 29, 0.55);
  }
  .status {
    font-size: 13px;
    color: var(--muted);
    background: linear-gradient(180deg, rgba(17, 29, 51, 0.9), rgba(13, 22, 40, 0.9));
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .scoreboard { display: flex; flex-direction: column; gap: 10px; }
  .agent-card {
    position: relative;
    border: 1px solid var(--line);
    border-left: 3px solid var(--agent-color);
    background: linear-gradient(135deg, rgba(17, 29, 51, 0.95), rgba(11, 19, 35, 0.95));
    border-radius: 12px;
    padding: 11px 12px 12px;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    overflow: hidden;
  }
  .agent-card::after {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 12% 0%, var(--agent-glow), transparent 55%);
    pointer-events: none;
  }
  .agent-card.dead { opacity: 0.52; filter: grayscale(0.35); }
  .agent-card.winner { border-color: rgba(251, 191, 36, 0.55); box-shadow: 0 0 0 1px rgba(251, 191, 36, 0.2), 0 10px 28px rgba(251, 191, 36, 0.12); }
  .agent-head { position: relative; z-index: 1; display: flex; align-items: center; gap: 8px; font-size: 13px; }
  .dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--agent-color);
    box-shadow: 0 0 10px var(--agent-glow);
  }
  .tag {
    margin-left: auto;
    font-size: 10px;
    letter-spacing: 0.08em;
    color: var(--muted);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 2px 7px;
  }
  .score-row { position: relative; z-index: 1; display: flex; align-items: baseline; gap: 6px; margin-top: 7px; }
  .score { font-size: 25px; font-weight: 800; line-height: 1; letter-spacing: -0.02em; }
  .score-label { color: var(--muted); font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; }
  .state { margin-left: auto; font-size: 10px; font-weight: 700; letter-spacing: 0.1em; color: var(--good); }
  .agent-card.dead .state { color: var(--accent-2); }
  .bar-row {
    position: relative;
    z-index: 1;
    display: grid;
    grid-template-columns: 18px 1fr 22px;
    align-items: center;
    gap: 7px;
    margin-top: 7px;
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 0.04em;
  }
  .bar-row b { color: var(--text); font-size: 11px; text-align: right; }
  .bar { height: 6px; border-radius: 999px; background: rgba(2, 6, 16, 0.6); overflow: hidden; border: 1px solid rgba(255, 255, 255, 0.05); }
  .bar i { display: block; height: 100%; border-radius: 999px; transition: width 120ms linear; }
  .controls {
    border: 1px solid var(--line);
    background: linear-gradient(180deg, rgba(17, 29, 51, 0.92), rgba(11, 19, 35, 0.92));
    border-radius: 12px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .tickline { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12px; color: var(--muted); }
  .rule-pill {
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    border-radius: 999px;
    padding: 4px 8px;
    border: 1px solid currentColor;
    color: var(--muted);
    background: rgba(142, 163, 192, 0.08);
  }
  .rule-pill[data-rule="gold_rush"] { color: var(--gold); background: rgba(251, 191, 36, 0.1); }
  .rule-pill[data-rule="frenzy"] { color: #f87171; background: rgba(248, 113, 113, 0.1); }
  .rule-pill[data-rule="famine"] { color: var(--violet); background: rgba(192, 132, 252, 0.1); }
  .rule-pill[data-rule="bloom"] { color: var(--good); background: rgba(52, 211, 153, 0.1); }
  .winner-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; min-height: 22px; }
  .winner-line { flex: 1; font-size: 12px; font-weight: 700; color: var(--gold); letter-spacing: 0.02em; }
  #next { padding: 4px 9px; font-size: 11px; font-weight: 700; color: var(--gold); border-color: rgba(251, 191, 36, 0.4); }
  .matchline {
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 10px;
    padding: 9px 12px;
    line-height: 1.45;
  }
  .standings {
    border: 1px solid var(--line);
    background: linear-gradient(180deg, rgba(17, 29, 51, 0.92), rgba(11, 19, 35, 0.92));
    border-radius: 12px;
    padding: 12px;
  }
  .standings-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .standings-head span:last-child { font-weight: 500; letter-spacing: 0.02em; text-transform: none; font-size: 10px; }
  .standings table { width: 100%; border-collapse: collapse; font-size: 11px; }
  .standings th, .standings td { padding: 4px 3px; text-align: right; white-space: nowrap; }
  .standings th { color: var(--muted); font-weight: 600; font-size: 10px; letter-spacing: 0.06em; text-transform: uppercase; border-bottom: 1px solid var(--line); }
  .standings th:nth-child(2), .standings td:nth-child(2) { text-align: left; max-width: 120px; overflow: hidden; text-overflow: ellipsis; }
  .standings tbody tr:first-child td { color: var(--text); font-weight: 700; }
  .standings tbody tr:first-child td:nth-child(2) { color: var(--gold); }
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
    transition: border-color 120ms ease, transform 120ms ease, background 120ms ease;
  }
  button:hover, select:hover { border-color: var(--muted); transform: translateY(-1px); }
  button.primary {
    background: linear-gradient(135deg, #38bdf8, #0ea5e9);
    color: #04121f;
    font-weight: 800;
    min-width: 78px;
    border-color: transparent;
    box-shadow: 0 8px 20px rgba(56, 189, 248, 0.22);
  }
  select { margin-left: auto; }
  .legend {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .legend span { display: flex; align-items: center; gap: 7px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; box-shadow: 0 0 8px rgba(0, 0, 0, 0.4); }
  .hint { color: var(--muted); font-size: 11px; margin: 0; line-height: 1.55; }
  @media (max-width: 900px) {
    main { grid-template-columns: 1fr; }
    .side { border-left: 0; border-top: 1px solid var(--line); }
    #arena { width: min(70vh, 100%); }
  }
</style>
</head>
<body>
<header>
  <div class="brand">AI<span>SPLOIT</span><em id="mode-label">Live Spectate</em></div>
  <div class="meta" id="meta">Connecting to match...</div>
  <div class="live">LIVE</div>
</header>

<main>
  <section class="stage">
    <canvas id="arena" width="640" height="640" aria-label="Live arena"></canvas>
  </section>

  <aside class="side">
    <div class="status" id="status">Loading live match...</div>
    <div class="matchline" id="matchline" hidden></div>
    <div class="scoreboard" id="scoreboard"></div>

    <div class="controls">
      <div class="tickline"><span id="tick">Tick 0 / 0</span><span class="rule-pill" id="rule" data-rule="standard">standard</span></div>
      <div class="winner-row">
        <div class="winner-line" id="winner"></div>
        <button id="next" type="button" hidden>Next match</button>
      </div>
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

    <div class="standings" id="standings-card" hidden>
      <div class="standings-head"><span>Standings</span><span id="standings-progress"></span></div>
      <table>
        <thead><tr><th>#</th><th>contender</th><th>W</th><th>L</th><th>D</th><th>pts</th><th>diff</th><th>viol</th></tr></thead>
        <tbody id="standings-body"></tbody>
      </table>
    </div>

    <div class="legend">
      <span><i class="swatch" style="background:#26344d"></i>Wall</span>
      <span><i class="swatch" style="background:#0c192c"></i>Floor</span>
      <span><i class="swatch" style="background:#34d399"></i>Resource</span>
      <span><i class="swatch" style="background:#38bdf8"></i>Spawn</span>
      <span><i class="swatch" style="background:#38bdf8"></i>Agent 0</span>
      <span><i class="swatch" style="background:#fb7185"></i>Agent 1</span>
    </div>
    <p class="hint" id="hint">Frames are streamed live from the local match server. Space: play / pause. Left and Right: step one tick.</p>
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
  const modeLabel = document.querySelector("#mode-label");
  const matchLine = document.querySelector("#matchline");
  const nextButton = document.querySelector("#next");
  const standingsCard = document.querySelector("#standings-card");
  const standingsBody = document.querySelector("#standings-body");
  const standingsProgress = document.querySelector("#standings-progress");
  const hintLabel = document.querySelector("#hint");

  const AGENT_STYLE = [
    { base: "#38bdf8", light: "#bae6fd", dark: "#0369a1", glow: "56,189,248" },
    { base: "#fb7185", light: "#fecdd3", dark: "#9f1239", glow: "251,113,133" }
  ];

  const state = {
    meta: null,
    index: 0,
    frame: null,
    playing: false,
    timer: null,
    cache: new Map(),
    token: 0,
    tournament: null,
    matchIndex: 0,
    doneMatch: -1,
    advanceTimer: null
  };

  async function fetchJson(url) {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error(url + " -> " + response.status);
    return response.json();
  }

  function rgba(style, alpha) {
    return "rgba(" + style.glow + "," + alpha + ")";
  }

  function healthColor(ratio) {
    if (ratio > 0.5) return "#34d399";
    if (ratio > 0.2) return "#fbbf24";
    return "#f87171";
  }

  function roundRect(x, y, width, height, radius) {
    const r = Math.max(0, Math.min(radius, width / 2, height / 2));
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + width, y, x + width, y + height, r);
    ctx.arcTo(x + width, y + height, x, y + height, r);
    ctx.arcTo(x, y + height, x, y, r);
    ctx.arcTo(x, y, x + width, y, r);
    ctx.closePath();
  }

  function pause() {
    state.playing = false;
    if (state.timer !== null) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    playButton.textContent = "Play";
  }

  function clearAdvance() {
    if (state.advanceTimer !== null) {
      clearTimeout(state.advanceTimer);
      state.advanceTimer = null;
    }
  }

  function metaUrl() {
    return state.tournament
      ? "/api/match/" + state.matchIndex + "/meta"
      : "/api/meta";
  }

  function frameUrl(index) {
    return state.tournament
      ? "/api/match/" + state.matchIndex + "/frame?index=" + index
      : "/api/frame?index=" + index;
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
    clearAdvance();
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
      payload = await fetchJson(frameUrl(clamped));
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

  function drawFloor(x, y, cell) {
    const px = x * cell;
    const py = y * cell;
    ctx.fillStyle = (x + y) % 2 === 0 ? "#0a1628" : "#0c192c";
    ctx.fillRect(px, py, cell + 0.5, cell + 0.5);
    ctx.fillStyle = "rgba(148, 163, 184, 0.02)";
    ctx.fillRect(px + 1, py + 1, cell - 2, cell - 2);
  }

  function drawWall(x, y, cell) {
    const px = x * cell;
    const py = y * cell;
    ctx.fillStyle = "#26344d";
    ctx.fillRect(px, py, cell + 0.5, cell + 0.5);
    ctx.fillStyle = "rgba(255, 255, 255, 0.07)";
    ctx.fillRect(px + 1, py + 1, cell - 2, Math.max(1, cell * 0.08));
    ctx.fillStyle = "rgba(0, 0, 0, 0.3)";
    ctx.fillRect(px + 1, py + cell - Math.max(1, cell * 0.1) - 1, cell - 2, Math.max(1, cell * 0.1));
    ctx.fillStyle = "rgba(255, 255, 255, 0.025)";
    roundRect(px + cell * 0.14, py + cell * 0.14, cell * 0.72, cell * 0.72, cell * 0.1);
    ctx.fill();
    ctx.strokeStyle = "rgba(6, 11, 22, 0.55)";
    ctx.lineWidth = 1;
    ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
  }

  function drawGem(cx, cy, cell) {
    const r = cell * 0.26;
    ctx.save();
    ctx.shadowColor = "rgba(34, 197, 94, 0.8)";
    ctx.shadowBlur = cell * 0.5;
    const gradient = ctx.createLinearGradient(cx - r, cy - r, cx + r, cy + r);
    gradient.addColorStop(0, "#bbf7d0");
    gradient.addColorStop(0.45, "#34d399");
    gradient.addColorStop(1, "#15803d");
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx + r * 0.8, cy - r * 0.15);
    ctx.lineTo(cx + r * 0.45, cy + r);
    ctx.lineTo(cx - r * 0.45, cy + r);
    ctx.lineTo(cx - r * 0.8, cy - r * 0.15);
    ctx.closePath();
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
    ctx.beginPath();
    ctx.ellipse(cx - r * 0.2, cy - r * 0.3, r * 0.3, r * 0.16, -0.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(240, 253, 244, 0.45)";
    ctx.lineWidth = Math.max(1, cell * 0.025);
    ctx.stroke();
    ctx.restore();
  }

  function drawSpawnPad(cx, cy, cell, style) {
    ctx.save();
    ctx.shadowColor = rgba(style, 0.55);
    ctx.shadowBlur = cell * 0.4;
    ctx.strokeStyle = rgba(style, 0.75);
    ctx.lineWidth = Math.max(1.5, cell * 0.06);
    ctx.beginPath();
    ctx.arc(cx, cy, cell * 0.3, 0, Math.PI * 2);
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = rgba(style, 0.22);
    ctx.lineWidth = Math.max(1, cell * 0.03);
    ctx.beginPath();
    ctx.arc(cx, cy, cell * 0.18, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  function drawArenaFrame(side, cell) {
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.24)";
    ctx.lineWidth = Math.max(1, cell * 0.045);
    ctx.strokeRect(0.5, 0.5, side - 1, side - 1);
    const length = cell * 0.7;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
    ctx.lineWidth = Math.max(2, cell * 0.08);
    ctx.lineCap = "round";
    const corners = [
      [1, 1, 1, 1],
      [side - 1, 1, -1, 1],
      [1, side - 1, 1, -1],
      [side - 1, side - 1, -1, -1]
    ];
    for (const [x, y, dx, dy] of corners) {
      ctx.beginPath();
      ctx.moveTo(x, y + length * dy);
      ctx.lineTo(x, y);
      ctx.lineTo(x + length * dx, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawTrails(frame, cell) {
    for (const agent of frame.agents) {
      if (!agent.alive) continue;
      const style = AGENT_STYLE[agent.id % AGENT_STYLE.length];
      const start = Math.max(0, state.index - 5);
      for (let i = start; i < state.index; i += 1) {
        const payload = state.cache.get(i);
        if (!payload) continue;
        const old = payload.frame.agents.find((item) => item.id === agent.id && item.alive);
        if (!old) continue;
        const age = state.index - i;
        const alpha = 0.24 * (1 - age / 7);
        if (alpha <= 0) continue;
        ctx.fillStyle = rgba(style, alpha);
        ctx.beginPath();
        ctx.arc(
          (old.x + 0.5) * cell,
          (old.y + 0.5) * cell,
          Math.max(2, cell * 0.18 * (1 - age / 8)),
          0,
          Math.PI * 2
        );
        ctx.fill();
      }
    }
  }

  function drawAgent(agent, cell, frame) {
    const style = AGENT_STYLE[agent.id % AGENT_STYLE.length];
    const cx = (agent.x + 0.5) * cell;
    const cy = (agent.y + 0.5) * cell;
    const r = Math.max(4, cell * 0.32);
    const alive = agent.alive;

    if (alive) {
      ctx.save();
      ctx.fillStyle = "rgba(0, 0, 0, 0.35)";
      ctx.beginPath();
      ctx.ellipse(cx, cy + r * 0.7, r * 0.9, r * 0.32, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      const glow = ctx.createRadialGradient(cx, cy, r * 0.2, cx, cy, r * 1.8);
      glow.addColorStop(0, rgba(style, 0.35));
      glow.addColorStop(1, rgba(style, 0));
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(cx, cy, r * 1.8, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.globalAlpha = alive ? 1 : 0.3;
    const body = ctx.createRadialGradient(cx - r * 0.35, cy - r * 0.4, r * 0.1, cx, cy, r);
    body.addColorStop(0, style.light);
    body.addColorStop(0.5, style.base);
    body.addColorStop(1, style.dark);
    ctx.fillStyle = body;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();

    const ringRadius = r * 1.18;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx.lineWidth = Math.max(1, cell * 0.045);
    ctx.beginPath();
    ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
    ctx.stroke();

    const energy = Math.max(0, Math.min(1, agent.energy / 10));
    if (energy > 0) {
      ctx.strokeStyle = alive ? rgba(style, 0.9) : "rgba(255, 255, 255, 0.25)";
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(cx, cy, ringRadius, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * energy);
      ctx.stroke();
    }

    ctx.strokeStyle = alive ? "rgba(255, 255, 255, 0.9)" : "rgba(255, 255, 255, 0.25)";
    ctx.lineWidth = Math.max(1, cell * 0.045);
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    if (alive) {
      const eyeRadius = Math.max(1.2, r * 0.14);
      ctx.fillStyle = "#06121f";
      for (const dx of [-0.3, 0.3]) {
        ctx.beginPath();
        ctx.arc(cx + dx * r, cy - r * 0.08, eyeRadius, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
      for (const dx of [-0.3, 0.3]) {
        ctx.beginPath();
        ctx.arc(cx + dx * r - eyeRadius * 0.25, cy - r * 0.08 - eyeRadius * 0.3, eyeRadius * 0.35, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.strokeStyle = "rgba(6, 18, 31, 0.75)";
      ctx.lineWidth = Math.max(1, r * 0.08);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(cx, cy + r * 0.18, r * 0.32, Math.PI * 0.15, Math.PI * 0.85);
      ctx.stroke();
    } else {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
      ctx.lineWidth = Math.max(1, r * 0.1);
      ctx.lineCap = "round";
      for (const dx of [-0.28, 0.28]) {
        const ex = cx + dx * r;
        const ey = cy - r * 0.05;
        const size = r * 0.12;
        ctx.beginPath();
        ctx.moveTo(ex - size, ey - size);
        ctx.lineTo(ex + size, ey + size);
        ctx.moveTo(ex + size, ey - size);
        ctx.lineTo(ex - size, ey + size);
        ctx.stroke();
      }
    }

    const badgeRadius = Math.max(5, r * 0.34);
    const badgeX = cx + r * 0.72;
    const badgeY = cy + r * 0.72;
    ctx.fillStyle = "rgba(6, 18, 31, 0.9)";
    ctx.beginPath();
    ctx.arc(badgeX, badgeY, badgeRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = rgba(style, alive ? 0.9 : 0.4);
    ctx.lineWidth = Math.max(1, cell * 0.03);
    ctx.stroke();
    ctx.fillStyle = alive ? "#e5edf9" : "rgba(229, 237, 249, 0.5)";
    ctx.font = "700 " + Math.max(7, Math.floor(cell * 0.22)) + "px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(agent.id), badgeX, badgeY + 0.5);
    ctx.globalAlpha = 1;

    if (alive) {
      const barWidth = cell * 0.7;
      const barHeight = Math.max(3, cell * 0.09);
      const barX = cx - barWidth / 2;
      const barY = cy - r - barHeight - Math.max(2, cell * 0.06);
      ctx.fillStyle = "rgba(6, 11, 22, 0.85)";
      roundRect(barX, barY, barWidth, barHeight, barHeight / 2);
      ctx.fill();
      const hp = Math.max(0, Math.min(1, agent.health / 10));
      if (hp > 0) {
        ctx.fillStyle = healthColor(hp);
        roundRect(barX + 1, barY + 1, Math.max(1, (barWidth - 2) * hp), Math.max(1, barHeight - 2), (barHeight - 2) / 2);
        ctx.fill();
      }
      ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
      ctx.lineWidth = 1;
      roundRect(barX, barY, barWidth, barHeight, barHeight / 2);
      ctx.stroke();
    }

    if (frame.done && frame.winner === agent.id) {
      ctx.strokeStyle = "rgba(251, 191, 36, 0.9)";
      ctx.lineWidth = Math.max(1.5, cell * 0.05);
      ctx.beginPath();
      ctx.arc(cx, cy, r * 1.32, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function draw() {
    const frame = state.frame;
    if (!frame) return;
    const fitted = fitCanvas();
    const side = fitted.side;
    ctx.setTransform(fitted.dpr, 0, 0, fitted.dpr, 0, 0);
    ctx.clearRect(0, 0, side, side);

    const background = ctx.createLinearGradient(0, 0, side, side);
    background.addColorStop(0, "#07101f");
    background.addColorStop(1, "#0a1830");
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, side, side);

    const cell = side / frame.width;
    for (let y = 0; y < frame.height; y += 1) {
      const row = frame.tiles[y];
      for (let x = 0; x < frame.width; x += 1) {
        const tile = row[x];
        if (tile === "#") {
          drawWall(x, y, cell);
          continue;
        }
        drawFloor(x, y, cell);
      }
    }

    ctx.strokeStyle = "rgba(148, 163, 184, 0.035)";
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

    const vignette = ctx.createRadialGradient(side / 2, side / 2, side * 0.35, side / 2, side / 2, side * 0.78);
    vignette.addColorStop(0, "rgba(0, 0, 0, 0)");
    vignette.addColorStop(1, "rgba(0, 0, 0, 0.38)");
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, side, side);

    drawTrails(frame, cell);
    for (let y = 0; y < frame.height; y += 1) {
      const row = frame.tiles[y];
      for (let x = 0; x < frame.width; x += 1) {
        const tile = row[x];
        if (tile === "1" || tile === "2") {
          drawSpawnPad((x + 0.5) * cell, (y + 0.5) * cell, cell, AGENT_STYLE[tile === "1" ? 0 : 1]);
        }
      }
    }
    for (const resource of frame.resources) {
      drawGem((resource.x + 0.5) * cell, (resource.y + 0.5) * cell, cell);
    }

    if (cell >= 22) {
      ctx.save();
      ctx.font = "700 " + Math.floor(cell * 0.24) + "px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.shadowColor = "rgba(0, 0, 0, 0.9)";
      ctx.shadowBlur = 3;
      ctx.fillStyle = "#d1fae5";
      for (const resource of frame.resources) {
        ctx.fillText(String(resource.amount), (resource.x + 1) * cell - 3, (resource.y + 1) * cell - 2);
      }
      ctx.restore();
    }

    const ordered = frame.agents.slice().sort((a, b) => a.y - b.y);
    for (const agent of ordered) {
      drawAgent(agent, cell, frame);
    }
    drawArenaFrame(side, cell);
  }

  function renderScoreboard(frame) {
    const names = state.meta.contenders;
    const winner = frame.done ? frame.winner : null;
    scoreboard.innerHTML = "";
    for (const agent of frame.agents) {
      const style = AGENT_STYLE[agent.id % AGENT_STYLE.length];
      const hp = Math.max(0, Math.min(100, (agent.health / 10) * 100));
      const energy = Math.max(0, Math.min(100, (agent.energy / 10) * 100));
      const card = document.createElement("div");
      card.className = "agent-card" + (agent.alive ? "" : " dead") + (winner === agent.id ? " winner" : "");
      card.style.setProperty("--agent-color", style.base);
      card.style.setProperty("--agent-glow", "rgba(" + style.glow + ",0.35)");
      card.innerHTML =
        '<div class="agent-head"><span class="dot"></span><strong>' +
        escapeHtml(names[agent.id] || ("agent " + agent.id)) +
        '</strong><span class="tag">P' + (agent.id + 1) + "</span></div>" +
        '<div class="score-row"><span class="score">' + agent.score +
        '</span><span class="score-label">pts</span><span class="state">' +
        (agent.alive ? "ALIVE" : "KO") + "</span></div>" +
        '<div class="bar-row"><span>HP</span><div class="bar"><i style="width:' + hp +
        "%;background:" + healthColor(agent.health / 10) + '"></i></div><b>' + agent.health + "</b></div>" +
        '<div class="bar-row"><span>EN</span><div class="bar"><i style="width:' + energy +
        '%;background:#38bdf8"></i></div><b>' + agent.energy + "</b></div>";
      scoreboard.appendChild(card);
    }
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

  function render() {
    const frame = state.frame;
    if (!frame || !state.meta) return;
    draw();
    renderScoreboard(frame);

    tickLabel.textContent = "Tick " + frame.tick + " / " + state.meta.max_ticks;
    const rule = frame.active_rule || "standard";
    ruleLabel.textContent = rule.replace(/_/g, " ");
    ruleLabel.dataset.rule = rule;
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
    if (frame.done) handleMatchDone();
  }

  function formatSeeds(seeds) {
    if (!Array.isArray(seeds) || seeds.length === 0) return "";
    const parts = [];
    let start = seeds[0];
    let previous = seeds[0];
    for (let i = 1; i < seeds.length; i += 1) {
      if (seeds[i] === previous + 1) {
        previous = seeds[i];
        continue;
      }
      parts.push(start === previous ? String(start) : start + "-" + previous);
      start = previous = seeds[i];
    }
    parts.push(start === previous ? String(start) : start + "-" + previous);
    return parts.join(",");
  }

  function updateMetaLabel(meta) {
    const shiftText = meta.shift_interval
      ? " | rule shift every " + meta.shift_interval + " ticks"
      : "";
    if (state.tournament) {
      metaLabel.textContent =
        state.tournament.contenders.length + " contenders | " +
        state.tournament.match_count + " matches | seeds " +
        formatSeeds(state.tournament.seeds) + shiftText;
      return;
    }
    metaLabel.textContent = "seed " + meta.seed + " | max " + meta.max_ticks +
      " ticks" + shiftText + " | " + meta.contenders[0] + " vs " + meta.contenders[1];
  }

  function renderStandings(rows, through) {
    standingsBody.innerHTML = "";
    rows.forEach((row, position) => {
      const tr = document.createElement("tr");
      const values = [
        String(position + 1),
        row.name,
        String(row.wins),
        String(row.losses),
        String(row.draws),
        String(row.score),
        (row.score_diff > 0 ? "+" : "") + row.score_diff,
        String(row.violations)
      ];
      values.forEach((value, index) => {
        const td = document.createElement("td");
        td.textContent = value;
        if (index === 1) td.title = row.name;
        tr.appendChild(td);
      });
      standingsBody.appendChild(tr);
    });
    standingsProgress.textContent = through < 0
      ? "before first match"
      : "after match " + (through + 1);
  }

  async function refreshStandings(through) {
    const payload = await fetchJson("/api/standings?through=" + through);
    renderStandings(payload.standings, through);
  }

  async function startTournamentMatch(index) {
    clearAdvance();
    pause();
    state.matchIndex = index;
    state.doneMatch = -1;
    state.cache = new Map();
    state.token += 1;
    state.frame = null;
    const meta = await fetchJson(metaUrl());
    state.meta = meta;
    slider.min = "0";
    slider.max = String(meta.last_index);
    slider.value = "0";
    matchLine.hidden = false;
    matchLine.textContent = "Match " + (index + 1) + " / " + meta.match_count +
      " | seed " + meta.seed + " | " + meta.contenders[0] + " vs " + meta.contenders[1];
    updateMetaLabel(meta);
    nextButton.hidden = true;
    await showIndex(0);
    play();
  }

  async function nextMatch() {
    if (!state.tournament) return;
    if (state.matchIndex >= state.tournament.match_count - 1) return;
    try {
      await startTournamentMatch(state.matchIndex + 1);
    } catch (error) {
      statusLabel.textContent = "Could not load next match: " + error.message;
      pause();
    }
  }

  function handleMatchDone() {
    if (!state.tournament || state.doneMatch === state.matchIndex) return;
    state.doneMatch = state.matchIndex;
    refreshStandings(state.matchIndex).catch((error) => {
      statusLabel.textContent = "Standings error: " + error.message;
    });
    const violations = state.meta.violations;
    const violationText = violations + " violation" + (violations === 1 ? "" : "s");
    if (state.matchIndex >= state.tournament.match_count - 1) {
      statusLabel.textContent = "Tournament complete | " + violationText;
      nextButton.hidden = true;
      return;
    }
    statusLabel.textContent = "Match complete | " + violationText + " | next match soon";
    nextButton.hidden = false;
    state.advanceTimer = setTimeout(() => {
      state.advanceTimer = null;
      nextMatch();
    }, 3200);
  }

  async function startTournament(overview) {
    state.tournament = overview;
    modeLabel.textContent = "Live Tournament";
    document.title = "AI Sploit Live Tournament";
    standingsCard.hidden = false;
    hintLabel.textContent = "Frames stream live from the local tournament server. Matches advance automatically; use Next match to skip ahead. Space: play / pause. Left and Right: step one tick.";
    await refreshStandings(-1);
    await startTournamentMatch(0);
  }

  async function start() {
    try {
      const tournamentResponse = await fetch("/api/tournament", { cache: "no-store" });
      if (tournamentResponse.ok) {
        await startTournament(await tournamentResponse.json());
        return;
      }
      const meta = await fetchJson("/api/meta");
      state.meta = meta;
      slider.min = "0";
      slider.max = String(meta.last_index);
      slider.value = "0";
      updateMetaLabel(meta);
      await showIndex(0);
      play();
    } catch (error) {
      statusLabel.textContent = "Could not connect: " + error.message;
      metaLabel.textContent = "Match unavailable";
      pause();
    }
  }

  playButton.addEventListener("click", toggle);
  nextButton.addEventListener("click", () => { clearAdvance(); pause(); nextMatch(); });
  backButton.addEventListener("click", () => { clearAdvance(); pause(); showIndex(state.index - 1); });
  forwardButton.addEventListener("click", () => { clearAdvance(); pause(); showIndex(state.index + 1); });
  slider.addEventListener("input", () => { clearAdvance(); pause(); showIndex(Number(slider.value)); });
  speedSelect.addEventListener("change", () => { if (state.playing) { pause(); play(); } });

  window.addEventListener("keydown", (event) => {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    if (event.code === "Space") {
      event.preventDefault();
      toggle();
    } else if (event.code === "ArrowRight") {
      event.preventDefault();
      clearAdvance();
      pause();
      showIndex(state.index + 1);
    } else if (event.code === "ArrowLeft") {
      event.preventDefault();
      clearAdvance();
      pause();
      showIndex(state.index - 1);
    }
  });

  window.addEventListener("resize", () => { if (state.frame) draw(); });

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
