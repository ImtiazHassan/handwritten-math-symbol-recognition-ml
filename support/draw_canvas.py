"""A drawing box for the app: write a character with the mouse, finger or pen.

draw_canvas() shows a white square with a black pen. When a stroke ends, the
drawing is sent to Python as a PNG and returned as a PIL image, so it goes
through exactly the same run_pipeline() path as an uploaded photo.
"""
from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

HTML = """
<div class="pad">
  <canvas width="320" height="320" aria-label="Drawing area: write one character here"></canvas>
  <div class="tools">
    <label>Pen <input type="range" min="6" max="30" value="16" class="size"></label>
    <button type="button" class="undo">Undo</button>
    <button type="button" class="clear">Clear</button>
  </div>
</div>
"""

CSS = """
.pad { display: flex; flex-direction: column; align-items: center; gap: 10px; }
canvas {
  width: 100%; max-width: 320px; aspect-ratio: 1 / 1;
  background: #fff; border-radius: 14px; cursor: crosshair;
  touch-action: none; box-shadow: 0 0 0 2px rgba(168, 85, 247, .55);
}
.tools { display: flex; gap: 12px; align-items: center; font: 14px sans-serif;
  color: var(--st-text-color, #eee); }
button {
  padding: 6px 16px; border-radius: 999px; border: 1px solid rgba(168, 85, 247, .7);
  background: transparent; color: inherit; cursor: pointer; font: inherit;
}
button:hover { background: rgba(168, 85, 247, .2); }
"""

JS = """
export default function (component) {
  const { parentElement, setStateValue } = component;
  const canvas = parentElement.querySelector("canvas");
  if (!canvas || canvas.dataset.ready) return;   // set up only once
  canvas.dataset.ready = "1";
  const ctx = canvas.getContext("2d");
  const size = parentElement.querySelector(".size");
  const strokes = [];          // list of strokes, each a list of points
  let current = null;

  function redraw() {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#111111";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const s of strokes) {
      ctx.lineWidth = s.width;
      ctx.beginPath();
      s.points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      if (s.points.length === 1) ctx.lineTo(s.points[0][0] + 0.1, s.points[0][1]);
      ctx.stroke();
    }
  }
  function send() {
    setStateValue("image", strokes.length ? canvas.toDataURL("image/png") : "");
  }
  function point(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * canvas.width / r.width,
            (e.clientY - r.top) * canvas.height / r.height];
  }
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    current = { width: Number(size.value), points: [point(e)] };
    strokes.push(current);
    redraw();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!current) return;
    current.points.push(point(e));
    redraw();
  });
  const end = () => { if (current) { current = null; send(); } };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  parentElement.querySelector(".clear").addEventListener("click", () => {
    strokes.length = 0; redraw(); send();
  });
  parentElement.querySelector(".undo").addEventListener("click", () => {
    strokes.pop(); redraw(); send();
  });
  redraw();
}
"""

_canvas = st.components.v2.component("inkmind_draw_canvas", html=HTML, css=CSS, js=JS)


def decode_drawing(data_url: str | None) -> Image.Image | None:
    """PNG data URL from the canvas -> RGB PIL image (None if empty)."""
    if not data_url or "," not in data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1])
    image = Image.open(BytesIO(raw)).convert("RGB")
    if np.asarray(image.convert("L")).min() > 200:  # nothing dark drawn
        return None
    return image


def draw_canvas(key: str = "draw_canvas") -> Image.Image | None:
    """Show the drawing box; return what is drawn as a PIL image, or None."""
    result = _canvas(key=key, on_image_change=lambda: None)
    data_url = getattr(result, "image", None)
    # same drawing as last run -> return the same image object, so the app
    # can tell "nothing changed" with an `is` check
    cache_key = f"{key}_cache"
    cached = st.session_state.get(cache_key)
    if cached is not None and cached[0] == data_url:
        return cached[1]
    image = decode_drawing(data_url)
    st.session_state[cache_key] = (data_url, image)
    return image
