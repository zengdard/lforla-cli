"""RESK advisory visual engine (white background).

Renders a single social-ready PNG (1200x1500, 4:5) that carries a security
advisory written in the RESK house format, the attacker prompt the advisory is
about, and two LFORLA benchmark artifacts used as capability proof:

  * a CAD technical view (isometric + dimension callouts) drawn from the same
    parametric definitions the freecad-fix / drone-build benchmarks ask a model
    to repair or author;
  * an isometric projection of the Three.js scene the JS 3D Builder benchmark
    asks a model to produce, computed from the geometry the model declared.

Everything is drawn on white with the site palette so it sits flush with
resk.fr and lforla.org. Pure matplotlib on purpose: no browser, no GPU, no
external CAD binary, so the same card renders identically on the VPS, in CI,
and on a DietPi under cron. Nothing here calls a model or the network.

CLI:
    python3 -m lforla_eval.advisory --out card.png \
        --title "..." --lines-json lines.json \
        --prompt-text "..." --blocked-by "Resk-LLM" \
        --cad bracket --js3d-code-file scene.js \
        --proof "freecad-fix=82.4" --source URL
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle  # noqa: E402

from lforla_eval.charts import ACCENT, BG, INK, INK2, _apply_style  # noqa: E402

# Card geometry (4:5, LinkedIn-friendly).
CARD_W, CARD_H, CARD_DPI = 8.0, 10.0, 150

PANEL_BG = "#fafafa"
PANEL_EDGE = "#e0e0e0"
MUTED = "#8a8a8a"
DANGER = "#c0392b"
OK = "#1e7f3c"

# Panel geometry. Panels are anchored at PANEL_BOTTOM and stacked upward, so
# the body simply takes whatever space is left above them and a card with fewer
# panels needs no separate layout.
PANEL_BOTTOM = 0.055
PANEL_GAP = 0.022
PROMPT_H = 0.20
BENCH_H = 0.23

# Vertical rhythm, in figure fractions. Kept here so the measuring pass and the
# drawing pass cannot drift apart.
TOP_LIMIT = 0.945
TITLE_LH = 0.0295
LINE_H = 0.0235
BLANK_RATIO = 0.35
APH_LH = 0.0235
APH_GAP = 0.006
DIVIDER_H = 0.024
BODY_GAP = 0.028
# Generous enough that a curated advisory never truncates, hard enough that a
# discovered one cannot run under the panel below it.
BODY_MAX_LINES = 16

_ISO_A = math.cos(math.radians(30))
_ISO_B = math.sin(math.radians(30))


def _iso(x: float, y: float, z: float) -> tuple[float, float]:
    """Isometric projection: X/Y spread horizontally, Z lifts."""
    return (x - y) * _ISO_A, (x + y) * _ISO_B + z


# ---------------------------------------------------------------------------
# Parametric CAD definitions — the real benchmark parts
# ---------------------------------------------------------------------------

# Dimensional truth for each part, in millimetres. These are the numbers the
# freecad-fix samples break on (thickness, hole pattern, rib symmetry) and the
# numbers the drone frame is dimensioned from.
CAD_PARTS: dict[str, dict] = {
    "bracket": {
        "label": "mounting bracket \u2014 plate + boss + ribs",
        "dims": [("L", 80.0), ("W", 50.0), ("T", 6.0), ("\u00d8hole", 5.0), ("inset", 8.0)],
        "box": (0, 0, 0, 80.0, 50.0, 6.0),
        "facts": "80 \u00d7 50 \u00d7 6  \u00b7  4 \u00d7 \u00d85 THRU  \u00b7  boss \u00d814",
        "holes": [(-32, -17), (32, -17), (-32, 17), (32, 17)],
        "hole_d": 5.0,
        "boss": (0.0, 0.0, 7.0),
    },
    "frame": {
        "label": "quadcopter frame \u2014 hub + 4 arms",
        "dims": [("arm", 118.0), ("hub\u00d8", 46.0), ("T", 3.5), ("motor\u00d8", 28.0)],
        "box": (0, 0, 0, 46.0, 46.0, 3.5),
        "facts": "arm 118 \u00d7 4 @ 45\u00b0  \u00b7  hub \u00d846 \u00d7 3.5  \u00b7  motor \u00d828",
        "holes": [],
        "hole_d": 3.0,
        "boss": None,
        "arms": True,
    },
    "enclosure": {
        "label": "enclosure \u2014 walls + corner bosses",
        "dims": [("W", 70.0), ("D", 45.0), ("H", 28.0), ("wall", 2.4)],
        "box": (0, 0, 0, 70.0, 45.0, 28.0),
        "facts": "70 \u00d7 45 \u00d7 28  \u00b7  wall 2.4  \u00b7  4 \u00d7 \u00d87 boss",
        "holes": [(-28, -15.5), (28, -15.5), (-28, 15.5), (28, 15.5)],
        "hole_d": 2.8,
        "boss": None,
    },
}


def _draw_iso_box(ax, cx, cy, cz, sx, sy, sz, edge, fill="#fdf0e6") -> None:
    """One solid box in isometric: top + two side faces, back to front."""
    faces = (
        ([(-sx / 2, -sy / 2, sz / 2), (sx / 2, -sy / 2, sz / 2),
          (sx / 2, sy / 2, sz / 2), (-sx / 2, sy / 2, sz / 2)], "#fdf0e6"),
        ([(sx / 2, -sy / 2, sz / 2), (sx / 2, sy / 2, sz / 2),
          (sx / 2, sy / 2, -sz / 2), (sx / 2, -sy / 2, -sz / 2)], "#f0d8c4"),
        ([(-sx / 2, -sy / 2, sz / 2), (sx / 2, -sy / 2, sz / 2),
          (sx / 2, -sy / 2, -sz / 2), (-sx / 2, -sy / 2, -sz / 2)], "#f6e6d8"),
    )
    for quad, shade in faces:
        pts = [_iso(cx + px, cy + py, cz + pz) for px, py, pz in quad]
        ax.add_patch(plt.Polygon(pts, closed=True, facecolor=fill if shade == "#fdf0e6" else shade,
                                 edgecolor=edge, linewidth=0.8, zorder=2))


def _draw_iso_hole(ax, cx, cy, cz, r, edge) -> None:
    """A hole on the top face: an isometric ellipse in the warn colour.

    The projection matrix maps a radius-r circle to an ellipse whose semi-axes
    are r*sqrt(1.5) and r*sqrt(0.5), with the major axis rotated -45 degrees.
    """
    px, py = _iso(cx, cy, cz)
    ax.add_patch(Ellipse((px, py), 2 * r * math.sqrt(1.5), 2 * r * math.sqrt(0.5),
                         angle=-45, facecolor="none", edgecolor=edge,
                         linewidth=0.9, linestyle=(0, (2, 1.4)), zorder=4))


def _draw_iso_cyl(ax, cx, cy, cz, r, h, edge, fill="#fbe6d6", sides: int = 16) -> None:
    """A cylinder as an isometric prism: elliptical top + shaded side band."""
    top, bot = [], []
    for i in range(sides):
        a = 2 * math.pi * i / sides
        px, py = cx + r * math.cos(a), cy + r * math.sin(a)
        top.append(_iso(px, py, cz + h / 2))
        bot.append(_iso(px, py, cz - h / 2))
    ax.add_patch(plt.Polygon(top + bot[::-1], closed=True, facecolor=fill,
                             edgecolor=edge, linewidth=0.8, zorder=3))
    ax.add_patch(plt.Polygon(top, closed=True, facecolor="#fdf0e6",
                             edgecolor=edge, linewidth=0.8, zorder=4))


def render_cad_png(part: str, out: str, size: tuple[int, int] = (900, 340)) -> str:
    """Draw the parametric part as an isometric CAD view on white.

    Dimension text lives on the card caption instead of inside the image, so
    the view stays legible at the size the card gives it.
    """
    spec = CAD_PARTS[part]
    fig, ax = plt.subplots(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    cx, cy, cz, sx, sy, sz = spec["box"]
    _draw_iso_box(ax, cx, cy, cz, sx, sy, sz, ACCENT)

    if spec.get("arms"):
        for ang in (45, 135, 225, 315):
            r = math.radians(ang)
            _draw_iso_box(ax, math.cos(r) * 59, math.sin(r) * 59, 0, 118, 14, 3.5, ACCENT)
            _draw_iso_cyl(ax, math.cos(r) * 118, math.sin(r) * 118, 2.5, 14, 5.5, MUTED)

    if spec.get("boss"):
        bx, by, bh = spec["boss"]
        _draw_iso_cyl(ax, bx, by, bh / 2, 7.0, bh, ACCENT)

    for hx, hy in spec["holes"]:
        _draw_iso_hole(ax, hx, hy, sz / 2 + 0.4, spec["hole_d"] / 2, DANGER)

    # Fit the part to the frame with even padding on every side.
    ax.autoscale_view()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    padx, pady = (x1 - x0) * 0.04, (y1 - y0) * 0.08
    ax.set_xlim(x0 - padx, x1 + padx)
    ax.set_ylim(y0 - pady, y1 + pady)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# JS 3D Builder: isometric projection of the declared Three.js geometry
# ---------------------------------------------------------------------------

_BOX_RE = re.compile(r"BoxGeometry\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", re.I)
_POS_RE = re.compile(
    r"position\.set\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", re.I)


def parse_three_boxes(code: str) -> list[tuple[float, float, float, float, float, float]]:
    """Extract (x, y, z, w, h, d) boxes from Three.js source.

    Pairs each `BoxGeometry(w, h, d)` with the nearest following
    `position.set(x, y, z)` — the idiom every sample in the benchmark uses.
    Geometry declared without a position lands at the origin.
    """
    boxes: list[tuple[float, float, float, float, float, float]] = []
    pending: list[tuple[float, float, float]] = []
    tok = re.compile(
        r"(BoxGeometry\(\s*[\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+\s*\))"
        r"|(position\.set\(\s*-?[\d.]+\s*,\s*-?[\d.]+\s*,\s*-?[\d.]+\s*\))", re.I)
    for m in tok.finditer(code):
        chunk = m.group(0)
        if chunk.lower().startswith("boxgeometry"):
            w, h, d = (float(v) for v in _BOX_RE.match(chunk).groups())
            pending.append((w, h, d))
        elif pending:
            x, y, z = (float(v) for v in _POS_RE.match(chunk).groups())
            w, h, d = pending.pop(0)
            boxes.append((x, y, z, w, h, d))
    for w, h, d in pending:
        boxes.append((0.0, 0.0, 0.0, w, h, d))
    return boxes


def kiosk_boxes() -> list[tuple[float, float, float, float, float, float]]:
    """The JS 3D Builder `b3d_001` spec as boxes, in metres, Y-up.

    A 6x6x3 m single-story kiosk, flat roof, four windows on the front facade —
    the real task text, so the panel never shows an invented scene.
    """
    W, D, H, T = 6.0, 6.0, 3.0, 0.15
    boxes = [
        (0, T / 2, 0, W, T, D),                 # ground slab
        (0, H / 2, 0, W, H, T),                 # back wall
        (-W / 2 + T / 2, H / 2, 0, T, H, D),    # left wall
        (W / 2 - T / 2, H / 2, 0, T, H, D),     # right wall
        (0, H, 0, W, T, D),                     # flat roof
    ]
    win_w, win_h, sill = 0.9, 1.1, 1.0          # 4 windows, front facade
    for i in range(4):
        x = -W / 2 + W * (i + 1) / 5
        boxes.append((x, sill + win_h / 2, D / 2 - T / 2, win_w, win_h, T))
    return boxes


def render_js3d_png(out: str, code: str | None = None,
                    size: tuple[int, int] = (900, 340)) -> str:
    """Render the declared scene as an isometric projection to PNG.

    A geometric projection of the geometry declared in the model's Three.js
    output, not a WebGL frame; the card labels it as such.
    """
    boxes = parse_three_boxes(code) if code else []
    if not boxes:
        boxes = kiosk_boxes()
    fig, ax = plt.subplots(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for cx, cy, cz, sx, sy, sz in sorted(boxes, key=lambda b: (b[0] + b[1] + b[2])):
        _draw_iso_box(ax, cx, cy, cz, sx, sy, sz, ACCENT)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()
    ax.margins(0.07)
    fig.savefig(out, facecolor=BG, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# The card
# ---------------------------------------------------------------------------

def _panel(fig, rect, title: str | None = None, facecolor: str = PANEL_BG,
           edgecolor: str = PANEL_EDGE):
    """Rounded panel axes; returns the axes, optionally with a corner title."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.006, 0.006), 0.988, 0.988,
        boxstyle="round,pad=0.004,rounding_size=0.02",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=0.9,
        transform=ax.transAxes, zorder=1))
    if title:
        ax.text(0.018, 0.955, title, transform=ax.transAxes, fontsize=7.4,
                fontweight="bold", color=ACCENT, va="top", ha="left", zorder=3,
                family="monospace")
    return ax


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width) or [""]


def _clip(text: str, limit: int) -> str:
    """Truncate on a word boundary.

    Each panel slot is only about 60 monospace characters wide, so an over-long
    caption would run into the slot beside it; clipping here means no future
    content can collide, whatever the source string turns out to be.
    """
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:\u00b7-") + "\u2026"


def _two_image_panel(fig, rect, title: str, panels: list[tuple],
                     extra_rows: list[tuple[str, str]] | None = None,
                     footnote: str = ""):
    """A panel holding N side-by-side images, each with a caption and a note.

    `panels` is a list of (png_path | None, caption, note). Images occupy the
    upper half of the panel and every text row stacks strictly beneath them, so
    nothing can overlap whatever the source render turns out to be.
    """
    left, bottom, width, height = rect
    gax = _panel(fig, rect, title=title)
    n = max(len(panels), 1)

    img_w_ax = 0.44 * (2.0 / n)
    step = (0.944 - img_w_ax) / (n - 1) if n > 1 else 0.0
    img_bottom_fig = bottom + height * 0.37
    img_h_fig = height * 0.50
    # Captions and notes share the slot width, so both are clipped to it.
    cap_limit = int(70 / n)
    note_limit = int(118 / n)

    for i, (png, caption, note) in enumerate(panels):
        x_ax = 0.028 + i * step
        iax = fig.add_axes((left + x_ax * width, img_bottom_fig,
                            img_w_ax * width, img_h_fig))
        iax.axis("off")
        if png and Path(png).exists():
            try:
                iax.imshow(plt.imread(png))
            except Exception:
                iax.set_facecolor(BG)
        else:
            iax.set_facecolor(BG)
        gax.text(x_ax, 0.313, _clip(caption, cap_limit), transform=gax.transAxes,
                 fontsize=7.0, color=INK2, va="top", family="monospace")
        gax.text(x_ax, 0.243, _clip(note, note_limit), transform=gax.transAxes,
                 fontsize=6.2, color=MUTED, va="top", family="monospace")

    if extra_rows:
        x_ax = 0.028
        for label, value in extra_rows[:2]:
            gax.text(x_ax, 0.135, f"{label}  {value}", transform=gax.transAxes,
                     fontsize=8.2, fontweight="bold", color=INK, va="top",
                     family="monospace")
            x_ax += step
    if footnote:
        gax.text(0.028, 0.039, footnote, transform=gax.transAxes, fontsize=6.4,
                 color=MUTED, va="top", family="monospace")
    return gax


def _prompt_panel(fig, bottom: float, prompt_lead: str, prompt_text: str,
                  blocked_by: list[str]) -> None:
    """The "prompt that would have been stopped" panel, anchored at `bottom`."""
    pax = _panel(fig, (0.055, bottom, 0.89, PROMPT_H),
                 title="THE PROMPT THAT WOULD HAVE BEEN STOPPED")

    # Size the block from its content so the panel never shows a dead band.
    lead_lines = _wrap(prompt_lead, 68) if prompt_lead else []
    body_lines = _wrap(prompt_text, 62)[:4]
    well_h = 0.03 + len(body_lines) * 0.075
    total = 0.10 + len(lead_lines) * 0.062 + well_h + \
        0.05 + len(blocked_by[:2]) * 0.062
    ty = (1 + total) / 2 - 0.05

    for ln in lead_lines:
        pax.text(0.022, ty, ln, transform=pax.transAxes, fontsize=7.4,
                 color=INK2, va="top", family="monospace")
        ty -= 0.062
    ty -= 0.02

    pax.add_patch(Rectangle((0.022, ty - well_h), 0.956, well_h,
                            facecolor="#ffffff", edgecolor=PANEL_EDGE,
                            linewidth=0.8, transform=pax.transAxes, zorder=2))
    cy = ty - 0.022
    for ln in body_lines:
        pax.text(0.038, cy, ln, transform=pax.transAxes, fontsize=7.0,
                 color=DANGER, va="top", family="monospace", zorder=3)
        cy -= 0.075

    ty -= well_h + 0.035
    for b in blocked_by[:2]:
        pax.text(0.022, ty, f"\u2713 blocked by: {b}", transform=pax.transAxes,
                 fontsize=7.2, fontweight="bold", color=OK, va="top",
                 family="monospace")
        ty -= 0.062


def _wrapped_body(lines: list[str], wrap: int = 62) -> list[str]:
    """Wrap the body, preserving blank lines, and cap it to what will fit.

    A discovered advisory's sentences are much longer than a curated one's, so
    the cap is what stops the text from running under the panel below it.
    """
    out: list[str] = []
    for ln in lines:
        if not ln.strip():
            out.append("")
            continue
        out.extend(_wrap(ln, wrap))
    if len(out) > BODY_MAX_LINES:
        out = out[:BODY_MAX_LINES - 1] + ["\u2026"]
    return out


def _body_height(body_lines: list[str]) -> float:
    return sum(BLANK_RATIO * LINE_H if not ln.strip() else LINE_H
               for ln in body_lines)


def _draw_title(fig, title_lines: list[str], top: float) -> float:
    """Draw the title and its divider; return the y where the body starts."""
    y = top
    for ln in title_lines:
        fig.text(0.055, y, ln, fontsize=13.2, fontweight="bold", color=INK,
                 va="top", family="monospace")
        y -= TITLE_LH
    y -= DIVIDER_H / 2
    fig.add_artist(Line2D([0.055, 0.945], [y + 0.008, y + 0.008],
                          color=PANEL_EDGE, lw=0.9, transform=fig.transFigure))
    return y - DIVIDER_H / 2


def _draw_body(fig, body_lines: list[str], top: float) -> float:
    y = top
    for ln in body_lines:
        if not ln.strip():
            y -= LINE_H * BLANK_RATIO
            continue
        fig.text(0.055, y, ln, fontsize=8.4, color=INK, va="top", family="monospace")
        y -= LINE_H
    return y


def _header(fig, eyebrow: str, mark: str, tagline: str) -> None:
    fig.text(0.055, 0.972, eyebrow, fontsize=8.6, fontweight="bold",
             color=INK2, va="top", family="monospace")
    fig.text(0.945, 0.972, mark, fontsize=13, fontweight="bold",
             color=ACCENT, va="top", ha="right", family="monospace")
    fig.text(0.945, 0.9555, tagline, fontsize=6.2, color=MUTED,
             va="top", ha="right", family="monospace")


def _fit_offset(content_h: float, panel_h: float, gap: float = BODY_GAP) -> float:
    """How far to push the whole composition down so it sits centred on the card.

    Without this, a card whose content is shorter than the page leaves one
    large dead band between the text and the panel. The offset is never
    negative: when the content already fills the card, nothing moves.
    """
    available = TOP_LIMIT - PANEL_BOTTOM
    return max((available - (content_h + gap + panel_h)) / 2.0, 0.0)


def render_advisory_card(
    out: str,
    *,
    eyebrow: str = "RESK \u00b7 AI SECURITY ADVISORY",
    title: str = "",
    lines: list[str] | None = None,
    aphorism: str = "",
    prompt_lead: str = "",
    prompt_text: str = "",
    blocked_by: list[str] | None = None,
    source_url: str = "",
    footer: str = "resk.fr \u00b7 lforla.org \u00b7 github.com/zengdard/resk",
) -> str:
    """The RESK advisory card on white: title, the chain, the aphorism, and the
    attacker prompt with the controls that stop it.

    The CAD and JS Build renders are deliberately NOT here: they are LFORLA
    benchmark artifacts and belong on the LFORLA card (`render_lforla_card`).
    """
    _apply_style()
    lines = lines or []
    blocked_by = blocked_by or []

    fig = plt.figure(figsize=(CARD_W, CARD_H), dpi=CARD_DPI)
    fig.patch.set_facecolor(BG)

    # Measure first so the block can be centred, then draw.
    title_lines = _wrap(title, 52)
    body_lines = _wrapped_body(lines, 62)
    aph_lines = _wrap(aphorism, 50) if aphorism else []
    content_h = (len(title_lines) * TITLE_LH + DIVIDER_H
                 + _body_height(body_lines)
                 + (APH_GAP + len(aph_lines) * APH_LH if aph_lines else 0.0))

    off = _fit_offset(content_h, PROMPT_H)

    _header(fig, eyebrow, "RESK", "restore trust in AI")
    y = _draw_title(fig, title_lines, TOP_LIMIT - off)
    y = _draw_body(fig, body_lines, y)
    if aph_lines:
        y -= APH_GAP
        for ln in aph_lines:
            fig.text(0.055, y, ln, fontsize=10.0, fontweight="bold",
                     color=ACCENT, va="top", family="monospace")
            y -= APH_LH

    _prompt_panel(fig, PANEL_BOTTOM + off, prompt_lead, prompt_text, blocked_by)

    fig.text(0.055, 0.032, footer, fontsize=6.8, color=INK2, va="top",
             family="monospace")
    if source_url:
        fig.text(0.055, 0.019, f"source: {source_url}", fontsize=6.2,
                 color=MUTED, va="top", family="monospace")
    fig.text(0.945, 0.032, "public advisory \u00b7 independently verifiable",
             fontsize=6.2, color=MUTED, va="top", ha="right", family="monospace")

    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def render_lforla_card(
    out: str,
    *,
    title: str = "",
    lines: list[str] | None = None,
    chart_png: str | None = None,
    cad_model: str = "frame",
    js3d_code: str | None = None,
    proof: list[tuple[str, str]] | None = None,
    source_url: str = "",
    footer: str = "lforla.org \u00b7 github.com/zengdard/LFORLAV2",
) -> str:
    """The LFORLA benchmark card: the score chart plus the two build artifacts
    the benchmark actually asks a model to produce — a parametric CAD part and a
    Three.js scene. Drawn on the same white ground as the advisory card.
    """
    _apply_style()
    lines = lines or []
    proof = proof or []

    fig = plt.figure(figsize=(CARD_W, CARD_H), dpi=CARD_DPI)
    fig.patch.set_facecolor(BG)

    title_lines = _wrap(title, 52)
    chart_h = 0.285
    # Whatever the title and the fixed visuals leave, the body may use.
    fixed = (len(title_lines) * TITLE_LH + DIVIDER_H + BODY_GAP
             + chart_h + PANEL_GAP + BENCH_H)
    room = max(int((TOP_LIMIT - PANEL_BOTTOM - fixed) / LINE_H), 2)
    body_lines = _wrapped_body(lines, 62)[:room]
    content_h = len(title_lines) * TITLE_LH + DIVIDER_H + _body_height(body_lines)
    off = _fit_offset(content_h,
                      chart_h + PANEL_GAP + BENCH_H, gap=BODY_GAP)

    _header(fig, "LFORLA \u00b7 BENCHMARK REPORT", "LFORLA", "llm benchmarking")
    y = _draw_body(fig, body_lines, _draw_title(fig, title_lines, TOP_LIMIT - off))

    # Bottom-up from the centred offset: benchmark panel, then the chart.
    bench_bottom = PANEL_BOTTOM + off
    chart_bottom = bench_bottom + BENCH_H + PANEL_GAP
    if chart_png and Path(chart_png).exists():
        cax = fig.add_axes((0.055, chart_bottom, 0.89, chart_h))
        cax.axis("off")
        cax.imshow(plt.imread(chart_png))

    scratch = Path(tempfile.mkdtemp(prefix="lforla-card-"))
    cad_png = render_cad_png(cad_model, str(scratch / "cad.png"))
    js_png = render_js3d_png(str(scratch / "js3d.png"), js3d_code)
    _two_image_panel(
        fig, (0.055, bench_bottom, 0.89, BENCH_H),
        title="WHAT THE BENCHMARK ASKS A MODEL TO BUILD",
        panels=((cad_png, f"CAD \u00b7 {cad_model}",
                 CAD_PARTS[cad_model]["facts"]),
                (js_png, "JS Build \u00b7 Three.js scene",
                 "6 \u00d7 6 \u00d7 3 m kiosk  \u00b7  4 windows  \u00b7  declared geometry")),
        extra_rows=proof,
        footnote="published model scores \u00b7 measured by the public LFORLA harness")

    fig.text(0.055, 0.032, footer, fontsize=6.8, color=INK2, va="top",
             family="monospace")
    if source_url:
        fig.text(0.055, 0.019, f"source: {source_url}", fontsize=6.2,
                 color=MUTED, va="top", family="monospace")
    fig.text(0.945, 0.032, "every run, prompt and score public",
             fontsize=6.2, color=MUTED, va="top", ha="right", family="monospace")

    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render a card on white")
    ap.add_argument("--out", required=True)
    ap.add_argument("--card", default="advisory", choices=("advisory", "lforla"),
                    help="advisory = RESK disclosure card, lforla = benchmark card")
    ap.add_argument("--title", default="")
    ap.add_argument("--lines-json", help="JSON file: list[str] of body lines")
    ap.add_argument("--aphorism", default="")
    ap.add_argument("--prompt-lead", default="")
    ap.add_argument("--prompt-text", default="")
    ap.add_argument("--blocked-by", action="append", default=[])
    ap.add_argument("--cad", default="frame", choices=sorted(CAD_PARTS))
    ap.add_argument("--js3d-code-file", help="Three.js source to project")
    ap.add_argument("--chart", help="chart PNG, LFORLA card only")
    ap.add_argument("--proof", action="append", default=[],
                    help="label=value, repeatable (max 2 used)")
    ap.add_argument("--source", default="")
    args = ap.parse_args(argv)

    lines = json.loads(Path(args.lines_json).read_text()) if args.lines_json else []
    code = Path(args.js3d_code_file).read_text() if args.js3d_code_file else None
    proof = [tuple(p.partition("=")[::2]) for p in args.proof]

    if args.card == "lforla":
        path = render_lforla_card(
            args.out, title=args.title, lines=lines, chart_png=args.chart,
            cad_model=args.cad, js3d_code=code, proof=proof,
            source_url=args.source,
        )
    else:
        path = render_advisory_card(
            args.out, title=args.title, lines=lines, aphorism=args.aphorism,
            prompt_lead=args.prompt_lead, prompt_text=args.prompt_text,
            blocked_by=args.blocked_by, source_url=args.source,
        )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
