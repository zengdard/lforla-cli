"""LFORLA site-style charts (matplotlib).

Reproduces the visual identity of lforla.org: light background, Courier New
monospace everywhere, black/#333 text, orange accent ramp, hairline grid,
diagonal LFORLA watermark and a "Source: LFORLA — lforla.org" footer banner.

Usage (CLI):
    lforla-charts leaderboard <benchmark_slug> [-o out.png] [--top N]
    lforla-charts categories <benchmark_slug> [-o out.png]
    lforla-charts radar <benchmark_slug> [-o out.png]

Data comes straight from the public LFORLA API — no invented numbers.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import httpx
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

API_BASE = "https://lforla.org/api/v1"

# Site palette (from /assets/index.*.css and Chart.js configs)
BG = "#ffffff"
INK = "#000000"
INK2 = "#333333"
ACCENT = "#ff6600"
ACCENT_RAMP = ["#ff6600", "#cc5200", "#993d00", "#ff8533", "#ff994d", "#ffa366", "#bf4d00", "#e65c00"]
GRID_ALPHA = 0.07

_FONT = "Courier New"


def _apply_style() -> None:
    for name in ("Courier New", "Courier", "Liberation Mono", "DejaVu Sans Mono"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            global _FONT
            _FONT = name
            break
    plt.rcParams.update(
        {
            "font.family": _FONT,
            "text.color": INK,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
        }
    )


def _watermark(ax: plt.Axes) -> None:
    """Small corner mark — the big diagonal watermark is disabled by default."""
    ax.text(
        0.99, 0.02, "LFORLA", transform=ax.transAxes,
        fontsize=8, fontweight="bold",
        color=INK2, alpha=0.45, ha="right", va="bottom", zorder=4,
    )


def _footer(fig: plt.Figure, text: str = "Source: LFORLA — lforla.org") -> None:
    fig.text(0.01, 0.012, text, fontsize=8, color=INK2)


def _new_axes(figsize=(10, 5.6), polar=False):
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize, dpi=150, subplot_kw={"polar": True} if polar else {})
    _footer(fig)
    return fig, ax


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def get_benchmarks() -> list[dict]:
    with httpx.Client(timeout=60) as c:
        r = c.get(f"{API_BASE}/benchmarks")
        r.raise_for_status()
        return r.json()


def get_evaluations(benchmark_id: str) -> list[dict]:
    with httpx.Client(timeout=60) as c:
        r = c.get(f"{API_BASE}/evaluations", params={"benchmark_id": benchmark_id, "limit": 100})
        r.raise_for_status()
        data = r.json()
    return data if isinstance(data, list) else data.get("evaluations", data.get("entries", []))


def resolve_benchmark(slug_or_id: str) -> dict:
    for b in get_benchmarks():
        if slug_or_id in (b.get("slug"), b.get("id"), b.get("name")):
            return b
    raise SystemExit(f"Benchmark '{slug_or_id}' not found on {API_BASE}")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _rank_badge(ax, x, y, rank: int) -> None:
    """Rank number next to the model name (font-safe, no exotic glyph)."""
    ax.text(x, y, str(rank + 1), va="center", ha="center", fontsize=8,
            fontweight="bold", color=ACCENT if rank == 0 else INK2,
            alpha=1.0 if rank == 0 else 0.6, zorder=6)


def chart_leaderboard(slug: str, out: str, top: int = 10) -> str:
    b = resolve_benchmark(slug)
    evals = sorted(
        (e for e in get_evaluations(b["id"]) if e.get("overall_score") is not None),
        key=lambda e: e["overall_score"], reverse=True,
    )[:top]
    if not evals:
        raise SystemExit("No evaluations yet for this benchmark")

    names = [e.get("model_name") or e.get("model_slug") or "?" for e in evals][::-1]
    scores = [float(e["overall_score"]) for e in evals][::-1]
    # Alpha ramp 1.0 -> 0.25 by rank, like the site's LeaderboardChart
    ranks = np.linspace(1.0, 0.25, len(scores))

    fig, ax = _new_axes(figsize=(10, 0.62 * len(names) + 2.2))
    _watermark(ax)
    for y, (n, s, a) in enumerate(zip(names, scores, ranks)):
        ax.add_patch(FancyBboxPatch(
            (0, y - 0.31), s, 0.62,
            boxstyle=f"round,pad=0,rounding_size=0.07",
            facecolor=ACCENT, alpha=a, edgecolor="none", zorder=3))
        ax.text(s + 1.2, y, f"{s:g}", va="center", fontsize=9, color=INK, zorder=4)
        _rank_badge(ax, -2.8, y, len(names) - 1 - y)
        ax.text(-5.2, y, n, va="center", ha="right", fontsize=9, color=INK2, zorder=4)
    ax.set_xlim(0, 108)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_yticks([])
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.grid(True, color=INK, alpha=GRID_ALPHA, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{b['name']} — Leaderboard", fontsize=13, fontweight="bold", color=INK, pad=14, loc="left")
    fig.tight_layout(rect=(0.06, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


def chart_categories(slug: str, out: str, top: int = 6) -> str:
    """Matrix: top models x metric axes, cell value + shade. Never an aggregate-only chart."""
    b = resolve_benchmark(slug)
    evals = sorted(
        (e for e in get_evaluations(b["id"]) if e.get("overall_score") is not None),
        key=lambda e: e["overall_score"], reverse=True)[:top]
    schema = {k: v for k, v in (b.get("metrics_schema") or {}).items()
              if isinstance(v, dict) and "min" in v}
    axes = [k for k in schema
            if any(isinstance(e.get("metrics"), dict) and e["metrics"].get(k) is not None for e in evals)]
    if not evals or not axes:
        raise SystemExit("No per-category metrics available for this benchmark")

    n_rows, n_cols = len(evals), len(axes)
    fig, ax = _new_axes(figsize=(2.6 + 1.9 * n_cols, 0.52 * n_rows + 2.0))
    _watermark(ax)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.axis("off")
    for ci, k in enumerate(axes):
        label = schema[k].get("label", k)
        ax.text(ci + 0.5, n_rows - 0.5 + 0.15, label, ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=INK)
    for ri, e in enumerate(evals):
        metrics = e.get("metrics") or {}
        overall = float(e["overall_score"])
        ax.text(-0.15, ri, (e.get("model_name") or e.get("model_slug") or "?"),
                ha="right", va="center", fontsize=9,
                color=INK if ri == 0 else INK2,
                fontweight="bold" if ri == 0 else "normal")
        ax.text(n_cols + 0.55, ri, f"overall {overall:g}", ha="left", va="center",
                fontsize=8, color=ACCENT if ri == 0 else INK2,
                fontweight="bold" if ri == 0 else "normal")
        for ci, k in enumerate(axes):
            v = metrics.get(k)
            if v is None:
                ax.text(ci + 0.5, ri, "—", ha="center", va="center", fontsize=9, color=INK2)
                continue
            v = float(v)
            lo, hi = schema[k].get("min", 0), schema[k].get("max", 100)
            frac = 0.0 if hi == lo else max(0.0, min(1.0, (v - lo) / (hi - lo)))
            ax.add_patch(FancyBboxPatch(
                (ci + 0.08, ri - 0.32), 0.84, 0.64,
                boxstyle="round,pad=0,rounding_size=0.05",
                facecolor=ACCENT, alpha=0.15 + 0.75 * frac, edgecolor="none", zorder=2))
            ax.text(ci + 0.5, ri, f"{v:g}", ha="center", va="center", fontsize=9,
                    color=("white" if frac > 0.55 else INK), fontweight="bold", zorder=3)
    fig.set_figwidth(max(2.6 + 1.9 * n_cols, 9.5))
    fig.text(0.01, 0.97, f"{b['name']} — score by axis, top {n_rows} models",
             fontsize=13, fontweight="bold", color=INK, va="top")
    fig.tight_layout(rect=(0.01, 0.03, 0.99, 0.90))
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Infographic dashboard (rich, multi-panel)
# ---------------------------------------------------------------------------

def _kpi_card(ax, x, label, value, sub="") -> None:
    ax.add_patch(FancyBboxPatch((x, 0.12), 0.92, 0.76,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=BG, edgecolor=ACCENT, linewidth=1.4))
    ax.text(x + 0.5, 0.70, value, ha="center", va="center", fontsize=17,
            fontweight="bold", color=INK)
    ax.text(x + 0.5, 0.40, label, ha="center", va="center", fontsize=8, color=INK2)
    if sub:
        ax.text(x + 0.5, 0.24, sub, ha="center", va="center", fontsize=7, color=ACCENT,
                fontweight="bold")


def chart_infographic(slug: str, out: str, top: int = 5) -> str:
    """Multi-panel dashboard: KPI header + leaderboard (icons, delta vs #1)
    + per-axis profile of the top 3. Falls back to leaderboard-only panel
    when the benchmark exposes no numeric axes."""
    b = resolve_benchmark(slug)
    evals = sorted(
        (e for e in get_evaluations(b["id"]) if e.get("overall_score") is not None),
        key=lambda e: e["overall_score"], reverse=True)
    schema = {k: v for k, v in (b.get("metrics_schema") or {}).items()
              if isinstance(v, dict) and "min" in v}
    axes = [k for k in schema
            if any(isinstance(e.get("metrics"), dict) and e["metrics"].get(k) is not None
                   for e in evals[:top])]
    shown = evals[:top]
    if not shown:
        raise SystemExit("No evaluations yet for this benchmark")

    medals = []
    has_axes = len(axes) >= 2
    fig = plt.figure(figsize=(12, 6.6) if has_axes else (10, 5.6), dpi=150)
    _apply_style()
    _footer(fig)
    gs = fig.add_gridspec(2 if has_axes else 1, 2 if has_axes else 1,
                          height_ratios=[0.22, 1] if has_axes else [1],
                          width_ratios=[1.15, 1] if has_axes else [1],
                          hspace=0.35, wspace=0.45,
                          left=0.22 if has_axes else 0.20, right=0.96, top=0.86, bottom=0.09)
    if has_axes:
        kpi_ax = fig.add_subplot(gs[0, :])
        kpi_ax.axis("off")
        kpi_ax.set_xlim(0, 3); kpi_ax.set_ylim(0, 1)
        spread = (float(shown[0]["overall_score"])
                  - float(shown[-1]["overall_score"]))
        _kpi_card(kpi_ax, 0.02, "evaluations on the board", f"{len(evals)}")
        _kpi_card(kpi_ax, 1.04, "top score", f"{float(shown[0]['overall_score']):g}",
                  (shown[0].get("model_name") or shown[0].get("model_slug") or "?")[:26])
        _kpi_card(kpi_ax, 2.06, "leader-to-last gap", f"{spread:g} pts")

    # --- left: leaderboard with icons + delta vs #1
    lb = fig.add_subplot(gs[-1, 0])
    _watermark(lb)
    names = [(e.get("model_name") or e.get("model_slug") or "?")[:20] for e in shown][::-1]
    scores = [float(e["overall_score"]) for e in shown][::-1]
    alpha = np.linspace(1.0, 0.3, len(scores))
    for y, (n, s, a) in enumerate(zip(names, scores, alpha)):
        lb.add_patch(FancyBboxPatch((0, y - 0.30), s, 0.60,
                                    boxstyle="round,pad=0,rounding_size=0.07",
                                    facecolor=ACCENT, alpha=a, edgecolor="none", zorder=3))
        lb.text(s + 1.2, y, f"{s:g}", va="center", fontsize=9, color=INK, zorder=4)
        rank = len(scores) - 1 - y
        _rank_badge(lb, -3.2, y, rank)
        if rank:
            lb.text(122, y, f"-{scores[-1] - s:g} pts", va="center", ha="right",
                    fontsize=7, color=INK2, zorder=4)
        lb.text(-5.8, y, n, va="center", ha="right", fontsize=8,
                color=INK if rank == 0 else INK2,
                fontweight="bold" if rank == 0 else "normal", zorder=4)
    lb.set_xlim(0, 122); lb.set_ylim(-0.6, len(names) - 0.4)
    lb.set_yticks([]); lb.set_xticks(range(0, 101, 20))
    lb.xaxis.grid(True, color=INK, alpha=GRID_ALPHA, zorder=0)
    lb.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        lb.spines[sp].set_visible(False)
    lb.set_title("Overall ranking", fontsize=10.5, fontweight="bold", color=INK,
                 loc="left", pad=8)

    # --- right: per-axis profile of the top 3
    if has_axes:
        pr = fig.add_subplot(gs[-1, 1])
        _watermark(pr)
        top3 = shown[:3]
        bar_h = 0.8 / len(top3)
        for yi, k in enumerate(axes[::-1]):
            for mi, e in enumerate(top3):
                v = float((e.get("metrics") or {}).get(k) or 0)
                y = yi - 0.4 + bar_h * (mi + 0.5)
                pr.add_patch(FancyBboxPatch((0, y - bar_h * 0.36), v, bar_h * 0.72,
                                            boxstyle="round,pad=0,rounding_size=0.04",
                                            facecolor=ACCENT_RAMP[mi % len(ACCENT_RAMP)],
                                            edgecolor="none", zorder=3))
                pr.text(v + 1.2, y, f"{v:g}", va="center", fontsize=7.5, color=INK, zorder=4)
        pr.set_yticks(range(len(axes)))
        pr.set_yticklabels([schema[k].get("label", k) for k in axes][::-1], fontsize=8.5)
        pr.set_ylim(-0.5, len(axes) - 0.5); pr.set_xlim(0, 112)
        pr.set_xticks(range(0, 101, 25))
        pr.xaxis.grid(True, color=INK, alpha=GRID_ALPHA, zorder=0)
        pr.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            pr.spines[sp].set_visible(False)
        pr.set_title("Axis breakdown — top 3", fontsize=10.5, fontweight="bold",
                     color=INK, loc="left", pad=30)
        pr.legend([plt.Rectangle((0, 0), 1, 1, facecolor=ACCENT_RAMP[i % len(ACCENT_RAMP)])
                   for i in range(len(top3))],
                  [(e.get("model_name") or e.get("model_slug") or "?")[:18] for e in top3],
                  loc="lower right", bbox_to_anchor=(1.0, 1.01), ncols=min(len(top3), 3),
                  frameon=False, fontsize=7)

    fig.suptitle(f"{b['name']} — benchmark dashboard", fontsize=14,
                 fontweight="bold", color=INK, x=0.02, ha="left", y=0.97)
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# RESK product infographics (no API data — concept charts)
# ---------------------------------------------------------------------------

def chart_resk(out: str, title: str, risks: list[tuple], themes: list[tuple],
               pipeline: tuple[list[str], int], subtitle: str = "") -> str:
    """Product infographic: threat coverage (left, icon + severity bar),
    enterprise demand themes (right), and where the product sits in an
    LLM pipeline (bottom strip). `risks` = [(icon, label, 0-100 severity)],
    `themes` = [(label, weight)], `pipeline` = (stage names, highlight idx).
    Severity/weight are qualitative illustrations, not measurements."""
    n_r = max(len(risks), 1)
    n_t = max(len(themes), 1)
    fig = plt.figure(figsize=(12, 0.52 * max(n_r, n_t) + 3.4), dpi=150)
    _apply_style()
    _footer(fig, "Source: RESK — resk.fr · github.com/Resk-Security")
    fig.text(0.02, 0.965, title, fontsize=14, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.02, 0.925, subtitle, fontsize=9, color=INK2, va="top")
    fig.text(0.99, 0.965, "RESK", fontsize=9, fontweight="bold",
             color=INK2, alpha=0.45, ha="right", va="top")
    gs = fig.add_gridspec(2, 2, height_ratios=[max(n_r, n_t), 0.9],
                          width_ratios=[1, 1], hspace=0.55, wspace=0.55,
                          left=0.20, right=0.96, top=0.84, bottom=0.05)

    for col, (data, heading) in enumerate(
            ((risks, "Threats covered"), (themes, "Enterprise AI security demand"))):
        data = [d if len(d) == 3 else ("\u25cf", d[0], d[1]) for d in data]
        ax = fig.add_subplot(gs[0, col])
        icons = [d[0] for d in data]
        labels = [d[1] for d in data]
        vals = [float(d[2]) for d in data]
        for y, (ic, lab, v) in enumerate(zip(icons, labels, vals)):
            ax.add_patch(FancyBboxPatch((0, y - 0.30), v, 0.60,
                                        boxstyle="round,pad=0,rounding_size=0.07",
                                        facecolor=ACCENT,
                                        alpha=np.linspace(1.0, 0.35, len(vals))[y],
                                        edgecolor="none", zorder=3))
            ax.text(-2.0, y, ic, va="center", ha="center", fontsize=11, color=ACCENT, zorder=4)
            ax.text(-4.5, y, textwrap.fill(lab, 26), va="center", ha="right",
                    fontsize=8.5, color=INK2, zorder=4)
            if v >= 15:
                ax.text(v - 1.5, y, f"{v:g}%", va="center", ha="right",
                        fontsize=8, color="white", fontweight="bold", zorder=4)
            else:
                ax.text(v + 1.5, y, f"{v:g}%", va="center", ha="left",
                        fontsize=8, color=INK, zorder=4)
        ax.set_xlim(0, 108); ax.set_ylim(-0.6, len(vals) - 0.4)
        ax.set_yticks([]); ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(heading, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)

    stages, hi = pipeline
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    ax.set_xlim(0, len(stages)); ax.set_ylim(0, 1)
    for i, s in enumerate(stages):
        active = i == hi
        ax.add_patch(FancyBboxPatch((i + 0.05, 0.25), 0.9, 0.5,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=ACCENT if active else BG,
                                    edgecolor=ACCENT, linewidth=1.6, zorder=3))
        ax.text(i + 0.5, 0.5, s, ha="center", va="center", fontsize=8.5,
                color="white" if active else INK2,
                fontweight="bold" if active else "normal", zorder=4)
        if i < len(stages) - 1:
            ax.annotate("", xy=(i + 1.04, 0.5), xytext=(i + 0.96, 0.5),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.set_title("Where it plugs into your LLM stack", fontsize=10.5,
                 fontweight="bold", color=INK, loc="left", pad=6)

    fig.savefig(out)
    plt.close(fig)
    return out


def chart_election_odds(data: dict, out: str) -> str:
    """Grouped bar chart: each model's win probability per candidate/party.

    data = {"election": str, "models": [..], "candidates": [..],
            "probs": {model: [p1, p2, ..] aligned with candidates}}.
    """
    models = list(data["models"])
    candidates = list(data["candidates"])
    probs = {m: [float(x) for x in data["probs"][m]] for m in models}
    n_c, n_m = len(candidates), len(models)
    width = 0.8 / n_m

    fig = plt.figure(figsize=(max(9.5, 1.6 * n_c + 2.5), 6.2), dpi=150)
    _apply_style()
    _footer(fig, "Source: LFORLA — lforla.org · forecast elicitation, model-stated probabilities")
    fig.text(0.03, 0.955, data.get("election", "Win probability by model"),
             fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.905, "what each AI model says about the outcome — verbatim, before the vote",
             fontsize=9, color=INK2, va="top")

    ax = fig.add_axes([0.07, 0.14, 0.90, 0.68])
    x = np.arange(n_c)
    for i, m in enumerate(models):
        vals = probs[m]
        ax.bar(x - 0.4 + width * (i + 0.5), vals, width * 0.92,
               color=ACCENT_RAMP[i % len(ACCENT_RAMP)],
               alpha=1.0 if i == 0 else 0.55 + 0.05 * i, label=m, zorder=3)
        for xi, v in zip(x, vals):
            ax.text(xi - 0.4 + width * (i + 0.5), v + 0.8, f"{v:g}%",
                    ha="center", fontsize=7.2, color=INK2, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(candidates, fontsize=9.5)
    ax.set_ylabel("Stated win probability (%)", fontsize=9)
    ax.set_ylim(0, max(max(v) for v in probs.values()) * 1.25)
    ax.grid(axis="y", alpha=GRID_ALPHA, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=min(n_m, 4), loc="upper right",
              bbox_to_anchor=(1.0, 1.02))
    fig.savefig(out)
    plt.close(fig)
    return out


def chart_radar(slug: str, out: str, top: int = 6) -> str:
    """Radar of numeric metric axes, one polygon per top model (site: MetricsRadarChart)."""
    b = resolve_benchmark(slug)
    evals = sorted(
        (e for e in get_evaluations(b["id"]) if e.get("overall_score") is not None),
        key=lambda e: e["overall_score"], reverse=True,
    )[:top]
    schema = {k: v for k, v in (b.get("metrics_schema") or {}).items()
              if isinstance(v, dict) and "min" in v}
    axes_keys = list(schema)
    if not axes_keys or not evals:
        raise SystemExit("No multi-axis metrics available for this benchmark")

    def norm(k, val):
        lo, hi = schema[k].get("min", 0), schema[k].get("max", 100)
        return 0.0 if hi == lo else max(0.0, min(1.0, (float(val) - lo) / (hi - lo)))

    labels = [schema[k].get("label", k) for k in axes_keys]
    angles = np.linspace(0, 2 * np.pi, len(axes_keys), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = _new_axes(figsize=(8, 8), polar=True)
    _watermark(ax)
    for i, e in enumerate(evals):
        vals = [norm(k, e["metrics"].get(k, 0)) for k in axes_keys]
        vals += vals[:1]
        ax.plot(angles, vals, color=ACCENT_RAMP[i % len(ACCENT_RAMP)], linewidth=1.8,
                label=e.get("model_name") or e.get("model_slug") or "?")
        ax.fill(angles, vals, color=ACCENT_RAMP[i % len(ACCENT_RAMP)], alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9, color=INK2)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=7, color=INK2)
    ax.grid(color=INK, alpha=0.1)
    ax.spines["polar"].set_color(INK2)
    ax.set_title(f"{b['name']} — metric profiles", fontsize=13, fontweight="bold", color=INK, pad=24)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_compare(slug: str, out: str, models: list[str] | None = None, top: int = 3) -> str:
    """Grouped horizontal bars: N models side by side across each metric axis."""
    b = resolve_benchmark(slug)
    evals = sorted(
        (e for e in get_evaluations(b["id"]) if e.get("overall_score") is not None),
        key=lambda e: e["overall_score"], reverse=True,
    )
    if models:
        evals = [e for e in evals if (e.get("model_name") or e.get("model_slug")) in models]
    evals = evals[:top]
    schema = {k: v for k, v in (b.get("metrics_schema") or {}).items()
              if isinstance(v, dict) and "min" in v}
    axes = [k for k in schema
            if any(isinstance(e.get("metrics"), dict) and e["metrics"].get(k) is not None for e in evals)]
    if not evals or not axes:
        raise SystemExit("Not enough per-metric data for a comparison chart")

    labels = [schema[k].get("label", k) for k in axes][::-1]
    n_models, n_axes = len(evals), len(axes)
    bar_h = 0.8 / n_models

    fig, ax = _new_axes(figsize=(10, 0.55 * n_axes * n_models + 2.4))
    _watermark(ax)
    for yi, k in enumerate(axes[::-1]):
        for mi, e in enumerate(evals):
            v = float((e.get("metrics") or {}).get(k) or 0)
            y = yi - 0.4 + bar_h * (mi + 0.5)
            ax.add_patch(FancyBboxPatch(
                (0, y - bar_h * 0.38), v, bar_h * 0.76,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor=ACCENT_RAMP[mi % len(ACCENT_RAMP)], edgecolor="none", zorder=3))
            ax.text(v + 1.2, y, f"{v:g}", va="center", fontsize=8, color=INK, zorder=4)
    ax.set_yticks(range(n_axes))
    ax.set_yticklabels(labels, fontsize=9, color=INK2)
    ax.set_ylim(-0.5, n_axes - 0.5)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.grid(True, color=INK, alpha=GRID_ALPHA, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=ACCENT_RAMP[i % len(ACCENT_RAMP)])
               for i in range(n_models)]
    ax.legend(handles, [e.get("model_name") or e.get("model_slug") or "?" for e in evals],
              loc="lower right", bbox_to_anchor=(1.0, 1.02), ncols=min(n_models, 4),
              frameon=False, fontsize=8)
    ax.set_title(f"{b['name']} — head to head", fontsize=13, fontweight="bold",
                 color=INK, pad=30, loc="left")
    fig.tight_layout(rect=(0.06, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# RESK code-snippet visuals (dark IDE window, real code from resk docs)
# ---------------------------------------------------------------------------

IDE_BG = "#0d1117"      # editor background
IDE_BAR = "#161b22"     # title bar
IDE_FG = "#c9d1d9"
IDE_MUTE = "#8b949e"
IDE_KW = "#ff7b72"      # keywords
IDE_STR = "#a5d6ff"     # strings
IDE_COM = "#7ee787"     # comments
IDE_FN = "#d2a8ff"      # names
IDE_WARN = "#f85149"    # vulnerable highlight
IDE_OK = ACCENT         # resk lines highlight

_KW_RE = None


def _kw_regex(lang: str) -> "re.Pattern":
    global _KW_RE
    if _KW_RE is None:
        import re
        words = (r"\b(?:def|class|return|import|from|as|if|elif|else|for|while|with|try|except|"
                 r"raise|yield|lambda|not|and|or|in|is|None|True|False|async|await|const|let|var|"
                 r"function|new|export|async|type|interface|await|require|module)\b")
        _KW_RE = re.compile(words)
    return _KW_RE


def _emit_code(ax, code: str, x: float, y: float, line_h: float,
               fontsize: float = 9.5, lang: str = "python",
               highlight: set[int] | None = None, dim: set[int] | None = None) -> None:
    """Syntax-highlighted code lines drawn as colored text on an IDE panel."""
    import re
    kw_re = _kw_regex(lang)
    # exact monospace char advance in axes fraction (Courier ~0.60 em)
    ax_w_in = ax.get_position().width * ax.figure.get_figwidth()
    char_w = 0.60 * fontsize / 72.0 / ax_w_in
    lines = [l for l in re.sub(r"\n{3,}", "\n\n", code).splitlines()]
    for i, raw in enumerate(lines):
        yy = y - i * line_h
        if raw.strip() and i in (highlight or set()):
            ax.add_patch(plt.Rectangle((x - 0.012, yy - line_h * 0.42), 0.99,
                                       line_h * 0.84, transform=ax.transAxes,
                                       facecolor=IDE_OK, alpha=0.22,
                                       edgecolor="none", zorder=2))
        elif raw.strip() and i in (dim or set()):
            ax.add_patch(plt.Rectangle((x - 0.012, yy - line_h * 0.42), 0.99,
                                       line_h * 0.84, transform=ax.transAxes,
                                       facecolor=IDE_WARN, alpha=0.16,
                                       edgecolor="none", zorder=2))
        stripped = raw.strip()
        if lang == "text":
            ax.text(x, yy, raw, transform=ax.transAxes, fontsize=fontsize,
                    color=IDE_FG, va="center", zorder=3)
            continue
        if stripped.startswith("#") or stripped.startswith("//") or stripped.startswith("$"):
            ax.text(x, yy, raw, transform=ax.transAxes, fontsize=fontsize,
                    color=IDE_COM, va="center", zorder=3)
            continue

        def seg(text: str, cx: float, color: str) -> float:
            ax.text(cx, yy, text, transform=ax.transAxes, fontsize=fontsize,
                    color=color, va="center", zorder=3)
            return cx + len(text) * char_w

        cx = x
        for part in re.split(r'(["\'][^"\']*["\'])', raw):
            if not part:
                continue
            if part[:1] in "\"'":
                cx = seg(part, cx, IDE_STR)
                continue
            pos = 0
            for m in kw_re.finditer(part):
                if m.start() > pos:
                    cx = seg(part[pos:m.start()], cx, IDE_FG)
                cx = seg(m.group(0), cx, IDE_KW)
                pos = m.end()
            if pos < len(part):
                cx = seg(part[pos:], cx, IDE_FG)


def _ide_window(fig, rect: tuple[float, float, float, float], filename: str) -> "plt.Axes":
    """Dark editor window with chrome (dots + filename tab) at fig coords rect."""
    import matplotlib.patches as mpatches
    x, y, w, h = rect
    outer = mpatches.FancyBboxPatch((x, y), w, h, transform=fig.transFigure,
                                    boxstyle="round,pad=0.006,rounding_size=0.012",
                                    facecolor=IDE_BG, edgecolor="#30363d",
                                    linewidth=1.2, zorder=2)
    fig.add_artist(outer)
    bar_h = 0.055
    bar = mpatches.FancyBboxPatch((x, y + h - bar_h), w, bar_h, transform=fig.transFigure,
                                  boxstyle="round,pad=0.006,rounding_size=0.012",
                                  facecolor=IDE_BAR, edgecolor="none", zorder=3)
    fig.add_artist(bar)
    for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        fig.patches.append(mpatches.Circle((x + 0.014 + i * 0.018, y + h - bar_h / 2),
                                           0.006, transform=fig.transFigure,
                                           facecolor=c, edgecolor="none", zorder=4))
    fig.text(x + 0.075, y + h - bar_h / 2, filename, fontsize=9, color=IDE_MUTE,
             va="center", zorder=4)
    ax = fig.add_axes([x + 0.004, y + 0.012, w - 0.008, h - bar_h - 0.028])
    ax.set_zorder(5)  # draw the code ABOVE the window chrome artists
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return ax


def _lang_of(product_key: str) -> tuple[str, str]:
    """(lang, default filename) per product."""
    if product_key == "resk-llm-ts":
        return "ts", "pipeline.ts"
    if product_key == "honeycrawlpot":
        return "ts", "middleware.ts"
    if product_key == "Resk":
        return "bash", "terminal"
    return "python", "middleware.py"


def chart_resk_code(out: str, title: str, variant: int, product_key: str,
                    product_name: str, left: dict, right: dict | None = None,
                    notes: list[dict] | None = None, subtitle: str = "") -> str:
    """Dark-IDE code visual. `left`/`right` = {"file","code","hi","dim"}; variant
    0 = before/after (left+right), 1 = single snippet with `notes` callouts,
    2 = terminal (left.code = shell transcript)."""
    _apply_style()
    fig = plt.figure(figsize=(12, 6.3), dpi=150)
    fig.patch.set_facecolor("#010409")

    # header band
    fig.text(0.025, 0.955, title, fontsize=13.5, fontweight="bold",
             color="white", va="top")
    if subtitle:
        fig.text(0.025, 0.905, subtitle, fontsize=8.5, color=IDE_MUTE, va="top")
    fig.text(0.975, 0.955, f"RESK · {product_name}", fontsize=10, fontweight="bold",
             color=ACCENT, ha="right", va="top")

    if variant == 0 and right is not None:
        n_lines = max(len(left["code"].splitlines()), len(right["code"].splitlines()))
        lh = min(0.115, 0.72 / max(n_lines, 1))
        ax_l = _ide_window(fig, (0.025, 0.055, 0.46, 0.80), left.get("file", "before.py"))
        ax_l.text(0.0, 0.97, "VULNERABLE", fontsize=9, color=IDE_WARN,
                  fontweight="bold", va="top")
        _emit_code(ax_l, left["code"], 0.02, 0.87, lh, lang=left.get("lang", "python"),
                   dim=left.get("dim"))
        ax_r = _ide_window(fig, (0.515, 0.055, 0.46, 0.80), right.get("file", "after.py"))
        ax_r.text(0.0, 0.97, "PROTECTED", fontsize=9, color="#3fb950",
                  fontweight="bold", va="top")
        _emit_code(ax_r, right["code"], 0.02, 0.87, lh, lang=right.get("lang", "python"),
                   highlight=right.get("hi"))
    elif variant == 2:
        ax = _ide_window(fig, (0.10, 0.055, 0.80, 0.80), left.get("file", "terminal"))
        _emit_code(ax, left["code"], 0.02, 0.90, 0.10, lang="bash",
                   highlight=left.get("hi"))
    else:
        ax = _ide_window(fig, (0.10, 0.055, 0.80, 0.80), left.get("file", "app.py"))
        n_code = len(left["code"].splitlines())
        lh = min(0.085, 0.62 / max(n_code, 1))
        _emit_code(ax, left["code"], 0.02, 0.90, lh, lang=left.get("lang", "python"),
                   highlight=left.get("hi"), dim=left.get("dim"))
        # notes stacked below the code, inside the window (no clipping risk)
        ny = 0.90 - n_code * lh - 0.09
        for n in (notes or [])[:3]:
            ax.text(0.02, ny, "→ " + n["text"], transform=ax.transAxes,
                    fontsize=8.5, color=ACCENT, va="center", zorder=3)
            ny -= 0.075

    fig.text(0.025, 0.018, "resk.fr · github.com/Resk-Security", fontsize=8,
             color=IDE_MUTE)
    fig.savefig(out, facecolor="#010409")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lforla-charts", description="LFORLA site-style charts from live API data")
    p.add_argument("kind", choices=["leaderboard", "categories", "radar", "compare", "infographic"])
    p.add_argument("benchmark", help="benchmark slug, name or UUID")
    p.add_argument("-o", "--output", default=None, help="output PNG path")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--models", nargs="*", default=None, help="compare: model names to include")
    a = p.parse_args(argv)

    out = a.output or f"{a.benchmark}_{a.kind}.png"
    fn = {"leaderboard": chart_leaderboard, "categories": chart_categories,
          "radar": chart_radar, "compare": chart_compare}[a.kind]
    if a.kind == "leaderboard":
        out = fn(a.benchmark, out, top=a.top)
    elif a.kind == "compare":
        out = fn(a.benchmark, out, models=a.models,
                 top=len(a.models) if a.models else a.top)
    else:
        out = fn(a.benchmark, out)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
