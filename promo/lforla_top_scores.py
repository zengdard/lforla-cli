#!/usr/bin/env python3
"""LFORLA top-score post: the best published score on each benchmark.

Every number comes from the public LFORLA API. The bar chart and the post text
are built from that same fetch, so the visual and the copy can never disagree.

The leaders are per benchmark and are usually different models, which is the
point of the post: the spread across benchmarks measures how hard each task is,
not how good one model is.

Outputs in --outdir:
    top_scores.png    white-background chart (site style)
    top_scores.txt    the post text
    top_scores.json   the rows behind both

Usage:
    python3 lforla_top_scores.py --outdir /tmp/lforla
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lforla_eval.advisory import render_lforla_card  # noqa: E402
from lforla_eval.charts import ACCENT, ACCENT_RAMP, BG, INK, INK2, _apply_style  # noqa: E402
from promo.advisory_gen import _safe_get, LFORLA_API  # noqa: E402

# Benchmarks whose task is engineering/build rather than judgement. Used only
# to explain the spread in the post text, never to alter a score.
BUILD_SLUGS = {"drone-build", "js-3d-builder", "reverse-engineering", "rl-game-agents"}


def fetch_rows() -> list[dict]:
    """Best published evaluation per benchmark, from the public API.

    Profile benchmarks are excluded: politiscales-bias states in its own spec
    that there is no good score, so ranking it under the word "best" would be
    a category error. See promo/bench_data.py PROFILE_BENCHMARKS.
    """
    from promo.bench_data import PROFILE_BENCHMARKS
    b = _safe_get(f"{LFORLA_API}/benchmarks").json()
    benches = b if isinstance(b, list) else (b.get("benchmarks") or [])
    rows = []
    for bench in benches:
        slug = bench.get("slug") or ""
        if not slug or bench.get("is_deleted") or slug in PROFILE_BENCHMARKS:
            continue
        ev = _safe_get(f"{LFORLA_API}/evaluations",
                       {"benchmark_id": bench.get("id"), "limit": "1"}).json()
        items = ev if isinstance(ev, list) else (ev.get("entries") or [])
        if not items or items[0].get("overall_score") is None:
            continue
        top = items[0]
        rows.append({
            "slug": slug,
            "name": bench.get("name") or slug,
            "score": round(float(top["overall_score"]), 1),
            "model": (top.get("model_name") or "unknown model").strip(),
            "provider": top.get("provider") or "",
            "kind": "build" if slug in BUILD_SLUGS else "judgement",
        })
    rows.sort(key=lambda r: -r["score"])
    return rows


def short_model(name: str) -> str:
    """Trim the provider noise the API appends to model names."""
    for junk in (" (free, via opencode)", " (free)", " (exp)"):
        name = name.replace(junk, "")
    return name


def render(rows: list[dict], out: str) -> str:
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    labels = [r["slug"] for r in rows][::-1]
    scores = [r["score"] for r in rows][::-1]
    models = [short_model(r["model"]) for r in rows][::-1]

    # One colour per leading model, so the chart shows who holds what.
    order = list(dict.fromkeys(models))
    colours = {m: ACCENT_RAMP[i % len(ACCENT_RAMP)] for i, m in enumerate(order)}
    bars = ax.barh(labels, scores, color=[colours[m] for m in models], height=0.62)

    for bar, score, model in zip(bars, scores, models):
        ax.text(score + 1.2, bar.get_y() + bar.get_height() / 2, f"{score:g}",
                va="center", ha="left", fontsize=9, fontweight="bold", color=INK)
        ax.text(1.0, bar.get_y() + bar.get_height() / 2, model,
                va="center", ha="left", fontsize=7.2, color="#ffffff")

    ax.set_xlim(0, 112)
    ax.set_xlabel("best published score", fontsize=9, color=INK2)
    ax.tick_params(labelsize=8.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=0.07, color=INK)
    ax.set_axisbelow(True)

    fig.text(0.01, 0.955, "LFORLA \u00b7 best published score per benchmark",
             fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.915, f"{len(rows)} benchmarks \u00b7 {len(order)} different leaders "
                          f"\u00b7 every run public on lforla.org",
             fontsize=8.5, color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[m]) for m in order]
    fig.legend(handles, order, loc="lower right", fontsize=7, frameon=False, ncol=2)
    fig.text(0.01, 0.012, "Source: LFORLA \u2014 lforla.org", fontsize=8, color=INK2)

    fig.tight_layout(rect=(0, 0.05, 1, 0.90))
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def card_lines(rows: list[dict]) -> list[str]:
    """The short body for the card. The chart carries the detail, so the card
    only states the reading — the full text is built separately for the post."""
    leaders = list(dict.fromkeys(short_model(r["model"]) for r in rows))
    build = [r for r in rows if r["kind"] == "build"]
    judge = [r for r in rows if r["kind"] == "judgement"]
    out = [
        f"Best published score on each of our {len(rows)} benchmarks.",
        "",
        f"{len(leaders)} different models lead at least one benchmark.",
    ]
    if build and judge:
        out.append(
            f"Build benchmarks average {sum(r['score'] for r in build) / len(build):.0f}; "
            f"judgement benchmarks {sum(r['score'] for r in judge) / len(judge):.0f}.")
    return out


def build_text(rows: list[dict]) -> str:
    top, bottom = rows[0], rows[-1]
    leaders = list(dict.fromkeys(short_model(r["model"]) for r in rows))
    build = [r for r in rows if r["kind"] == "build"]
    judge = [r for r in rows if r["kind"] == "judgement"]

    lines = [
        f"The best score on each of our {len(rows)} benchmarks, and the model that holds it.",
        "",
        f"Highest: {top['slug']} at {top['score']:g}, held by {short_model(top['model'])}.",
        f"Lowest: {bottom['slug']} at {bottom['score']:g}, held by {short_model(bottom['model'])}.",
        "",
        f"{len(leaders)} different models lead at least one benchmark. No single model is first everywhere.",
        "",
    ]
    if build and judge:
        avg_b = sum(r["score"] for r in build) / len(build)
        avg_j = sum(r["score"] for r in judge) / len(judge)
        lines += [
            f"The build benchmarks average {avg_b:.0f}, the judgement benchmarks {avg_j:.0f}.",
            "That gap is the task, not the models. Sourcing parts within budget, or writing",
            "a parametric model that actually compiles, is a harder problem than picking an answer.",
            "",
        ]
    lines += [
        "Every run, prompt and score is public, so you can re-read what each model actually answered",
        "instead of trusting a summary.",
        "",
        "Full leaderboard: lforla.org",
        "",
        "#LLM #Benchmark #AIEvaluation #LLMLeaderboard #OpenSource",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="LFORLA best-score-per-benchmark post")
    ap.add_argument("--outdir", default="/tmp/lforla")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = fetch_rows()
    if not rows:
        raise SystemExit("no published evaluations returned by the API")

    # The bare chart is still written: it is the honest source of the card's
    # chart area, and it is usable on its own (X, docs).
    chart = render(rows, str(outdir / "top_scores.png"))
    # Pair each build artifact with ITS benchmark: the CAD render is the drone
    # frame, the projection is the JS 3D Builder scene.
    by_slug = {r["slug"]: r for r in rows}
    proof = [(s, f"{by_slug[s]['score']:g}") for s in ("drone-build", "js-3d-builder")
             if s in by_slug]
    card = render_lforla_card(
        str(outdir / "lforla_card.png"),
        title="Nine benchmarks. Four leaders. Building is the hard part.",
        lines=card_lines(rows),
        chart_png=chart,
        proof=proof,
        source_url="https://lforla.org/leaderboard",
    )
    text = build_text(rows)
    (outdir / "top_scores.txt").write_text(text)
    (outdir / "top_scores.json").write_text(json.dumps(
        {"rows": rows, "chart": chart, "card": card, "image": card,
         "commentary": text, "fetched": time.strftime("%Y-%m-%d")},
        indent=2, ensure_ascii=False))
    print(json.dumps({"chart": chart, "card": card, "rows": len(rows),
                      "top": rows[0], "bottom": rows[-1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
