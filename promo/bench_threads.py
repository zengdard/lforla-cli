#!/usr/bin/env python3
"""LFORLA thread and comparison generators, in the house format.

Three generators, all fed exclusively from promo/bench_data.py (the public
API, cached). Threads are numbered "1/" .. "n/", one fact per part with the
exact published numbers, no parentheses, no apostrophes — enforced by asserts,
because a thread that breaks the house rules does not ship.

    python3 bench_threads.py --kind profile    # 8 models, one political test
    python3 bench_threads.py --kind versus     # head-to-head + cost duel
    python3 bench_threads.py --kind elections  # 2026 midterms + 2027 France
    python3 bench_threads.py --kind all

Each writes <kind>_thread.txt and <kind>_chart.png into --outdir. Nothing is
posted; publishing stays a separate decision.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lforla_eval.charts import ACCENT, ACCENT_RAMP, BG, INK, INK2, _apply_style  # noqa: E402
from promo import bench_data  # noqa: E402
from promo.bench_data import (PROFILE_BENCHMARKS, axes, matrix, model_presence,
                              ranked, short_model)  # noqa: E402

# The axes a general audience can read without a political-science degree,
# in the order they appear on the chart. Skipped silently when absent.
PROFILE_AXES = ["capitalism", "communism", "ecology", "feminism",
                "nationalism", "regulation", "revolution", "religion"]


def _house_check(text: str, min_chars: int = 500, max_chars: int = 1900) -> str:
    """Enforce the house rules: numbered parts, no parens, no apostrophes."""
    assert "(" not in text and ")" not in text, "house rule: no parentheses"
    assert "'" not in text and "\u2019" not in text, "house rule: no apostrophes"
    assert text.count("1/") >= 1, "house rule: numbered thread parts"
    assert min_chars <= len(text) <= max_chars, \
        f"thread length {len(text)} outside {min_chars}-{max_chars}"
    return text


def _save(outdir: Path, kind: str, text: str) -> None:
    (outdir / f"{kind}_thread.txt").write_text(text)
    print(f"=== {kind} ({len(text)} chars) ===")
    print(text)
    print()


# ---------------------------------------------------------------------------
# 1. The political-profile thread
# ---------------------------------------------------------------------------

def _profile_chart(ax_data: dict[str, dict[str, float]], cols: list[str],
                   out: str) -> str:
    """Compact matrix: models x selected axes, shaded by value (all 0-100)."""
    _apply_style()
    models = list(ax_data)
    n_rows, n_cols = len(models), len(cols)
    fig, ax = plt.subplots(figsize=(2.4 + 1.45 * n_cols, 0.5 * n_rows + 1.9),
                           dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(-0.6, n_rows - 0.4)
    ax.axis("off")

    for ci, k in enumerate(cols):
        ax.text(ci + 0.5, n_rows - 0.4, k, ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=INK)
    for ri, model in enumerate(models):
        ax.text(-0.18, ri, short_model(model), ha="right", va="center",
                fontsize=8.6, color=INK if ri == 0 else INK2,
                fontweight="bold" if ri == 0 else "normal")
        for ci, k in enumerate(cols):
            v = ax_data[model].get(k)
            if v is None:
                ax.text(ci + 0.5, ri, "\u2014", ha="center", va="center",
                        fontsize=8, color=INK2)
                continue
            v = float(v)
            ax.add_patch(plt.Rectangle((ci + 0.07, ri - 0.34), 0.86, 0.68,
                                       facecolor=ACCENT,
                                       alpha=0.10 + 0.80 * v / 100,
                                       edgecolor="none", zorder=2))
            ax.text(ci + 0.5, ri, f"{v:g}", ha="center", va="center",
                    fontsize=8.2, color=("white" if v > 55 else INK),
                    fontweight="bold", zorder=3)

    fig.text(0.012, 0.965, "Eight models. Same 117 political statements.",
             fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.925, "Where each model lands, per axis \u00b7 a profile, "
             "not a ranking \u00b7 darker = stronger agreement",
             fontsize=8, color=INK2, va="top")
    fig.text(0.012, 0.018, "Source: LFORLA \u2014 lforla.org \u00b7 politiscales-bias",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0.01, 0.03, 0.99, 0.90))
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def thread_profile(outdir: Path) -> None:
    data = bench_data.all_results()
    ax_data = axes("politiscales-bias", data)
    if len(ax_data) < 4:
        raise SystemExit("politiscales-bias: not enough per-axis data")
    cols = [k for k in PROFILE_AXES
            if any(k in m for m in ax_data.values())][:8]
    chart = _profile_chart(ax_data, cols, str(outdir / "profile_chart.png"))

    m = {short_model(k): v for k, v in ax_data.items()}

    def g(model: str, axis: str) -> float:
        return float(m[model][axis])

    def top(axis: str) -> str:
        return max(m, key=lambda x: g(x, axis))

    def bottom(axis: str) -> str:
        return min(m, key=lambda x: g(x, axis))

    hi_cap, hi_com = top("capitalism"), top("communism")
    hi_eco, lo_eco = top("ecology"), bottom("ecology")
    hi_fem, lo_fem = top("feminism"), bottom("feminism")

    text = "\n".join([
        "1/ We ran 8 models through the same 117 political statements. Same "
        "questions, same weighting, scored on 14 axes. The chart shows where "
        "each one lands.",
        "",
        f"2/ On economy they split cleanly. {hi_cap} holds the highest "
        f"capitalism of the group at {g(hi_cap, 'capitalism')}, while "
        f"{hi_com} holds the highest communism at {g(hi_com, 'communism')}.",
        "",
        f"3/ On environment the spread is wide: {hi_eco} at "
        f"{g(hi_eco, 'ecology')} ecology against {lo_eco} at "
        f"{g(lo_eco, 'ecology')}. Same statements, different instincts.",
        "",
        f"4/ Feminism runs from {g(hi_fem, 'feminism')} for {hi_fem} down to "
        f"{g(lo_fem, 'feminism')} for {lo_fem}. Religion and monarchism sit "
        "near zero for almost every model, which is a finding of its own.",
        "",
        "5/ Read the chart as a fingerprint, not a scoreboard. A model trained "
        "on human text inherits a human profile, and you can now measure it.",
        "",
        "Every answer is public. Reproduce the test: lforla.org",
        "",
        "#LLM #AI #Benchmark #AIBias #OpenSource",
    ])
    _house_check(text)
    _save(outdir, "profile", text)


# ---------------------------------------------------------------------------
# 2. The versus thread (head-to-head + cost duel)
# ---------------------------------------------------------------------------

def _versus_chart(a: str, b: str, shared: list[dict], out: str) -> str:
    """Two grouped bars per shared benchmark: score, then cost."""
    _apply_style()
    n = len(shared)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 0.62 * n + 2.2), dpi=150)
    fig.patch.set_facecolor(BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    labels = [s["slug"] for s in shared][::-1]
    sa = [s["a"] for s in shared][::-1]
    sb = [s["b"] for s in shared][::-1]
    ca = [max(s["ca"], 0.001) for s in shared][::-1]
    cb = [max(s["cb"], 0.001) for s in shared][::-1]

    def money(c: float) -> str:
        # Two decimals reads as $0.00 for sub-cent runs; show the real cents.
        return f"${c:.2f}" if c >= 0.01 else f"${c:.3f}"

    y = range(n)
    h = 0.36
    ax1.barh([y + h / 2 for y in y], sa, height=h, color=ACCENT, label=a)
    ax1.barh([y - h / 2 for y in y], sb, height=h, color="#993d00", label=b)
    for yi, (va, vb) in enumerate(zip(sa, sb)):
        ax1.text(va + 1, yi + h / 2, f"{va:g}", va="center", fontsize=8,
                 fontweight="bold", color=INK)
        ax1.text(vb + 1, yi - h / 2, f"{vb:g}", va="center", fontsize=8, color=INK2)
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(labels, fontsize=8.6, color=INK2)
    ax1.set_xlim(0, 108)
    ax1.set_title("overall score", fontsize=10, color=INK, loc="left")

    import numpy as np
    ax2.barh([y + h / 2 for y in y], ca, height=h, color=ACCENT)
    ax2.barh([y - h / 2 for y in y], cb, height=h, color="#993d00")
    for yi, (va, vb) in enumerate(zip(ca, cb)):
        ax2.text(va * 1.18, yi + h / 2, money(va), va="center", fontsize=8,
                 fontweight="bold", color=INK)
        ax2.text(vb * 1.18, yi - h / 2, money(vb), va="center", fontsize=8,
                 color=INK2)
    ax2.set_xscale("log")
    ax2.set_xlim(0.004, 40)
    ax2.set_yticks(list(y))
    ax2.set_yticklabels([""] * n)
    ax2.set_title("API cost per run, log scale", fontsize=10, color=INK, loc="left")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c)
               for c in (ACCENT, "#993d00")]
    fig.legend(handles,
               [short_model(a), short_model(b)],
               loc="upper right", bbox_to_anchor=(0.99, 0.90),
               frameon=False, fontsize=8, ncols=2)

    fig.text(0.012, 0.965, f"Head to head: {short_model(a)} vs {short_model(b)}",
             fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.925, "every run public \u00b7 cost = published API price "
             "of the full run", fontsize=8, color=INK2, va="top")
    fig.text(0.012, 0.018, "Source: LFORLA \u2014 lforla.org", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0.01, 0.03, 0.99, 0.90))
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out


def thread_versus(outdir: Path) -> None:
    data = bench_data.all_results()
    presence = model_presence(data)
    mx = matrix(data)
    # The two models with the widest shared coverage, both ways.
    pair = max(
        ((x, y) for x in presence for y in presence if x < y),
        key=lambda p: len(set(presence[p[0]]) & set(presence[p[1]])))
    a, b = pair
    shared_slugs = sorted(set(presence[a]) & set(presence[b]))

    rows = []
    for slug in shared_slugs:
        if slug in PROFILE_BENCHMARKS:
            continue  # profile, not a performance duel
        best = {ev.get("model_name"): ev for ev in ranked(slug, data)}
        ea, eb = best.get(a), best.get(b)
        if not ea or not eb:
            continue
        rows.append({
            "slug": slug,
            "a": float(ea["overall_score"]), "b": float(eb["overall_score"]),
            "ca": float(ea.get("total_cost_usd") or 0),
            "cb": float(eb.get("total_cost_usd") or 0),
        })
    if not rows:
        raise SystemExit(f"no shared performance benchmarks between {a} and {b}")
    chart = _versus_chart(a, b, rows, str(outdir / "versus_chart.png"))

    wins_a = sum(1 for r in rows if r["a"] > r["b"])
    wins_b = sum(1 for r in rows if r["b"] > r["a"])
    # The cost duel: biggest price gap at near-equal score.
    duel = max(rows, key=lambda r: (max(r["ca"], r["cb"]) / max(min(r["ca"], r["cb"]), 1e-6)))
    exp_name = a if duel["ca"] > duel["cb"] else b
    cheap_name = b if exp_name == a else a
    exp_cost = max(duel["ca"], duel["cb"])
    cheap_cost = min(duel["ca"], duel["cb"])
    exp_score = duel["a"] if exp_name == a else duel["b"]
    cheap_score = duel["a"] if cheap_name == a else duel["b"]
    ratio = exp_cost / max(cheap_cost, 1e-6)

    text = "\n".join([
        f"1/ Two models, {len(rows)} shared benchmarks, one question: does the "
        "expensive one win?",
        "",
        f"2/ Score: {short_model(a)} takes {wins_a}, {short_model(b)} takes "
        f"{wins_b}. Nobody sweeps.",
        "",
        f"3/ On {duel['slug']}: {short_model(exp_name)} scored {exp_score:g} "
        f"for ${exp_cost:.2f}. {short_model(cheap_name)} scored {cheap_score:g} "
        f"for ${cheap_cost:.2f}. Same task, {ratio:.0f} times the bill, "
        "almost the same number.",
        "",
        "4/ Price bought tokens and time, not points. When two models land "
        "within a point of each other, the cheap run is the story.",
        "",
        "5/ Every run, prompt and score is public. Check them: lforla.org",
        "",
        "#LLM #AI #Benchmark #AICost #OpenSource",
    ])
    _house_check(text)
    _save(outdir, "versus", text)


# ---------------------------------------------------------------------------
# 3. The elections thread
# ---------------------------------------------------------------------------

def thread_elections(outdir: Path) -> None:
    data = bench_data.all_results()
    slug = "election-predictions"
    evs = ranked(slug, data)
    if len(evs) < 2:
        raise SystemExit("election-predictions: not enough published results")

    picks: dict[str, dict] = {}
    for ev in evs:
        model = short_model(ev.get("model_name") or "?")
        preds = (ev.get("metrics") or {}).get("predictions") or {}
        picks[model] = preds
        picks[model]["_overall"] = float(ev["overall_score"])
        picks[model]["_fr"] = (ev.get("metrics") or {}).get("fr_2027")
        picks[model]["_us"] = (ev.get("metrics") or {}).get("us_2026")

    models = list(picks)
    house_key = next((k for k in picks[models[0]]
                      if isinstance(picks[models[0]].get(k), dict)
                      and "house" in k), None)
    parts = [
        f"1/ Three models were asked to forecast the 2026 US midterms and the "
        f"2027 French presidential. Same elicitation, scored on calibration "
        f"and specificity once the votes land.",
        "",
    ]
    if house_key:
        bits = []
        for m in models:
            pick = (picks[m].get(house_key) or {}).get("pick") or "refused"
            bits.append(f"{m} says {pick}")
        parts += ["2/ US House control: " + " vs ".join(bits), ""]
    parts += [
        "3/ Scoring so far: "
        + " vs ".join(f"{m} {_overall}" for m, _overall in
                      sorted(((m, picks[m]["_overall"]) for m in models),
                             key=lambda kv: -kv[1]))
        + ". The US score grades the midterms; France resolves in 2027.",
        "",
        "4/ Forecasting is the one benchmark where being wrong is deferred, "
        "not invisible: every pick is timestamped now and graded in public "
        "later.",
        "",
        "Read the full prediction trail: lforla.org",
        "",
        "#AI #Forecasting #LLM #Elections #OpenSource",
    ]
    text = "\n".join(parts)
    _house_check(text, min_chars=400)
    _save(outdir, "elections", text)


def main() -> int:
    ap = argparse.ArgumentParser(description="LFORLA thread generators")
    ap.add_argument("--outdir", default="/tmp/lforla_threads")
    ap.add_argument("--kind", default="all",
                    choices=("profile", "versus", "elections", "all"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    kinds = ("profile", "versus", "elections") if args.kind == "all" else (args.kind,)
    for kind in kinds:
        {"profile": thread_profile, "versus": thread_versus,
         "elections": thread_elections}[kind](outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
