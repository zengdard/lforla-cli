#!/usr/bin/env python3
"""StationetRechar fuel bot v2 — multi-tweets, threads, charts.

Data: official open data "Prix des carburants en France - flux instantane v2"
(data.economie.gouv.fr, Opendatasoft API, refreshed ~every 10 min).

Slots (cron on the DietPi, all shareNow to the X account):
  morning 08h15 -> X thread (2 tweets): prix nationaux + station la moins
                  chere, puis carte des ruptures
  midday  12h30 -> 1 tweet + chart prix (moyennes + top/flop departements)
  evening 19h30 -> 1 tweet + carte: bilan de la journee, top/flop, evolution

Extras:
  - prices formatted with the euro sign (1,845 EUR/L)
  - cheapest station (nom de ville, code departement) with fresh price (<=7d)
  - price evolution vs the previous run, kept in fuel_history.json next to
    this script (survives /tmp cleanup)
  - hashtags + link to https://stationsetrecharge.com on every tweet
  - threads via Buffer metadata.twitter.thread (per-post assets)
  - redesigned shortage map (header band, gradient legend, rates in the
    top-3 callout)

Usage:
  python3 fuel_bot.py --slot morning --outdir /tmp/fuel [--dry] [--now]
  python3 fuel_bot.py --dry                (morning by default)

Credentials: BUFFER_TOKEN, BUFFER_CHANNEL_STATIONET in
~/.brigade/workspace/.credentials
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

API = ("https://data.economie.gouv.fr/api/explore/v2.1/catalog/datasets/"
       "prix-des-carburants-en-france-flux-instantane-v2/records")
LITTERBOX = "https://litterbox.catbox.moe/resources/internals/api.php"
GEOJSON = ("https://raw.githubusercontent.com/gregoiredavid/france-geojson/"
           "master/departements-version-simplifiee.geojson")
CREDS = Path(os.path.expanduser("~/.brigade/workspace/.credentials"))
CACHE = Path("/tmp/fr_departements.geojson")
HISTORY = Path(__file__).resolve().parent / "fuel_history.json"
SITE = "https://stationsetrecharge.com"

BG, INK, INK2, ACCENT = "#ffffff", "#111111", "#444444", "#ff6600"
GOOD = "#1f9d63"
FUELS = {"gazole": "Gazole", "sp98": "SP98", "sp95": "SP95", "e10": "E10"}
FUEL_ORDER = ["gazole", "sp95", "sp98", "e10"]
HASHTAGS_MORNING = "#Carburants #Essence #Prixdscarburants #Gazole"
HASHTAGS_MAP = "#Penurie #Carburants #Essence"
HASHTAGS_EVOL = "#Carburants #Essence #Gazole #Energie"
DEP_NAMES: dict[str, str] = {}


def creds() -> dict:
    out = {}
    if CREDS.exists():
        for line in CREDS.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip()
    return out


def ods(params: dict) -> list[dict]:
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "stationetrechar-bot"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)["results"]


def eur(v: float, unit: str = " €/L") -> str:
    return f"{v:.3f}".replace(".", ",") + unit


def cents(delta: float) -> str:
    arrow = "▼" if delta < 0 else ("▲" if delta > 0 else "≈")
    return f"{arrow}{abs(delta) * 100:.1f}c"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def fetch_stats() -> dict:
    s: dict = {}
    rows = ods({"select": ",".join(f"avg({f}_prix) as {f}" for f in FUELS),
                "limit": 1})
    s["national"] = {f: round(v, 3) for f, v in rows[0].items() if v is not None}

    s["dept"] = {}
    for f in FUELS:
        rows = ods({"select": "code_departement as dep,avg(" + f + "_prix) as moy",
                    "group_by": "code_departement",
                    "where": f + "_prix IS NOT NULL",
                    "order_by": "moy DESC", "limit": 120})
        vals = [(r["dep"], round(r["moy"], 3)) for r in rows if r.get("dep")]
        vals.sort(key=lambda kv: -kv[1])  # DESC, NULL-safe (l'API classe mal les NULL)
        if len(vals) >= 2:
            s["dept"][f] = vals

    rows = ods({"select": "code_departement as dep,count(*) as n",
                "group_by": "code_departement",
                "where": "carburants_rupture_temporaire IS NOT NULL",
                "order_by": "n DESC", "limit": 120})
    s["ruptures"] = {r["dep"]: r["n"] for r in rows}

    rows = ods({"select": "code_departement as dep,count(*) as n",
                "group_by": "code_departement", "limit": 120})
    s["stations"] = {r["dep"]: r["n"] for r in rows}

    rows = ods({"select": "count(*) as n",
                "where": "carburants_rupture_temporaire IS NOT NULL", "limit": 1})
    s["rupture_total"] = rows[0]["n"]

    # cheapest station per fuel, price updated within the last 7 days
    fresh = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 7 * 86400))
    s["cheapest"] = {}
    for f in FUELS:
        rows = ods({"select": "ville,code_departement," + f + "_prix as prix",
                    "where": f"{f}_prix IS NOT NULL AND {f}_rupture_type IS NULL "
                             f"AND {f}_maj >= '{fresh}'",
                    "order_by": f + "_prix ASC", "limit": 1})
        if rows:
            s["cheapest"][f] = {"ville": rows[0]["ville"],
                                "dep": rows[0]["code_departement"],
                                "prix": round(rows[0]["prix"], 3)}
    return s


def load_history() -> dict:
    if HISTORY.exists():
        try:
            return json.loads(HISTORY.read_text())
        except Exception:
            pass
    return {"days": {}}


def save_history(s: dict, hist: dict) -> dict:
    """Store today's national averages; return per-fuel delta vs previous day."""
    today = time.strftime("%Y-%m-%d")
    prev = hist.get("last_day")
    deltas: dict[str, float] = {}
    if prev and prev != today and hist["days"].get(prev):
        for f, v in s["national"].items():
            p = hist["days"][prev].get(f)
            if p:
                deltas[f] = round(v - p, 4)
    hist["days"][today] = s["national"]
    hist["last_day"] = today
    hist["days"] = dict(sorted(hist["days"].items())[-30:])
    try:
        HISTORY.write_text(json.dumps(hist, indent=1))
    except OSError as e:
        print(f"[fuel] history not saved: {e}", file=sys.stderr)
    return deltas


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _style(fig, ax):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    fig.text(0.01, 0.012, "Source : prix-carburants.gouv.fr (flux instantané v2)",
             fontsize=7, color=INK2)
    fig.text(0.99, 0.012, SITE.replace("https://", ""), fontsize=7.5,
             color=ACCENT, ha="right", fontweight="bold")


def chart_prices(s: dict, out: str, deltas: dict | None = None) -> str:
    nat = s["national"]
    fig = plt.figure(figsize=(11, 5.6), dpi=150)
    ax_bg = fig.add_subplot(111)
    _style(fig, ax_bg)
    ax_bg.axis("off")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.5,
                          left=0.20, right=0.96, top=0.82, bottom=0.10)

    ax = fig.add_subplot(gs[0, 0])
    fuels = [f for f in FUEL_ORDER if f in nat]
    vals = [nat[f] for f in fuels]
    for y, (f, v) in enumerate(zip(fuels, vals)):
        ax.add_patch(FancyBboxPatch((0, y - 0.3), v, 0.6,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=ACCENT,
                                    alpha=1.0 - 0.16 * y, edgecolor="none", zorder=3))
        d = (deltas or {}).get(f)
        extra = f"  {cents(d)}" if d is not None else ""
        ax.text(v + 0.03, y, eur(v) + extra, va="center",
                fontsize=10, color=INK, fontweight="bold", zorder=4)
        ax.text(-0.03, y, FUELS[f], va="center", ha="right", fontsize=9, color=INK2, zorder=4)
    ax.set_xlim(0, max(vals) * 1.30)
    ax.set_ylim(-0.6, len(fuels) - 0.4)
    ax.axis("off")
    ax.set_title("Prix moyen national (€/L)", fontsize=11, fontweight="bold",
                 color=INK, loc="left", pad=10)

    ax = fig.add_subplot(gs[0, 1])
    f = "gazole" if "gazole" in s["dept"] else next(iter(s["dept"]))
    depts = s["dept"][f]
    top, flop = depts[:3], depts[-3:][::-1]
    rows = top + flop
    labels = [f"{d} {DEP_NAMES.get(d, '')[:22]}".strip() for d, _ in rows]
    values = [v for _, v in rows]
    lo = min(values)
    colors = [ACCENT] * 3 + [GOOD] * 3
    alphas = [1.0, 0.7, 0.45] * 2
    span = max(values) - lo or 0.1
    for y, (lab, v, c, a) in enumerate(zip(labels, values, colors, alphas)):
        w = (v - lo) / span * 3.0 + 0.6
        ax.add_patch(FancyBboxPatch((0, y - 0.3), w, 0.6,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=c, alpha=a, edgecolor="none", zorder=3))
        ax.text(-0.06, y, lab, va="center", ha="right", fontsize=8.5,
                color=INK if y in (0, 5) else INK2, zorder=4)
        ax.text(w + 0.05, y, eur(v), va="center", fontsize=8.5, color=INK, zorder=4)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.1, 4.6)
    ax.axis("off")
    ax.set_title(f"{FUELS[f]} — les + et les − chers (€/L)", fontsize=11,
                 fontweight="bold", color=INK, loc="left", pad=10)
    fig.suptitle(time.strftime("Carburants en France — %d %B %Y"),
                 fontsize=13, fontweight="bold", color=INK, x=0.02, ha="left", y=0.95)
    fig.savefig(out)
    plt.close(fig)
    return out


def chart_rupture(s: dict, out: str) -> str:
    if not CACHE.exists():
        req = urllib.request.Request(GEOJSON, headers={"User-Agent": "stationetrechar-bot"})
        with urllib.request.urlopen(req, timeout=120) as r:
            CACHE.write_bytes(r.read())
    geo = json.loads(CACHE.read_text())

    global DEP_NAMES
    cmap = LinearSegmentedColormap.from_list("sr", ["#fff7ef", "#ff8a3d", "#d6340f", "#6b1200"])
    SEA, NODATA = "#eef1f5", "#d4d8de"
    fig, ax = plt.subplots(figsize=(10, 9.4), dpi=150)
    fig.patch.set_facecolor(SEA)
    ax.set_facecolor(SEA)

    rates = {}
    for d, n in s["ruptures"].items():
        tot = s["stations"].get(d) or 1
        rates[d] = min(1.0, n / max(tot * 0.35, 1))
    vmax = max(rates.values(), default=0.0) or 1.0

    for feat in geo["features"]:
        code = feat["properties"]["code"]
        DEP_NAMES[code] = feat["properties"].get("nom", "")
        rings = []
        for poly in feat["geometry"]["coordinates"]:
            if feat["geometry"]["type"] == "Polygon":
                poly = [poly]
            for ring in poly:
                rings.append(([q[0] for q in ring], [q[1] for q in ring]))
        v = rates.get(code)
        for xs, ys in rings:  # ombre portee legere
            ax.fill([x + 0.14 for x in xs], [y - 0.14 for y in ys],
                    color="#9aa3ad", alpha=0.35, zorder=2, linewidth=0)
        for xs, ys in rings:
            if v is None:
                ax.fill(xs, ys, color=NODATA, zorder=3,
                        edgecolor="white", linewidth=0.7)
            else:
                ax.fill(xs, ys, color=cmap(v / vmax), zorder=3,
                        edgecolor="white", linewidth=0.7)
    ax.set_aspect(1.25)
    ax.axis("off")

    # --- bandeau titre ---
    band = FancyBboxPatch((0.012, 0.905), 0.976, 0.075, transform=fig.transFigure,
                          boxstyle="round,pad=0.004,rounding_size=0.012",
                          facecolor=ACCENT, edgecolor="none", zorder=6)
    fig.add_artist(band)
    fig.text(0.035, 0.9385, "Stations en rupture temporaire", fontsize=15,
             fontweight="bold", color="white", va="center", zorder=7)
    fig.text(0.965, 0.9385, f"{s['rupture_total']:,} stations".replace(",", " "),
             fontsize=14, fontweight="bold", color="white", ha="right", va="center", zorder=7)
    fig.text(0.035, 0.912, time.strftime("%d/%m/%Y — part des stations du département"),
             fontsize=8.5, color="#ffe3cf", va="center", zorder=7)

    # --- top 3 en chips ---
    top = sorted(s["ruptures"].items(), key=lambda kv: -kv[1])[:3]
    chip_w, gap, x0, y0 = 0.30, 0.018, 0.035, 0.838
    for i, (d, n) in enumerate(top):
        tot = s["stations"].get(d) or 1
        x = x0 + i * (chip_w + gap)
        chip = FancyBboxPatch((x, y0), chip_w, 0.052, transform=fig.transFigure,
                              boxstyle="round,pad=0.004,rounding_size=0.01",
                              facecolor="white", edgecolor=ACCENT, linewidth=1.0, zorder=6)
        fig.add_artist(chip)
        fig.text(x + 0.012, y0 + 0.034, f"{i + 1}. {DEP_NAMES.get(d, d)}"[:30],
                 fontsize=8.5, fontweight="bold", color=INK, va="center", zorder=7)
        fig.text(x + 0.012, y0 + 0.013,
                 f"{n} stations · {n / tot * 100:.0f} % du dép.",
                 fontsize=7.5, color=ACCENT, va="center", zorder=7)

    # --- legende cadre arrondi ---
    lax = fig.add_axes([0.045, 0.048, 0.28, 0.020])
    import numpy as _np
    lax.imshow(_np.linspace(0, 1, 256).reshape(1, -1), aspect="auto", cmap=cmap,
               extent=[0, 1, 0, 1])
    lax.set_yticks([])
    lax.set_xticks([0, 1])
    lax.set_xticklabels(["0 %", f"{min(vmax * 35, 35):.0f} %+"], fontsize=7.5, color=INK2)
    for sp in lax.spines.values():
        sp.set_visible(False)
    lax.tick_params(length=0)
    lax.set_zorder(7)
    frame = FancyBboxPatch((0.030, 0.030), 0.31, 0.062, transform=fig.transFigure,
                           boxstyle="round,pad=0.004,rounding_size=0.01",
                           facecolor="white", edgecolor="#d4d8de", linewidth=0.8, zorder=5)
    fig.add_artist(frame)
    fig.text(0.042, 0.080, "Part des stations en rupture", fontsize=7.5,
             color=INK2, va="center", zorder=6)

    fig.text(0.5, 0.012, "Source : prix-carburants.gouv.fr", fontsize=7,
             color=INK2, ha="center")
    fig.text(0.985, 0.012, SITE.replace("https://", ""), fontsize=8,
             color=ACCENT, ha="right", fontweight="bold")

    fig.savefig(out, facecolor=SEA)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Upload + Buffer
# ---------------------------------------------------------------------------

def litterbox_upload(path: str) -> str | None:
    boundary = "----srbot" + str(int(time.time()))
    with open(path, "rb") as f:
        data = f.read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"reqtype\"\r\n\r\n"
            f"fileupload\r\n--{boundary}\r\nContent-Disposition: form-data; "
            f"name=\"time\"\r\n\r\n72h\r\n--{boundary}\r\nContent-Disposition: "
            f"form-data; name=\"fileToUpload\"; filename=\"map.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    for attempt in range(3):
        try:
            req = urllib.request.Request(LITTERBOX, data=body, headers={
                "Content-Type": "multipart/form-data; boundary=" + boundary,
                "User-Agent": "stationetrechar-bot"}, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                url = r.read().decode().strip()
            break
        except Exception as e:
            print(f"[fuel] litterbox attempt {attempt + 1} failed: {e}", file=sys.stderr)
            url = ""
            time.sleep(5)
    u = urllib.parse.urlsplit(url)
    if u.scheme == "https" and u.hostname == "litterbox.catbox.moe":
        return url
    return None

CATBOX = "https://catbox.moe/user/api.php"       # permanent, direct URL
UGUU = "https://uguu.se/upload"                  # 48h, direct URL


def upload_catbox(path: str) -> str | None:
    """Fallback: catbox.moe (same family as Litterbox, permanent, direct URL)."""
    boundary = "----srbot" + str(int(time.time()))
    with open(path, "rb") as f:
        data = f.read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"reqtype\"\r\n\r\n"
            f"fileupload\r\n--{boundary}\r\nContent-Disposition: form-data; "
            f"name=\"fileToUpload\"; filename=\"image.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + data + \
        f"\r\n--{boundary}--\r\n".encode()
    try:
        req = urllib.request.Request(CATBOX, data=body, headers={
            "Content-Type": "multipart/form-data; boundary=" + boundary,
            "User-Agent": "stationetrechar-bot"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            url = r.read().decode().strip()
        u = urllib.parse.urlsplit(url)
        return url if u.scheme == "https" and u.hostname == "files.catbox.moe" else None
    except Exception as e:
        print(f"[fuel] fallback catbox failed: {e}", file=sys.stderr)
        return None


def upload_uguu(path: str) -> str | None:
    """Fallback: uguu.se (48h retention, direct URL)."""
    boundary = "----srbot" + str(int(time.time()))
    with open(path, "rb") as f:
        data = f.read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; "
            f"name=\"files[]\"; filename=\"image.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + data + \
        f"\r\n--{boundary}--\r\n".encode()
    try:
        req = urllib.request.Request(UGUU, data=body, headers={
            "Content-Type": "multipart/form-data; boundary=" + boundary,
            "User-Agent": "stationetrechar-bot"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            text = r.read().decode(errors="replace")
        m = re.search(r"https:\\/\\/d\.uguu\.se\\/[A-Za-z0-9]+\.png", text)
        url = m.group(0).replace("\\/", "/") if m else ""
        u = urllib.parse.urlsplit(url)
        return url if u.scheme == "https" and u.hostname == "d.uguu.se" else None
    except Exception as e:
        print(f"[fuel] fallback uguu failed: {e}", file=sys.stderr)
        return None


def upload_image(path: str) -> str | None:
    """Litterbox first (3 tries), then fallbacks. None = post without image."""
    url = litterbox_upload(path)
    if url:
        return url
    print("[fuel] litterbox down, trying fallbacks", file=sys.stderr)
    return upload_catbox(path) or upload_uguu(path)


def buffer_post(c: dict, channel: str, tweets: list[dict], now: bool) -> dict:
    """tweets: [{'text': str, 'image_url': str|None}, ...] — 1 item = single post,
    several = X thread via metadata.twitter.thread."""
    first = tweets[0]
    inp: dict = {"text": first["text"], "channelId": channel,
                 "schedulingType": "automatic",
                 "mode": "shareNow" if now else "addToQueue"}
    assets = ([{"image": {"url": first["image_url"]}}]
              if first.get("image_url") else None)
    if len(tweets) == 1:
        if assets:
            inp["assets"] = assets
    else:
        items = []
        for t in tweets:
            it: dict = {"text": t["text"]}
            if t.get("image_url"):
                it["assets"] = [{"image": {"url": t["image_url"]}}]
            items.append(it)
        inp["metadata"] = {"twitter": {"thread": items}}
    q = """mutation CreatePost($input: CreatePostInput!) {
      createPost(input: $input) {
        ... on PostActionSuccess { post { id text status } }
        ... on MutationError { message }
      }
    }"""
    body = json.dumps({"query": q, "variables": {"input": inp}}).encode()
    req = urllib.request.Request("https://api.buffer.com/graphql", data=body, headers={
        "Authorization": "Bearer " + c["BUFFER_TOKEN"],
        "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


# ---------------------------------------------------------------------------
# Tweets
# ---------------------------------------------------------------------------

def _national_lines(s: dict, deltas: dict | None) -> list[str]:
    lines = []
    for f in FUEL_ORDER:
        if f in s["national"]:
            d = (deltas or {}).get(f)
            extra = f" ({cents(d)})" if d is not None else ""
            lines.append(f"{FUELS[f]} {eur(s['national'][f])}{extra}")
    return lines


def _cheapest_line(s: dict, fuel: str = "gazole") -> str:
    st = s["cheapest"].get(fuel)
    if not st:
        return ""
    return (f"📍 Moins cher : {st['ville']} ({st['dep']}) — "
            f"{eur(st['prix'])}")


def _link_comment() -> str:
    """Posted as the last tweet of the thread = the comment under the post."""
    return f"🔗 Cartes, détails et station la moins chère : {SITE}"


def tweet_morning(s: dict, deltas: dict | None) -> list[dict]:
    t1 = time.strftime("⛽ Carburants du %d/%m\n") + "\n".join(_national_lines(s, deltas))
    cheap = _cheapest_line(s)
    if cheap:
        t1 += "\n" + cheap
    t1 += "\n" + HASHTAGS_MORNING
    n = s["rupture_total"]
    top = sorted(s["ruptures"].items(), key=lambda kv: -kv[1])[:3]
    top_s = " · ".join(f"{DEP_NAMES.get(d, d)} ({v})" for d, v in top) if top else "—"
    t2 = (f"🗺️ Pénuries : {n:,} stations en rupture temporaire\n".replace(",", " ") +
          f"Top : {top_s}\nCarte ci-dessous 👇\n{HASHTAGS_MAP}")
    return [{"text": t1[:279]}, {"text": t2[:279], "image": "ruptures"},
            {"text": _link_comment()}]


def tweet_midday(s: dict, deltas: dict | None) -> list[dict]:
    f = "gazole"
    dep = s.get("dept", {}).get(f)
    txt = time.strftime("🔁 Point de %Hh — %d/%m\n")
    txt += "\n".join(_national_lines(s, deltas))
    cheap = _cheapest_line(s, f)
    if cheap:
        txt += "\n" + cheap
    if dep:
        hi, lo = dep[0], dep[-1]
        txt += (f"\n{FUELS[f]} : de {eur(lo[1])} ({DEP_NAMES.get(lo[0], lo[0])}) "
                f"à {eur(hi[1])} ({DEP_NAMES.get(hi[0], hi[0])})")
    txt += "\n" + HASHTAGS_EVOL
    return [{"text": txt[:279], "image": "prix"}, {"text": _link_comment()}]


def tweet_evening(s: dict, deltas: dict | None) -> list[dict]:
    f = "gazole"
    dep = s.get("dept", {}).get(f)
    txt = time.strftime("🌙 Bilan carburants du %d/%m\n")
    g = s["national"].get(f)
    if g is not None:
        d = (deltas or {}).get(f)
        extra = f" ({cents(d)})" if d is not None else ""
        txt += f"{FUELS[f]} {eur(g)}{extra}\n"
    cheap = _cheapest_line(s, f)
    if cheap:
        txt += cheap + "\n"
    if dep:
        hi, lo = dep[0], dep[-1]
        txt += (f"Écart {FUELS[f]} : {eur(hi[1])} {DEP_NAMES.get(hi[0], hi[0])} vs "
                f"{eur(lo[1])} {DEP_NAMES.get(lo[0], lo[0])}\n")
    txt += (f"{s['rupture_total']:,} stations en rupture\n{HASHTAGS_EVOL}".replace(",", " "))
    return [{"text": txt[:279], "image": "ruptures"}, {"text": _link_comment()}]


SLOTS = {"morning": tweet_morning, "midday": tweet_midday, "evening": tweet_evening}


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/tmp/fuel")
    ap.add_argument("--slot", choices=list(SLOTS), default="morning")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--now", action="store_true")
    a = ap.parse_args()
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    s = fetch_stats()
    print("[fuel] stats ok:", json.dumps({"national": s["national"],
                                          "rupture_total": s["rupture_total"],
                                          "cheapest": s["cheapest"].get("gazole")},
                                         default=str, ensure_ascii=False))
    chart_rupture(s, str(outdir / "ruptures.png"))   # fills DEP_NAMES first
    hist = load_history()
    deltas = save_history(s, hist)
    chart_prices(s, str(outdir / "prix.png"), deltas)

    tweets = SLOTS[a.slot](s, deltas)
    for i, t in enumerate(tweets):
        print(f"[fuel] tweet {i + 1}/{len(tweets)} ({len(t['text'])} cars):\n{t['text']}\n")

    if a.dry:
        return 0
    c = creds()
    channel = c.get("BUFFER_CHANNEL_STATIONET", "")
    if not channel or "BUFFER_TOKEN" not in c:
        print("[fuel] Buffer creds/channel missing")
        return 1
    for t in tweets:
        if t.get("image"):
            path = str(outdir / (t["image"] + ".png"))
            t["image_url"] = upload_image(path)
            print(f"[fuel] image {t['image']}:", t["image_url"])  # None = post sans image
    res = buffer_post(c, channel, tweets, a.now)
    data = res.get("data", {}).get("createPost", {})
    if data and "post" in data:
        print("[fuel] Buffer OK id=" + str(data["post"].get("id")))
        return 0
    print("[fuel] Buffer FAILED:", res)
    return 1


if __name__ == "__main__":
    sys.exit(main())
