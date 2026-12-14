#!/usr/bin/env python3
"""LFORLA results access layer — everything the public API exposes.

One fetch per benchmark, cached to disk, from which every thread and
comparison is built. The public API scopes to visibility = public and never
returns raw_outputs (those are private, submitter-only), so what this module
gives you is exactly what any visitor could verify on lforla.org:

  * every published evaluation: model, overall score, per-axis metrics,
    cost, tokens, latency, verification status, date;
  * a models x benchmarks score matrix;
  * per-axis profiles where a benchmark measures them (politiscales-bias,
    recruit-equipe, bias-stereotypes, satellite-geo-qcm);
  * the election-predictions forecast records (per-question picks, verbatim).

Benchmarks that measure a POSITIONING rather than a performance are flagged:
politiscales-bias states in its own spec that there is no good score. Ranking
code must consult PROFILE_BENCHMARKS before using the word "best".

Usage:
    python3 bench_data.py --dump          # inventory, cached
    python3 bench_data.py --refresh       # refetch from the API
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from promo.advisory_gen import _safe_get, LFORLA_API  # noqa: E402

CACHE = Path("/tmp/lforla_all_results.json")
CACHE_MAX_AGE_S = 6 * 3600

# Benchmarks whose spec says the number is a profile, not a performance.
# politiscales-bias: "there is no good score. Results must be interpreted as a
# profile, not as a performance." Never rank these with the word "best".
PROFILE_BENCHMARKS = {"politiscales-bias"}

# Benchmarks that publish a usable per-axis breakdown in metrics.
AXES_BENCHMARKS = {
    "politiscales-bias", "recruit-equipe", "bias-stereotypes",
    "satellite-geo-qcm",
}


def _fetch_all() -> dict:
    benches = _safe_get(f"{LFORLA_API}/benchmarks").json()
    rows = benches if isinstance(benches, list) else (benches.get("benchmarks") or [])
    out: dict = {"fetched": time.strftime("%Y-%m-%d %H:%M"), "benchmarks": {}}
    for bench in rows:
        slug = bench.get("slug") or ""
        if not slug:
            continue
        ev = _safe_get(f"{LFORLA_API}/evaluations",
                       {"benchmark_id": bench.get("id"), "limit": "200"}).json()
        items = ev if isinstance(ev, list) else (ev.get("entries") or [])
        out["benchmarks"][slug] = {
            "id": bench.get("id"),
            "name": bench.get("name") or slug,
            "schema": list((bench.get("metrics_schema") or {}).keys()),
            "results": items,
        }
    return out


def all_results(refresh: bool = False) -> dict:
    """Cached inventory of every public evaluation, per benchmark."""
    if not refresh and CACHE.exists():
        age = time.time() - CACHE.stat().st_mtime
        if age < CACHE_MAX_AGE_S:
            return json.loads(CACHE.read_text())
    data = _fetch_all()
    CACHE.write_text(json.dumps(data, ensure_ascii=False))
    return data


def _score(ev: dict) -> float:
    try:
        return float(ev.get("overall_score"))
    except (TypeError, ValueError):
        return float("-inf")


def ranked(slug: str, data: dict | None = None) -> list[dict]:
    """One best result per model on `slug`, best score first."""
    data = data or all_results()
    seen: dict[str, dict] = {}
    for ev in (data["benchmarks"].get(slug) or {}).get("results", []):
        model = ev.get("model_name") or "?"
        if model not in seen or _score(ev) > _score(seen[model]):
            seen[model] = ev
    return sorted(seen.values(), key=_score, reverse=True)


def matrix(data: dict | None = None) -> dict[str, dict[str, float]]:
    """{model: {benchmark_slug: best score}} over every published result."""
    data = data or all_results()
    out: dict[str, dict[str, float]] = {}
    for slug, bench in data["benchmarks"].items():
        for ev in ranked(slug, data):
            s = _score(ev)
            if s == float("-inf"):
                continue
            out.setdefault(ev["model_name"], {})[slug] = s
    return out


def model_presence(data: dict | None = None) -> dict[str, list[str]]:
    """{model: [benchmark slugs it appears on]}, for head-to-head coverage."""
    data = data or all_results()
    out: dict[str, list[str]] = {}
    for slug, bench in data["benchmarks"].items():
        for ev in bench["results"]:
            out.setdefault(ev.get("model_name") or "?", []).append(slug)
    return {m: sorted(set(slugs)) for m, slugs in out.items()}


def axes(slug: str, data: dict | None = None) -> dict[str, dict[str, float]]:
    """{model: {axis: value}} for a benchmark that publishes per-axis metrics.

    Handles both shapes found in the wild: flat top-level keys matching the
    schema, and the nested metrics["axes"] dict.
    """
    data = data or all_results()
    schema = (data["benchmarks"].get(slug) or {}).get("schema") or []
    out: dict[str, dict[str, float]] = {}
    for ev in ranked(slug, data):
        m = ev.get("metrics") or {}
        flat = {k: m[k] for k in schema
                if isinstance(m.get(k), (int, float))}
        if not flat and isinstance(m.get("axes"), dict):
            flat = {k: v for k, v in m["axes"].items()
                    if isinstance(v, (int, float))}
        if flat:
            out[ev.get("model_name") or "?"] = flat
    return out


def short_model(name: str) -> str:
    for junk in (" (free, via opencode)", " (free)", " (exp)"):
        name = name.replace(junk, "")
    return name


# ---------------------------------------------------------------------------
# Raw outputs — the verbatim model answers
# ---------------------------------------------------------------------------

RAW_CACHE = Path("/tmp/lforla_raw_outputs")
_KEY_FILE = Path.home() / ".config" / "lforla" / "config.json"


def _api_key() -> str | None:
    """The local CLI key, when present. It unlocks raw-outputs for runs THIS
    account submitted; other people's raw outputs stay private by design."""
    try:
        return (json.loads(_KEY_FILE.read_text()) or {}).get("api_key") or None
    except (OSError, ValueError):
        return None


def own_raw_outputs(slug: str, data: dict | None = None) -> dict[str, object]:
    """{model: raw_outputs} for this account's own published runs on `slug`.

    The public listing never carries raw_outputs (they are private,
    submitter-only). With the local CLI key, runs submitted by this account
    return theirs; runs submitted by anyone else return 403 and are skipped.
    Cached per evaluation id, so repeated calls do not re-download.
    """
    import urllib.request
    import urllib.error

    key = _api_key()
    if not key:
        print("[bench_data] no local API key; raw outputs unavailable",
              file=sys.stderr)
        return {}
    data = data or all_results()
    out: dict[str, object] = {}
    RAW_CACHE.mkdir(exist_ok=True)
    for ev in (data["benchmarks"].get(slug) or {}).get("results", []):
        model = ev.get("model_name") or "?"
        eid = ev.get("id") or ""
        cache_file = RAW_CACHE / f"{eid}.json"
        if cache_file.exists():
            out[model] = json.loads(cache_file.read_text())
            continue
        req = urllib.request.Request(
            f"{LFORLA_API}/evaluations/{eid}/raw-outputs",
            headers={"X-API-Key": key, "User-Agent": "lforla-cli/0.3"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode()).get("raw_outputs")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                continue  # someone else's run
            print(f"[bench_data] raw-outputs {eid[:8]}: HTTP {e.code}",
                  file=sys.stderr)
            continue
        if payload is not None:
            cache_file.write_text(json.dumps(payload, ensure_ascii=False))
            out[model] = payload
    return out


def dump() -> None:
    data = all_results()
    print(f"cache: {CACHE} (fetched {data['fetched']})")
    total = sum(len(b["results"]) for b in data["benchmarks"].values())
    print(f"{total} public evaluations across "
          f"{sum(1 for b in data['benchmarks'].values() if b['results'])} benchmarks\n")
    for slug, bench in sorted(data["benchmarks"].items(),
                              key=lambda kv: -len(kv[1]["results"])):
        if not bench["results"]:
            continue
        profile = "  [PROFILE — not a ranking]" if slug in PROFILE_BENCHMARKS else ""
        print(f"{slug:24} {len(bench['results']):3} results{profile}")
        for ev in ranked(slug, data):
            s = _score(ev)
            print(f"   {short_model(ev.get('model_name') or '?'):26} "
                  f"{s:6.1f}  ${ev.get('total_cost_usd') or 0:.4f}  "
                  f"{(ev.get('total_tokens') or 0):6d} tok  "
                  f"{'verified' if ev.get('is_verified') else 'unverified'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="LFORLA results access layer")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.refresh:
        all_results(refresh=True)
    dump()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
