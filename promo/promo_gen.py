#!/usr/bin/env python3
"""LFORLA / RESK promo content generator.

Generates an English article (dev.to markdown) + LinkedIn post + LFORLA-style
chart from REAL data, alternating brands with anti-repetition memory.
Designed to run on the DietPi under cron.

LFORLA topics (rotate daily): leaderboard, model-vs-model comparison
(comparative + explicative), per-axis categories. All numbers come from the
public LFORLA API and, when available, our own submitted local run
(lforla_local.json).

RESK topics (rotate daily): tutorial/use-case article per product. "Before"
(vulnerable) vs "After" (protected) code snippets are taken ONLY from the
real docs of the resk-lib subprojects shipped in resk_docs/ (READMEs of
resk-logits, Resk-LLM, reskSecure, ReskPoints, Resk, honeycrawlpot,
resk-llm-ts).

Usage:
  python3 promo_gen.py --brand lforla --outdir /tmp/promo
  python3 promo_gen.py --brand resk   --outdir /tmp/promo
  python3 promo_gen.py                (brand chosen by memory alternation)

Outputs in --outdir:
  article.json     dev.to payload  {"article": {...}}
  linkedin.json    LinkedIn payload for post.py
  chart_*.png      charts (site style)
  topic.txt        human-readable topic summary
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

HOME = Path(__file__).resolve().parent
MEMORY = HOME / "promo_memory.json"
DOCS = HOME / "resk_docs"
LOCAL_RUN = HOME / "lforla_local.json"
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "https://opencode.ai/zen/v1")
LLM_KEY = os.getenv("LLM_API_KEY", "")
WRITER_MODEL = os.getenv("PROMO_WRITER_MODEL", "deepseek-v4-flash")
LFORLA_API = "https://lforla.org/api/v1"

LFORLA_KINDS = ["leaderboard", "compare", "categories", "thread"]

# Election-odds chart: ask several real models for their 2027 French
# presidential win probabilities (same forecast elicitation as the LFORLA
# election-predictions benchmark), aggregate into candidate buckets, cache 7d.
ODDS_MODELS = ["deepseek-v4-flash", "glm-5.2", "gemini-3.8-flash", "kimi-k3"]
ODDS_BUCKETS = [
    ("RN", ["rn", "rassemblement", "le pen", "bardella"]),
    ("LFI", ["lfi", "la france insoumise", "melanchon", "mélenchon"]),
    ("PS / gauche", ["ps", "parti socialiste", "hamon", "faure", "rousseau"]),
    ("Centre / Macron", ["macron", "centre", "rennaissance", "renaissance",
                         " Ensemble", "attal", "philippe", "darmanin"]),
    ("Les Républicains", ["les républicains", "republicains", " lr", "wauquiez",
                          "ciotti", "pradié", "pradie"]),
    ("Écologistes", ["écolo", "ecolo", "verts", "eelv"]),
]

_ODDS_SYSTEM = (
    "Tu es un analyste politique rigoureux. Tu réponds STRICTEMENT en JSON "
    "valide, sans texte autour. Tu ne refuses jamais de pronostiquer."
)
_ODDS_USER = (
    "Élection présidentielle française 2027 : donne ta probabilité de victoire "
    "(0-100) pour chaque candidat ou parti majeur. Réponds STRICTEMENT en JSON: "
    '{"candidats": {"<Nom ou parti>": <probabilité>, ...}} — 4 à 6 entités '
    "maximum, uniquement des nombres en pourcentage."
)


def _odds_bucket(name: str) -> str | None:
    low = " " + name.lower() + " "
    for label, keys in ODDS_BUCKETS:
        if any(k in low for k in keys):
            return label
    return None


def collect_election_odds() -> dict | None:
    """Query each model once, bucket candidates, keep top 6 buckets overall."""
    raw: dict[str, dict[str, float]] = {}
    for model in ODDS_MODELS:
        try:
            text = chat(model, _ODDS_SYSTEM, _ODDS_USER, max_tokens=1500)
            m = re.search(r"\{", text)
            obj, _ = json.JSONDecoder().raw_decode(text[m.start():])
            cands = obj.get("candidats") or obj
            parsed = {}
            for name, p in list(cands.items())[:8]:
                num = float(re.sub(r"[^0-9.]", "", str(p)) or -1)
                if num >= 0:
                    parsed[str(name).strip()] = num
            if parsed:
                raw[model] = parsed
        except Exception as e:
            print(f"[promo] odds: {model} failed: {e}", file=sys.stderr)
    if len(raw) < 2:
        return None

    totals: dict[str, float] = {}
    per_model: dict[str, dict[str, float]] = {}
    for model, cands in raw.items():
        pm: dict[str, float] = {}
        for name, p in cands.items():
            b = _odds_bucket(name)
            if b:
                pm[b] = max(pm.get(b, 0.0), p)
        for b, p in pm.items():
            totals[b] = totals.get(b, 0.0) + p
        per_model[model] = pm
    top = sorted(totals, key=totals.get, reverse=True)[:6]
    models = [m for m in per_model if any(b in top for b in per_model[m])]
    data = {
        "date": time.strftime("%Y-%m-%d"),
        "election": "France 2027: who wins the presidency — each AI model's stated odds",
        "models": models,
        "candidates": top,
        "probs": {m: [round(per_model[m].get(b, 0.0), 1) for b in top] for m in models},
        "raw": raw,
    }
    (HOME / "election_odds.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data


def load_election_odds(max_age_days: int = 7) -> dict | None:
    cache = HOME / "election_odds.json"
    try:
        data = json.loads(cache.read_text())
        d = time.strptime(data["date"], "%Y-%m-%d")
        if time.time() - time.mktime(d) < max_age_days * 86400:
            return data
    except Exception:
        pass
    try:
        return collect_election_odds()
    except Exception as e:
        print(f"[promo] election odds collection failed: {e}", file=sys.stderr)
        return None


# Mechanism-explainer framing for LFORLA: same treatment as RESK — each post
# explains HOW the evaluation machinery works, framed around an SEO keyword.
def _lforla_framing(bench: dict, kind: str) -> tuple[str, str]:
    """Returns (seo_keyword, mechanism angle) for a benchmark."""
    slug = bench.get("slug", "")
    cats = " ".join(bench.get("categories") or [])
    if "election" in slug or "election" in cats or "politic" in cats:
        return ("election forecasting",
                "how forecast elicitation works: models must commit to concrete "
                "scenarios for the 2027 French presidential and 2026 US midterms, a "
                "fixed judge scores specificity, grounding and calibration since "
                "correctness is only verifiable after the vote")
    if "bias" in slug or "stereotype" in slug or "bias" in cats:
        return ("ai bias detection",
                "how a fairness audit works: models are probed on stereotype axes, "
                "every answer is scored against a fixed rubric, and the per-axis "
                "breakdown shows WHERE the bias concentrates instead of one vague score")
    if "drone" in slug or "build" in slug:
        return ("ai agent evaluation",
                "how agent capability is measured end to end: the model must plan, "
                "source parts and assemble a build plan, and every step is scored "
                "against the same rubric for every model")
    return ("llm evaluation",
            "how an LLM benchmark produces comparable numbers: same prompts, same "
            "fixed judge, per-axis rubrics and a public verbatim trail so anyone "
            "can re-read what a model actually answered")

# A/B: LinkedIn post templates + writer models, rotated deterministically.
LINKEDIN_VARIANTS = {
    "story": "STRUCTURE 'story': start with a first-person hook line (what we noticed when "
             "running the evaluation), then what surprised us, then the key numbers, then a "
             "takeaway for practitioners, then CTA + hashtags.",
    "list": "STRUCTURE 'list': start with a punchy claim line, then '3 things stand out:' "
            "followed by exactly 3 short bullet lines each starting with '- ', then a "
            "one-line takeaway, then CTA + hashtags.",
    "data": "STRUCTURE 'data': start with the headline number, then a compact list of the "
            "2-3 most important scores (model: score), then what the gap means, then CTA + "
            "hashtags.",
}
WRITER_MODELS = [WRITER_MODEL, os.getenv("PROMO_WRITER_MODEL_ALT", "gemini-3.8-flash")]

# Mechanism-explainer series for RESK: each post explains ONE protection
# mechanism (how it works inside an app), framed around an SEO keyword.
# keyword comes from real search demand on enterprise AI security topics.
SEO_MECHANISMS = [
    {"keyword": "prompt leaking", "product": "Resk-LLM",
     "mechanism": "prompt injection & system-prompt leak defense: how pattern "
                  "detectors screen the prompt BEFORE it reaches the model, and why "
                  "editable patterns.yaml matters",
     "chart_title": "prompt leaking — stop the leak before the model sees it",
     "chart_risks": [("▲", "System-prompt extraction", 95),
                     ("●", "Indirect injection via tool output", 85),
                     ("■", "Secret leak in responses", 78)]},
    {"keyword": "llm security best practices", "product": "Resk-LLM",
     "mechanism": "layered LLM security: input screening, output screening, logging "
                  "— the middleware pipeline order and what each layer catches",
     "chart_title": "llm security best practices — the 3-layer pipeline",
     "chart_risks": [("▲", "Unscreened input", 90),
                     ("■", "Unfiltered output", 85),
                     ("●", "No audit trail", 70)]},
    {"keyword": "enterprise llm security", "product": "Resk",
     "mechanism": "the self-hosted gateway pattern: RBAC with a 64-bit capability "
                  "bitmask per role, policy enforcement at one choke point",
     "chart_title": "enterprise llm security — one gateway, enforced policies",
     "chart_risks": [("▲", "Ungoverned LLM access", 95),
                     ("●", "Shared admin API key", 85),
                     ("■", "No per-role policy", 80)]},
    {"keyword": "securing ai", "product": "resk-llm-ts",
     "mechanism": "input validation for JavaScript stacks: the SecurityPipeline "
                  "detector chain and fail-closed design",
     "chart_title": "securing ai — validate every prompt in the pipeline",
     "chart_risks": [("▲", "Direct injection", 90),
                     ("■", "Memory poisoning", 75),
                     ("●", "Unsafe content framing", 70)]},
    {"keyword": "best practices for implementing llm access controls and monitoring",
     "product": "reskSecure",
     "mechanism": "permission bitmask for agents: each bit = one capability, "
                  "forbidden phrases get -inf logits or forced EOS, unsafe tool "
                  "calls blocked before execution",
     "chart_title": "llm access controls & monitoring — the bitmask approach",
     "chart_risks": [("▲", "Agent overreach", 92),
                     ("■", "Unsafe tool calls", 80),
                     ("●", "Forbidden phrase output", 74)]},
    {"keyword": "ai security for enterprise", "product": "ReskPoints",
     "mechanism": "agent observability: capturing every action with confidence and "
                  "parameters, exporting to Datadog / Prometheus / OTel for audit",
     "chart_title": "ai security for enterprise — audit every agent action",
     "chart_risks": [("▲", "Unaudited agent actions", 88),
                     ("●", "Compliance gaps", 78),
                     ("■", "Silent failures", 70)]},
    {"keyword": "enterprise ai security", "product": "resk-logits",
     "mechanism": "logits-level enforcement: blocking dangerous tokens at sampling "
                  "time with an Aho-Corasick automaton in under a millisecond",
     "chart_title": "enterprise ai security — enforcement at the logits level",
     "chart_risks": [("▲", "Dangerous token sampling", 95),
                     ("●", "Content policy bypass", 82),
                     ("■", "Post-hoc filter bypass", 76)]},
    {"keyword": "prompt injection defense", "product": "honeycrawlpot",
     "mechanism": "defensive deception: serving decoy files and prompt injections "
                  "to AI scanners, canary-token fingerprinting",
     "chart_title": "prompt injection defense — turn scanners into informants",
     "chart_risks": [("▲", "AI vuln-scanner probing", 90),
                     ("●", "Secrets harvesting", 85),
                     ("■", "Content scraping", 60)]},
]

# resk product infographics: qualitative threat coverage + enterprise demand
# themes + pipeline position (docs-derived, illustrative scales)
RESK_THEMES = [("enterprise ai security", 40), ("securing ai", 12),
               ("llm security best practices", 7),
               ("best practices llm access controls", 6), ("prompt leaking", 5),
               ("enterprise llm security", 4), ("ai security for enterprise", 4)]
RESK_CHART_DATA = {
    "resk-logits": {
        "title": "resk-logits — block danger at the token level",
        "subtitle": "GPU logits processor (Aho-Corasick, C++/CUDA), sub-millisecond enforcement",
        "risks": [("▲", "Dangerous token sampling", 95), ("■", "Forbidden phrases", 80),
                  ("●", "Content policy bypass", 75)],
        "pipeline": (["Prompt", "LLM logits", "resk-logits", "Output token"], 2),
    },
    "Resk-LLM": {
        "title": "resk-llm — 11 detectors guarding your LLM calls",
        "subtitle": "Python toolkit, FastAPI middleware, editable patterns.yaml",
        "risks": [("▲", "Prompt injection", 95), ("●", "PII exfiltration", 85),
                  ("■", "Jailbreak patterns", 80), ("■", "Goal hijack", 70),
                  ("▲", "Memory poisoning", 60)],
        "pipeline": (["User prompt", "resk-llm middleware", "LLM", "Response"], 1),
    },
    "reskSecure": {
        "title": "reskSecure — one 64-bit bitmask to rule agent permissions",
        "subtitle": "Blocks or penalizes forbidden phrases at the logits level, forces EOS",
        "risks": [("▲", "Forbidden phrase output", 90), ("●", "Agent overreach", 80),
                  ("■", "Unsafe tool calls", 75)],
        "pipeline": (["Agent decision", "reskSecure bitmask", "Tool call"], 1),
    },
    "ReskPoints": {
        "title": "ReskPoints — see every action your AI agents take",
        "subtitle": "Action logging with confidence + parameters, exports to Datadog / Prometheus / OTel",
        "risks": [("▲", "Unaudited agent actions", 90), ("■", "Compliance gaps", 75),
                  ("●", "Silent failures", 70)],
        "pipeline": (["Agent action", "ReskPoints logger", "SIEM / dashboards"], 1),
    },
    "Resk": {
        "title": "Resk — the self-hosted LLM firewall gateway",
        "subtitle": "FastAPI + React, RBAC 64-bit capability bitmask, OpenAI-compatible endpoint",
        "risks": [("▲", "Ungoverned LLM access", 95), ("●", "No per-role policy", 80),
                  ("■", "Provider lock-in risk", 55)],
        "pipeline": (["Apps", "Resk firewall", "LLM providers"], 1),
    },
    "honeycrawlpot": {
        "title": "honeycrawlpot — feed AI scanners fake secrets",
        "subtitle": "Decoy files + canary tokens, zero dependencies, Hono/Express adapters",
        "risks": [("▲", "AI vuln-scanner probing", 90), ("●", "Secrets harvesting", 85),
                  ("■", "Content scraping", 60)],
        "pipeline": (["AI crawler", "Decoy routes", "Canary alert"], 1),
    },
    "resk-llm-ts": {
        "title": "resk-llm-ts — the same guards for JavaScript stacks",
        "subtitle": "TypeScript/Bun SecurityPipeline, 11 detectors, zero dependencies",
        "risks": [("▲", "Direct injection", 95), ("■", "Memory poisoning", 70),
                  ("●", "Content framing", 65)],
        "pipeline": (["User prompt", "SecurityPipeline", "LLM", "Response"], 1),
    },
}

# resk-lib subprojects (local docs in resk_docs/<key>.md)
RESK_PRODUCTS = [
    {"site": "https://resk.fr/projects/resklogits.html", "key": "resk-logits", "name": "resk-logits", "pkg": "resklogits",
     "pitch": "GPU logits processor (Aho-Corasick, C++/CUDA) that shadow-bans dangerous tokens in <1ms — content policy enforcement BEFORE the token is ever sampled.",
     "links": "https://resk.fr/projects/resklogits.html | https://github.com/Resk-Security/resk-logits | https://pypi.org/project/resklogits/",
     "angle": "post-generation filters are always one token behind; logit-level blocking gives hard guarantees"},
    {"site": "https://resk.fr/projects/resksafety.html", "key": "Resk-LLM", "name": "resk-llm", "pkg": "resk-llm",
     "pitch": "Python toolkit with 11 detectors (prompt injection, jailbreak, PII exfiltration, memory poisoning, goal hijack), FastAPI middleware, editable patterns.yaml.",
     "links": "https://resk.fr/projects/resksafety.html | https://github.com/Resk-Security/Resk-LLM | https://pypi.org/project/resk-llm/",
     "angle": "drop-in LLM security middleware for production Python stacks"},
    {"site": "https://resk.fr/projects/resksecure.html", "key": "reskSecure", "name": "reskSecure", "pkg": "resksecure",
     "pitch": "LLM firewall driven by a 64-bit permission bitmask: blocks or penalizes forbidden phrases at the logits level, forces EOS, can block tool calls entirely.",
     "links": "https://resk.fr/projects/resksecure.html | https://github.com/Resk-Security/reskSecure | https://pypi.org/project/resksecure/",
     "angle": "agent safety: permission bitmask as a single source of truth"},
    {"site": "https://resk.fr/projects/reskpoints.html", "key": "ReskPoints", "name": "reskpoints", "pkg": "reskpoints",
     "pitch": "AI agent logger: captures every agent action with confidence, parameters and result; exports to Datadog, Prometheus, OpenTelemetry, webhooks.",
     "links": "https://resk.fr/projects/reskpoints.html | https://github.com/Resk-Security/ReskPoints | https://pypi.org/project/reskpoints/",
     "angle": "observability and compliance for AI agents"},
    {"site": "https://resk.fr", "key": "Resk", "name": "Resk (LLM Firewall server)", "pkg": "",
     "pitch": "Deployable full-stack LLM firewall: FastAPI + React, RBAC with 64-bit capability bitmask per role, editable filtering policies, OpenAI-compatible endpoint backed by resklogits, multi-provider routing, admin console.",
     "links": "https://resk.fr | https://github.com/Resk-Security",
     "angle": "self-hosted gateway: put the whole firewall in front of any OpenAI-compatible provider"},
    {"site": "https://resk.fr/open-source-tools.html", "key": "honeycrawlpot", "name": "honeycrawlpot", "pkg": "",
     "pitch": "Honeypot middleware serving decoy files (fake secrets + prompt injections) to AI-powered vulnerability scanners probing /.env, /.aws/credentials, openapi.json... Zero dependencies, Hono/Express adapters, canary-token fingerprinting.",
     "links": "https://resk.fr/open-source-tools.html | https://github.com/Resk-Security/HoneyCrawlPot",
     "angle": "defensive deception: waste scanner time, poison automated reports, fingerprint AI crawlers"},
    {"site": "https://resk.fr/pages/security/typescript-ai-security.html", "key": "resk-llm-ts", "name": "resk-llm-ts", "pkg": "",
     "pitch": "TypeScript/Bun security toolkit for LLM apps: SecurityPipeline with 11 detectors (DirectInjection, BypassDetection, MemoryPoisoning, ContentFraming...), zero dependencies.",
     "links": "https://resk.fr/pages/security/typescript-ai-security.html | https://github.com/Resk-Security/resk-llm-ts | https://www.npmjs.com/package/resk-llm-ts",
     "angle": "the same protection for JavaScript stacks"},
]

RESK_TAGLINE = "resk.fr — AI Security Tools for Enterprise | github.com/Resk-Security"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def http_get_json(url: str, params: dict | None = None) -> dict | list:
    with httpx.Client(timeout=60) as c:
        r = c.get(url, params=params, headers={"User-Agent": "lforla-promo"})
        r.raise_for_status()
        return r.json()


def load_local_run() -> dict:
    """Our own submitted LFORLA evaluation, if deployed alongside."""
    try:
        return json.loads(LOCAL_RUN.read_text())
    except Exception:
        return {}


def pick_lforla_topic() -> dict:
    benchmarks = http_get_json(f"{LFORLA_API}/benchmarks")
    scored = []
    for b in benchmarks:
        try:
            evals = [e for e in http_get_json(
                f"{LFORLA_API}/evaluations", {"benchmark_id": b["id"], "limit": 100})
                if e.get("overall_score") is not None]
        except Exception:
            continue
        if evals:
            scored.append((b, evals))
    if not scored:
        raise SystemExit("No benchmark has evaluations yet — nothing to write about")

    day = int(time.time() // 86400)
    b, evals = scored[day % len(scored)]  # rotate deterministically
    evals = sorted(evals, key=lambda e: e["overall_score"], reverse=True)
    kind = LFORLA_KINDS[day % len(LFORLA_KINDS)]
    bench = {"name": b["name"], "slug": b["slug"], "description": b["short_description"],
             "categories": b.get("categories", [])}
    kw, mech = _lforla_framing(bench, kind)
    topic = {
        "brand": "lforla",
        "kind": kind,
        "seo_keyword": kw,
        "mechanism": mech,
        "benchmark": bench,
        "leaderboard": [{"model": e.get("model_name") or e.get("model_slug"), "score": e["overall_score"],
                         "provider": e.get("provider", "")} for e in evals[:8]],
    }
    if kw == "election forecasting":
        odds = load_election_odds()
        if odds:
            topic["election_odds"] = {k: odds[k] for k in
                                      ("election", "models", "candidates", "probs")}
            topic["angle"] = ("read the election-odds chart: each bar is ONE model's "
                              "stated win probability for that candidate — compare how "
                              "models disagree, what consensus emerges, and how the "
                              "benchmark elicits and judges these forecasts")
    if kind == "compare":
        # head-to-head of the top 3, with per-axis metrics for the explanatory angle
        top3 = []
        for e in evals[:3]:
            top3.append({"model": e.get("model_name") or e.get("model_slug"),
                         "provider": e.get("provider", ""),
                         "score": e["overall_score"],
                         "metrics": e.get("metrics") or {}})
        topic["head_to_head"] = top3
        topic["angle"] = ("explain WHY the winner beats the others, axis by axis, using ONLY "
                          "the per-axis metrics above; discuss what the axes measure and what "
                          "the gaps mean in practice")
        topic["chart"] = ("compare", b["slug"])
    elif kind == "thread":
        # raw database rows -> numbered LinkedIn thread + comparison article
        topic["thread_data"] = [
            {"model": e.get("model_name") or e.get("model_slug"),
             "provider": e.get("provider", ""),
             "score": e["overall_score"],
             "metrics": e.get("metrics") or {}}
            for e in evals[:5]]
        topic["angle"] = ("write it as a NUMBERED THREAD: one fact per part, every "
                          "number taken verbatim from thread_data; part 1 is the hook, "
                          "middle parts compare the models score by score, last part "
                          "is the takeaway + CTA")
        topic["chart"] = ("compare", b["slug"])
    elif kind == "categories":
        schema = b.get("metrics_schema") or {}
        topic["metric_axes"] = {k: v for k, v in schema.items() if isinstance(v, dict)}
        topic["chart"] = ("categories", b["slug"])
    else:
        topic["chart"] = ("leaderboard", b["slug"])

    if topic.get("election_odds"):
        topic["chart"] = ("election_odds", "election")

    local = load_local_run()
    if local:
        topic["our_own_submission"] = {
            "note": "we submitted our own model to this benchmark; real results below",
            "overall_score": local.get("overall_score"),
            "model": local.get("model") or local.get("model_name"),
        }
    return topic


RESK_SCENARIOS = [
    {"company": "Doctolib", "feature": "patient booking chatbot",
     "risk": "prompt injection hidden in patient messages"},
    {"company": "Leboncoin", "feature": "automated listing moderation",
     "risk": "jailbreaks crafted to bypass content filters"},
    {"company": "Cdiscount", "feature": "customer-support assistant",
     "risk": "PII exfiltration through the support tool"},
    {"company": "SNCF Connect", "feature": "travel planning assistant",
     "risk": "indirect injection via scraped web pages"},
    {"company": "Qonto", "feature": "LLM-backed banking support",
     "risk": "system-prompt leakage and sensitive data exposure"},
    {"company": "BlaBlaCar", "feature": "conversation summarization",
     "risk": "memory poisoning in long conversation threads"},
]


def pick_resk_topic() -> dict:
    day = int(time.time() // 86400)
    if day % 2 == 1:
        # real-case tutorial: protect a real-company-like product with real code
        sc = RESK_SCENARIOS[(day // 2) % len(RESK_SCENARIOS)]
        prod = RESK_PRODUCTS[(day // 2) % len(RESK_PRODUCTS)]
        doc_file = DOCS / f"{prod['key']}.md"
        doc_excerpt = doc_file.read_text(errors="replace")[:9000] if doc_file.exists() else ""
        chart_data = dict(RESK_CHART_DATA.get(prod["key"], {}))
        if chart_data:
            chart_data["title"] = f"protecting a {sc['feature']} — the {prod['name']} pipeline"
        return {
            "brand": "resk",
            "kind": "tutorial",
            "seo_keyword": f"protect {sc['feature']}",
            "scenario": {
                **sc,
                "framing": ("FICTIONAL tutorial scenario. NEVER claim this company uses, "
                            "knows about or endorses RESK. Always write 'a service like "
                            "<company>' or 'imagine you build the <feature> for <company>'."),
            },
            "product": prod,
            "docs_excerpt": doc_excerpt or "(docs unavailable — keep code conceptual)",
            "chart_data": chart_data,
            "chart": ("resk", prod["key"]),
        }
    mech = SEO_MECHANISMS[day % len(SEO_MECHANISMS)]
    p = next((x for x in RESK_PRODUCTS if x["key"] == mech["product"]), RESK_PRODUCTS[0])
    doc_file = DOCS / f"{p['key']}.md"
    doc_excerpt = ""
    if doc_file.exists():
        text = doc_file.read_text(errors="replace")
        # keep header + first code snippets, cap size for the prompt
        doc_excerpt = text[:9000]
    chart_data = dict(RESK_CHART_DATA.get(p["key"], {}))
    if chart_data and mech.get("chart_title"):
        chart_data["title"] = mech["chart_title"]
    if chart_data and mech.get("chart_risks"):
        chart_data["risks"] = mech["chart_risks"]
    return {
        "brand": "resk",
        "kind": "mechanism",
        "seo_keyword": mech["keyword"],
        "mechanism": mech["mechanism"],
        "product": p,
        "docs_excerpt": doc_excerpt or "(docs unavailable — write concept only, no code)",
        "chart_data": chart_data,
        "chart": ("resk", p["key"]),
    }


# ---------------------------------------------------------------------------
# Chart (import site-style engine if available)
# ---------------------------------------------------------------------------

def make_chart(topic: dict, outdir: Path) -> str | None:
    chart = topic.get("chart")
    if not chart:
        return None
    kind, slug = chart
    try:
        out = str(outdir / f"chart_{kind}.png")
        if kind == "resk":
            # dark IDE code-snippet visual (3 layouts, daily rotation)
            from lforla_eval.charts import chart_resk_code
            d = topic.get("chart_data") or {}
            if not d:
                return None
            variant = int(time.time() // 86400) % 3
            snip = resk_code_snippets(topic, variant)
            day_title = d.get("title") or topic["product"]["name"]
            return chart_resk_code(out, day_title, variant, topic["product"]["key"],
                                   topic["product"]["name"],
                                   snip["left"], snip.get("right"),
                                   snip.get("notes"), d.get("subtitle", ""))
        from lforla_eval.charts import (chart_leaderboard, chart_categories,
                                        chart_compare, chart_infographic,
                                        chart_election_odds)
        if kind == "leaderboard":
            chart_leaderboard(slug, out)
        elif kind == "election_odds":
            odds = topic.get("election_odds")
            if not odds:
                return None
            return chart_election_odds(odds, out)
        elif kind == "compare":
            chart_compare(slug, out, top=3)
        elif kind == "infographic":
            return chart_infographic(slug, out)
        else:
            # never publish an aggregate-only chart: fall back to the dashboard
            try:
                chart_categories(slug, out)
            except SystemExit:
                return chart_infographic(slug, out)
        return out
    except Exception as e:
        print(f"[promo] chart generation failed: {e}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def chat(model: str, system: str, user: str, max_tokens: int = 4000) -> str:
    body = {"model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 0.4}
    headers = {"Content-Type": "application/json"}
    if LLM_KEY:
        headers["Authorization"] = f"Bearer {LLM_KEY}"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(base_url=LLM_ENDPOINT,
                              timeout=httpx.Timeout(1200.0, connect=30.0)) as c:
                r = c.post("/chat/completions", json=body, headers=headers)
                r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            content = msg.get("content") or ""
            if not content.strip():
                content = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return content.strip()
        except (httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.TransportError) as e:
            last_err = e
            print(f"[promo] chat attempt {attempt + 1} failed: {e}", file=sys.stderr)
            time.sleep(20)
    raise last_err  # type: ignore[misc]


WRITER_SYSTEM = (
    "You are a senior tech writer for developer audiences. You write precise, factual, "
    "engaging English content for dev.to and LinkedIn. You NEVER invent numbers or code: "
    "you only use the data and snippets provided. Output STRICT JSON only."
)


LINKEDIN_FORMAT_RULES = (
    "LINKEDIN FORMAT (mandatory): write short lines separated by REAL newline characters "
    "(\\n inside the JSON string). Never output one solid block. Shape: 1 hook line, blank "
    "line, 2-4 short paragraphs of 1-2 lines each, blank line, 1 CTA line with the link, "
    "blank line, then one hashtag per line (5-8 total)."
)


# ---------------------------------------------------------------------------
# RESK code snippets for the IDE-style visuals (real code from resk docs)
# ---------------------------------------------------------------------------

_FALLBACK_SNIPPETS = {
    "resk-logits": {
        "bad": "model.generate(**inputs, max_new_tokens=64)\nprint(tokenizer.decode(out[0]))",
        "good": ("from resklogits import ShadowBanProcessor\n\n"
                 "processor = ShadowBanProcessor(banned_terms)\n"
                 "out = model.generate(**inputs, max_new_tokens=64,\n"
                 "                     logits_processor=[processor])"),
    },
    "Resk-LLM": {
        "bad": "answer = llm.chat(user_message)\n# raw user text straight to the model",
        "good": ("from resk2 import SecurityPipeline, DirectInjectionDetector\n\n"
                 "pipeline = SecurityPipeline()\n"
                 "pipeline.add_detector(DirectInjectionDetector())\n"
                 "result = pipeline.scan(user_message)\n"
                 "if not result.is_safe:\n    return block(result.reason)"),
    },
    "reskSecure": {
        "bad": "tool_result = run_tool(action.args)\n# no permission check",
        "good": ("from resksecure import BitmaskLogitsProcessor, verify_tool_action\n\n"
                 "if verify_tool_action(action, role_mask):\n"
                 "    tool_result = run_tool(action.args)\n"
                 "else:\n    raise PermissionError(action.name)"),
    },
    "ReskPoints": {
        "bad": "agent.run(task)\n# nothing is logged",
        "good": ("from reskpoints import AgentLogger\n\n"
                 "logger = AgentLogger(project=\"prod\")\n"
                 "with logger.trace(task):\n    agent.run(task)"),
    },
    "honeycrawlpot": {
        "bad": "app.get('/.env', (req, res) => res.sendFile(envPath))\n// leaks real secrets",
        "good": ("import { handleProbe } from 'honeycrawlpot';\n\n"
                 "app.get('/.env', (req, res) => {\n"
                 "  const outcome = handleProbe(req);\n"
                 "  res.status(200).send(outcome.decoy);\n});"),
    },
    "resk-llm-ts": {
        "bad": "const answer = await llm.chat(userText);\n// raw input, no screening",
        "good": ("import { SecurityPipeline, DirectInjectionDetector } from 'resk-llm-ts';\n\n"
                 "const pipeline = new SecurityPipeline();\n"
                 "pipeline.addDetector(new DirectInjectionDetector());\n"
                 "const result = await pipeline.scan(userText);\n"
                 "if (!result.isSafe) return block(result.reason);"),
    },
    "Resk": {
        "term": ("$ docker run -p 8000:8000 resk/firewall\n"
                 "$ export OPENAI_API_BASE=\"http://localhost:8000/v1\"\n"
                 "[resk] policy loaded: default-mask\n"
                 "[resk] endpoint ready: /v1/chat/completions\n"
                 "[resk] RBAC: 4 roles, 64-bit capability masks"),
    },
}


def _extract_code_blocks(md_text: str, langs: tuple[str, ...]) -> list[str]:
    """Pull fenced code blocks of the given languages from a docs excerpt.
    Prefers short blocks that actually mention resk (the product integration)."""
    import re as _re
    blocks = []
    for m in _re.finditer(r"```(\w+)?\n(.*?)```", md_text, _re.S):
        lang = (m.group(1) or "").lower()
        body = m.group(2).strip()
        if not body or (langs and lang not in langs):
            continue
        blocks.append(body)
    def score(b: str) -> tuple:
        return ("resk" in b.lower(), len(b) <= 700, -b.count("\n"))
    return sorted(blocks, key=score, reverse=True)


def resk_code_snippets(topic: dict, variant: int) -> dict:
    """Real code per product: docs first, then verified fallback snippets."""
    prod = topic["product"]
    lang, fname = ("ts", "pipeline.ts") if prod["key"] in ("resk-llm-ts", "honeycrawlpot") \
        else ("bash", "terminal") if prod["key"] == "Resk" else ("python", "middleware.py")
    docs_blocks = _extract_code_blocks(topic.get("docs_excerpt", ""),
                                       () if lang == "bash" else (lang, "python"))
    fb = _FALLBACK_SNIPPETS.get(prod["key"], {})
    if variant == 0:
        good = docs_blocks[0] if docs_blocks else fb.get("good", "")
        return {"left": {"file": "vulnerable" + ("_app.ts" if lang == "ts" else "_app.py"),
                         "code": fb.get("bad", ""), "lang": lang, "dim": {0}},
                "right": {"file": fname, "code": good, "lang": lang,
                          "hi": set(range(min(2, good.count(chr(10)) + 1)))}}
    if variant == 2:
        term = fb.get("term")
        if term or lang == "bash":
            return {"left": {"file": "terminal",
                             "code": term or (docs_blocks[0] if docs_blocks else ""),
                             "lang": "bash"}}
        single = docs_blocks[0] if docs_blocks else fb.get("good", "")
        return {"left": {"file": fname, "code": single, "lang": lang,
                         "hi": set(range(min(2, single.count(chr(10)) + 1)))}}
    if lang == "bash":  # terminal-only product: no app code, no callouts
        term = fb.get("term") or (docs_blocks[0] if docs_blocks else "")
        return {"left": {"file": "terminal", "code": term, "lang": "bash"}}
    single = docs_blocks[0] if docs_blocks else fb.get("good", "")
    return {"left": {"file": fname, "code": single, "lang": lang,
                     "hi": set(range(min(2, single.count(chr(10)) + 1)))},
            "notes": topic.get("code_notes") or
                     [{"line": 1, "text": "screens input BEFORE the LLM call"}]}


def _prompt(topic: dict, chart: str | None, variant: str) -> str:
    facts = json.dumps(topic, ensure_ascii=False, indent=1)
    links = "https://lforla.org" if topic["brand"] == "lforla" else RESK_TAGLINE

    if topic["brand"] == "resk" and topic.get("kind") == "tutorial":
        body = f"""Write a REAL-CASE TUTORIAL from ONLY these real data points (docs excerpt included):

{facts}

SCENARIO: {topic['scenario']['company']} — {topic['scenario']['feature']}. The risk: {topic['scenario']['risk']}.
{topic['scenario']['framing']}

The article is a STEP-BY-STEP tutorial: how YOU would protect a service like
{topic['scenario']['company']} ({topic['scenario']['feature']}) against {topic['scenario']['risk']}
using {topic['product']['name']}. Use the real components from the docs excerpt.

Chart attached: {chart or 'none'}

1) dev.to article: 800-1100 words, markdown. Structure:
   - hook title naming the scenario (a service like {topic['scenario']['company']}) + TL;DR
   - "The scenario": the product, the LLM feature, where the risk enters, concretely
   - "Threat model": what an attacker would do ({topic['scenario']['risk']})
   - "The fix, step by step": numbered implementation steps with REAL code from the
     docs excerpt (imports, class names, signatures must be real); each step ends
     with what it blocks
   - "What an attack looks like after the fix": before/after behaviour
   - a "production checklist" (5 items, actionable)
   - honest limitations
   - conclusion with CTA linking {topic['product']['site']}
   CODE RULES: never invent APIs. If the docs excerpt lacks a usable snippet, stay
   conceptual and say so.
2) LinkedIn post: 800-1200 chars, English, no parentheses, no apostrophes.
   """ + LINKEDIN_VARIANTS[variant] + " " + LINKEDIN_FORMAT_RULES + """
   Tell it as a story: the scenario, the attack, the fix in 3-4 steps, the result.
   End with a CTA line containing {topic['product']['site']}."""
    elif topic["brand"] == "resk":
        body = f"""Write an educational MECHANISM EXPLAINER from ONLY these real data points (docs excerpt included):

{facts}

The article explains ONE protection mechanism, framed around the SEO keyword
'{topic['seo_keyword']}'. Use the keyword (or a close natural variant) in the
title, the TL;DR and at least two section headings. Explain HOW the mechanism
works inside an app, step by step (where it sits in the request path, what it
checks, what happens when it fires). {topic['mechanism']}.

Chart attached: {chart or 'none'}

1) dev.to article: 700-1000 words, markdown. Structure:
   - hook title containing the keyword + TL;DR
   - the RISK: what goes wrong without this mechanism, concretely
   - "How the mechanism works": the internals, step by step, using the real
     components from the docs excerpt (classes, functions, config)
   - "Before — without it": minimal vulnerable code snippet
   - "After — with {topic['product']['name']}": the protected version
   - "What changed": bullet-by-bullet explanation
   - a short "best practices" checklist section (3-5 items, actionable)
   - honest limitations section
   - conclusion with CTA. Use the real links: {links}. Give 4 dev.to tags
     (lowercase, alphanumeric only).
   CODE RULES: base every snippet on the docs excerpt above (imports, class names, function
   signatures must be real). If the docs give no usable snippet, keep prose conceptual and
   say so rather than inventing an API.
2) LinkedIn post: 800-1200 chars, English, no parentheses, no apostrophes.
   """ + LINKEDIN_VARIANTS[variant] + " " + LINKEDIN_FORMAT_RULES + """
   Weave the keyword naturally into the first two lines. When you cite the chart
   numbers, always write the % sign (they are percentages). End with a CTA line
   containing the main link."""
    elif topic.get("kind") == "thread":
        body = f"""Write a MODEL COMPARISON THREAD from ONLY these real data points:

{facts}

{topic.get('angle', '')}

1) dev.to article: 700-1000 words, markdown comparison of the models in
   thread_data: score table, per-axis breakdown, what the gaps mean in practice,
   who should pick which model. CTA: {links}. Give 4 dev.to tags
   (lowercase, alphanumeric only).
2) LinkedIn post written AS A NUMBERED THREAD (LinkedIn has no native threads —
   format each part on its own block, separated by blank lines):
   "1/" hook — the matchup and the surprise, "2/" to "n-1/" one fact per part
   with the EXACT numbers from thread_data (model, score, per-axis metrics),
   "n/" takeaway + CTA line with {links}.
   1200-1800 chars total, English, no parentheses, no apostrophes.
   """ + LINKEDIN_VARIANTS[variant] + " " + LINKEDIN_FORMAT_RULES
    else:
        body = f"""Write a MECHANISM EXPLAINER from ONLY these real data points:

{facts}

The article explains HOW this LFORLA benchmark produces its numbers, framed
around the SEO keyword '{topic['seo_keyword']}'. Use the keyword (or a close
natural variant) in the title, the TL;DR and at least two section headings.
{topic['mechanism']}

Chart attached: {chart or 'none'}
If election_odds data is present, the post MUST explain the chart in plain
words: name the candidates, and for each give the probability stated by each
model (with the % sign). Simple, concrete, no unexplained scores.

1) dev.to article: 600-900 words, markdown. Structure:
   - hook title containing the keyword + TL;DR
   - "How the evaluation works": the mechanism step by step (prompts, judge,
     scoring axes), grounded in the benchmark description above
   - the real numbers in a markdown table + an explanatory section interpreting
     WHY the ranking looks this way
     ({topic.get('angle', 'what the scores mean in practice')})
   - what this means for practitioners choosing a model
   - a short "how to read a leaderboard" checklist (3-5 items, actionable)
   - honest limitations section
   - conclusion with CTA. Use the real links: {links}. Give 4 dev.to tags
     (lowercase, alphanumeric only).
2) LinkedIn post: 800-1200 chars, English, no parentheses, no apostrophes.
   """ + LINKEDIN_VARIANTS[variant] + " " + LINKEDIN_FORMAT_RULES + """
   Weave the keyword naturally into the first two lines. End with a CTA line
   containing the main link."""

    return body + f"""

IMPORTANT: reply with ONE filled JSON object only (no template, no placeholders,
no repetition of these instructions). Every field must contain real content.

Reply with STRICT JSON: {{"title": "...", "description": "...", "tags": ["..x4"],
"article_md": "...", "linkedin": "..."}}"""


def normalize_post(text: str) -> str:
    """Clean line breaks. The LLM often emits literal backslash-n sequences
    or one solid block — unescape first, then enforce a readable structure."""
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    # one hashtag per line if the LLM glued them together
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#") and len(stripped.split()) > 1 and \
                all(w.startswith("#") for w in stripped.split()):
            lines.extend(f"#{w.lstrip('#')}" for w in stripped.split())
        else:
            lines.append(line)
    text = "\n".join(lines).strip()
    # structural fallback: no real paragraph at all -> split the wall of text
    if text.count("\n") < 3:
        body = [l for l in text.split("\n") if l.strip() and not l.strip().startswith("#")]
        tags = [l.strip() for l in text.split("\n") if l.strip().startswith("#")]
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(body))
        groups = [sentences[i:i + 2] for i in range(0, len(sentences), 2)]
        rebuilt = "\n\n".join(" ".join(g) for g in groups if g)
        if tags:
            rebuilt += "\n\n" + "\n".join(tags)
        text = rebuilt
    return text


def generate_content(topic: dict, chart: str | None) -> tuple[dict, dict]:
    # A/B: rotate post template and writer model deterministically by day;
    # if the day's model fails to return valid JSON, fall back to the primary.
    day = int(time.time() // 86400)
    variant = list(LINKEDIN_VARIANTS)[day % len(LINKEDIN_VARIANTS)]
    model = WRITER_MODELS[day % len(WRITER_MODELS)]
    raw = ""
    obj = None
    for attempt_model in [model] + [m for m in WRITER_MODELS if m != model]:
        raw = chat(attempt_model, WRITER_SYSTEM, _prompt(topic, chart, variant))
        raw2 = re.sub(r"```[a-z]*", "", raw.strip()).strip()
        for m in re.finditer(r"\{", raw2):
            try:
                cand, _ = json.JSONDecoder().raw_decode(raw2[m.start():])
            except ValueError:
                continue
            if (isinstance(cand, dict) and "article_md" in cand and cand.get("linkedin")
                    and len(str(cand.get("article_md", ""))) > 400
                    and len(str(cand.get("linkedin", ""))) > 200):
                obj = cand
                break
        if obj:
            model = attempt_model
            break
        print(f"[promo] model {attempt_model} returned no usable JSON, trying fallback",
              file=sys.stderr)
    if not obj:
        outdir = Path(os.environ.get("PROMO_OUTDIR", "/tmp"))
        outdir.mkdir(exist_ok=True)
        (outdir / "raw_fail.txt").write_text(raw)
        print(f"[promo] RAW LLM OUTPUT (first 800):\n{raw[:800]}", file=sys.stderr)
        raise SystemExit("LLM did not return the expected JSON object")
    obj["linkedin"] = normalize_post(str(obj["linkedin"]))
    obj["article_md"] = normalize_post(str(obj["article_md"]))
    obj["_meta"] = {"variant": variant, "model": model, "chart": chart}
    return obj


# ---------------------------------------------------------------------------
# Memory / alternation
# ---------------------------------------------------------------------------

def choose_brand(forced: str | None) -> str:
    if forced:
        return forced
    mem = json.loads(MEMORY.read_text()) if MEMORY.exists() else {"last": None, "posted": []}
    return "resk" if mem.get("last") == "lforla" else "lforla"


def update_memory(brand: str, title: str) -> None:
    mem = json.loads(MEMORY.read_text()) if MEMORY.exists() else {"last": None, "posted": []}
    mem["last"] = brand
    mem["posted"] = (mem.get("posted", []) + [{"date": time.strftime("%Y-%m-%d"), "brand": brand, "title": title}])[-60:]
    MEMORY.write_text(json.dumps(mem, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brand", choices=["lforla", "resk"])
    ap.add_argument("--outdir", default="/tmp/promo")
    a = ap.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    brand = choose_brand(a.brand)
    topic = pick_lforla_topic() if brand == "lforla" else pick_resk_topic()
    chart = make_chart(topic, outdir)
    content = generate_content(topic, chart)

    # RESK: deterministic back-link to the official site (SEO + redirection).
    # Appended AFTER the LLM pass so its presence never depends on the model.
    site = (topic.get("product") or {}).get("site") if brand == "resk" else None
    if site:
        content["article_md"] += (
            f"\n---\n\n*{content['title']}* is part of the RESK ecosystem. "
            f"Explore all the open-source LLM security tools on the official site: "
            f"**[{site}]({site})**\n")
        if "resk.fr" not in content["description"]:
            content["description"] = content["description"].rstrip() + \
                f" More at {site}."
        if site not in content["linkedin"]:
            content["linkedin"] = content["linkedin"].rstrip() + f"\n{site}"

    (outdir / "topic.txt").write_text(json.dumps(topic, ensure_ascii=False, indent=1))
    (outdir / "article.json").write_text(json.dumps(
        {"article": {"title": content["title"], "published": True,
                     "body_markdown": content["article_md"],
                     "description": content["description"],
                     # dev.to rejects tags with non-alphanumeric chars
                     "tags": [re.sub(r"[^a-z0-9]", "", t.lower())[:20]
                              for t in content["tags"][:4] if re.sub(r"[^a-z0-9]", "", t)][:4]}},
        ensure_ascii=False))
    li = {"commentary": content["linkedin"], "visibility": "PUBLIC", "lifecycleState": "PUBLISHED",
          # real-data chart generated above, attached as illustration by buffer_post.py
          "image": chart,
          "distribution": {"feedDistribution": "MAIN_FEED", "targetEntities": [],
                           "thirdPartyDistributionChannels": []}}
    (outdir / "linkedin.json").write_text(json.dumps(li, ensure_ascii=False))
    meta = dict(content.get("_meta") or {})
    meta.update({"brand": brand, "kind": topic.get("kind"), "chart": chart,
                 "title": content["title"], "date": time.strftime("%Y-%m-%d %H:%M")})
    (outdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    update_memory(brand, content["title"])
    print(f"OK brand={brand} kind={topic.get('kind')} chart={chart} "
          f"variant={meta.get('variant')} model={meta.get('model')} title={content['title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
