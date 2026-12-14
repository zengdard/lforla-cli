#!/usr/bin/env python3
"""RESK FR bot — posts perso de Jérémy publiés sur la page LinkedIn RESK.

Daily content source, rotating:
  - gofin.fr projects: from the portfolio JSON data (openSource, publications,
    projects) deployed in portfolio/
  - X bookmarks: files dropped in inbox/ (one .txt per bookmark: first line =
    tweet URL, rest = optional quote/note; or just the URL)

Output: a first-person LinkedIn post IN FRENCH, published as the RESK
organization (author = urn:li:organization:RESK_ORG_URN, org token already in
the credentials file). By default it lands in drafts/ (approval queue for the
admin web UI); APPROVAL=0 + --force-publish publishes directly.

Usage:
  python3 personal_bot.py                 (pick source, generate, draft/publish)
  python3 personal_bot.py --source bookmark
  python3 personal_bot.py --publish draft_<ts>.json   (publish a stored draft)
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
INBOX = HOME / "inbox"
PORTFOLIO = HOME / "portfolio"
DRAFTS = HOME / "drafts"
MEMORY = HOME / "memory.json"
CREDENTIALS = Path(os.path.expanduser("~/.brigade/workspace/.credentials"))

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "https://opencode.ai/zen/v1")
LLM_KEY = os.getenv("LLM_API_KEY", "")
WRITER_MODEL = os.getenv("PROMO_WRITER_MODEL", "deepseek-v4-flash")

LINKEDIN_VERSION = "202601"
RESK_ORG_URN = os.getenv("LINKEDIN_ORG_URN", "91584460")
SIGNATURE = "gofin.fr"


def creds() -> dict:
    out = {}
    if CREDENTIALS.exists():
        for line in CREDENTIALS.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip()
    return out


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def portfolio_items() -> list[dict]:
    items = []
    for fname, kind in (("openSource.json", "project"), ("publications.json", "publication"),
                        ("portfolio.json", "portfolio")):
        try:
            data = json.loads((PORTFOLIO / fname).read_text())
        except Exception:
            continue
        for v in data.values():
            if isinstance(v, list):
                for it in v:
                    if isinstance(it, dict) and (it.get("title") or it.get("project") or it.get("name")):
                        items.append({"kind": kind, "raw": it})
    return items


def pick_source(forced: str | None) -> dict:
    mem = json.loads(MEMORY.read_text()) if MEMORY.exists() else {"used": [], "posted": []}
    used = set(mem.get("used", []))
    if forced == "bookmark" or (forced is None and INBOX.exists() and any(INBOX.glob("*.txt"))):
        existing_drafts = ""
        if DRAFTS.exists():
            existing_drafts = "".join(f.read_text(errors="replace") for f in DRAFTS.glob("draft_*.json"))
        # oldest unprocessed bookmark file without an existing draft
        for f in sorted(INBOX.glob("*.txt")):
            if f.name in used or f.name in existing_drafts or f.name.startswith("done_"):
                continue
            lines = f.read_text(errors="replace").strip().splitlines()
            url = lines[0].strip() if lines else ""
            note = " ".join(l.strip() for l in lines[1:] if l.strip())
            return {"type": "bookmark", "id": f.name, "url": url, "note": note}
    items = [it for it in portfolio_items() if json.dumps(it, sort_keys=True) not in used]
    if items:
        it = items[int(time.time() // 86400) % len(items)]
        return {"type": "gofin", "id": json.dumps(it, sort_keys=True)[:120], "item": it}
    # everything used: recycle round-robin rather than fail
    all_items = portfolio_items()
    if all_items:
        it = all_items[int(time.time() // 86400) % len(all_items)]
        return {"type": "gofin_recycled", "id": json.dumps(it, sort_keys=True)[:120], "item": it}
    raise SystemExit("No source available: no portfolio data and no bookmark in inbox/")


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def chat(system: str, user: str, max_tokens: int = 1500) -> str:
    body = {"model": WRITER_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens, "temperature": 0.6}
    headers = {"Content-Type": "application/json"}
    if LLM_KEY:
        headers["Authorization"] = f"Bearer {LLM_KEY}"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(base_url=LLM_ENDPOINT, timeout=httpx.Timeout(1200.0, connect=30.0)) as c:
                r = c.post("/chat/completions", json=body, headers=headers)
                r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            content = msg.get("content") or ""
            if not content.strip():
                content = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return content.strip()
        except (httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.TransportError) as e:
            last_err = e
            print(f"[personal] chat attempt {attempt + 1} failed: {e}", file=sys.stderr)
            time.sleep(20)
    raise last_err  # type: ignore[misc]


SYSTEM = (
    "Tu écris des posts LinkedIn EN FRANÇAIS pour la page RESK (sécurité IA), "
    "signés par Jérémy, spécialiste cybersécurité et IA (chercheur en sécurité "
    "LLM, créateur de la boîte à outils Resk, développeur dans un centre de "
    "recherche en sécurité interdisciplinaire). Voix : première personne, "
    "directe, technique mais accessible, pas plus de deux emojis, pas de "
    " engagement bait. Tout est vu sous l'angle Cyber x AI."
)


def normalize_post(text: str) -> str:
    """Unescape literal backslash-n, clean spacing, one hashtag per line,
    and break a solid block into short paragraphs."""
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#") and len(stripped.split()) > 1 and \
                all(w.startswith("#") for w in stripped.split()):
            lines.extend(f"#{w.lstrip('#')}" for w in stripped.split())
        else:
            lines.append(line)
    text = "\n".join(lines).strip()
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


FORMAT_RULES = (
    "FORMAT OBLIGATOIRE : des lignes courtes séparées par de VRAIS retours à la "
    "ligne (\\n dans la chaîne JSON). Jamais un bloc monolithique. Structure : "
    "1 ligne d'accroche, ligne vide, 2-4 paragraphes courts de 1-2 lignes, "
    "ligne vide, 1 ligne CTA avec le lien, ligne vide, puis un hashtag par "
    "ligne (3-5 au total)."
)


def generate(source: dict) -> str:
    if source["type"].startswith("bookmark"):
        src = f"""Source : un tweet que j'ai mis en signet sur X.
URL : {source['url']}
Ma note : {source['note'] or '(aucune — construit à partir du contexte)'}

Écris un post LinkedIn où je partage ce signet : ce qu'il dit, pourquoi c'est
important pour les praticiens Cyber x AI, ce que j'en retiens. Mentionne que
c'est un contenu que j'ai sauvegardé sur X. Termine par une ligne pointant
vers gofin.fr. Si l'URL est absente ou inutilisable, écris le post à partir de
ma note, ou tombe en repli sur un post Cyber x AI général sur l'importance de
curer ses signaux. 600-1100 caractères, 3-5 hashtags."""
    else:
        facts = json.dumps(source["item"], ensure_ascii=False, indent=1)
        src = f"""Source : un de mes propres projets/publications présentés sur gofin.fr.

{facts}

Écris un post LinkedIn où je présente ce travail comme le mien : le problème
résolu, un détail technique concret, pourquoi c'est important pour Cyber x AI.
Pointe vers gofin.fr à la fin. 600-1100 caractères, 3-5 hashtags."""

    user = src + "\n\n" + FORMAT_RULES + """

Réponds avec un STRICT JSON uniquement : {"post": "..."} — le texte du post seul."""
    raw = chat(SYSTEM, user)
    raw2 = re.sub(r"```[a-z]*", "", raw.strip()).strip()
    for m in re.finditer(r"\{", raw2):
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw2[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and len(str(obj.get("post", ""))) > 200:
            return str(obj["post"]).strip()
    raise SystemExit(f"LLM did not return expected JSON (first 400 chars): {raw[:400]}")


# ---------------------------------------------------------------------------
# Publish / drafts
# ---------------------------------------------------------------------------

def publish_org(token: str, org_urn: str, text: str) -> dict:
    body = {"author": f"urn:li:organization:{org_urn}", "commentary": text,
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED", "targetEntities": [],
                             "thirdPartyDistributionChannels": []},
            "lifecycleState": "PUBLISHED"}
    with httpx.Client(timeout=60) as c:
        r = c.post("https://api.linkedin.com/rest/posts", json=body,
                   headers={"Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                            "X-Restli-Protocol-Version": "2.0.0",
                            "LinkedIn-Version": LINKEDIN_VERSION})
        r.raise_for_status()
        return r.json() if r.text else {}


def save_draft(source: dict, text: str) -> Path:
    DRAFTS.mkdir(exist_ok=True)
    p = DRAFTS / f"draft_{int(time.time())}.json"
    p.write_text(json.dumps({"source_type": source["type"], "source_id": source["id"],
                             "target": f"RESK (urn:li:organization:{RESK_ORG_URN})",
                             "text": text, "created": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False, indent=1))
    return p


def update_memory(source: dict, text: str) -> None:
    mem = json.loads(MEMORY.read_text()) if MEMORY.exists() else {"used": [], "posted": []}
    if source["type"].startswith("bookmark"):
        (INBOX / source["id"]).rename(INBOX / f"done_{source['id']}")
    else:
        mem["used"] = (mem.get("used", []) + [source["id"]])[-120:]
    mem["posted"] = (mem.get("posted", []) + [
        {"date": time.strftime("%Y-%m-%d"), "type": source["type"],
         "preview": text[:80]}])[-60:]
    MEMORY.write_text(json.dumps(mem, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["bookmark", "gofin", "auto"], default="auto")
    ap.add_argument("--publish", metavar="DRAFT_JSON", help="publish a stored draft and exit")
    ap.add_argument("--force-publish", action="store_true",
                    help="publish today's post directly (skip draft queue)")
    a = ap.parse_args()

    if a.publish:
        c = creds()
        token = c.get("LINKEDIN_TOKEN", "")
        urn = os.environ.get("LINKEDIN_ORG_URN") or c.get("LINKEDIN_ORG_URN", "") or RESK_ORG_URN
        if not token:
            print("MISSING: LINKEDIN_TOKEN in .credentials")
            return 1
        text = json.loads(Path(a.publish).read_text())["text"]
        res = publish_org(token, urn, text)
        print(f"PUBLISHED {res or 'ok'}")
        Path(a.publish).unlink()  # consumed
        return 0

    source = pick_source(None if a.source == "auto" else a.source)
    text = generate(source)
    text = normalize_post(text).rstrip()
    if SIGNATURE not in text:
        text += f"\n\nPlus sur {SIGNATURE}"

    c = creds()
    token = c.get("LINKEDIN_TOKEN", "")
    if a.force_publish and token:
        publish_org(token, RESK_ORG_URN, text)
        update_memory(source, text)
        print(f"PUBLISHED source={source['type']} target=RESK")
    else:
        p = save_draft(source, text)
        print(f"DRAFT {p} source={source['type']} target=RESK (approval queue)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
