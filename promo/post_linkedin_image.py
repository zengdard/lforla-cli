#!/usr/bin/env python3
"""Post to LinkedIn with an image attached, through the REST API.

The older publisher in this fleet (posts/publish_all.py) sends text only, so a
card like the advisory visual never made it into a post. LinkedIn needs three
calls for an image, and this script does exactly those:

    1. POST /rest/images?action=initializeUpload  -> uploadUrl + image URN
    2. PUT  <uploadUrl>                           -> the PNG bytes
    3. POST /rest/posts                           -> the post, referencing the URN

Credentials come from ~/.brigade/workspace/.credentials:
    LINKEDIN_TOKEN      OAuth token with w_organization_social
    LINKEDIN_ORG_URN    the page to post as; a bare numeric id or a full URN

Usage:
    python3 post_linkedin_image.py --text post.txt --image card.png
    python3 post_linkedin_image.py --text post.txt --image card.png --dry-run

--dry-run performs step 1 only: it proves the token and the page are usable
without publishing anything.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CREDS = Path(os.path.expanduser("~/.brigade/workspace/.credentials"))
API = "https://api.linkedin.com"
LINKEDIN_VERSION = "202601"

# Only LinkedIn is ever contacted, and only over https.
ALLOWED_HOSTS = {"api.linkedin.com", "media.licdn.com", "www.linkedin.com"}

UA = ("Mozilla/5.0 (X11; Linux aarch64; rv:128.0) "
      "Gecko/20100101 Firefox/128.0")


def load_creds(path: Path = CREDS) -> dict:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def check_url(url: str) -> str:
    """Refuse anything that is not https on an allowlisted host."""
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https":
        raise ValueError(f"refusing non-https url: {url!r}")
    if u.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"refusing host {u.hostname!r}; allowed: {sorted(ALLOWED_HOSTS)}")
    return url


def _call(url: str, token: str, *, method: str = "GET", body: bytes | None = None,
          content_type: str = "application/json") -> tuple[int, str]:
    req = urllib.request.Request(
        check_url(url), data=body, method=method,
        headers={"Authorization": "Bearer " + token,
                 "Content-Type": content_type,
                 "LinkedIn-Version": LINKEDIN_VERSION,
                 "X-Restli-Protocol-Version": "2.0.0",
                 "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def as_owner_urn(value: str) -> str:
    """Accept a bare page id or a full URN and always return a valid URN."""
    value = (value or "").strip()
    if value.startswith("urn:li:"):
        return value
    if value.isdigit():
        return f"urn:li:organization:{value}"
    raise SystemExit(f"LINKEDIN_ORG_URN is neither an id nor a URN: {value!r}")


def upload_image(token: str, owner: str, image: Path) -> str:
    """Returns the image URN to reference in the post."""
    q = urllib.parse.urlencode({"action": "initializeUpload"})
    status, body = _call(f"{API}/rest/images?{q}", token, method="POST",
                         body=json.dumps({"initializeUploadRequest":
                                          {"owner": owner}}).encode())
    if status not in (200, 201):
        raise SystemExit(f"initializeUpload failed: HTTP {status} {body[:400]}")
    data = json.loads(body).get("value", {})
    upload_url, image_urn = data.get("uploadUrl"), data.get("image")
    if not upload_url or not image_urn:
        raise SystemExit(f"initializeUpload returned no upload slot: {body[:400]}")

    req = urllib.request.Request(
        check_url(upload_url), data=image.read_bytes(), method="PUT",
        headers={"Authorization": "Bearer " + token,
                 "Content-Type": "image/png", "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            if resp.status not in (200, 201):
                raise SystemExit(f"image upload failed: HTTP {resp.status}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"image upload failed: HTTP {e.code} "
                         f"{e.read().decode(errors='replace')[:400]}")
    return image_urn


def create_post(token: str, owner: str, commentary: str, image_urn: str | None) -> None:
    payload: dict = {
        "author": owner,
        "commentary": commentary,
        "visibility": "PUBLIC",
        "distribution": {"feedDistribution": "MAIN_FEED",
                         "targetEntities": [],
                         "thirdPartyDistributionChannels": []},
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    if image_urn:
        payload["content"] = {"media": {"id": image_urn}}

    status, body = _call(f"{API}/rest/posts", token, method="POST",
                         body=json.dumps(payload, ensure_ascii=False).encode())
    if status not in (200, 201):
        raise SystemExit(f"createPost failed: HTTP {status} {body[:500]}")
    post_id = body
    print(f"HTTP {status} — post created: {post_id.strip() or '(id in header)'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Post to LinkedIn with an image")
    ap.add_argument("--text", required=True, help="file containing the post text")
    ap.add_argument("--image", help="PNG to attach")
    ap.add_argument("--owner", help="override the page URN")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the token and page, publish nothing")
    args = ap.parse_args()

    creds = load_creds()
    token = creds.get("LINKEDIN_TOKEN", "")
    if not token:
        raise SystemExit(f"LINKEDIN_TOKEN missing in {CREDS}")
    owner = as_owner_urn(args.owner or creds.get("LINKEDIN_ORG_URN", "")
                         or "urn:li:organization:91584460")
    commentary = Path(args.text).read_text().strip()
    if not commentary:
        raise SystemExit(f"{args.text} is empty")

    if args.dry_run:
        # Step 1 alone proves the token grants w_organization_social on this
        # page: an invalid token fails here and nothing is published.
        q = urllib.parse.urlencode({"action": "initializeUpload"})
        status, body = _call(f"{API}/rest/images?{q}", token, method="POST",
                             body=json.dumps({"initializeUploadRequest":
                                              {"owner": owner}}).encode())
        ok = status in (200, 201)
        print(f"dry-run: owner={owner} chars={len(commentary)} "
              f"image={'yes' if args.image else 'no'}")
        print(f"dry-run: initializeUpload -> HTTP {status} "
              f"{'OK, token and page are usable' if ok else body[:300]}")
        return 0 if ok else 1

    image_urn = None
    if args.image:
        image_urn = upload_image(token, owner, Path(args.image))
        print(f"image uploaded: {image_urn}")
    create_post(token, owner, commentary, image_urn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
