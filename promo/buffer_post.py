#!/usr/bin/env python3
"""Publish to Buffer via the GraphQL API (legacy REST is deprecated).

Usage:
  python3 buffer_post.py <brand> <text-file-or-json-file> [now] [image.png]

brand: one of the channel keys configured in .credentials
(lforla, resk, personal...). Channel IDs come from .credentials as
BUFFER_CHANNEL_<BRAND_UPPER>.
A .json source is treated as a promo linkedin.json payload (commentary
field + optional "image" path) or an article.json (body_markdown).
'now' posts immediately; default adds to the Buffer queue.
An optional image path (or the payload's "image" key) is uploaded to
Litterbox (temporary public host, 72h) and attached to the post —
Buffer requires a hosted image URL.

Credentials (in ~/.brigade/workspace/.credentials):
  BUFFER_TOKEN=...          personal API key (buffer.com Settings > API)
  BUFFER_CHANNEL_LFORLA=...
  BUFFER_CHANNEL_RESK=...
  BUFFER_CHANNEL_PERSONAL=...
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

GRAPHQL_HOST = "api.buffer.com"
GRAPHQL_PATH = "/graphql"
LITTERBOX_HOST = "litterbox.catbox.moe"
LITTERBOX = "https://" + LITTERBOX_HOST + "/resources/internals/api.php"
CREDS = os.path.expanduser("~/.brigade/workspace/.credentials")
# uploads/charts live in tmp dirs or next to this script
_ALLOWED_PATH_ROOTS = ["/tmp", os.path.dirname(os.path.abspath(__file__))]


def safe_path(p: str) -> str | None:
    """Resolve and confine to the allowed roots; no traversal outside."""
    try:
        rp = os.path.realpath(p)
    except (OSError, ValueError):
        return None
    if not os.path.isfile(rp):
        return None
    if not any(rp == r or rp.startswith(r.rstrip("/") + os.sep)
               for r in _ALLOWED_PATH_ROOTS):
        return None
    return rp


def check_url(url: str, allowed_hosts: set[str]) -> str | None:
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.hostname not in allowed_hosts:
        return None
    return url


def creds() -> dict:
    out = {}
    if os.path.exists(CREDS):
        for line in open(CREDS):
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                out[k.strip()] = v.strip()
    return out


def gql(token: str, query: str, variables: dict | None = None) -> dict:
    body = {"query": query}
    if variables:
        body["variables"] = variables
    req = urllib.request.Request(
        "https://" + GRAPHQL_HOST + GRAPHQL_PATH, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + token,
                 "Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _host_ok(url: str, host: str) -> str | None:
    u = urllib.parse.urlsplit(url)
    return url if u.scheme == "https" and u.hostname == host else None


def _multipart(path: str, fields: list[tuple[str, str]], filename: str) -> tuple[bytes, str]:
    boundary = "----promobot" + str(int(time.time()))
    ext = os.path.splitext(path)[1].lstrip(".") or "png"
    with open(path, "rb") as f:
        data = f.read()
    parts = b""
    for k, v in fields:
        parts += (f"--{boundary}\r\nContent-Disposition: form-data; "
                  f"name=\"{k}\"\r\n\r\n{v}\r\n").encode()
    parts += (f"--{boundary}\r\nContent-Disposition: form-data; "
              f"name=\"fileToUpload\"; filename=\"chart.{ext}\"\r\n"
              f"Content-Type: image/{ext}\r\n\r\n").encode() + data + \
        f"\r\n--{boundary}--\r\n".encode()
    return parts, boundary


def litterbox_upload(path: str, attempts: int = 2) -> str | None:
    for i in range(attempts):
        try:
            body, boundary = _multipart(path, [("reqtype", "fileupload"),
                                               ("time", "72h")], "chart")
            req = urllib.request.Request(LITTERBOX, data=body, headers={
                "Content-Type": "multipart/form-data; boundary=" + boundary}, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                url = r.read().decode().strip()
            return check_url(url, {LITTERBOX_HOST})
        except Exception as e:
            print(f"litterbox attempt {i + 1} failed: {e}", file=sys.stderr)
            time.sleep(4)
    return None


CATBOX = "https://catbox.moe/user/api.php"


def catbox_upload(path: str) -> str | None:
    try:
        body, boundary = _multipart(path, [("reqtype", "fileupload")], "chart")
        req = urllib.request.Request(CATBOX, data=body, headers={
            "Content-Type": "multipart/form-data; boundary=" + boundary}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            url = r.read().decode().strip()
        return _host_ok(url, "files.catbox.moe")
    except Exception as e:
        print(f"catbox failed: {e}", file=sys.stderr)
        return None


def upload_image(path: str) -> str | None:
    """Litterbox first, then catbox. None = post without image."""
    return litterbox_upload(path) or catbox_upload(path)


def create_post(token: str, channel_id: str, text: str, now: bool,
                image_url: str | None = None) -> dict:
    q = """mutation CreatePost($input: CreatePostInput!) {
      createPost(input: $input) {
        ... on PostActionSuccess { post { id text status } }
        ... on MutationError { message }
      }
    }"""
    inp = {"text": text, "channelId": channel_id,
           "schedulingType": "automatic",
           "mode": "shareNow" if now else "addToQueue"}
    if image_url:
        inp["assets"] = [{"image": {"url": image_url}}]
    return gql(token, q, {"input": inp})


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    brand, src = sys.argv[1], sys.argv[2]
    now = len(sys.argv) > 3 and sys.argv[3] == "now"
    image = sys.argv[4] if len(sys.argv) > 4 else None
    c = creds()
    token = c.get("BUFFER_TOKEN", "")
    channel = c.get("BUFFER_CHANNEL_" + brand.upper(), "")
    if not token:
        print("ERROR: BUFFER_TOKEN missing in .credentials")
        return 1
    if not channel:
        print("ERROR: BUFFER_CHANNEL_" + brand.upper() + " missing in .credentials")
        return 1

    src_path = safe_path(src)
    if not src_path:
        print("ERROR: source file not found or outside allowed dirs (/tmp, script dir)")
        return 1
    text = open(src_path).read()
    data: dict = {}
    if src_path.endswith(".json"):
        data = json.loads(text)
    text = (data.get("commentary")
            or data.get("article", {}).get("body_markdown") or text)
    image = data.get("image") or image
    # short version for 280-char services (X): hook line + link line.
    # LinkedIn channels (lforla/resk orgs) keep the full text.
    hook = next((l for l in text.split("\n") if l.strip()), text[:200])
    link = next((l for l in text.split("\n") if "http" in l), "")
    if len(text) > 280:  # Buffer lforla/resk channels are X accounts -> keep it short
        text = hook[:200]
        if link and link not in text:
            text = (text + "\n" + link)[:275]
        elif len(text) > 275:
            text = text[:272] + "..."

    image_url = None
    if image:
        img_path = safe_path(image)
        if not img_path:
            print("ERROR: image not found or outside allowed dirs (/tmp, script dir)")
            return 1
        image_url = upload_image(img_path)
        print("image: " + str(image_url))
        if not image_url:
            print("ERROR: image upload failed")
            return 1

    res = create_post(token, channel, text, now, image_url)
    data = res.get("data", {}).get("createPost", {})
    if data and "post" in data:
        p = data["post"]
        print("Buffer OK channel=" + brand + " mode=" + ("now" if now else "queue")
              + " id=" + str(p.get("id")) + " status=" + str(p.get("status")))
        return 0
    print("Buffer FAILED: " + str(data.get("message") if data else res))
    return 1


if __name__ == "__main__":
    sys.exit(main())
