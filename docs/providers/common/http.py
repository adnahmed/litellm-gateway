"""HTTP helpers shared by every provider updater.

Every updater inlined a urllib wrapper with the same shape: optional Bearer
auth, JSON content-type when a body is present, lower-cased response header
capture, and HTTP/URLError converted to a RuntimeError carrying the server text.
This module is the single implementation.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


def http_request(
    url: str,
    *,
    api_key: str | None = None,
    method: str = "GET",
    body: bytes | None = None,
    accept: str = "application/json",
    timeout: int = 45,
    user_agent: str = "applypilot-provider-refresh/1.0",
) -> tuple[bytes, dict[str, str]]:
    """Perform a urllib request; return ``(body_bytes, lowercased_headers)``.

    Errors surfaces as ``RuntimeError`` with a readable message instead of
    ``HTTPError``/``URLError``, matching the pre-refactor behavior all 17
    updaters relied on.
    """
    headers = {
        "Accept": accept,
        "User-Agent": user_agent,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if body is not None:
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, headers=headers, method=method, data=body)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return (
                resp.read(),
                {k.lower(): v for k, v in resp.headers.items()},
            )
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        text = raw.decode("utf-8", errors="replace")
        err_headers = {k.lower(): v for k, v in exc.headers.items()}
        raise RuntimeError(
            f"HTTP {exc.code} from {url}: {text[:1600]}; headers={err_headers}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Unable to fetch {url}: {exc}") from exc


def http_json(
    url: str,
    *,
    api_key: str | None = None,
    method: str = "GET",
    body: bytes | None = None,
    **kwargs: Any,
) -> Any:
    """GET/POST a URL and parse the response body as JSON."""
    raw, _ = http_request(
        url, api_key=api_key, method=method, body=body, **kwargs
    )
    return json.loads(raw.decode("utf-8"))


def http_text(
    url: str,
    accept: str = "text/html,text/plain,*/*",
    **kwargs: Any,
) -> str:
    """GET a URL and return the response body as a lossy-decoded string."""
    raw, _ = http_request(url, accept=accept, **kwargs)
    return raw.decode("utf-8", errors="replace")
