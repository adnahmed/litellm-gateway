"""One-request inference probe for rate/quota response headers.

Many updaters (groq, kilo, openxlab, orcarouter, poolside, requesty, sensenova,
zai) each inlined the same ``probe_headers``: POST one tiny chat message, parse
the response, and keep only the rate/limit/quota/reset/retry-after headers.
"""
from __future__ import annotations

import json
from typing import Any

from .fs import now_utc
from .http import http_request

_HEADER_HINTS = ("rate", "limit", "quota", "remaining", "reset")


def probe_headers(
    chat_url: str,
    model_id: str,
    api_key: str,
    *,
    consumed_one_inference_request: bool = True,
    note: str | None = None,
) -> dict[str, Any]:
    """Send one 1-token chat request and return captured rate/quota headers.

    ``note`` defaults to a generic "captured verbatim; undocumented header
    semantics are not inferred" wording, but callers may override with a
    provider-specific note.
    """
    body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")

    raw, headers = http_request(
        chat_url, api_key=api_key, method="POST", body=body
    )
    json.loads(raw.decode("utf-8"))

    selected = {}
    for key, value in headers.items():
        low = key.lower()
        if any(hint in low for hint in _HEADER_HINTS) or low == "retry-after":
            selected[low] = value

    return {
        "model_id": model_id,
        "observed_at": now_utc(),
        "consumed_one_inference_request": consumed_one_inference_request,
        "headers": selected,
        "note": note or (
            "Captured verbatim; undocumented header semantics are not inferred."
        ),
    }
