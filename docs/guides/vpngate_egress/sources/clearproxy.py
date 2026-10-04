"""ClearProxy checked-proxy-list adapter.

Updated every ~5 minutes, publishing *checked* proxies (~123 HTTP + ~545 SOCKS5) with
country / ASN / ISP / anonymity / per-site validity metadata. Unlike a raw scraper dump,
every row has already passed ClearProxy's liveness + protocol verification — so these are
pre-filtered and our reflector only confirms the exit IP. We consume the rich ``all.json``
per protocol and fall back to the plain lists.
"""
from __future__ import annotations

from typing import Any

from .base import EgressCandidate, Source
from .common import get_text, parse_json_rows, parse_plain

_RAW = "https://raw.githubusercontent.com/ClearProxy/checked-proxy-list/main"
JSON_URLS = (
    ("http", f"{_RAW}/http/json/all.json"),
    ("socks5", f"{_RAW}/socks5/json/all.json"),
)
PLAIN_URLS = (
    ("http", f"{_RAW}/http/all.txt"),
    ("socks5", f"{_RAW}/socks5/all.txt"),
)


class ClearProxySource(Source):
    name = "clearproxy"

    def __init__(self, timeout: float = 60.0, client: Any | None = None) -> None:
        self.timeout = timeout
        self._client = client

    async def fetch(self) -> list[EgressCandidate]:
        out: list[EgressCandidate] = []
        for default_proto, url in JSON_URLS:
            try:
                text = await get_text(url, client=self._client, timeout=self.timeout)
                out.extend(parse_json_rows(text, source=self.name, default_proto=default_proto))
            except Exception:
                continue
        if out:
            return out
        # Fallback: plain lists.
        out = []
        for proto, url in PLAIN_URLS:
            try:
                text = await get_text(url, client=self._client, timeout=self.timeout)
            except Exception:
                continue
            out.extend(parse_plain(text, source=self.name, default_proto=proto))
        return out
