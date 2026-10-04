"""Relayglass free-proxy-list adapter.

Small but high-signal: ~500 actually checked proxies refreshed every 5 minutes, each
with anonymity, country, latency (response_ms) and uptime (uptime_pct). Uses the rich
``all.json``; falls back to the plain ``all.txt``.
"""
from __future__ import annotations

from typing import Any

from .base import EgressCandidate, Source
from .common import get_text, parse_json_rows, parse_plain

JSON_URL = "https://raw.githubusercontent.com/relayglass/free-proxy-list/main/all.json"
TXT_URL = "https://raw.githubusercontent.com/relayglass/free-proxy-list/main/all.txt"


class RelayglassSource(Source):
    name = "relayglass"

    def __init__(self, url: str = JSON_URL, timeout: float = 45.0,
                 client: Any | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self._client = client

    async def fetch(self) -> list[EgressCandidate]:
        try:
            text = await get_text(self.url, client=self._client, timeout=self.timeout)
            return parse_json_rows(text, source=self.name, default_proto="http")
        except Exception:
            text = await get_text(TXT_URL, client=self._client, timeout=self.timeout)
            return parse_plain(text, source=self.name, default_proto="http")
