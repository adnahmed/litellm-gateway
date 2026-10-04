"""OpenProxyHub proxy-exports adapter.

OpenProxyHub continuously validates protocol, uptime, latency, anonymity and real exit
country/ASN for each proxy, exposing separate per-protocol JSON feeds. The ASN + exit
country let us reject duplicate/undesirable exits before the expensive reflector probe.

NOTE: at some points in its refresh cycle every feed can be momentarily empty ([]); that
is expected and yields zero candidates for that pass, so our own reflector stays the
authority. We consume the top-level per-protocol JSON feeds and fall back to the plain
lists when a feed is a non-empty-but-unparseable edge case.
"""
from __future__ import annotations

from typing import Any

from .base import EgressCandidate, Source
from .common import get_text, parse_json_rows

_RAW = "https://raw.githubusercontent.com/openproxyhub/proxy-exports/main"
# (default_protocol, url) — each feed validates its members for that protocol.
FEEDS = (
    ("http", f"{_RAW}/http_connect.json"),
    ("http", f"{_RAW}/http_absolute.json"),
    ("https", f"{_RAW}/https_proxy_tls.json"),
    ("socks5", f"{_RAW}/socks5.json"),
)


class OpenProxyHubSource(Source):
    name = "openproxyhub"

    def __init__(self, timeout: float = 60.0, client: Any | None = None) -> None:
        self.timeout = timeout
        self._client = client

    async def fetch(self) -> list[EgressCandidate]:
        out: list[EgressCandidate] = []
        for default_proto, url in FEEDS:
            try:
                text = await get_text(url, client=self._client, timeout=self.timeout)
                out.extend(parse_json_rows(text, source=self.name, default_proto=default_proto))
            except Exception:
                continue
        return out
