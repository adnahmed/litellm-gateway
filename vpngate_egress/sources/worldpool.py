"""Worldpool validated-proxy adapter.

Worldpool aggregates 120+ upstream lists (casa-ls ~50k, ErcinDedeoglu ~33k, VMHeaven
~19k, zevtyardt, r00tee, mmpx12, ClearProxy, vakhov, spys.me, ...), then dedupes and
checks liveness, anonymity, latency, hijacking and site reachability every ~20 minutes.
Its published snapshot is ~252 *alive* proxies — i.e. the pre-filter layer our raw-proxy
controller would otherwise have to do itself — so we consume its validated JSON
(``data/proxies.json``) and fall back to the per-protocol plain lists.
"""
from __future__ import annotations

from typing import Any

from .base import EgressCandidate, Source
from .common import get_text, parse_json_rows, parse_plain

JSON_URL = "https://raw.githubusercontent.com/CelestialBrain/worldpool/main/data/proxies.json"
PLAIN_URLS = (
    ("http", "https://raw.githubusercontent.com/CelestialBrain/worldpool/main/proxies/http.txt"),
    ("socks5", "https://raw.githubusercontent.com/CelestialBrain/worldpool/main/proxies/socks5.txt"),
)


class WorldpoolSource(Source):
    name = "worldpool"

    def __init__(self, url: str = JSON_URL, timeout: float = 45.0,
                 client: Any | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self._client = client

    async def fetch(self) -> list[EgressCandidate]:
        try:
            text = await get_text(self.url, client=self._client, timeout=self.timeout)
            # JSON records carry `host` + `port` separately (and `id` = "host:port"),
            # plus anonymity / latency_ms / reliability_pct / hijacked metadata.
            out = parse_json_rows(text, source=self.name, default_proto="http")
            if out:
                return out
        except Exception:
            pass
        # Fallback: per-protocol plain lists.
        out = []
        for proto, url in PLAIN_URLS:
            try:
                text = await get_text(url, client=self._client, timeout=self.timeout)
            except Exception:
                continue
            out.extend(parse_plain(text, source=self.name, default_proto=proto))
        return out
