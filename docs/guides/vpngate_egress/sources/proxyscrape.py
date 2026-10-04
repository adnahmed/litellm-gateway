"""ProxyScrape source adapter.

ProxyScrape publishes several free lists (HTTP, SOCKS4, SOCKS5) plus a meta list with
latency/uptime/ASN/country. The proxy-metalist endpoint carries the rich metadata we use
for filtering; the plain SOCKS5 endpoint is a simpler fallback.
"""
from __future__ import annotations

import asyncio
from typing import Any

from .base import EgressCandidate, Source

# jsDelivr mirror: array of objects with protocol/ip/port/country/anonymity/uptime_percent/
# asn/latency_ms. Updates ~every 5 min and carries the rich metadata we filter on.
ALL_JSON_URL = "https://cdn.jsdelivr.net/gh/proxyscrape/free-proxy-list@main/proxies/all/data.json"
# Official v4 API (fallback), returns {"proxies": [...]}.
API_URL = "https://api.proxyscrape.com/v4/free-proxy-list/get?request=display_proxies&protocol=http&proxy_format=ipport&format=json&timeout=20000"
# Plain-text mirror (last-resort fallback).
TXT_URL = "https://cdn.jsdelivr.net/gh/proxyscrape/free-proxy-list@main/proxies/all/data.txt"


class ProxyScrapeSource(Source):
    name = "proxyscrape"

    def __init__(self, timeout: float = 45.0, client: Any | None = None,
                 max_items: int | None = None) -> None:
        self.timeout = timeout
        self._client = client
        self.max_items = max_items

    async def fetch(self) -> list[EgressCandidate]:
        # Prefer the metadata-rich mirror, then the v4 API, then plain txt.
        for url, parser in (
            (ALL_JSON_URL, self._fetch_mirror_json),
            (API_URL, self._fetch_v4_json),
        ):
            try:
                return await parser()
            except Exception:
                continue
        return await self._fetch_txt()

    async def _get_text(self, url: str) -> str:
        if self._client is not None:
            resp = await self._client.get(url, timeout=self.timeout)
            resp.raise_for_status()
            return resp.text
        import urllib.request
        loop = asyncio.get_event_loop()

        def _sync() -> str:
            with urllib.request.urlopen(url, timeout=self.timeout) as r:
                return r.read().decode("utf-8")

        return await loop.run_in_executor(None, _sync)

    async def _fetch_mirror_json(self) -> list[EgressCandidate]:
        text = await self._get_text(ALL_JSON_URL)
        import json
        rows = json.loads(text)
        if isinstance(rows, dict):
            rows = rows.get("proxies") or rows.get("data") or []
        return _rows_to_candidates(self, rows, default_proto="http")

    async def _fetch_v4_json(self, url: str = API_URL) -> list[EgressCandidate]:
        text = await self._get_text(API_URL)
        import json
        data = json.loads(text)
        rows = data.get("proxies") if isinstance(data, dict) else data
        return _rows_to_candidates(self, rows or [], default_proto="http")

    async def _fetch_txt(self) -> list[EgressCandidate]:
        text = await self._get_text(TXT_URL)
        out: list[EgressCandidate] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            proto, rest = _split_typed(line)
            proto = proto or "http"
            host, port = _host_port(rest)
            if not host or not port:
                continue
            scheme = proto
            out.append(
                EgressCandidate(source=self.name, protocol=scheme, endpoint=f"{host}:{port}")
            )
        return out[: self.max_items] if self.max_items else out


def _rows_to_candidates(source: ProxyScrapeSource, rows, *, default_proto: str) -> list[EgressCandidate]:
    out: list[EgressCandidate] = []
    for item in rows or []:
        if not isinstance(item, dict):
            continue
        proto = str(item.get("protocol") or default_proto).strip().lower()
        if proto not in {"http", "https", "socks5"}:
            proto = default_proto
        host = str(item.get("ip") or item.get("host") or "").strip()
        port = str(item.get("port") or "").strip()
        if not host or not port:
            continue
        out.append(
            EgressCandidate(
                source=source.name,
                protocol=proto,
                endpoint=f"{host}:{port}",
                # Mirror uses separate country_code; fall back to full country name.
                country=_clean(item.get("country_code") or item.get("country")),
                asn=_clean(item.get("asn")),
                latency_ms=_num(item.get("latency_ms") or item.get("latency")),
                uptime=_fraction(item.get("uptime_percent") or item.get("uptime")),
                reliability=_num(item.get("alive") or item.get("reliability")),
                anonymity=_clean(item.get("anonymity")),
            )
        )
    return out[: source.max_items] if source.max_items else out


def _split_typed(line: str) -> tuple[str, str]:
    if "://" in line:
        proto, _, rest = line.partition("://")
        return proto.strip().lower(), rest.strip()
    return "", line


def _host_port(rest: str) -> tuple[str, str]:
    rest = rest.strip()
    if rest.startswith("["):
        if "]" in rest:
            host, _, tail = rest.partition("]")
            return host[1:], tail.lstrip(":").strip()
        return rest, ""
    if rest.count(":") == 1:
        host, port = rest.rsplit(":", 1)
        return host.strip(), port.strip()
    return rest, ""


def _num(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fraction(value: Any) -> float | None:
    n = _num(value)
    if n is None:
        return None
    if 0.0 <= n <= 1.0:
        return n
    # Percentage form (e.g. "98.5" meant 98.5%).
    return max(0.0, min(1.0, n / 100.0))


def _clean(value: Any) -> str | None:
    if value is None or value == "":
        return None
    s = str(value).strip()
    return s or None
