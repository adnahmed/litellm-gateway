"""Proxio source adapter.

Proxio publishes a large pool of HTTP/HTTPS/SOCKS5 entries with reliability, latency,
uptime and country metadata (refreshed ~every 20 min). A useful high-yield source for
filling warm spares; because free public proxies are untrusted, the pool keeps Proxio
(and the other raw-proxy feeds) as spread candidates rather than primary lanes.
"""
from __future__ import annotations

import asyncio
from typing import Any

from .base import EgressCandidate, Source

JSON_URL = "https://raw.githubusercontent.com/proxio-io/proxy-list/main/all.json"
TXT_URL = "https://raw.githubusercontent.com/proxio-io/proxy-list/main/all.txt"


class ProxioSource(Source):
    name = "proxio"

    def __init__(self, url: str = JSON_URL, timeout: float = 45.0,
                 client: Any | None = None, max_items: int | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self._client = client
        self.max_items = max_items

    async def fetch(self) -> list[EgressCandidate]:
        try:
            return await self._fetch_json()
        except Exception:
            return await self._fetch_txt()

    async def _get_text(self) -> str:
        if self._client is not None:
            resp = await self._client.get(self.url, timeout=self.timeout)
            resp.raise_for_status()
            return resp.text
        import urllib.request
        loop = asyncio.get_event_loop()

        def _sync() -> str:
            with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
                return r.read().decode("utf-8")

        return await loop.run_in_executor(None, _sync)

    async def _fetch_json(self) -> list[EgressCandidate]:
        text = await self._get_text()
        import json
        data = json.loads(text)
        rows = data.get("proxies") if isinstance(data, dict) else data
        out: list[EgressCandidate] = []
        for item in rows or []:
            if not isinstance(item, dict):
                continue
            host = str(item.get("ip") or item.get("host") or "").strip()
            port = str(item.get("port") or "").strip()
            if not host or not port:
                continue
            # `protocols` is an array like ["HTTP","CONNECT80"|"SOCKS5"|...]. Map to one
            # consumable scheme, preferring socks5 > https > http.
            protos = item.get("protocols") or []
            if isinstance(protos, str):
                protos = [protos]
            scheme = _pick_scheme(protos)
            if scheme is None:
                continue
            # Reliability is 0..100 from the feed; uptime is 0..1.
            out.append(
                EgressCandidate(
                    source=self.name,
                    protocol=scheme,
                    endpoint=f"{host}:{port}",
                    country=_clean(item.get("code") or item.get("country")),
                    latency_ms=_seconds_to_ms(_num(item.get("latency_s"))),
                    reliability=_num(item.get("reliability")),
                    uptime=_num(item.get("uptime")),
                    anonymity=_clean(item.get("anonymity")),
                    asn=_clean(item.get("asn")),
                )
            )
        return out[: self.max_items] if self.max_items else out

    async def _fetch_txt(self) -> list[EgressCandidate]:
        text = await self._get_text()
        out: list[EgressCandidate] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            proto, rest = _split_typed(line)
            if proto not in {"http", "https", "socks5", ""}:
                continue
            proto = proto or "http"
            host, port = _host_port(rest)
            if not host or not port:
                continue
            out.append(
                EgressCandidate(source=self.name, protocol=proto, endpoint=f"{host}:{port}")
            )
        return out[: self.max_items] if self.max_items else out


def _split_typed(line: str) -> tuple[str, str]:
    if "://" in line:
        proto, _, rest = line.partition("://")
        return proto.strip().lower(), rest.strip()
    return "", line


def _pick_scheme(protos: list) -> str | None:
    lower = {str(p).strip().lower() for p in protos}
    for preferred in ("socks5", "https", "http"):
        if preferred in lower:
            return preferred
    # CONNECT-only entries (CONNECT80/CONNECT25) aren't usable as a generic egress.
    return None


def _seconds_to_ms(value: float | None) -> float | None:
    if value is None:
        return None
    return value * 1000.0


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
    return max(0.0, min(1.0, n / 100.0))


def _clean(value: Any) -> str | None:
    if value is None or value == "":
        return None
    s = str(value).strip()
    return s or None
