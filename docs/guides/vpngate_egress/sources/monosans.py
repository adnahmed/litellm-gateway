"""monosans/proxy-list adapter.

Published hourly, re-checked, and (uniquely among the free feeds) actually reports the
observed exit IP, ASN, location and response time alongside each proxy. That reported
exit IP lets us reject duplicate /24 / ASN neighbors BEFORE spending a worker slot.
"""
from __future__ import annotations

import json
from typing import Any

from .base import EgressCandidate, Source

# JSON list of {"protocol","host","port","response_time","country","asn","anon","uptime",...}
JSON_URL = "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies.json"
# Plain list of type://ip:port lines (fallback / lighter).
TXT_URL = "https://raw.githubusercontent.com/monosans/proxy-list/main/proxies/all.txt"


class MonosansSource(Source):
    name = "monosans"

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
            # Fall back to the plain-list endpoint rather than dropping the source.
            return await self._fetch_txt()

    async def _get_text(self) -> str:
        if self._client is not None:
            resp = await self._client.get(self.url, timeout=self.timeout)
            resp.raise_for_status()
            return resp.text
        import urllib.request
        import asyncio
        loop = asyncio.get_event_loop()

        def _sync() -> str:
            with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
                return r.read().decode("utf-8")

        return await loop.run_in_executor(None, _sync)

    async def _fetch_json(self) -> list[EgressCandidate]:
        text = await self._get_text()
        data = json.loads(text)
        out: list[EgressCandidate] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            proto = str(item.get("protocol") or "").strip().lower()
            if not _usable_proxy_proto(proto):
                continue
            host = str(item.get("host") or "").strip()
            port = str(item.get("port") or "").strip()
            if not host or not port:
                continue
            scheme = "socks5" if proto == "socks5" else "http"
            if proto == "https":
                scheme = "https"
            # Latency is reported as `timeout` (seconds to a full URL fetch).
            latency = _num(item.get("timeout"))
            if latency is not None:
                latency = latency * 1000.0  # s -> ms
            out.append(
                EgressCandidate(
                    source=self.name,
                    protocol=scheme,
                    endpoint=f"{host}:{port}",
                    country=_country(item),
                    asn=_asn(item),
                    reported_exit_ip=_str(item.get("exit_ip")),
                    latency_ms=latency,
                )
            )
        return _cap(out, self.max_items)

    async def _fetch_txt(self) -> list[EgressCandidate]:
        url_backup = self.url
        self.url = TXT_URL
        try:
            text = await self._get_text()
        finally:
            self.url = url_backup
        out: list[EgressCandidate] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            proto, rest = _split_typed(line)
            if not _usable_proxy_proto(proto):
                continue
            host, port = _host_port(rest)
            if not host or not port:
                continue
            scheme = "socks5" if proto == "socks5" else "http"
            if proto == "https":
                scheme = "https"
            out.append(
                EgressCandidate(
                    source=self.name, protocol=scheme,
                    endpoint=f"{host}:{port}",
                )
            )
        return _cap(out, self.max_items)


def _usable_proxy_proto(proto: str) -> bool:
    return proto in {"http", "https", "socks5"}


def _asn(item: dict) -> str | None:
    asn = item.get("asn")
    if isinstance(asn, dict):
        num = asn.get("autonomous_system_number")
        if num is not None:
            return f"AS{num}"
        return None
    return _str(asn)


def _country(item: dict) -> str | None:
    geo = item.get("geolocation")
    if isinstance(geo, dict):
        country = geo.get("country")
        if isinstance(country, dict):
            iso = country.get("iso_code")
            if iso:
                return str(iso).strip()
    return None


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


def _str(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value).strip()


def _cap(items: list[EgressCandidate], limit: int | None) -> list[EgressCandidate]:
    if limit is None:
        return items
    return items[:limit]
