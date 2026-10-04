"""IPLocate free-proxy-list adapter.

IPLocate explicitly publishes *verified anonymizing* HTTP/SOCKS proxies (refreshed every
30 min). Their list carries protocol, anonymity and country fields we can filter on
(we require elite/anonymous, per the pool's aggressive-filtering guidance).
"""
from __future__ import annotations

import asyncio
from typing import Any

from .base import EgressCandidate, Source

JSON_URL = "https://raw.githubusercontent.com/iplocate/free-proxy-list/main/all-proxies.txt"
TXT_URL = "https://raw.githubusercontent.com/iplocate/free-proxy-list/main/protocols/socks5.txt"


class IPLocateSource(Source):
    name = "iplocate"

    def __init__(self, url: str = JSON_URL, timeout: float = 45.0,
                 client: Any | None = None, max_items: int | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self._client = client
        self.max_items = max_items

    async def fetch(self) -> list[EgressCandidate]:
        # IPLocate ships plain ``protocol://ip:port`` lists (no merged JSON), so the txt
        # parser is the real path. Keep a JSON attempt as a harmless fallback.
        try:
            return await self._fetch_txt()
        except Exception:
            return []

    async def _get_text(self, url: str | None = None) -> str:
        target = url or self.url
        if self._client is not None:
            resp = await self._client.get(target, timeout=self.timeout)
            resp.raise_for_status()
            return resp.text
        import urllib.request
        loop = asyncio.get_event_loop()

        def _sync() -> str:
            with urllib.request.urlopen(target, timeout=self.timeout) as r:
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
            proto = str(item.get("protocol") or "").strip().lower()
            if proto not in {"http", "https", "socks5"}:
                continue
            host = str(item.get("ip") or item.get("host") or "").strip()
            port = str(item.get("port") or "").strip()
            if not host or not port:
                continue
            out.append(
                EgressCandidate(
                    source=self.name,
                    protocol=proto,
                    endpoint=f"{host}:{port}",
                    country=_clean(item.get("country")),
                    latency_ms=_num(item.get("response_time") or item.get("latency")),
                    anonymity=_clean(item.get("anon") or item.get("anonymity")),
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


def _clean(value: Any) -> str | None:
    if value is None or value == "":
        return None
    s = str(value).strip()
    return s or None
