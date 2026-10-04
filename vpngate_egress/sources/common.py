"""Shared helpers for raw-proxy source adapters.

Nearly every public free-proxy feed is either a plain ``ip:port`` /
``protocol://ip:port`` text list or a JSON array of ``{ip, port, protocols...}``
records. These helpers centralize the fetch + parse so a new feed is one small
adapter instead of a copy of the same urllib/httpx + line-splitting boilerplate.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from .base import EgressCandidate, Source

# The pool only consumes these proxy protocols. Anything else (socks4, plain CONNECT)
# is dropped at parse time.
CONSUMABLE_PROTOCOLS = {"http", "https", "socks5"}


async def get_text(url: str, *, client: Any | None = None,
                   timeout: float = 45.0, headers: dict[str, str] | None = None) -> str:
    """Fetch a URL as text, preferring a shared httpx client with a urllib fallback."""
    if client is not None:
        if headers:
            resp = await client.get(url, timeout=timeout, headers=headers)
        else:
            resp = await client.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.text
    import urllib.request
    loop = asyncio.get_event_loop()

    def _sync() -> str:
        req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")

    return await loop.run_in_executor(None, _sync)


def parse_plain(text: str, *, source: str, default_proto: str = "http") -> list[EgressCandidate]:
    """Parse a text list of ``ip:port`` or ``protocol://ip:port`` lines.

    Lines without an explicit protocol default to ``default_proto``. Only the pool's
    consumable protocols are kept; socks4 and bare CONNECT-only entries are dropped.
    """
    out: list[EgressCandidate] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        proto, rest = _split_typed(line)
        proto = proto or default_proto
        scheme = proto if proto in CONSUMABLE_PROTOCOLS else _map_proto(proto)
        if scheme is None:
            continue
        host, port = _host_port(rest)
        if not host or not port:
            continue
        try:
            if not 1 <= int(port) <= 65535:
                continue
            import ipaddress
            address = ipaddress.ip_address(host)
            if not address.is_global:
                continue
        except ValueError:
            # Plain public feeds must be literal IP:port, not URLs or credentials.
            continue
        endpoint = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        out.append(EgressCandidate(source=source, protocol=scheme, endpoint=endpoint))
    return out


def parse_json_rows(text: str, *, source: str, default_proto: str = "http",
                    ip_key: str = "ip", port_key: str = "port",
                    proto_key: str | None = "protocol",
                    protos_key: str | None = "protocols") -> list[EgressCandidate]:
    """Parse a JSON list/object of proxy records into candidates.

    Each record is ``{ip, port, protocol|protocols[], country, ...}``. A ``protocols``
    array yields one candidate per consumable protocol (preferring socks5 > https > http
    when a record lists several). Unknown keys in the payload are ignored.
    """
    data = json.loads(text)
    rows = data.get("data") if isinstance(data, dict) and "data" in data else \
        data.get("proxies") if isinstance(data, dict) else data
    if isinstance(rows, dict):
        rows = rows.get("proxies") or rows.get("data") or []
    out: list[EgressCandidate] = []
    for item in rows or []:
        if not isinstance(item, dict):
            continue
        host = _clean(item.get(ip_key) or item.get("host"))
        port = _clean(item.get(port_key))
        if not host or not port:
            continue
        schemes = _schemes(item, proto_key, protos_key, default_proto)
        for scheme in schemes:
            out.append(
                EgressCandidate(
                    source=source,
                    protocol=scheme,
                    endpoint=f"{host}:{port}",
                    country=_clean(item.get("country") or item.get("country_code")),
                    asn=_clean(item.get("asn")),
                    latency_ms=_ms(item.get("response_ms") or item.get("latency_ms")
                                   or item.get("latency")),
                    uptime=_fraction(item.get("uptime_pct") or item.get("uptime")),
                    reliability=_num(item.get("reliability") or item.get("alive")),
                    anonymity=_clean(item.get("anonymity") or item.get("anon")),
                )
            )
    return out


def _schemes(item: dict, proto_key: str | None, protos_key: str | None,
             default_proto: str) -> list[str]:
    protos = (item.get(protos_key) if protos_key else None) or \
             ([item[proto_key]] if proto_key and item.get(proto_key) else None)
    if protos is None:
        protos = [default_proto]
    if isinstance(protos, str):
        protos = [protos]
    seen: list[str] = []
    for p in protos:
        scheme = _map_proto(str(p).strip().lower())
        if scheme is None or scheme in seen:
            continue
        seen.append(scheme)
    if not seen:
        seen = [_map_proto(default_proto)] if _map_proto(default_proto) else []
    return seen


def _map_proto(proto: str) -> str | None:
    proto = proto.strip().lower()
    if proto in {"http", "https"}:
        return proto
    if proto in {"socks5", "socks5h"}:
        return "socks5"
    # socks4 / socks4a have no entry in the pool's consumable set.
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


def _ms(value: Any) -> float | None:
    n = _num(value)
    if n is None:
        return None
    # Some feeds report latency in seconds (e.g. monosans' `timeout`); treat values
    # under 10 as seconds and rescale to ms only then.
    return n * 1000.0 if n < 10.0 else n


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


class PlainListSource(Source):
    """Base for the many GitHub feeds that publish plain ``protocol://ip:port`` lists.

    A subclass sets ``name`` and ``urls`` (each tagged with its default protocol), e.g.::

        class TheSpeedXSource(PlainListSource):
            name = "thespeedx"
            urls = [("http", "https://.../http.txt"),
                    ("socks5", "https://.../socks5.txt")]

    ``fetch`` reads every URL (skipping any that fail) and merges the parsed endpoints,
    capped at ``max_items``.
    """

    name: str
    #: List of (default_protocol, url) pairs. Protocol may be "" to let each line decide.
    urls: list[tuple[str, str]] = []
    timeout: float = 45.0
    max_items: int | None = None

    def __init__(self, timeout: float | None = None, client: Any | None = None,
                 max_items: int | None = None) -> None:
        self._client = client
        if timeout is not None:
            self.timeout = timeout
        if max_items is not None:
            self.max_items = max_items

    async def fetch(self) -> list[EgressCandidate]:
        from ..scheduling import interleave
        buckets: dict[str, list[EgressCandidate]] = {}
        self.last_report = {}
        async def one(default_proto: str, url: str) -> None:
            try:
                text = await get_text(url, client=self._client, timeout=self.timeout)
                if len(text) > 16 * 1024 * 1024:
                    raise ValueError("source_size_limit")
                batch = parse_plain(text, source=self.name, default_proto=default_proto or "http")
                buckets[url] = batch
                self.last_report[url] = {"parsed": len(batch)}
            except Exception as exc:
                self.last_report[url] = {"parsed": 0, "error_type": type(exc).__name__}
        await asyncio.gather(*(one(proto, url) for proto, url in self.urls))
        # Restore configured order after concurrent downloads complete.
        out = interleave({url: buckets[url] for _, url in self.urls if url in buckets})
        return out[:self.max_items] if self.max_items else out
