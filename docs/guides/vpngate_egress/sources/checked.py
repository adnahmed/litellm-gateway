"""Publisher-checked public feeds: prioritization hints, never admission evidence.

Attribution/format references: ../CHECKED_SOURCES.md. No upstream scripts execute.
All rows pass the existing literal-public-address and protocol parser.
"""
from __future__ import annotations
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from typing import Any
from .base import EgressCandidate, Source
from .common import PlainListSource, get_text, parse_plain

RAW = 'https://raw.githubusercontent.com'


def _num(value: Any, *, scale: float = 1) -> float | None:
    try:
        n = float(value) * scale
        return n if math.isfinite(n) and n >= 0 else None
    except (ValueError, TypeError):
        return None


def _stamp(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return dt.replace(tzinfo=dt.tzinfo or timezone.utc).timestamp()
    except ValueError:
        return None


def parse_checked_json(text: str, *, source: str) -> list[EgressCandidate]:
    if len(text) > 8*1024*1024:
        raise ValueError('checked_feed_size_limit')
    data = json.loads(text)
    updated = data.get('updatedAt') if isinstance(data, dict) else None
    rows = data.get('proxies') if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError('checked_feed_requires_array')
    out = []
    for row in rows:
        if not isinstance(row, dict) or row.get('username') or row.get('password'):
            continue
        proto = str(row.get('protocol') or row.get('type') or '').lower()
        # Preserve explicit transport schemes. Do not reinterpret TLS-to-proxy as
        # HTTP CONNECT or import SOCKS4 into a client that does not support it.
        if proto not in {'http', 'https', 'socks5'}:
            continue
        host, port = str(row.get('ip') or row.get('host') or ''), row.get('port')
        endpoint = f'[{host}]:{port}' if ':' in host and not host.startswith('[') else f'{host}:{port}'
        candidates = parse_plain(f'{proto}://{endpoint}', source=source)
        if not candidates:
            continue
        latency = _num(row.get('latencyMs') if source == 'proxmint' else row.get('latency_ms'))
        if source == 'naravid19':
            latency = _num(row.get('timeout'), scale=1000)
        metadata = {
            'publisher_checked': True, 'publisher_latency_ms': latency,
            'publisher_score': _num(row.get('score')),
            'publisher_uptime_pct': _num(row.get('uptimePct')),
            'publisher_streak': _num(row.get('streak')),
            'publisher_updated_at': _stamp(row.get('updated_utc') or updated),
            'publisher_protocol': str(row.get('protocol') or row.get('type')),
        }
        # DO NOT import exit_ip, geography or verification timestamps as facts.
        # Retain scores in extra only, avoiding upstream metadata rejection gates.
        out.append(replace(candidates[0], extra={k:v for k,v in metadata.items() if v is not None}))
    return out


class CheckedJsonSource(Source):
    url: str
    def __init__(self, client=None, timeout=25.0, max_items=None):
        self._client, self.timeout, self.max_items = client, timeout, max_items
        self.last_report = {}
    async def fetch(self) -> list[EgressCandidate]:
        text = await get_text(self.url, client=self._client, timeout=self.timeout)
        out = parse_checked_json(text, source=self.name)
        self.last_report = {self.url: {'parsed': len(out), 'publisher_checked_claim': True}}
        return out[:self.max_items] if self.max_items is not None else out


class ProxmintSource(CheckedJsonSource):
    name = 'proxmint'
    url = f'{RAW}/proxmint/free-proxy-list/main/proxies/all.json'


class NaravidSource(CheckedJsonSource):
    name = 'naravid19'
    # The README's root *.txt links lag the repository layout. JSON is explicit.
    url = f'{RAW}/naravid19/checked-proxies/main/proxies_pretty.json'


class ThordataSource(CheckedJsonSource):
    name = 'thordata'
    url = f'{RAW}/Thordata/awesome-free-proxy-list/main/proxies/json/all.json'


class KangCheckedSource(PlainListSource):
    name = 'kangproxy-tested'
    urls = [('', f'{RAW}/officialputuid/KangProxy/main/xResults/RAW.txt')]


class VannCheckedSource(PlainListSource):
    name = 'vann-checked'
    urls = [('http', f'{RAW}/Vann-Dev/proxy-list/main/proxies/https-tested/{site}.txt')
            for site in ('google', 'microsoft')]


class ElliottCheckedSource(PlainListSource):
    name = 'elliott-checked'
    urls = [('', f'{RAW}/elliottophellia/proxylist/master/results/pmix_checked.txt')]


def checked_sources(client=None) -> list[Source]:
    return [cls(client=client) for cls in (ProxmintSource, NaravidSource, ThordataSource,
                                         KangCheckedSource, VannCheckedSource, ElliottCheckedSource)]
