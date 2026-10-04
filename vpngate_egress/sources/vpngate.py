"""VPNGate source adapter.

Reuses the battle-tested CSV parser/logic from the parent ``vpngate_egress.fetch`` and
normalizes its ``ServerProfile`` rows into ``EgressCandidate`` objects.
"""
from __future__ import annotations

import asyncio
import ipaddress
from typing import Any

from .base import EgressCandidate, Source

DEFAULT_URL = "https://www.vpngate.net/api/iphone/"


class VPNGateSource(Source):
    """Fetch VPNGate's volunteer OpenVPN server list and normalize to candidates."""

    name = "vpngate"

    def __init__(self, url: str = DEFAULT_URL, timeout: float = 45.0,
                 client: Any | None = None) -> None:
        self.url = url
        self.timeout = timeout
        self._client = client

    async def fetch(self) -> list[EgressCandidate]:
        from vpngate_egress.fetch import parse_vpngate_csv, supports_openvpn

        text = await self._download()
        profiles = parse_vpngate_csv(text)
        out: list[EgressCandidate] = []
        for profile in profiles:
            if not supports_openvpn(profile):
                continue
            ip = _validate_ipv4(profile.server_ip)
            if ip is None:
                continue
            out.append(
                EgressCandidate(
                    source=self.name,
                    protocol="openvpn",
                    endpoint=f"{profile.server_ip}:{_ovpn_port(profile.ovpn_config)}",
                    ovpn_config=profile.ovpn_config,
                    country=profile.country_short or profile.country_long or None,
                    uptime=_norm_scale(profile.uptime),
                    latency_ms=profile.ping if profile.ping and profile.ping > 0 else None,
                    extra={"hostname": profile.hostname, "score": profile.score,
                           "speed": profile.speed, "operator": profile.operator,
                           "log_type": profile.log_type},
                )
            )
        return out

    async def _download(self) -> str:
        import urllib.request
        if self._client is not None:
            resp = await self._client.get(self.url, timeout=self.timeout)
            resp.raise_for_status()
            return resp.text
        # Sync fallback off the event loop so we don't block the pool's gather.
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_fetch)

    def _sync_fetch(self) -> str:
        import urllib.request
        with urllib.request.urlopen(self.url, timeout=self.timeout) as resp:
            return resp.read().decode("utf-8")


def _validate_ipv4(value: str) -> str | None:
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return None
    if addr.version != 4:
        return None
    return str(addr)


def _ovpn_port(ovpn_config: str) -> int:
    import re
    m = re.search(r"(?mi)^\s*remote\s+\S+\s+(\d+)", ovpn_config)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return 1194


def _norm_scale(uptime: float) -> float | None:
    """VPNGate uptime is reported as e.g. 930 (hours up); clamp to a 0..1 score proxy."""
    if uptime is None:
        return None
    if 0.0 < uptime <= 1.0:
        return uptime
    # Treat raw hours as fractional-of-a-week stability (cap at 1.0).
    return max(0.0, min(1.0, uptime / (7 * 24)))
