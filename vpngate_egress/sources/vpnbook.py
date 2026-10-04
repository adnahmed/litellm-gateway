"""VPNBook source adapter.

VPNBook publishes a handful of OpenVPN configs with *shared* credentials that rotate
regularly. It only ever adds a small number of independent exits, so it is treated as
supplemental OpenVPN diversity -- never a primary supply. We fetch its marker page to
confirm the source is reachable, then pull the small set of configs it exposes.

Because VPNBook's shared credentials rotate and must be re-scraped with each refresh,
we lean on the worker container's configuration: OpenVPN cannot retry an auth challenge
forever, so a stale-credential worker fails the health probe and the controller simply
does not keep it. To keep this source honest and non-flaky, we only ship candidates here
when we can also resolve the current shared username/password; if that scrape fails we
return [] (better zero than poisoned candidates).
"""
from __future__ import annotations

import asyncio
import re
from typing import Any

from .base import EgressCandidate, Source

MARKER_URL = "https://www.vpnbook.com/"
CONFIGS_INDEX = "https://www.vpnbook.com/freevpn"


class VPNBookSource(Source):
    name = "vpnbook"

    def __init__(self, timeout: float = 45.0, client: Any | None = None,
                 max_items: int | None = 12) -> None:
        self.timeout = timeout
        self._client = client
        self.max_items = max_items

    async def fetch(self) -> list[EgressCandidate]:
        # Small, optional source: if it fails, return [] rather than poisoning the pool.
        try:
            return await self._fetch()
        except Exception:
            return []

    async def _get_text(self, url: str) -> str:
        if self._client is not None:
            resp = await self._client.get(url, timeout=self.timeout,
                                          follow_redirects=True)
            resp.raise_for_status()
            return resp.text
        import urllib.request
        loop = asyncio.get_event_loop()

        def _sync() -> str:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read().decode("utf-8")

        return await loop.run_in_executor(None, _sync)

    async def _fetch(self) -> list[EgressCandidate]:
        html = await self._get_text(MARKER_URL)
        creds = _scrape_credentials(html)
        if not creds:
            return []  # can't provide auth; don't ship unauthenticated configs
        username, password = creds

        index = await self._get_text(CONFIGS_INDEX)
        # Find tcp config download links (vpnbook provides per-server zip/tcp configs).
        links = _config_links(index)
        out: list[EgressCandidate] = []
        for url in links[: self.max_items or 12]:
            cfg = await self._download_config(url)
            if not cfg:
                continue
            cfg = _inject_auth(cfg, username, password)
            ip = _config_remote_ip(cfg)
            if not ip:
                continue
            port = _config_remote_port(cfg)
            out.append(
                EgressCandidate(
                    source=self.name,
                    protocol="openvpn",
                    endpoint=f"{ip}:{port}",
                    ovpn_config=cfg,
                    country=_guess_country(cfg, url),
                )
            )
        return out

    async def _download_config(self, url: str) -> str | None:
        try:
            text = await self._get_text(url)
        except Exception:
            return None
        # Some links point at .zip bundles; we can't unzip an auth'd download reliably
        # here, so only accept plain config text.
        if "client\n" in text or "dev tun" in text or "remote " in text:
            return text
        # Zip bundle: skip (rare; handled as manual if needed).
        return None

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"<VPNBookSource name={self.name!r}>"


def _scrape_credentials(html: str) -> tuple[str, str] | None:
    # VPNBook's front page lists "Username: vpnbook" and "Password: <x>" + a captcha.
    # We only pick up the free username; the password is behind a (captcha-laden) flip.
    # If we can't get both we treat the source as unavailable rather than guess.
    user = re.search(r"(?i)Username[:<>\"']{1,4}\s*([A-Za-z0-9]+)", html)
    pw = re.search(r"(?i)Password[:<>\"']{1,4}\s*([A-Za-z0-9]+)", html)
    if not user or not pw:
        return None
    return user.group(1), pw.group(1)


def _config_links(index_html: str) -> list[str]:
    # Marker: VPNBook serves configs at /vpnbook-<server>-tcp{,-443}.ovpn etc.
    links: list[str] = []
    for m in re.finditer(r"href=[\"']([^\"']*\.ovpn)[\"']", index_html, re.I):
        links.append(m.group(1))
    # Resolve relative to site root.
    return [u if u.startswith("http") else "https://www.vpnbook.com/" + u.lstrip("/") for u in links]


def _inject_auth(cfg: str, username: str, password: str) -> str:
    # Replace any existing auth-user-pass line with inline shared creds. VPNBook has no
    # per-user certs, so inline auth is the only way OpenVPN can connect non-interactively.
    lines = []
    for line in cfg.splitlines():
        if re.match(r"(?i)\s*auth-user-pass\b", line):
            lines.append("auth-user-pass")
            lines.append(username)
            lines.append(password)
            continue
        lines.append(line)
    return "\n".join(lines)


def _config_remote_ip(cfg: str) -> str | None:
    import ipaddress
    m = re.search(r"(?mi)^\s*remote\s+([0-9a-fA-F.:]+)\s+\d+", cfg)
    if not m:
        return None
    try:
        return str(ipaddress.ip_address(m.group(1)))
    except ValueError:
        return None


def _config_remote_port(cfg: str) -> int:
    import re
    m = re.search(r"(?mi)^\s*remote\s+\S+\s+(\d+)", cfg)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return 1194


def _guess_country(cfg: str, url: str) -> str | None:
    m = re.search(r"(?i)vpnbook[-_]([a-z]{2,3})\b", url)
    if m:
        return m.group(1).upper()
    return None
