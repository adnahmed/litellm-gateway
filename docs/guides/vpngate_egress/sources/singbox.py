"""Non-WARP sing-box candidate feeds: verified, secondary, and broader discovery.

Each feed publishes a machine-readable ``singbox.json`` whose ``outbounds`` array contains
ready-to-run sing-box server outbounds (vless / vmess / trojan / shadowsocks / hysteria2 /
tuic). A node carries everything needed to build a standalone sing-box config, but -- like
an OpenVPN route -- it is a *candidate*, not a *worker*: there is no proxy URL until a
sing-box child is spawned with a local SOCKS5 inbound. The singbox controller owns that
materialization (``singbox_controller``); this adapter only normalizes the feed.

Two publishers supply the normal discovery feeds:

  * 0xRadikal/Free-v2ray-Configs ``verified/singbox.json`` (primary; the ``verified``
    cascade filters out configs that failed a real proxied request in the upstream run).
    ``index.json`` is the integration contract finding the current artifact path.
  * Au1rxx/free-vpn-subscriptions ``output/singbox.json`` (secondary / fill).

The optional third feed is 0xRadikal ``all/singbox.json``, a broader universe
from the SAME publisher; it is not a third independent source.

The server address is NOT necessarily the public exit (CDNs and relays are common).
Only a proxied reflector quorum can establish exit identity. The node's
own outbound dict is carried in ``extra["singbox_outbound"]`` for the materializer.
"""
from __future__ import annotations

import json
import os
import logging
from urllib.parse import urljoin, urlsplit
from typing import Any

from .base import EgressCandidate, Source

# 0xRadikal machine-readable index (integration contract). The real artifact path is read
# from cascade_categories.verified.files.singbox_json on every fetch rather than hardcoded.
RADIKAL_INDEX_URL = "https://raw.githubusercontent.com/0xRadikal/Free-v2ray-Configs/main/index.json"
RADIKAL_INDEX_URL_MIRROR = "https://cdn.jsdelivr.net/gh/0xRadikal/Free-v2ray-Configs@main/index.json"
# Hard fallback artifact (if the index fetch fails, use the well-known path).
RADIKAL_SINGBOX_FALLBACK = "https://raw.githubusercontent.com/0xRadikal/Free-v2ray-Configs/main/verified/singbox.json"
RADIKAL_SINGBOX_FALLBACK_MIRROR = "https://cdn.jsdelivr.net/gh/0xRadikal/Free-v2ray-Configs@main/verified/singbox.json"

AU1RXX_SINGBOX_URL = "https://raw.githubusercontent.com/Au1rxx/free-vpn-subscriptions/main/output/singbox.json"
AU1RXX_SINGBOX_URL_MIRROR = "https://cdn.jsdelivr.net/gh/Au1rxx/free-vpn-subscriptions@main/output/singbox.json"

SUPPORTED_TYPES = {"vless", "vmess", "trojan", "shadowsocks", "hysteria2", "tuic"}
# Only these standalone outbound types may become managed workers.
ROUTABLE_TYPES = SUPPORTED_TYPES


def _http_client() -> Any:
    return None


async def _get_bytes(url: str, client: Any, timeout: float) -> bytes:
    if client is not None:
        resp = await client.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.content
    import asyncio
    import urllib.request

    def _sync() -> bytes:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read()

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync)


def _clean(server: Any) -> str | None:
    if server is None:
        return None
    s = str(server).strip()
    return s or None


def _outbounds_from_singbox_json(content: bytes) -> list[dict]:
    try:
        if len(content) > 32 * 1024 * 1024:
            return []
        data = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    obs = data.get("outbounds")
    if not isinstance(obs, list):
        return []
    out = []
    for o in obs:
        if not isinstance(o, dict):
            continue
        t = str(o.get("type") or "").strip()
        if t not in ROUTABLE_TYPES:
            continue
        server = _clean(o.get("server"))
        port = o.get("server_port")
        if not server:
            continue
        try:
            port_i = int(port)
        except (TypeError, ValueError):
            continue
        if not (1 <= port_i <= 65535):
            continue
        # A standalone worker must not inherit another outbound, local interface,
        # config-file paths, plugins or a WireGuard/WARP endpoint from the full feed.
        if any(o.get(k) for k in ("detour", "bind_interface", "netns", "plugin", "plugin_opts")):
            continue
        out.append(o)
    return out


def _candidates_from_outbounds(source: str, outbounds: list[dict]) -> list[EgressCandidate]:
    out: list[EgressCandidate] = []
    for o in outbounds:
        server = str(o.get("server"))
        port = int(o.get("server_port"))
        endpoint = f"{server}:{port}"
        out.append(
            EgressCandidate(
                source=source,
                protocol="singbox",
                endpoint=endpoint,
                reported_exit_ip=None,  # server/listener address is NOT measured exit evidence
                extra={"singbox_outbound": o},
            )
        )
    return out


class SingboxRadikalSource(Source):
    """0xRadikal verified sing-box feed (primary)."""

    name = "0xradikal-singbox"

    def __init__(
        self,
        index_url: str = RADIKAL_INDEX_URL,
        index_url_mirror: str = RADIKAL_INDEX_URL_MIRROR,
        fallback_url: str = RADIKAL_SINGBOX_FALLBACK,
        fallback_url_mirror: str = RADIKAL_SINGBOX_FALLBACK_MIRROR,
        timeout: float = 60.0,
        client: Any | None = None,
        max_items: int | None = None,
    ) -> None:
        self.index_url = index_url
        self.index_url_mirror = index_url_mirror
        self.fallback_url = fallback_url
        self.fallback_url_mirror = fallback_url_mirror
        self.timeout = timeout
        self._client = client
        self.max_items = max_items
        self.last_report = {}

    async def _resolve_artifact_url(self) -> str | None:
        """Read the current verified singbox artifact path from the index (with mirror
        fallback). Returns None if no index can be reached; caller falls back."""
        for url in (self.index_url, self.index_url_mirror):
            try:
                content = await _get_bytes(url, self._client, self.timeout)
                data = json.loads(content.decode("utf-8"))
                singbox = (
                    data
                    .get("cascade_categories", {})
                    .get("verified", {})
                    .get("files", {})
                    .get("singbox_json")
                )
                if isinstance(singbox, str) and singbox:
                    resolved = urljoin(RADIKAL_INDEX_URL, singbox)
                    if resolved.startswith(("https://raw.githubusercontent.com/0xRadikal/Free-v2ray-Configs/",
                                            "https://cdn.jsdelivr.net/gh/0xRadikal/Free-v2ray-Configs@")):
                        return resolved
            except Exception as exc:  # try mirror
                self.last_report[url] = {"error_type": type(exc).__name__}
                continue
        return None

    async def _fetch_singbox(self) -> list[EgressCandidate]:
        # Prefer the currently-published artifact URL (index is the contract), then the
        # well-known fallback path, each with a jsDelivr mirror for resilience.
        urls: list[str] = []
        artifact = await self._resolve_artifact_url()
        if artifact:
            urls.append(artifact)
            mirror = github_mirror(artifact)
            if mirror:
                urls.append(mirror)
        urls.append(self.fallback_url)
        urls.append(self.fallback_url_mirror)
        for url in dict.fromkeys(urls):
            try:
                content = await _get_bytes(url, self._client, self.timeout)
                obs = _outbounds_from_singbox_json(content)
                self.last_report[url] = {"parsed": len(obs), "bytes": len(content)}
                if obs:
                    return _candidates_from_outbounds(self.name, obs)
            except Exception as exc:  # try next mirror
                self.last_report[url] = {"error_type": type(exc).__name__}
                continue
        return []

    async def fetch(self) -> list[EgressCandidate]:
        out = await self._fetch_singbox()
        if self.max_items is not None:
            out = out[: self.max_items]
        return out


class SingboxAu1rxxSource(Source):
    """Au1rxx free-vpn-subscriptions sing-box feed (secondary / fill)."""

    name = "au1rxx-singbox"

    def __init__(
        self,
        url: str = AU1RXX_SINGBOX_URL,
        url_mirror: str = AU1RXX_SINGBOX_URL_MIRROR,
        timeout: float = 60.0,
        client: Any | None = None,
        max_items: int | None = None,
    ) -> None:
        self.url = url
        self.url_mirror = url_mirror
        self.timeout = timeout
        self._client = client
        self.max_items = max_items
        self.last_report = {}

    async def fetch(self) -> list[EgressCandidate]:
        for url in (self.url, self.url_mirror):
            try:
                content = await _get_bytes(url, self._client, self.timeout)
                obs = _outbounds_from_singbox_json(content)
                self.last_report[url] = {"parsed": len(obs), "bytes": len(content)}
                if not obs:
                    continue
                out = _candidates_from_outbounds(self.name, obs)
                if self.max_items is not None:
                    out = out[: self.max_items]
                return out
            except Exception as exc:  # try mirror
                self.last_report[url] = {"error_type": type(exc).__name__}
                continue
        return []

def github_mirror(url: str) -> str | None:
    p = urlsplit(url)
    if p.hostname != "raw.githubusercontent.com":
        return None
    parts = p.path.strip("/").split("/")
    if len(parts) < 4:
        return None
    owner, repo, ref = parts[:3]
    return f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{ref}/{'/'.join(parts[3:])}"


class SingboxRadikalAllSource(SingboxAu1rxxSource):
    """Wider reservoir, not independently verified or an independent publisher."""
    name = "0xradikal-all-singbox"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            url="https://raw.githubusercontent.com/0xRadikal/Free-v2ray-Configs/main/all/singbox.json",
            url_mirror="https://cdn.jsdelivr.net/gh/0xRadikal/Free-v2ray-Configs@main/all/singbox.json",
            **kwargs,
        )


def build_singbox_sources(client: Any | None = None) -> list[Source]:
    sources: list[Source] = [SingboxRadikalSource(client=client), SingboxAu1rxxSource(client=client)]
    if os.getenv("EGRESS_SINGBOX_INCLUDE_ALL", "true").lower() in {"1", "true", "yes", "on"}:
        sources.append(SingboxRadikalAllSource(client=client))
    return sources
