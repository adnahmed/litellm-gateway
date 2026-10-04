"""Probe each worker proxy for its public exit IP.

These helpers are used both by the standalone controller and (optionally) by the
LiteLLM egress manager's health loop. Verification semantics are shared with the
sing-box backend via ``vpngate_egress.verification.verify_public_ipv4`` (reflector
quorum), so OpenVPN/raw proxy and sing-box agree on what counts as verified.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
from typing import Any

import httpx

DEFAULT_TIMEOUT = 12.0

from .verification import verify_public_ipv4


def normalize_ip(value: Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip().strip('"')
    if not raw:
        return None
    try:
        return str(ipaddress.ip_address(raw))
    except ValueError:
        return None


def _ip_from_response(response: httpx.Response) -> str | None:
    ctype = response.headers.get("content-type", "").lower()
    if "json" in ctype:
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            for key in ("ip", "query", "address"):
                parsed = normalize_ip(payload.get(key))
                if parsed:
                    return parsed
    return normalize_ip(response.text)


async def probe_exit_ip(proxy_url: str, *, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Return the public exit IP seen through the given proxy (reflector quorum)."""
    return await verify_public_ipv4(
        proxy_url,
        timeout=timeout,
    )


async def probe_workers(workers: dict[str, str], *, timeout: float = DEFAULT_TIMEOUT) -> dict[str, dict[str, Any]]:
    """Probe all worker proxies concurrently. Returns {worker_id: result}."""
    async def _one(wid: str, proxy: str) -> tuple[str, dict[str, Any]]:
        res = await probe_exit_ip(proxy, timeout=timeout)
        res["worker_id"] = wid
        res["proxy_url"] = proxy
        return wid, res

    tasks = [_one(wid, proxy) for wid, proxy in workers.items()]
    results = await asyncio.gather(*tasks)
    return dict(results)


def group_by_exit(probed: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Group healthy worker ids by their verified exit IP. Workers without a verified
    IP or with an error are omitted from the grouping (they are 'unhealthy')."""
    groups: dict[str, list[str]] = {}
    for wid, res in probed.items():
        if not res.get("verified") or not res.get("exit_ip"):
            continue
        groups.setdefault(str(res["exit_ip"]), []).append(wid)
    return groups
