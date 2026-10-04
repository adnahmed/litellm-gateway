"""Shared state helpers for the VpnGate egress pool.

The authoritative worker/lease state lives in the (reused) main egress Redis state
module (``warp_egress.state``). This module just re-exports the worker-list parser so
the controller and manager can build the worker map from the same env var, plus a small
wrapper to read worker exit state out of Redis if the manager is running.
"""
from __future__ import annotations

import os
from typing import Any

# Reuse the exact same parser contract as the WARP manager: worker-id=http://host:port
from . import health  # noqa: F401  (keep module importable)


def parse_egress_workers(raw: str | None) -> dict[str, str]:
    """Parse 'name=http://host:port,...' into {name: url}. Mirrors
    warp_egress.state.parse_workers so either egress backend can use the same env var.
    """
    out: dict[str, str] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid egress worker entry {item!r}; expected worker-id=http://host:port")
        worker_id, proxy_url = item.split("=", 1)
        worker_id = worker_id.strip()
        proxy_url = proxy_url.strip()
        if not worker_id or not proxy_url.startswith(("http://", "https://", "socks5://", "socks5h://")):
            raise ValueError(f"invalid egress worker entry {item!r}")
        out[worker_id] = proxy_url
    return out


def worker_exits_from_redis(redis_prefix: str = "litellm:warp_egress:v1") -> dict[str, tuple[str, bool, str]]:
    """(Optional) read worker exit state that the manager already wrote to Redis.

    Returns {worker_id: (exit_ip, exit_verified, state)}. The controller can prefer
    this over live probing when the manager is running, to avoid extra egress load.
    We do not import redis here to keep deps light for offline assignment tooling.
    """
    try:
        from redis.asyncio import Redis  # type: ignore
    except Exception:
        return {}

    async def _read():
        url = os.getenv("WARP_EGRESS_REDIS_URL") or os.getenv("REDIS_URL")
        redis = Redis.from_url(url, decode_responses=True) if url else None
        if redis is None:
            return {}
        workers: dict[str, Any] = {}
        try:
            async for key in redis.scan_iter(f"{redis_prefix}:worker:*"):
                wid = key.rsplit(":", 1)[-1]
                d = await redis.hgetall(key)
                workers[wid] = (
                    str(d.get("exit_ip") or ""),
                    d.get("exit_verified") == "1",
                    str(d.get("state") or "active"),
                )
        finally:
            await redis.aclose()
        return workers

    try:
        import asyncio
        return asyncio.run(_read())
    except Exception:
        return {}
