"""Exercise the quota read path using the installed SDK and Redis, not an LLM.

Default: run isolated, expiring Redis fixtures, then READ the real inventory.
--read-only: skip fixtures; only read the real inventory. Neither mode resets
real counters/cooldowns or sends provider requests. Run after restarting LiteLLM:
  docker compose -f docs/guides/docker-compose.litellm.yml exec -T litellm \
    python /app/scripts/check_quota_guard.py

PASS verifies quota evaluation, not provider credentials, capacity or completions.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import importlib
import sys
import time
import uuid
from pathlib import Path
from typing import Any


class CheckFailed(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


async def exercise_backend(module: Any, client: Any) -> int:
    """Use the production reader/writer against our own temporary namespace.

    TTLs are set in the same transaction as fixture values. Cleanup deletes only
    the exact known fixture keys, never a SCAN pattern or any real quota state.
    """
    backend = copy.copy(module._backend)
    backend.redis = client
    backend.prefix = f"{module._backend.prefix}:diagnostic:{uuid.uuid4().hex}"
    rolling = {"metric": "requests", "window": "rolling", "window_seconds": 60, "limit": 2}
    daily = {"metric": "requests", "window": "rolling", "window_seconds": 86400, "limit": 100}
    calendar = {"metric": "tokens", "window": "calendar", "calendar": "day", "timezone": "UTC", "limit": 1000}
    anchored = {"metric": "tokens", "window": "anchored", "window_seconds": 300, "limit": 10}
    backend.pools = {"test:windows": {"credential": "test", "limits": [rolling, daily, calendar, anchored]}}
    backend.model_pools = {"test-lane": ["test:windows"]}
    backend.families = {"test-family": ["test-lane"]}
    backend.lane_profiles = {}
    backend.lane_credentials = {"test-lane": "test"}
    backend.lane_priorities = {"test-lane": 1}
    backend.family_priorities = {"test-family": 1}
    now = time.time()
    minute_key = backend._rolling_key("test:windows", rolling)
    day_key = backend._rolling_key("test:windows", daily)
    calendar_key, _ = backend._calendar_key("test:windows", calendar, now)
    anchor_key = backend._anchor_key("test:windows", anchored)
    anchored_key = backend._anchored_usage_key("test:windows", anchored)
    cooldown_key = backend._cooldown_key("test:windows")
    fixture_keys = (minute_key, day_key, calendar_key, anchor_key, anchored_key, cooldown_key)
    # Instrumentation belongs to this short-lived checker process, not the
    # serving proxy's metrics registry. Suppress fixture metric labels entirely.
    gauges = {name: getattr(module, name) for name in ("_QUOTA_USED", "_QUOTA_COOLDOWN")}
    for name in gauges:
        setattr(module, name, None)
    passed = 0
    try:
        pipe = client.pipeline(transaction=True)
        # The daily counter is small relative to its limit but greater than the
        # minute limit. It must not overwrite the separate minute reading.
        pipe.zadd(minute_key, {"stale|999": now - 120, "recent|1": now})
        pipe.expire(minute_key, 120)
        pipe.zadd(day_key, {"today|10": now})
        pipe.expire(day_key, 120)
        pipe.set(calendar_key, "3", ex=120)
        pipe.set(anchor_key, str(now - 600), ex=120)
        pipe.set(anchored_key, "10", ex=120)  # expired anchor: usage must be zero
        await pipe.execute()

        async def verdict() -> dict[str, Any]:
            return (await backend.candidates_available_bulk(["test-family"]))["test-family"]

        result = await verdict()
        require(result["available"], "rolling/calendar/expired-anchor fixture should be available")
        require(abs(result["headroom"]["test:windows"] - 0.5) < 1e-9, "minute/day headroom readings collided")
        passed += 1
        # Exercise the actual sorted-set writer before the next bulk read. The
        # old GET implementation crashed as soon as this type of key existed.
        await backend.record("test:windows", "requests", 1.0)
        result = await verdict()
        require(not result["available"], "rolling request limit was not enforced")
        require(any("rolling_60s" in reason for reason in result["reasons"]), "blocked rule lacks its window")
        passed += 1
        # reset ONLY the isolated fixture, never a real pool.
        await client.delete(minute_key)
        await client.set(anchor_key, str(time.time()), ex=120)
        require(not (await verdict())["available"], "active anchored limit was not enforced")
        passed += 1
        await client.set(anchored_key, "0", ex=120)
        require((await verdict())["available"], "cleared test anchor usage should be available")
        passed += 1
        await client.set(cooldown_key, str(time.time() + 60), ex=120)
        require(not (await verdict())["available"], "cooldown was ignored")
        passed += 1
        await client.delete(cooldown_key)
        await client.set(calendar_key, "1000", ex=120)
        # Calendar rollover at UTC midnight is not a reader error. The fixed
        # bucket assertion is skipped if the check happens to cross that edge.
        current_calendar_key, _ = backend._calendar_key("test:windows", calendar, time.time())
        if current_calendar_key == calendar_key:
            require(not (await verdict())["available"], "calendar limit was not enforced")
            passed += 1
        require(await client.type(day_key) in ("zset", b"zset"), "test rolling counter type was altered")
        passed += 1
        return passed
    finally:
        for name, metric in gauges.items():
            setattr(module, name, metric)
        await client.delete(*fixture_keys)


async def run_checks(module: Any, *, read_only: bool = False) -> int:
    backend = module._backend
    try:
        if not read_only:
            count = await exercise_backend(module, backend.redis)
            print(f"PASS: {count} isolated Redis quota checks (temporary fixture keys removed).")
        # Direct backend call intentionally does NOT invoke the fail-open router
        # policy: an unavailable Redis is a failed diagnostic, not a green light.
        candidates = list(backend.families) or list(backend.model_pools)
        require(bool(candidates), "quota inventory has no configured candidates")
        result = await backend.candidates_available_bulk(candidates)
        require(set(result) == set(candidates), "quota evaluation returned an incomplete inventory")
        available = sum(bool(item["available"]) for item in result.values())
        blocked = len(result) - available
        print(f"PASS: live quota evaluation: {len(result)} candidates; {available} available; {blocked} blocked.")
        print("No real counters/cooldowns reset; no LLM requests sent.")
        if not available:
            print("ATTENTION: quota evaluation works, but no candidate is currently eligible.")
            return 2
        print("PASS means quota evaluation works, not that every provider/model can complete a request.")
        return 0
    finally:
        await backend.redis.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-only", action="store_true", help="Read real quota state only; do not create test keys")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        module = importlib.import_module("plugins.provider_quota_guard")
        return asyncio.run(run_checks(module, read_only=args.read_only))
    except Exception as exc:
        # Avoid printing credentials embedded in a connection URL or arbitrary
        # upstream exception payload. Invariant messages are locally controlled.
        if isinstance(exc, CheckFailed):
            detail = str(exc)
        elif "WRONGTYPE" in str(exc):
            detail = "Redis WRONGTYPE: check that the patched plugin is mounted; do not flush Redis"
        else:
            detail = "quota check failed; inspect plugin/config and Redis connectivity inside the LiteLLM container"
        print(f"FAIL [{type(exc).__name__}]: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
