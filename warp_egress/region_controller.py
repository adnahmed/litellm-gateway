"""Independent, backend-neutral country-evidence loop for the normal Compose stack.

Only probes public HTTPS geolocation reflectors through registered, verified exits.
Never imports the retired WARP manager, handles provider keys, rotates a lease,
or changes the region policy. Google rejections still override reflector evidence.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from typing import Any

from .regions import COUNTRY_TTL, refresh_country_evidence
from .state import EgressState

logger = logging.getLogger("egress.regions")


def status_key(state: EgressState) -> str:
    return f"{state.prefix}:region_controller:status"


async def run(*, interval: float = 30.0, once: bool = False) -> None:
    if interval < 1:
        raise ValueError("region refresh interval must be at least one second")
    state = EgressState()
    try:
        while True:
            started = time.time()
            try:
                await state.redis.hset(status_key(state), mapping={"last_started_at": str(started)})
                diagnostics: dict[str, Any] = {}
                counts = await refresh_country_evidence(state, diagnostics=diagnostics)
                finished = time.time()
                record: dict[str, Any] = {
                    "last_completed_at": str(finished),
                    "duration_seconds": str(round(finished - started, 3)),
                    "counts": json.dumps(counts, sort_keys=True),
                    "diagnostics": json.dumps(diagnostics, sort_keys=True),
                    "last_error_type": "country_task_errors" if diagnostics.get("task_errors") else "",
                }
                await state.redis.hset(status_key(state), mapping=record)
                # This heartbeat means the scan completed, NOT that Gemini is ready.
                await state.redis.expire(status_key(state), max(COUNTRY_TTL * 3, 3600))
                logger.info("egress_region_scan %s", json.dumps({**counts, **{k: v for k, v in diagnostics.items() if k != "probe_samples"}, "duration_seconds": round(finished-started, 3)}, sort_keys=True))
            except Exception as exc:
                # Do not dump proxy URLs, credentials or reflector response bodies.
                logger.warning("egress_region_scan_failed type=%s", type(exc).__name__)
                try:
                    await state.redis.hset(status_key(state), mapping={
                        "last_error_type": type(exc).__name__,
                        "last_error_at": str(time.time()),
                    })
                except Exception:
                    pass
                if once:
                    raise
            if once:
                return
            await asyncio.sleep(interval)
    finally:
        await state.redis.aclose()


async def healthcheck() -> int:
    state = EgressState()
    try:
        record = await state.redis.hgetall(status_key(state))
        stamp = float(record.get("last_completed_at", "0"))
        # Report a stuck/missing scan independently of exit availability.
        return 0 if stamp > 0 and 0 <= time.time() - stamp <= COUNTRY_TTL else 1
    except Exception:
        return 1
    finally:
        await state.redis.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="refresh country evidence once, then exit")
    parser.add_argument("--healthcheck", action="store_true", help="check the Redis scan heartbeat; no external probes")
    parser.add_argument("--interval", type=float, default=float(os.getenv("EGRESS_REGION_LOOP_SECONDS", "30")))
    args = parser.parse_args()
    if args.healthcheck:
        return asyncio.run(healthcheck())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(run(interval=args.interval, once=args.once))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
