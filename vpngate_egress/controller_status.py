"""Small Redis status records, independent of lease records; never store secrets."""
from __future__ import annotations
import asyncio
import json
import time
from typing import Any

async def status(state: Any, backend: str, **fields: Any) -> None:
    await state.redis.hset(f"{state.prefix}:controller:{backend}:status", mapping={
        k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list, bool)) else str(v)
        for k, v in fields.items()
    })

async def heartbeat(state: Any, backend: str) -> None:
    while True:
        try:
            await status(state, backend, heartbeat_at=time.time())
        except Exception:
            pass  # Redis failure must not cancel discovery or extend exit evidence.
        await asyncio.sleep(10)


async def healthcheck(backend: str) -> int:
    from warp_egress.state import EgressState
    state = EgressState()
    try:
        row = await state.redis.hgetall(f"{state.prefix}:controller:{backend}:status")
        age = time.time() - float(row.get("heartbeat_at", "0"))
        return 0 if 0 <= age <= 60 else 1
    except Exception:
        return 1
    finally:
        await state.redis.aclose()

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in {"raw_proxy", "singbox"}:
        raise SystemExit(2)
    raise SystemExit(asyncio.run(healthcheck(sys.argv[1])))
