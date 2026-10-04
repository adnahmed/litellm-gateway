"""Operator-controlled concurrency; unbounded mode has no application semaphore.

Compose defaults to bounded mode. Each finite discovery batch is dispatched at once;
credential/healthy targets, verification deadlines and ownership locks are separate.
Unbounded mode is an explicit operator override, never the default.
"""
from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import os
import time
import weakref
from typing import Any, Awaitable, Callable, Iterable, TypeVar

T = TypeVar('T')
R = TypeVar('R')
_LANE = ContextVar('egress_probe_lane', default='discovery')
_POOLS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def bounded_int(name: str, default: int, minimum: int = 1, maximum: int = 512) -> int:
    raw = os.getenv(name, '').strip()
    value = int(raw) if raw else default
    if not minimum <= value <= maximum:
        raise ValueError(f'{name} must be between {minimum} and {maximum}')
    return value


def unbounded() -> bool:
    mode = os.getenv("EGRESS_PARALLELISM_MODE", "bounded").strip().lower()
    if mode not in {"bounded", "unbounded"}:
        raise ValueError("EGRESS_PARALLELISM_MODE must be bounded or unbounded")
    return mode == "unbounded"


def concurrency_limit(value: int) -> int:
    """0 means unlimited. No hidden maximum or clamping of a positive setting."""
    value = int(value)
    if value < 0:
        raise ValueError("concurrency must be nonnegative; use 0 for unlimited")
    return 0 if unbounded() else value


def read_concurrency(name: str, default: int) -> int:
    # Mode is authoritative even when a prior deployment exports old numeric caps.
    return concurrency_limit(int(os.getenv(name, "").strip() or default))


class _NoGate:
    async def __aenter__(self):
        return self
    async def __aexit__(self, *args):
        return False


def concurrency_gate(value: int):
    limit = concurrency_limit(value)
    return asyncio.Semaphore(limit) if limit else _NoGate()


def http_limits(connections: int, keepalive: int = 0):
    import httpx
    limit = concurrency_limit(connections)
    return httpx.Limits(max_connections=limit or None, max_keepalive_connections=keepalive)


def discovery_batch(base: int, concurrency: int) -> int:
    # An explicit candidate budget always wins; this is batch size, NOT pool size.
    if os.getenv('EGRESS_CANDIDATE_WORKERS', '').strip():
        return base
    waves = bounded_int('EGRESS_DISCOVERY_BATCH_WAVES', 4, 1, 16)
    ceiling = int(os.getenv('EGRESS_DISCOVERY_BATCH_CEILING', '256'))
    if ceiling < 0:
        raise ValueError('EGRESS_DISCOVERY_BATCH_CEILING must be nonnegative')
    batch = max(base, concurrency * waves)
    return min(ceiling, batch) if ceiling else batch


async def parallel_map(fn: Callable[[T], Awaitable[R]], items: Iterable[T], concurrency: int,
                      *, return_exceptions: bool = False) -> list[R | BaseException]:
    """Dispatch all items when unlimited; always cancel/drain on error or exit."""
    values = list(items)
    results: list[Any] = [None] * len(values)
    iterator = iter(enumerate(values))
    async def worker() -> None:
        for index, value in iterator:
            try:
                results[index] = await fn(value)
            except Exception as exc:
                if not return_exceptions:
                    raise
                results[index] = exc
    limit = concurrency_limit(concurrency)
    task_count = min(limit, len(values)) if limit else len(values)
    tasks = [asyncio.create_task(worker()) for _ in range(task_count)]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return results


# Compatibility for existing callers/tests; no bound is imposed in unlimited mode.
bounded_map = parallel_map

@contextmanager
def probe_lane(lane: str):
    if lane not in {'discovery', 'maintenance', 'country'}:
        raise ValueError('unknown probe lane')
    token = _LANE.set(lane)
    try:
        yield
    finally:
        _LANE.reset(token)


class _Lane:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.sem = asyncio.Semaphore(limit) if limit else _NoGate()
        self.active = self.peak = self.requests = 0
        self.queue_seconds = 0.0


def _pool() -> _Lane:
    loop = asyncio.get_running_loop()
    lane = _LANE.get()
    env, default = {
        'discovery': ('EGRESS_DISCOVERY_HTTP_CONCURRENCY', 64),
        'maintenance': ('EGRESS_MAINTENANCE_HTTP_CONCURRENCY', 48),
        'country': ('GEMINI_EGRESS_HTTP_CONCURRENCY', 48),
    }[lane]
    limit = read_concurrency(env, default)
    pools = _POOLS.setdefault(loop, {})
    # Configuration is fixed for the lifetime of this event loop.
    if lane not in pools:
        pools[lane] = _Lane(limit)
    return pools[lane]


@asynccontextmanager
async def request_slot():
    pool = _pool()
    begin = time.monotonic()
    async with pool.sem:
        pool.queue_seconds += (time.monotonic() - begin) if pool.limit else 0.0
        pool.active += 1
        pool.requests += 1
        pool.peak = max(pool.peak, pool.active)
        try:
            yield
        finally:
            pool.active -= 1


def parallelism_status() -> dict:
    return {name: {'limit': p.limit, 'unlimited': p.limit == 0, 'active': p.active, 'peak': p.peak,
                   'requests': p.requests, 'queue_seconds': round(p.queue_seconds, 3)}
            for name, p in _POOLS.get(asyncio.get_running_loop(), {}).items()}
