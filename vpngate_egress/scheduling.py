"""Fair bounded discovery windows; full feeds are not process or exit capacity."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import TypeVar, Callable
from .sources.base import EgressCandidate

T = TypeVar("T")

def interleave(buckets: dict[str, list[T]]) -> list[T]:
    # Stable hash ordering within sources prevents permanently preferring file prefixes.
    out: list[T] = []
    for i in range(max((len(b) for b in buckets.values()), default=0)):
        for bucket in buckets.values():
            if i < len(bucket):
                out.append(bucket[i])
    return out


def rotate(items: list[T], budget: int, path: Path, *,
           eligible: Callable[[T], bool] | None = None) -> list[T]:
    """Advance over the STABLE universe, including filtered-out positions.

    Rotating a shrinking list after removing live/banned workers skips positions
    between passes. Apply eligibility while walking, not before cursor indexing.
    """
    if not items or budget <= 0:
        return []
    try:
        cursor = int(json.loads(path.read_text()).get("cursor", 0))
    except (OSError, ValueError, TypeError):
        cursor = 0
    chosen: list[T] = []
    inspected = 0
    while inspected < len(items) and len(chosen) < budget:
        item = items[(cursor + inspected) % len(items)]
        inspected += 1
        if eligible is None or eligible(item):
            chosen.append(item)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"cursor": cursor + inspected}))
    tmp.replace(path)
    return chosen


def proxy_universe(candidates: list[EgressCandidate]) -> list[EgressCandidate]:
    # A listener host is not a verified exit. Preserve different protocols/ports
    # even when a feed reports the same egress IP: one may work and another fail.
    seen, buckets = set(), {}
    for c in candidates:
        if not c.is_proxy or not c.proxy_url or c.proxy_url in seen:
            continue
        seen.add(c.proxy_url)
        buckets.setdefault(c.source, []).append(c)
    for b in buckets.values():
        b.sort(key=lambda c: hashlib.sha256(c.proxy_url.encode()).digest())
    return interleave(buckets)
