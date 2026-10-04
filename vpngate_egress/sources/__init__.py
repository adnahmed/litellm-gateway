"""Multi-source egress candidate pool: source registry + coordinated fetch.

Every adapter normalizes into ``sources.base.EgressCandidate``. ``fetch_all`` fans out
across sources concurrently and swallows per-source failures so one dead feed never
stops the pool.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from .base import EgressCandidate, Source
from .checked import checked_sources
from .vpngate import VPNGateSource
from .monosans import MonosansSource
from .proxyscrape import ProxyScrapeSource
from .iplocate import IPLocateSource
from .proxio import ProxioSource
from .vpnbook import VPNBookSource
from .geonode import GeonodeSource
from .proxifly import ProxiflySource
from .relayglass import RelayglassSource
from .databay import DatabaySource
from .jetkai import JetKaiSource
from .hproxy import HProxySource
from .github_plain import (
    TheSpeedXSource,
    Zaeem20Source,
    ShiftyTRSource,
    DpangestuwSource, OpenProxyListSource, ProxyMasterSource, AliilaProSource,
)
from .worldpool import WorldpoolSource
from .openproxyhub import OpenProxyHubSource
from .clearproxy import ClearProxySource
from .vpslab import VPSLabSource
from .vakhov import VakhovSource
from .singbox import SingboxAu1rxxSource, SingboxRadikalSource

logger = logging.getLogger("vpngate_egress.pool")

__all__ = [
    "EgressCandidate",
    "Source",
    "VPNGateSource",
    "VPNBookSource",
    "ProxyScrapeSource",
    "IPLocateSource",
    "MonosansSource",
    "ProxioSource",
    "GeonodeSource",
    "ProxiflySource",
    "RelayglassSource",
    "DatabaySource",
    "JetKaiSource",
    "HProxySource",
    "TheSpeedXSource",
    "Zaeem20Source",
    "ShiftyTRSource",
    "DpangestuwSource",
    "WorldpoolSource",
    "OpenProxyHubSource",
    "ClearProxySource",
    "VPSLabSource",
    "VakhovSource",
    "SingboxRadikalSource",
    "SingboxAu1rxxSource",
    "fetch_all",
    "build_sources",
    "default_sources",
]


def build_sources(client: Any | None = None, *, include: set[str] | None = None,
                  exclude: set[str] | None = None) -> list[Source]:
    """Instantiate the standard set of source adapters.

    Args:
        client:   Optional shared httpx.AsyncClient to reuse for all HTTP fetches.
        include:  If given, only these source names are enabled.
        exclude:  If given, these source names are skipped.
    """
    sources: list[Source] = [
        VPNGateSource(client=client),
        VPNBookSource(client=client),
        ProxyScrapeSource(client=client),
        IPLocateSource(client=client),
        MonosansSource(client=client),
        ProxioSource(client=client),
        GeonodeSource(client=client),
        ProxiflySource(client=client),
        RelayglassSource(client=client),
        DatabaySource(client=client),
        JetKaiSource(client=client),
        HProxySource(client=client),
        TheSpeedXSource(client=client),
        Zaeem20Source(client=client),
        ShiftyTRSource(client=client),
        DpangestuwSource(client=client),
        WorldpoolSource(client=client),
        OpenProxyHubSource(client=client),
        ClearProxySource(client=client),
        VPSLabSource(client=client),
        VakhovSource(client=client),
        OpenProxyListSource(client=client),
        ProxyMasterSource(client=client),
        AliilaProSource(client=client),
    ]
    sources.extend(checked_sources(client))
    configured = os.getenv("EGRESS_RAW_SOURCES", "").strip()
    if include is None and configured:
        include = {x.strip() for x in configured.split(",") if x.strip()}
    disabled = {x.strip() for x in os.getenv("EGRESS_DISABLED_SOURCES", "").split(",") if x.strip()}
    exclude = set(exclude or set()) | disabled
    if include is not None:
        wanted = {s.name for s in sources} & include
        sources = [s for s in sources if s.name in wanted]
    if exclude:
        sources = [s for s in sources if s.name not in exclude]
    return sources


def default_sources() -> list[Source]:
    """Convenience: the standard sources with no shared client."""
    return build_sources()


async def fetch_all(sources: list[Source] | None = None, *,
                    client: Any | None = None, concurrency: int | None = None,
                    report: dict | None = None, cache_dir=None) -> list[EgressCandidate]:
    """Parallel retrieval, per-source failure evidence and optional disk candidates.

    Diagnostics omit cache_dir: they neither read nor write controller snapshots.
    Cached candidates must still pass all the normal local verification stages.
    """
    from ..parallelism import read_concurrency, parallel_map
    from ..network_diagnostics import exception_details
    from .transport import _TRACE
    from .snapshot import SourceSnapshots
    srcs = sources if sources is not None else build_sources(client=client)
    limit = concurrency if concurrency is not None else read_concurrency("EGRESS_SOURCE_CONCURRENCY", 16)
    snapshots = SourceSnapshots(cache_dir) if cache_dir is not None else None

    async def guarded(source: Source) -> list[EgressCandidate]:
        begin, trace, items = time.monotonic(), [], []
        if snapshots is not None:
            cached, age = await asyncio.to_thread(snapshots.load, source)
            if cached and age is not None and age < float(os.getenv("EGRESS_FEED_REFRESH_SECONDS", "300")):
                if report is not None:
                    report[source.name] = {"candidates":len(cached), "fetched_candidates":0,
                        "fetch_failed":False, "source_cache_hit":True, "source_age_seconds":round(age,1),
                        "retained_candidates":len(cached), "cached_data_is_admission":False,
                        "fetch_detail":{}, "transport_attempts":[]}
                return cached
        token = _TRACE.set(trace)
        info = {}
        try:
            async with asyncio.timeout(float(os.getenv("EGRESS_SOURCE_TIMEOUT_SECONDS", "90"))):
                items = await source.fetch()
        except Exception as exc:
            info.update(error_type=type(exc).__name__, **exception_details(exc))
        finally:
            _TRACE.reset(token)
        detail = getattr(source, "last_report", {})
        # A fallback/mirror may have repaired the error. Group request sequences
        # by their attempt=1 boundaries; only a final failed sequence counts.
        terminal_failure = bool(trace and not trace[-1].get("ok"))
        detail_failure = any(isinstance(v,dict) and v.get("error_type") for v in detail.values()) if isinstance(detail,dict) else False
        failed = bool(info or not items or terminal_failure or detail_failure)
        info.update(candidates=len(items), fetched_candidates=len(items),
                    elapsed_seconds=round(time.monotonic()-begin,2), fetch_detail=detail,
                    fetch_failed=failed, transport_attempts=trace)
        if not items and 'error_type' not in info:
            info['error_type'] = 'empty_or_unparsed_feed'
        if snapshots is not None:
            try:
                items, cached = await asyncio.to_thread(snapshots.merge, source, items, failed=failed)
                info.update(cached)
            except Exception as exc:
                info['cache_error_type'] = type(exc).__name__
        info['candidates'] = len(items)
        if report is not None:
            report[source.name] = info
        logger.info("source %s fetched=%d delivered=%d failed=%s", source.name, info['fetched_candidates'],len(items),failed)
        return items

    results = await parallel_map(guarded, srcs, limit)
    return [c for batch in results for c in batch]
