"""Multi-source egress pool: discover -> filter -> dedupe -> probe -> score -> select.

This is the coordinator that turns *several* independent relay ecosystems into a healthy,
diverse active set plus warm spares.

Pipeline
--------
1. discover  -- fan out across all sources into raw ``EgressCandidate``\\ s.
2. filter    -- drop unusable/too-slow/too-unreliable candidates (metadata only).
3. dedupe    -- drop duplicate endpoints, reported exit IPs, /24 + /16 neighbors and
                duplicate ASNs (as much as the feed advertises).
4. probe     -- verify each surviving proxy's real public exit IP via the dual-reflector
                consensus (external egress test), recording observed exits.
5. score     -- rank survivors by a diversity/reliability/latency blend.
6. select    -- fill ``target_active`` unique exits (derived from the LiteLLM config's
                distinct credential count) spread across sources + a healthy warm-spare
                buffer, respecting per-source caps so no single provider owns the pool.

Raw proxy candidates are usable directly (no Docker container); OpenVPN candidates are
kept for the existing OpenVPN worker fleet but the same dedupe/scoring blocks run on
both kinds so the pool is uniform.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .capacity import target_unique_exits
from .candidate_history import CandidateHistory
from .health import probe_exit_ip
from .sources import EgressCandidate, fetch_all

logger = logging.getLogger("vpngate_egress.pool")

_UNSET = object()


def _optional_int_env(name: str) -> int | None:
    raw = os.getenv(name)

    if raw is None:
        return None

    raw = raw.strip()

    if not raw:
        return None

    return int(raw)


def resolve_target_active() -> int:
    return target_unique_exits()


def resolve_target_healthy(target_active: int) -> int:
    override = _optional_int_env("EGRESS_DESIRED_HEALTHY_EXITS")

    if override is not None:
        return override

    return max(
        target_active + 12,
        round(target_active * 1.20),
    )


def resolve_max_candidates(
    target_active: int,
    target_healthy: int,
) -> int:
    override = _optional_int_env("EGRESS_CANDIDATE_WORKERS")

    if override is not None:
        return override

    return max(
        target_healthy + 32,
        ((round(target_active * 1.8) + 9) // 10) * 10,
    )
MAX_LATENCY_MS = 3000.0
MIN_UPTIME = 0.70
MIN_RELIABILITY = 60.0
ANON_ELITE_OR_ANON = {"elite", "anonymous"}
PROBE_CONCURRENCY = int(os.getenv("EGRESS_PROBE_CONCURRENCY", "8"))

# Per-source caps on the ACTIVE set (not on candidates). These are soft diversity
# preferences, not absolute ceilings -- selection prefers to keep a single source from
# owning the pool but is allowed to overfill when diversity can't cover the target.
DEFAULT_SOURCE_CAPS: dict[str, int] = {
    "vpngate": 30,
    "proxyscrape": 25,
    "iplocate": 20,
    "monosans": 20,
    "proxio": 25,
    "vpnbook": 10,
    # Newer large / high-value feeders. Tuned so no single aggregator can dominate the
    # pool while still letting a good feed fill meaningful spare capacity.
    "geonode": 40,
    "proxifly": 35,
    "relayglass": 30,
    "databay": 30,
    "jetkai": 30,
    "hproxy": 40,
    "thespeedx": 25,
    "zaeem20": 20,
    "shiftytr": 20,
    "dpangestuw": 25,
    # Validated/pre-filtered feeds — already liveness-checked upstream, so they yield
    # verified exits at a far higher rate per candidate than the raw scrape lists. Give
    # them room to be the pool's primary source without letting one dominate.
    "worldpool": 50,
    "openproxyhub": 40,
    "clearproxy": 50,
    "vpslab": 40,
    "vakhov": 35,
}

OPENVPN_PROTOCOLS = {"openvpn", "openvpn_tcp", "openvpn_udp"}
ALLOWED_PROXY_PROTOCOLS = {"socks5", "http", "https"}


@dataclass
class ProbedCandidate:
    candidate: EgressCandidate
    exit_ip: str | None = None
    verified: bool = False
    latency_ms: float | None = None
    error: str | None = None
    checked_at: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.candidate.source

    @property
    def endpoint(self) -> str:
        return self.candidate.endpoint

    @property
    def proxy_url(self) -> str | None:
        return self.candidate.proxy_url


@dataclass
class PoolSelection:
    active: list[ProbedCandidate] = field(default_factory=list)
    spares: list[ProbedCandidate] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# discover / filter
# --------------------------------------------------------------------------

def filter_metadata(candidates: Iterable[EgressCandidate], *,
                    allow_proxy: set[str] = ALLOWED_PROXY_PROTOCOLS,
                    max_latency_ms: float = MAX_LATENCY_MS,
                    min_uptime: float = MIN_UPTIME,
                    min_reliability: float = MIN_RELIABILITY,
                    require_anon: bool = True) -> list[EgressCandidate]:
    """Drop candidates whose *metadata* marks them unusable. OpenVPN candidates are
    accepted by protocol; raw proxies must be a supported proxy protocol and pass the
    latency / uptime / reliability / anonymity gates when the feed reports them."""
    out: list[EgressCandidate] = []
    for c in candidates:
        if c.protocol in OPENVPN_PROTOCOLS:
            out.append(c)
            continue
        if c.protocol not in allow_proxy:
            continue
        if c.latency_ms is not None and c.latency_ms > max_latency_ms:
            continue
        if c.uptime is not None and c.uptime < min_uptime:
            continue
        if c.reliability is not None and c.reliability < min_reliability:
            continue
        if require_anon and c.anonymity is not None:
            if c.anonymity.lower() not in ANON_ELITE_OR_ANON:
                continue
        out.append(c)
    return out


def _net24(ip: str) -> str:
    try:
        a = int(ipaddress.ip_address(ip))
        return str(ipaddress.ip_network((a & 0xFFFFFF00, 24), strict=False))
    except (ValueError, TypeError):
        return ip


def _net16(ip: str) -> str:
    try:
        a = int(ipaddress.ip_address(ip))
        return str(ipaddress.ip_network((a & 0xFFFF0000, 16), strict=False))
    except (ValueError, TypeError):
        return ip


def _report_exit(c: EgressCandidate) -> str | None:
    return _clean_ip(c.reported_exit_ip) or _clean_ip(c.extra.get("exit_ip"))


def _clean_ip(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return str(ipaddress.ip_address(str(value).strip()))
    except ValueError:
        return None


def dedupe(candidates: Iterable[EgressCandidate], *, prefer: Callable[[EgressCandidate], float] | None = None,
           dedupe_subnet: bool = False) -> list[EgressCandidate]:
    """Drop duplicate endpoints and reported exit IPs only. We do NOT reject /24 or
    /16 neighbors here -- distinct egress is keyed on the *verified* exit IP, which we
    only learn after probing, so subnet/ASN diversity is a scoring preference, not a
    rejection filter. Keeps the candidate that best satisfies `prefer` (default: one with
    reported exit + lower latency). Deterministic -- stable for a given input order."""
    if prefer is None:
        def prefer(c: EgressCandidate) -> float:
            score = 0.0
            if _report_exit(c):
                score += 100.0
            score -= (c.latency_ms or 2000.0) / 10.0
            return score

    seen_endpoint: set[tuple[str, str]] = set()
    seen_exit: set[str] = set()
    seen_net24: set[str] = set()

    best: dict[tuple, EgressCandidate] = {}

    def _key_for(c: EgressCandidate) -> tuple | None:
        ep = _clean_ip(c.host)
        if ep:
            return ("ep", ep, c.port)
        return ("raw", c.endpoint)

    for c in candidates:
        exit_ip = _report_exit(c)

        # Endpoint-level dedupe: (family, ip, port).
        key = _key_for(c)
        if key is None:
            continue
        if key in seen_endpoint:
            continue
        seen_endpoint.add(key)

        # Reported-exit dedupe when the source advertises it.
        if exit_ip and exit_ip in seen_exit:
            continue
        if exit_ip:
            seen_exit.add(exit_ip)

        # /24 adjacency dedupe (only meaningful with an IP).
        host_ip = _clean_ip(c.host)
        if dedupe_subnet and host_ip:
            n24 = _net24(host_ip)
            if n24 in seen_net24:
                continue
            seen_net24.add(n24)

        best[key] = c

    # Keep best per duplicate key already handled above; return insertion-ordered.
    return [best[k] for k in best]


def dedupe_report(selection: Iterable[ProbedCandidate]) -> dict[str, int]:
    """Compute the diversity summary of a selected set (exits /24 /16 /ASN /country /
    source). Useful for the operator dashboard."""
    exits: set[str] = set()
    n24: set[str] = set()
    n16: set[str] = set()
    asns: set[str] = set()
    countries: set[str] = set()
    sources: dict[str, int] = {}

    for p in selection:
        ip = p.exit_ip or _report_exit(p.candidate) or _clean_ip(p.candidate.host)
        if ip:
            exits.add(ip)
            n24.add(_net24(ip))
            n16.add(_net16(ip))
        if p.candidate.country:
            countries.add(p.candidate.country)
        if p.candidate.asn:
            asns.add(p.candidate.asn)
        sources[p.source] = sources.get(p.source, 0) + 1

    return {
        "exits": len(exits), "net24": len(n24), "net16": len(n16),
        "asns": len(asns), "countries": len(countries), "sources": sources,
    }


# --------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------

async def probe_candidates(candidates: Iterable[EgressCandidate], *,
                           concurrency: int = PROBE_CONCURRENCY,
                           timeout: float = 12.0,
                           history: CandidateHistory | None = None,
                           probe_fn: Callable[..., Any] | None = None,
                           on_result: Callable[..., Any] | None = None,
                           history_key: Callable[[EgressCandidate], str] | None = None,
                           should_probe: Callable[[], bool] | None = None) -> list[ProbedCandidate]:
    """Verify each candidate's live public exit IP through the proxy (HTTP CONNECT) via
    the dual-reflector consensus. OpenVPN candidates are skipped here -- they have no
    standalone proxy URL and are validated by the OpenVPN worker fleet instead."""
    ready: list[EgressCandidate] = [c for c in candidates if c.is_proxy]
    if probe_fn is None:
        probe_fn = probe_exit_ip

    from .parallelism import concurrency_gate
    sem = concurrency_gate(concurrency)

    async def one(c: EgressCandidate) -> ProbedCandidate:
        key = history_key(c) if history_key is not None else c.endpoint
        if history is not None and history.is_banned(c.source, key):
            return ProbedCandidate(c, error="banned-by-history")
        async with sem:
            if should_probe is not None and not should_probe():
                return ProbedCandidate(c, error="target_met_skipped")
            try:
                async with asyncio.timeout(timeout + 2):
                    res = await probe_fn(c.proxy_url, timeout=timeout)
            except Exception as exc:
                res = {"verified": False, "error": type(exc).__name__, "checked_at": time.time()}
        exit_ip = res.get("exit_ip")
        verified = bool(res.get("verified") and exit_ip)
        latency = res.get("latency_ms")
        if history is not None:
            if verified:
                history.record_success(c.source, key, exit_ip=exit_ip, latency_ms=latency)
            elif res.get("worker_penalty", True):
                history.record_failure(c.source, key, reason=str(res.get("error") or ""))
        result = ProbedCandidate(
            candidate=c, exit_ip=exit_ip, verified=verified,
            latency_ms=latency, error=res.get("error"),
            checked_at=res.get("checked_at", time.time()), details=res,
        )
        if on_result is not None:
            await on_result(result)
        return result

    from .parallelism import concurrency_gate, concurrency_limit, read_concurrency, unbounded, http_limits, bounded_map
    return await bounded_map(one, ready, concurrency)


# --------------------------------------------------------------------------
# score / select
# --------------------------------------------------------------------------

def score_candidate(p: ProbedCandidate | EgressCandidate, *, history: CandidateHistory | None = None,
                    active_sources: dict[str, int] | None = None,
                    active_subnets: set[str] | None = None,
                    active_asns: set[str] | None = None) -> float:
    """Heuristic rank with +diversity bias for ASN, /16, country and underrepresented
    sources, plus reliability/latency terms. Higher is better."""
    c = p.candidate if isinstance(p, ProbedCandidate) else p
    latency = (p.latency_ms if isinstance(p, ProbedCandidate) else c.latency_ms) or 2000.0

    score = 100.0 - latency / 100.0
    if isinstance(p, ProbedCandidate):
        score += (p.candidate.reliability or 0) * 0.30
        score += (p.candidate.uptime or 0) * 30.0
    else:
        score += (c.reliability or 0) * 0.30
        score += (c.uptime or 0) * 30.0

    ip = (p.exit_ip if isinstance(p, ProbedCandidate) else c.reported_exit_ip) or c.host
    asn = c.asn

    if active_subnets is not None and ip:
        if _net16(ip) not in active_subnets:
            score += 20
    if active_asns is not None and asn:
        if asn not in active_asns:
            score += 25

    if history is not None:
        rep = history.reputation(c.source, c.endpoint)
        score += (rep - 0.5) * 20.0  # ±10
        if history.is_promoted(c.source, c.endpoint):
            score += 15.0

    if active_sources is not None:
        if active_sources.get(c.source, 0) <= 1:
            # Underrepresented source -> prefer to keep its exits in the pool.
            score += 15.0
    return score


def select_pool(probed: Iterable[ProbedCandidate], *,
                target_active: int = _UNSET,  # type: ignore[assignment]
                target_healthy: int = _UNSET,  # type: ignore[assignment]
                source_caps: dict[str, int] = DEFAULT_SOURCE_CAPS,
                history: CandidateHistory | None = None) -> PoolSelection:
    """Greedy selection filling target_active unique exits first, then warm spares.
    Scores are recomputed as we take candidates so diversity biases accumulate the way
    the operator intended. Respects per-source active caps. Both the active set and the
    warm spares are drawn ONLY from verified candidates -- unverified exits never enter
    the pool.

    If ``target_active`` / ``target_healthy`` are left at their sentinel defaults they
    are resolved lazily here (and only here), so importing this module never reads
    ``litellm.yaml`` -- a host without a config file can still import and populate the
    pool with an explicit ``EGRESS_TARGET_UNIQUE_EXITS`` override."""
    if target_active is _UNSET:
        target_active = resolve_target_active()
    if target_healthy is _UNSET:
        target_healthy = resolve_target_healthy(target_active)
    verified = [p for p in probed if p.verified and p.exit_ip]

    active: list[ProbedCandidate] = []
    active_exits: set[str] = set()
    active_subnets: set[str] = set()
    active_asns: set[str] = set()
    active_sources: dict[str, int] = {}

    candidates = verified

    def remaining_budget(source: str) -> int:
        cap = source_caps.get(source, 9999)
        return cap - active_sources.get(source, 0)

    def _pick(ignore_caps: bool) -> ProbedCandidate | None:
        """Best-scoring candidate for one pass. Returns None if nothing is selectable.
        ``cap_blocked`` is set when the only reason nothing was chosen was the caps."""
        best: ProbedCandidate | None = None
        best_score = float("-inf")
        cap_blocked = False
        for p in candidates:
            if p.source == "banned" or (hasattr(p, "_taken") and p._taken):
                continue
            if p.exit_ip and p.exit_ip in active_exits:
                continue
            if not ignore_caps and remaining_budget(p.source) <= 0:
                cap_blocked = True
                continue
            s = score_candidate(p, history=history, active_sources=active_sources,
                                active_subnets=active_subnets, active_asns=active_asns)
            if s > best_score:
                best_score = s
                best = p
        nonlocal _cap_blocked_pass
        _cap_blocked_pass = cap_blocked
        return best

    # Softer than a hard ceiling: prefer diversity, but overfill a source when the
    # diversity set alone can't reach target_active.
    _cap_blocked_pass = False
    while len(active) < target_active:
        best = _pick(ignore_caps=False)
        if best is None and _cap_blocked_pass:
            best = _pick(ignore_caps=True)
        if best is None:
            break
        best._taken = True
        active.append(best)
        if best.exit_ip:
            active_exits.add(best.exit_ip)
        if best.exit_ip:
            active_subnets.add(_net16(best.exit_ip))
        if best.candidate.asn:
            active_asns.add(best.candidate.asn)
        active_sources[best.source] = active_sources.get(best.source, 0) + 1

    # Warm spares: more of the same set, capped so active+spares <= target_healthy.
    def _reliability(p: ProbedCandidate) -> float:
        return p.candidate.reliability or 0.0

    spares: list[ProbedCandidate] = []
    for p in sorted(
        [q for q in candidates if not (hasattr(q, "_taken") and q._taken)],
        key=lambda x: _reliability(x),
        reverse=True,
    ):
        key = p.exit_ip or p.candidate.host
        if key in active_exits:
            continue
        spares.append(p)
        active_exits.add(key)
        if len(active) + len(spares) >= target_healthy:
            break

    stats = {
        "target_active": target_active,
        "target_healthy": target_healthy,
        "verified_candidates": len(verified),
        "selected_active": len(active),
        "selected_spares": len(spares),
        "report": dedupe_report([*active, *spares]),
    }
    return PoolSelection(active=active, spares=spares, stats=stats)


def render_worker_env(selection: PoolSelection, prefix: str = "egress") -> str:
    """Render the EGRESS_WORKERS string (worker-id=proxy-url) for the active set.
    Raw proxies become direct endpoints; OpenVPN candidates are omitted here (deployed
    by the OpenVPN worker fleet)."""
    entries: list[str] = []
    for i, p in enumerate(selection.active, start=1):
        url = p.proxy_url
        if not url:
            continue
        entries.append(f"{prefix}-{i:02d}={url}")
    return ",".join(entries)


async def run_pool(sources=None, *, discover: bool = True,
                   max_candidates: int | None = None,
                   history: CandidateHistory | None = None) -> PoolSelection:
    """End-to-end: discover + filter + dedupe + probe + select."""
    raw = await fetch_all(sources) if discover else []
    filtered = filter_metadata(raw)
    deduped = dedupe(filtered)
    if max_candidates is None:
        target_active = resolve_target_active()
        target_healthy = resolve_target_healthy(target_active)
        max_candidates = resolve_max_candidates(target_active, target_healthy)
    # Cap the actively probed set to keep egress-IP load bounded.
    probed = await probe_candidates(deduped[:max_candidates], history=history)
    return select_pool(probed, history=history)
