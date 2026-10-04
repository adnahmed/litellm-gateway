"""Raw-proxy discovery and independent refresh of previously verified workers."""
from __future__ import annotations
import asyncio
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

from warp_egress.state import _is_available, _stale_exit
from .network_diagnostics import process_resources
from .controller_status import status
from .pool import filter_metadata, probe_candidates, resolve_target_active, resolve_target_healthy, resolve_max_candidates
from .sources import build_sources, fetch_all
from .verification import verify_public_ipv4, inconclusive_for, ProbeSummary
from .parallelism import concurrency_gate, concurrency_limit, read_concurrency, unbounded, http_limits, bounded_map, discovery_batch, parallelism_status, probe_lane
from .source_quality import QualityScheduler, quality_proxy_universe
from .refill import DiscoveryCache

logger = logging.getLogger("vpngate_egress.raw_runtime")
CURSOR_PATH = Path(os.getenv("EGRESS_RAW_CURSOR_PATH", "/app/vpngate_egress_state/raw_cursor.json"))
TTL = float(os.getenv("EGRESS_RAW_VERIFICATION_TTL_SECONDS", "1800"))
EXPIRES = float(os.getenv("EGRESS_WORKER_EXPIRES_SECONDS", "86400"))
MAINTENANCE_INTERVAL = float(os.getenv("EGRESS_MAINTENANCE_SECONDS", "60"))
FAILURE_THRESHOLD = int(os.getenv("EGRESS_FAILURE_THRESHOLD", "3"))


def _fresh(w, now: float) -> bool:
    return bool(w.backend == "raw_proxy" and _is_available(w) and w.exit_verified and w.exit_ip and not _stale_exit(w, now))


def _managed_candidates(workers: list, target: int) -> list:
    # A bounded bootstrap recovers recently verified stale rows after controller
    # restart. Terminal/dead/quarantined historical rows never bypass discovery budget.
    return sorted((w for w in workers if w.backend == "raw_proxy" and w.healthy and w.exit_verified
                   and w.exit_ip and w.state in {"active", "available", "draining"}
                   and w.quarantine_until <= time.time()),
                  key=lambda w: (-w.verified_at, w.worker_id))[:target]


async def _register(state, wid: str, url: str, ip: str, stamp: float) -> None:
    await state.upsert_worker(wid, url, True, exit_ip=ip, state="available", exit_verified=True,
        backend="raw_proxy", verified_at=stamp, verification_ttl=TTL,
        expires_at=stamp+EXPIRES, quarantine_until=0)


async def maintain_once(state, admission: asyncio.Lock, *, concurrency: int, timeout: float, next_checks: dict) -> None:
    target = resolve_target_healthy(resolve_target_active())
    workers = _managed_candidates(await state.workers(), target)
    managed_ids = {w.worker_id for w in workers}
    for wid in list(next_checks):
        if wid not in managed_ids:
            next_checks.pop(wid, None)
    sem, errors = concurrency_gate(concurrency), Counter()
    checked = 0
    async def one(w) -> None:
        nonlocal checked
        interval = max(1, min(MAINTENANCE_INTERVAL, TTL/3, EXPIRES/3))
        # Discovery just verified this worker: do not repeat the same test on the
        # next 5-second maintenance tick. Old/stale bootstrap rows are still due.
        due = next_checks.setdefault(w.worker_id, w.verified_at + interval)
        if due > time.time():
            return
        async with sem:
            checked += 1
            with probe_lane("maintenance"):
                res = await verify_public_ipv4(w.proxy_url, timeout=timeout)
            async with admission:
                current = await state.worker(w.worker_id)
                # Respect a simultaneous application quarantine and newer evidence.
                if not current or current.quarantine_until > time.time():
                    return
                stamp = res.get("checked_at", time.time())
                if current.verified_at > stamp:
                    return
                if res.get("verified") and res.get("exit_ip"):
                    await _register(state, w.worker_id, w.proxy_url, res["exit_ip"], stamp)
                elif inconclusive_for(res, current.exit_ip):
                    errors["verification_inconclusive"] += 1
                    await state.redis.hset(state.worker_key(w.worker_id), mapping={
                        "last_inconclusive_at": str(time.time()),
                        "last_inconclusive_details": json.dumps(res)[:8192]})
                else:
                    reason = str(res.get("error") or "verification_failed")
                    errors[reason] += 1
                    failures = int(await state.redis.hincrby(state.worker_key(w.worker_id), "consecutive_failures", 1))
                    fields = {"last_failure_at": str(time.time()), "last_failure_reason": reason,
                              "last_probe_details": json.dumps(res)[:8192]}
                    conflict = any(ip != current.exit_ip for ip in res.get("reflector_votes", {}))
                    if failures >= FAILURE_THRESHOLD or conflict:
                        fields.update(healthy="0", state="quarantined", quarantine_until=str(time.time()+180))
                    await state.redis.hset(state.worker_key(w.worker_id), mapping=fields)
            next_checks[w.worker_id] = time.time() + max(1, min(MAINTENANCE_INTERVAL, TTL/3, EXPIRES/3))
    results = await bounded_map(one, workers, concurrency, return_exceptions=True)
    for result in results:
        if isinstance(result, Exception):
            errors[type(result).__name__] += 1
    await status(state, "raw_proxy", last_maintenance_at=time.time(), maintenance_checked=checked,
                 maintenance_errors=dict(errors), parallelism=parallelism_status(), network_resources=process_resources(), maintenance_pool=len(workers))


async def maintenance_loop(state, admission: asyncio.Lock, *, concurrency: int, timeout: float) -> None:
    next_checks = {}
    while True:
        try:
            await maintain_once(state, admission, concurrency=concurrency, timeout=timeout, next_checks=next_checks)
        except Exception as exc:
            logger.warning("raw maintenance failed type=%s", type(exc).__name__)
        await asyncio.sleep(5)


async def probe_discovery(proxy_url: str, *, timeout: float) -> dict:
    from urllib.parse import urlsplit
    from .verification import error_kind
    if os.getenv("EGRESS_RAW_TCP_PREFLIGHT", "false").lower() not in {"1", "true", "yes", "on"}:
        return await verify_public_ipv4(proxy_url, timeout=timeout)
    started = time.monotonic()
    parsed = urlsplit(proxy_url)
    writer = None
    try:
        preflight = min(timeout, max(.1, float(os.getenv("EGRESS_RAW_TCP_TIMEOUT", "3"))))
        async with asyncio.timeout(preflight):
            _, writer = await asyncio.open_connection(parsed.hostname, parsed.port)
    except Exception as exc:
        error = error_kind(exc)
        # A timeout may just be a slow listener: skip this batch, no hard ban.
        penalty = error == "connection_refused"
        return {"verified": False, "exit_ip": None, "error": "proxy_tcp:"+error,
                "outcome": "transport_failure" if penalty else "inconclusive",
                "worker_penalty": penalty, "reflector_attempts": 0,
                "reflector_votes": {}, "checked_at": time.time(),
                "tcp_preflight": error, "latency_ms": round((time.monotonic()-started)*1000, 1)}
    finally:
        if writer is not None:
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), .5)
            except (OSError, TimeoutError):
                pass
    result = await verify_public_ipv4(proxy_url, timeout=max(.01, timeout-(time.monotonic()-started)))
    result["tcp_preflight"] = "connected"
    result["latency_ms"] = round((time.monotonic()-started)*1000, 1)
    return result


async def refresh(state, *, concurrency: int, timeout: float, history=None, admission: asyncio.Lock | None = None,
                  discovery_cache: DiscoveryCache | None = None) -> dict:
    from .controllers import _worker_id_for_proxy
    admission = admission if admission is not None else asyncio.Lock()
    active = resolve_target_active(); target = resolve_target_healthy(active)
    budget = discovery_batch(resolve_max_candidates(active, target), concurrency)
    scheduler = QualityScheduler(CURSOR_PATH.with_name("raw_source_quality.json"))
    started, fetch_report = time.time(), {}
    before = await state.workers()
    # Snapshot BEFORE writes; a post-insert snapshot made the previous metric zero.
    prior_exits = {w.exit_ip for w in before if w.exit_ip}
    current = {w.worker_id: {"proxy_url": w.proxy_url, "exit_ip": w.exit_ip} for w in before if _fresh(w, started)}
    admitted_exits = {r["exit_ip"] for r in current.values()}
    managed_ids = {w.worker_id for w in _managed_candidates(before, target)}
    await status(state, "raw_proxy", phase="fetching", pass_started_at=started, last_error_type="",
                 target_active=active, target_healthy=target, candidate_batch_limit=budget,
                 capacity_scope="per_backend", below_target=len(admitted_exits) < target)
    if len(admitted_exits) >= target:
        await status(state, "raw_proxy", phase="idle", discovery_skipped_reason="target_met", probe_summary=ProbeSummary().report(), selected=0, last_completed_at=time.time(),
                     pass_duration_seconds=round(time.time()-started, 2),
                     fresh_unique_exits=len(admitted_exits), fresh_verified_workers=len(current))
        return current
    sources = build_sources(exclude={"vpngate", "vpnbook"})
    async def discover(report):
        from .sources.transport import FeedClient
        async with FeedClient() as client:
            return await fetch_all(build_sources(client=client, exclude={"vpngate", "vpnbook"}), report=report,
                                   cache_dir=Path(os.getenv("EGRESS_SOURCE_CACHE_DIR", str(CURSOR_PATH.parent / "source_snapshots"))))
    if discovery_cache is None:
        raw = await discover(fetch_report)
    else:
        raw, fetch_report = await discovery_cache.get(discover)
    filtered = filter_metadata(raw)
    universe = quality_proxy_universe(filtered)
    buckets = {}
    for c in universe:
        buckets.setdefault(c.source, []).append(c)
    selected = scheduler.select(buckets, budget, eligible=lambda c:
        _worker_id_for_proxy(c.proxy_url) not in managed_ids and
        not (history and history.is_banned(c.source, c.proxy_url)))
    await status(state, "raw_proxy", phase="probing", discovery_skipped_reason="", sources=fetch_report,
        fetched=len(raw), metadata_accepted=len(filtered), candidate_universe=len(universe),
        selected=len(selected), target_healthy=target, source_scheduler=scheduler.report(),
        candidate_concurrency=concurrency_limit(concurrency), parallelism_mode="unbounded" if unbounded() else "bounded", current_pass_completed=0, current_pass_probe_summary=ProbeSummary().report(),
        feed_cache=discovery_cache.describe() if discovery_cache else {})
    errors, per_attempt, per_verified, per_added, per_new, samples = Counter(), Counter(), Counter(), Counter(), Counter(), []
    summary = ProbeSummary()
    next_progress = 0.0
    async def accept(result) -> None:
        nonlocal next_progress
        summary.observe(result.details)
        if time.monotonic() >= next_progress:
            next_progress = time.monotonic() + 2
            await status(state, "raw_proxy", current_pass_completed=summary.completed,
                         current_pass_probe_summary=summary.report(), parallelism=parallelism_status(), network_resources=process_resources())
        c = result.candidate; wid = _worker_id_for_proxy(c.proxy_url)
        per_attempt[c.source] += 1
        if not result.verified or not result.exit_ip:
            errors[result.error or "verification_failed"] += 1
            if len(samples) < 8:
                samples.append({"worker": wid, "source": c.source, "result": result.details})
            scheduler.observe(c.source, result.details)
            return
        per_verified[c.source] += 1
        async with admission:
            existing = await state.worker(wid)
            if existing and existing.quarantine_until > time.time():
                errors["quarantine_active"] += 1
                scheduler.observe(c.source, result.details)
                return
            if result.exit_ip in admitted_exits or len(admitted_exits) >= target:
                scheduler.observe(c.source, result.details)
                return
            # Register as each probe finishes, not after the slowest candidate.
            await _register(state, wid, c.proxy_url, result.exit_ip, result.checked_at)
            current[wid] = {"proxy_url": c.proxy_url, "exit_ip": result.exit_ip}
            admitted_exits.add(result.exit_ip)
            per_added[c.source] += 1
            scheduler.observe(c.source, result.details, admitted=True)
            if result.exit_ip not in prior_exits:
                per_new[c.source] += 1
    from contextlib import nullcontext
    with history.batch() if history is not None else nullcontext():
        await probe_candidates(selected, concurrency=concurrency, timeout=timeout, history=history, on_result=accept,
                               probe_fn=probe_discovery,
                               history_key=lambda c: c.proxy_url,
                               should_probe=lambda: len(admitted_exits) < target)
    scheduler.save()
    report = {s.name: {
        "candidates_fetched": fetch_report.get(s.name, {}).get("candidates", 0),
        "after_dedupe": sum(c.source == s.name for c in universe),
        "attempted": per_attempt[s.name], "verified": per_verified[s.name],
        "admitted": per_added[s.name], "new_unique_exit_ips": per_new[s.name],
    } for s in sources}
    # Do NOT retire a previously verified worker just because this feed/window omits it.
    # Independent maintenance owns its TTL/health; fresh discovery only replenishes.
    actual = [w for w in await state.workers() if _fresh(w, time.time())]
    await status(state, "raw_proxy", phase="idle", last_completed_at=time.time(),
        pass_duration_seconds=round(time.time()-started, 2), probe_errors=dict(errors),
        probe_samples=samples, probe_summary=summary.report(), source_scheduler=scheduler.report(),
        parallelism=parallelism_status(), network_resources=process_resources(), current_pass_completed=summary.completed, current_pass_probe_summary=summary.report(), source_contribution=report, fresh_verified_workers=len(actual),
        fresh_unique_exits=len({w.exit_ip for w in actual}),
        below_target=len({w.exit_ip for w in actual}) < target)
    logger.info("raw_proxy pass complete: selected=%d admitted=%d fresh=%d errors=%s", len(selected), sum(per_added.values()), len(actual), dict(errors))
    return {w.worker_id: {"proxy_url": w.proxy_url, "exit_ip": w.exit_ip} for w in actual}
