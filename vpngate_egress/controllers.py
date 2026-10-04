"""Always-on egress controllers that register verified workers into the Redis registry.

This is the operational wiring for Security Decision #63 stage: the registry + Broker
already exist (``warp_egress.state.EgressState`` / ``warp_egress.broker.Broker``); what was
missing was a controller that *populates* the registry from the living candidate pool.

Two always-on loops live here (no prepare step, no generated runtime env/file handoff):

  * ``run_raw_proxy_controller`` -- discovers raw HTTP/HTTPS/SOCKS5 proxies from the
    multi-source pool, verifies each one's real public exit IP, and registers the
    verified set into Redis as ``backend="raw_proxy"`` workers. Independent
    maintenance renews known workers even during slow discovery or feed outages.
    Failed checks never extend successful verification timestamps.

  * ``run_openvpn_controller`` -- probes the running OpenVPN worker fleet (each a
    tinyproxy CONNECT endpoint whose tunnel goes through a distinct volunteer relay),
    registers verified workers as ``backend="openvpn"``, and drains/quarantines ones that
    stop verifying.

Both write into the SAME Redis prefix the LiteLLM callback reads
(``WARP_EGRESS_REDIS_PREFIX``), so the existing request proxy path
(``warp_egress.callback.WarpEgressCallback`` -> ``state.proxy_for(cid)``) consumes these
workers automatically. WARP/WoW workers remain excluded by the allocator.

The controller is intentionally resilient: a failed pool pass or probe never crashes the
loop, Redis unavailability is retried, and the registry's own ``sweep()`` is called each
cycle to escalate stale records.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from warp_egress.state import EgressState
from warp_egress.worker_state import WorkerState

from .candidate_history import CandidateHistory
from .health import probe_exit_ip
from .pool import (
    dedupe,
    filter_metadata,
    probe_candidates,
    resolve_max_candidates,
    resolve_target_active,
    resolve_target_healthy,
    select_pool,
)
from .sources import fetch_all, build_sources

logger = logging.getLogger("vpngate_egress.controllers")

BACKEND_RAW_PROXY = "raw_proxy"
BACKEND_OPENVPN = "openvpn"

# Public proxies are flaky: re-verify aggressively so stale exits are never leased too long.
POLL_INTERVAL = float(os.getenv("EGRESS_CONTROLLER_LOOP_SECONDS", "60"))
RAW_VERIFICATION_TTL = float(os.getenv("EGRESS_RAW_VERIFICATION_TTL_SECONDS", "1800"))
OPENVPN_VERIFICATION_TTL = float(
    os.getenv(
        "EGRESS_OPENVPN_VERIFICATION_TTL_SECONDS",
        str(max(POLL_INTERVAL * 3, 900)),
    )
)
DEFAULT_EXPIRES_AFTER = float(os.getenv("EGRESS_WORKER_EXPIRES_SECONDS", "86400"))

DEFAULT_HISTORY = Path(__file__).resolve().parent.parent / "vpngate_egress_state" / "candidate_history.json"


def _apply_optional_worker_cap(workers: dict[str, str]) -> dict[str, str]:
    raw = os.getenv("EGRESS_OPENVPN_WORKER_CAP", "").strip()
    if not raw:
        return workers
    return dict(list(workers.items())[:int(raw)])


def _worker_id_for_proxy(proxy_url: str) -> str:
    """Deterministic, stable worker id for a raw proxy endpoint so the same proxy keeps
    the same registry record across discovery cycles."""
    digest = hashlib.sha256(proxy_url.encode()).hexdigest()[:12]
    return f"rawproxy-{digest}"


async def _retire(state: EgressState, keep: set[str]) -> None:
    """Retire raw-proxy workers that are no longer in the curated, verified set."""
    await _retire_by_backend(state, BACKEND_RAW_PROXY, keep)


async def _refresh_raw_proxy(state: EgressState, *, concurrency: int, timeout: float,
                             history: CandidateHistory | None, admission=None, discovery_cache=None) -> dict:
    from .raw_runtime import refresh
    return await refresh(state, concurrency=concurrency, timeout=timeout,
                         history=history, admission=admission, discovery_cache=discovery_cache)


async def _per_source_report(
    state: EgressState,
    raw: list,
    deduped: list,
    probed: list,
    selection,
    *, prior_exits: set[str] | None = None,
) -> dict[str, dict]:
    """Per-source contribution report for one raw_proxy pass.

    Columns (the only one that matters is ``new_unique_exit_ips``):
      * candidates_fetched                    - how many endpoints the feed returned
      * new_candidates_after_global_dedupe    - how many of *this* source's endpoints
                                               survived global endpoint dedupe
      * verified                              - how many of this source's probed endpoints
                                               passed the dual-reflector check
      * new_unique_exit_ips                   - distinct exit IPs this source added to the
                                               registry this pass that were not already there
    """
    fetched: dict[str, int] = {}
    for c in raw:
        fetched[c.source] = fetched.get(c.source, 0) + 1
    after_dedupe: dict[str, int] = {}
    for c in deduped:
        after_dedupe[c.source] = after_dedupe.get(c.source, 0) + 1

    # Exit IPs already registered across the whole raw_proxy registry before this pass,
    # so "new" means genuinely new to the pool (the only number that matters).
    seen: set[str] = set(prior_exits or ())
    selected_exits: dict[str, set[str]] = {}
    if prior_exits is None:
        logger.warning("legacy source report called without pre-insert snapshot; new counts unavailable")
    for p in selection.active + selection.spares:
        if p.verified and p.exit_ip:
            selected_exits.setdefault(p.candidate.source, set()).add(p.exit_ip)

    report: dict[str, dict] = {}
    for src in sorted(set(fetched) | set(after_dedupe)):
        new_exits = sorted(selected_exits.get(src, set()) - seen)
        verified_count = sum(
            1 for p in probed
            if p.verified and p.exit_ip and p.candidate.source == src
        )
        report[src] = {
            "candidates_fetched": fetched.get(src, 0),
            "new_candidates_after_global_dedupe": after_dedupe.get(src, 0),
            "verified": verified_count,
            "new_unique_exit_ips": len(new_exits) if prior_exits is not None else None,
        }
    return report


def _emit_source_report(report: dict[str, dict]) -> None:
    """Log the per-source report and persist it to a JSON sidecar for the operator."""
    import json
    lines = ["per-source raw_proxy contribution:"]
    for src in sorted(report):
        r = report[src]
        lines.append(
            f"  {src:12s} fetched={r['candidates_fetched']:6d} "
            f"deduped={r['new_candidates_after_global_dedupe']:6d} "
            f"verified={r['verified']:4d} new_exits={r['new_unique_exit_ips']}"
        )
    logger.info("\n".join(lines))
    try:
        path = Path(__file__).resolve().parent.parent / "vpngate_egress_state" / "source_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - reporting must never break the controller
        logger.warning("could not write source_report.json: %s", exc)


async def _refresh_openvpn(
    state: EgressState,
    workers: dict[str, str],
    *,
    timeout: float,
    failure_threshold: int,
) -> dict[str, dict]:
    """Probe the OpenVPN fleet and register verified workers into Redis.

    Returns {worker_id: {proxy_url, exit_ip}} for the freshly verified set. Workers that
    do not verify are moved through the lifecycle: a transient failure only increments
    suspicion, and repeated failures escalate to dead after ``failure_threshold``
    consecutive failures.
    """
    verified: dict[str, dict] = {}
    now = time.time()

    results = await asyncio.gather(*(probe_exit_ip(url, timeout=timeout) for url in workers.values()))
    for (wid, url), res in zip(workers.items(), results):
        exit_ip = res.get("exit_ip")
        ok = bool(res.get("verified") and exit_ip)
        if ok:
            verified[wid] = {"proxy_url": url, "exit_ip": exit_ip}
            await state.upsert_worker(
                wid,
                url,
                True,
                exit_ip=exit_ip,
                state="available",
                exit_verified=True,
                backend=BACKEND_OPENVPN,
                verified_at=now,
                verification_ttl=OPENVPN_VERIFICATION_TTL,
                expires_at=now + DEFAULT_EXPIRES_AFTER,
            )
            logger.debug("registered openvpn worker %s (%s) exit=%s", wid, url, exit_ip)
            continue

        # Failure: do not register it this cycle (so it is not leased). Record the
        # consecutive failure in the registry so repeated failures are escalated to
        # draining/dead across passes without resetting the counter.
        await _record_failure(state, wid, str(res.get("error") or "probe_failed"), failure_threshold)

    return verified


async def _record_failure(
    state: EgressState,
    worker_id: str,
    reason: str,
    failure_threshold: int,
) -> None:
    """Controller-side failure bookkeeping on the registry record (no credential context).

    Increments ``consecutive_failures`` and moves the worker to DEAD once the count
    reaches ``failure_threshold``. Dead workers are not touched (they never accumulate
    absurd counters). A single flaky probe only increments suspicion; only repeated
    failures retire the worker deterministically.
    """
    worker = await state.worker(worker_id)
    if worker is None:
        return

    current_state = WorkerState.parse(worker.state)
    if current_state is WorkerState.DEAD:
        return

    key = state.worker_key(worker_id)
    failures = int(await state.redis.hincrby(
        key,
        "consecutive_failures",
        1,
    ))

    await state.redis.hset(
        key,
        mapping={
            "last_failure_at": f"{time.time():.6f}",
            "last_failure_reason": reason[:200],
        },
    )

    if failures >= failure_threshold:
        await state.mark_dead(worker_id)
        logger.warning(
            "worker %s failed %d consecutive probes; marked dead",
            worker_id,
            failures,
        )
    else:
        logger.debug(
            "worker %s probe failed (%d/%d): %s",
            worker_id,
            failures,
            failure_threshold,
            reason,
        )


async def _retire_by_backend(state: EgressState, backend: str, keep: set[str]) -> None:
    """Drain records of ``backend`` that are no longer in the curated ``keep`` set.

    Already-draining/dead workers are skipped so they are not rewritten and relogged
    every pass. The registry's ``sweep()`` then escalates drained records and never
    leases a dropped worker again.
    """
    for w in await state.workers():
        if w.backend != backend or w.worker_id in keep:
            continue
        if WorkerState.parse(w.state) is not WorkerState.AVAILABLE:
            continue

        await state.mark_draining(w.worker_id)
        logger.info(
            "retired %s worker %s (no longer verified)",
            backend,
            w.worker_id,
        )


async def run_raw_proxy_controller(
    *, poll_interval: float = POLL_INTERVAL,
    concurrency: int = int(os.getenv("EGRESS_PROBE_CONCURRENCY", "96")),
    timeout: float = float(os.getenv("EGRESS_RAW_VERIFY_TIMEOUT", "15")),
    history_path: Path | None = DEFAULT_HISTORY, once: bool = False,
) -> None:
    from .parallelism import read_concurrency, probe_lane
    if int(concurrency) < 0:
        raise ValueError("concurrency must be nonnegative")
    maintenance_concurrency = read_concurrency("EGRESS_MAINTENANCE_CONCURRENCY", 16)
    from .raw_runtime import maintenance_loop
    from .controller_status import heartbeat, status
    from .refill import DiscoveryCache, refill_delay
    state, admission = EgressState(), asyncio.Lock()
    if history_path is not None:
        Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    history = CandidateHistory(history_path)
    discovery_cache, consecutive_errors = DiscoveryCache(), 0
    tasks = [asyncio.create_task(heartbeat(state, "raw_proxy")),
             asyncio.create_task(maintenance_loop(state, admission, concurrency=maintenance_concurrency, timeout=timeout))]
    try:
        while True:
            try:
                verified = await _refresh_raw_proxy(state, concurrency=concurrency, timeout=timeout,
                                         history=history, admission=admission, discovery_cache=discovery_cache)
                consecutive_errors = 0
                fresh = len({row["exit_ip"] for row in verified.values()})
                await state.sweep()
                await state.reconcile_exclusive_leases()
            except Exception as exc:
                consecutive_errors += 1
                fresh = 0
                logger.exception("raw_proxy controller pass failed type=%s", type(exc).__name__)
                await status(state, "raw_proxy", phase="error", last_error_type=type(exc).__name__)
            if once:
                break
            try:
                target = resolve_target_healthy(resolve_target_active())
            except Exception:
                target = 1
            delay = refill_delay(fresh, target, poll_interval, errors=consecutive_errors)
            await status(state, "raw_proxy", next_discovery_delay_seconds=delay,
                         below_target=fresh < target, capacity_scope="per_backend")
            await asyncio.sleep(delay)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await state.redis.aclose()


async def run_openvpn_controller(
    workers: dict[str, str] | None = None,
    *,
    poll_interval: float = POLL_INTERVAL,
    probe_timeout: float = 12.0,
    failure_threshold: int = int(os.getenv("EGRESS_FAILURE_THRESHOLD", "3")),
    once: bool = False,
) -> None:
    """Always-on OpenVPN fleet registration loop.

    ``workers`` maps container id -> proxy URL (e.g. ``{"vpn-01": "http://vpn-01:8080"}``).
    If omitted, derived from the ``EGRESS_OPENVPN_WORKERS`` env var in the same
    ``name=http://host:port,...`` form as the WARP manager.
    """
    state = EgressState()
    if workers is None:
        workers = _parse_env_workers()
    workers = _apply_optional_worker_cap(workers)
    try:
        while True:
            try:
                verified = await _refresh_openvpn(state, workers, timeout=probe_timeout, failure_threshold=failure_threshold)
                await state.sweep()
                await state.reconcile_exclusive_leases()
                logger.info(
                    "openvpn controller pass complete: %d verified workers",
                    len(verified),
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("openvpn controller pass failed: %s", exc)
            if once:
                return
            await asyncio.sleep(poll_interval)
    finally:
        await state.redis.aclose()


def _parse_env_workers() -> dict[str, str]:
    from warp_egress.state import parse_workers
    return parse_workers(os.getenv("EGRESS_OPENVPN_WORKERS", ""))


def _quiet_http_logging() -> None:
    """Suppress routine httpx/httpcore INFO request lines from controller processes."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _controller_main(backend: str, argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    _quiet_http_logging()
    ap = argparse.ArgumentParser(description=f"{backend} egress registration controller (always-on)")
    ap.add_argument("--once", action="store_true", help="run a single pass and exit")
    ap.add_argument("--history", type=Path, default=DEFAULT_HISTORY, help="candidate history path (raw_proxy)")
    ap.add_argument("--poll", type=float, default=POLL_INTERVAL, help="loop interval seconds")
    args = ap.parse_args(argv)

    async def _run() -> None:
        if backend == BACKEND_RAW_PROXY:
            await run_raw_proxy_controller(poll_interval=args.poll, history_path=args.history, once=args.once)
        else:
            await run_openvpn_controller(poll_interval=args.poll, once=args.once)

    asyncio.run(_run())
    return 0


def main_raw_proxy(argv: list[str] | None = None) -> int:
    return _controller_main(BACKEND_RAW_PROXY, argv)


def main_openvpn(argv: list[str] | None = None) -> int:
    return _controller_main(BACKEND_OPENVPN, argv)


def main_singbox(argv: list[str] | None = None) -> int:
    # Keep the existing Compose entry point; use the sing-box-specific settings.
    from .singbox_controller import main_singbox as singbox_cli
    return singbox_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main_raw_proxy(sys.argv[1:]))
