"""Non-WARP sing-box pool with independent discovery and live-worker maintenance.

Historical Redis rows are not running processes. Only owned child handles enter
maintenance; new/recovered configurations use the bounded fair discovery budget.
"""
from __future__ import annotations
import asyncio
import copy
import hashlib
import ipaddress
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
import httpx

from warp_egress.state import EgressState, _is_available, _stale_exit
from .candidate_history import CandidateHistory
from .network_diagnostics import process_resources, exception_details
from .controller_status import heartbeat, status
from .pool import resolve_max_candidates, resolve_target_active, resolve_target_healthy
from .scheduling import interleave, rotate
from .sources import fetch_all
from .sources.singbox import build_singbox_sources, SUPPORTED_TYPES
from .verification import verify_public_ipv4, inconclusive_for, ProbeSummary
from .parallelism import concurrency_gate, concurrency_limit, read_concurrency, unbounded, http_limits, bounded_int, bounded_map, discovery_batch, parallelism_status, probe_lane
from .source_quality import QualityScheduler
from .refill import DiscoveryCache, refill_delay

logger = logging.getLogger("vpngate_egress.singbox_controller")
BACKEND_SINGBOX = "singbox"
SINGBOX_PROXY_HOST = os.getenv("EGRESS_SINGBOX_PROXY_HOST", "egress-singbox-controller")
SINGBOX_LISTEN = os.getenv("EGRESS_SINGBOX_LISTEN", "0.0.0.0")
SINGBOX_PORT_BASE = int(os.getenv("EGRESS_SINGBOX_PORT_BASE", "20000"))
SINGBOX_PORT_RANGE = int(os.getenv("EGRESS_SINGBOX_PORTS", "10000"))
SINGBOX_BIN = os.getenv("EGRESS_SINGBOX_BIN", "sing-box")
WORK_DIR = Path(os.getenv("EGRESS_SINGBOX_WORKDIR", "/tmp/applypilot-singbox"))
POLL_INTERVAL = float(os.getenv("EGRESS_SINGBOX_LOOP_SECONDS", "300"))
SINGBOX_VERIFICATION_TTL = float(os.getenv("EGRESS_SINGBOX_VERIFICATION_TTL_SECONDS", "900"))
DEFAULT_EXPIRES_AFTER = float(os.getenv("EGRESS_WORKER_EXPIRES_SECONDS", str(SINGBOX_VERIFICATION_TTL)))
SPAWN_CONCURRENCY = int(os.getenv("EGRESS_SINGBOX_SPAWN_CONCURRENCY", "48"))
VERIFY_TIMEOUT = float(os.getenv("EGRESS_SINGBOX_VERIFY_TIMEOUT", "15"))
FAILURE_THRESHOLD = int(os.getenv("EGRESS_SINGBOX_FAILURE_THRESHOLD", "3"))
VERIFY_JITTER_SECONDS = float(os.getenv("EGRESS_SINGBOX_VERIFY_JITTER_SECONDS", "30"))
MAINTENANCE_INTERVAL = float(os.getenv("EGRESS_MAINTENANCE_SECONDS", "60"))
CANDIDATE_HISTORY_PATH = Path(os.getenv("EGRESS_SINGBOX_HISTORY_PATH", str(WORK_DIR / "singbox_candidate_history.json")))
CURSOR_PATH = WORK_DIR / "singbox_pass_cursor.json"


def _node_key(outbound: dict) -> str:
    # Same CDN listener may host different UUID/SNI/transport/path configurations.
    # Never collapse those into one candidate or reuse the wrong old configuration.
    canonical = {k: v for k, v in outbound.items() if k != "tag"}
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]
    return f"{outbound.get('server', '')}:{outbound.get('server_port', 0)}#{digest}"


def _worker_id(source: str, node_key: str) -> str:
    return f"singbox-{source}-{hashlib.sha256(node_key.encode()).hexdigest()[:10]}"


def _socks_port(node_key: str) -> int:
    return SINGBOX_PORT_BASE + int(hashlib.sha256(("port:" + node_key).encode()).hexdigest()[:8], 16) % SINGBOX_PORT_RANGE


def _build_node_config(outbound: dict, listen_port: int) -> dict:
    if outbound.get("type") not in SUPPORTED_TYPES or outbound.get("detour"):
        raise ValueError("unsupported_or_chained_outbound")
    node = copy.deepcopy(outbound)
    node["tag"] = "node"
    if any(node.get(k) for k in ("bind_interface", "netns", "plugin", "plugin_opts")):
        raise ValueError("nonstandalone_outbound")
    # Imported DNS resolver tags refer to the original full configuration.
    node["domain_resolver"] = "bootstrap"
    if isinstance(node.get("tls"), dict):
        # Do not import external local files or disable transport certificate checks.
        if any(node["tls"].get(k) for k in ("certificate_path", "key_path", "certificate_provider")):
            raise ValueError("external_tls_material")
        node["tls"]["insecure"] = False
    return {
        "log": {"level": "error", "disabled": False},
        "dns": {"servers": [{"type": "local", "tag": "bootstrap"}]},
        "inbounds": [{"type": "socks", "tag": "socks-in", "listen": SINGBOX_LISTEN, "listen_port": listen_port}],
        "outbounds": [node],  # No direct escape hatch, selectors or WireGuard endpoints.
        "route": {"final": "node", "default_domain_resolver": "bootstrap"},
    }


def _is_ipv4(value: str | None) -> bool:
    try:
        return ipaddress.ip_address((value or "").strip()).version == 4
    except ValueError:
        return False


async def _verify_v4_exit(proxy_url: str, *, timeout: float) -> dict:
    return await verify_public_ipv4(proxy_url, timeout=timeout)


def child_error_category(text: str) -> str:
    # Never expose stderr verbatim: config errors can include credentials/tags.
    text = text.lower()
    for token, label in (
        ("unknown field", "config_unknown_field"), ("unknown outbound", "config_unknown_outbound"),
        ("decode config", "config_decode_error"), ("deprecated", "config_deprecated"),
        ("address already in use", "listener_port_collision"), ("permission denied", "permission_denied"),
        ("certificate", "tls_certificate_error"), ("tls", "tls_error"),
        ("no such host", "dns_error"), ("resolve", "dns_error"),
        ("connection refused", "connection_refused"), ("timeout", "timeout"),
    ):
        if token in text:
            return label
    return "child_error" if text else "no_child_error_captured"


class _SingboxChild:
    def __init__(self, worker_id: str, outbound: dict) -> None:
        self.worker_id, self.outbound = worker_id, outbound
        self.node_key = _node_key(outbound)
        self.port = _socks_port(self.node_key)
        self.proxy_url = f"socks5://{SINGBOX_PROXY_HOST}:{self.port}"
        self.proc: asyncio.subprocess.Process | None = None
        self.cfg_path: Path | None = None
        self.reader: asyncio.Task | None = None
        self.stderr_tail = b""
        self.lock = asyncio.Lock()
        self.exit_ip: str | None = None
        self.verified_at = 0.0
        self.next_check = 0.0

    async def start(self) -> None:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        self.cfg_path = WORK_DIR / f"{self.worker_id}.json"
        data = json.dumps(_build_node_config(self.outbound, self.port))
        fd = os.open(self.cfg_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(data)
        self.proc = await asyncio.create_subprocess_exec(
            SINGBOX_BIN, "run", "-c", str(self.cfg_path),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        self.reader = asyncio.create_task(self._read_errors())

    async def _read_errors(self) -> None:
        assert self.proc and self.proc.stderr
        while chunk := await self.proc.stderr.read(4096):
            self.stderr_tail = (self.stderr_tail + chunk)[-8192:]

    async def bound(self) -> bool:
        return bool(self.proc is not None and self.proc.returncode is None and await _port_open(self.port))

    async def wait_bound(self, *, attempts: int = 20, delay: float = 0.25) -> bool:
        for _ in range(attempts):
            if self.proc is None or self.proc.returncode is not None:
                return False
            if await self.bound():
                return True
            await asyncio.sleep(delay)
        return False

    def error(self) -> dict:
        return {"child_error": child_error_category(self.stderr_tail.decode(errors="replace")),
                "return_code": self.proc.returncode if self.proc else None}

    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=3)
            except ProcessLookupError:
                pass
            except TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        if self.reader:
            await asyncio.gather(self.reader, return_exceptions=True)
        self.proc = None
        if self.cfg_path:
            self.cfg_path.unlink(missing_ok=True)


async def _port_open(port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=0.5)
        writer.close()
        await writer.wait_closed()
        return True
    except (OSError, TimeoutError):
        return False


async def _discover_nodes(report: dict | None = None) -> dict[str, list[dict]]:
    from .sources.transport import FeedClient
    async with FeedClient() as client:
        raw = await fetch_all(build_singbox_sources(client), report=report,
                              cache_dir=Path(os.getenv("EGRESS_SOURCE_CACHE_DIR", str(WORK_DIR / "source_snapshots"))))
    out, seen = {}, set()
    for candidate in raw:
        ob = candidate.extra["singbox_outbound"]
        key = _node_key(ob)
        if key in seen:
            continue
        seen.add(key)
        source = candidate.source.removesuffix("-singbox")
        out.setdefault(source, []).append({"outbound": ob})
    for bucket in out.values():
        bucket.sort(key=lambda row: _node_key(row["outbound"]))
    return out


def _owns(owned_exits: dict[str, str], worker_id: str, exit_ip: str) -> bool:
    return owned_exits.get(worker_id) == exit_ip


def _load_cursor() -> int:
    try:
        return int(json.loads(CURSOR_PATH.read_text()).get("cursor", 0))
    except (OSError, ValueError, TypeError):
        return 0


def _rotate_probe(items: list, *, max_candidates: int) -> list:
    return rotate(items, max_candidates, CURSOR_PATH)


def _select_candidates(per_source: dict, history: CandidateHistory, *, available_exits: set[str],
                       registered_ids: set[str], max_candidates: int, target_healthy: int, scheduler: QualityScheduler | None = None) -> tuple[list, list]:
    # registered_ids MUST be live managed children, never every historical Redis row.
    universe = interleave({s: [(s, r["outbound"]) for r in b] for s, b in per_source.items()})
    live = [(source, ob) for source, ob in universe
            if _worker_id(source, _node_key(ob)) in registered_ids]
    def eligible(item):
        source, ob = item
        key = _node_key(ob)
        return _worker_id(source, key) not in registered_ids and not history.is_banned(source, key)
    if scheduler is None:
        selected = rotate(universe, max_candidates, CURSOR_PATH, eligible=eligible) if len(available_exits) < target_healthy else []
    else:
        buckets = {s: [(s,r["outbound"]) for r in rows] for s,rows in per_source.items()}
        selected = scheduler.select(buckets, max_candidates, eligible=eligible) if len(available_exits) < target_healthy else []
    return live, selected


def _live_exits(children: dict[str, _SingboxChild]) -> set[str]:
    now = time.time()
    return {c.exit_ip for c in children.values() if c.exit_ip and now-c.verified_at < min(SINGBOX_VERIFICATION_TTL, DEFAULT_EXPIRES_AFTER)}


def _next_check(child: _SingboxChild) -> float:
    jitter = int(hashlib.sha256(child.worker_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    interval = min(MAINTENANCE_INTERVAL, SINGBOX_VERIFICATION_TTL / 3, DEFAULT_EXPIRES_AFTER / 3)
    # A due timestamp, not a sleep while holding a concurrency slot.
    return time.time() + max(1, interval) + jitter * min(VERIFY_JITTER_SECONDS, interval / 4)


async def _register(state: EgressState, child: _SingboxChild, exit_ip: str, checked_at: float | None = None, *, new: bool = False) -> None:
    stamp = time.time() if checked_at is None else checked_at
    await state.upsert_worker(child.worker_id, child.proxy_url, True, exit_ip=exit_ip,
        state="available", exit_verified=True, backend=BACKEND_SINGBOX, verified_at=stamp,
        verification_ttl=SINGBOX_VERIFICATION_TTL, expires_at=stamp + DEFAULT_EXPIRES_AFTER,
        quarantine_until=0)
    child.exit_ip, child.verified_at, child.next_check = exit_ip, stamp, _next_check(child)


async def _maintain_once(state: EgressState, children: dict, admission: asyncio.Lock, *, concurrency: int, timeout: float) -> dict:
    from collections import Counter
    errors, sem = Counter(), concurrency_gate(concurrency)
    checked = 0
    async def one(wid: str, child: _SingboxChild) -> None:
        nonlocal checked
        if child.next_check > time.time():
            return
        async with sem, child.lock:
            if children.get(wid) is not child:
                return
            checked += 1
            worker = await state.worker(wid)
            if worker and worker.quarantine_until > time.time():
                async with admission:
                    children.pop(wid, None)
                await child.stop()
                errors["quarantine_active"] += 1
                return
            with probe_lane("maintenance"):
                res = await _verify_v4_exit(child.proxy_url, timeout=timeout) if await child.bound() else {"verified": False, "error": "child_not_running", **child.error()}
            if res.get("verified") and res.get("exit_ip"):
                async with admission:
                    current = await state.worker(wid)
                    if current and current.quarantine_until > time.time():
                        child.next_check = time.time()
                        errors["quarantine_active"] += 1
                        return
                    if current and current.verified_at > res.get("checked_at", time.time()):
                        return
                    other_exits = _live_exits({k: v for k, v in children.items() if k != wid})
                    if res["exit_ip"] not in other_exits:
                        await _register(state, child, res["exit_ip"], res.get("checked_at"))
                        return
                res = {"verified": False, "error": "duplicate_exit"}
            if inconclusive_for(res, child.exit_ip):
                errors["verification_inconclusive"] += 1
                await state.redis.hset(state.worker_key(wid), mapping={
                    "last_inconclusive_at": str(time.time()),
                    "last_inconclusive_details": json.dumps(res)[:8192]})
                child.next_check = _next_check(child)
                # Do not extend prior evidence and do not retain stale processes
                # indefinitely. Retirement on TTL expiry is not a dead-proxy ban.
                if time.time()-child.verified_at >= min(SINGBOX_VERIFICATION_TTL, DEFAULT_EXPIRES_AFTER):
                    await state.mark_draining(wid)
                    async with admission:
                        children.pop(wid, None)
                    await child.stop()
                return
            reason = str(res.get("error") or "verification_failed")
            errors[reason] += 1
            failures = int(await state.redis.hincrby(state.worker_key(wid), "consecutive_failures", 1))
            await state.redis.hset(state.worker_key(wid), mapping={"last_failure_at": str(time.time()),
                "last_failure_reason": reason, "last_probe_details": json.dumps(res)[:8192]})
            child.next_check = _next_check(child)
            # Prior evidence is not extended by a failed probe. TTL still fails closed.
            conflict = any(ip != child.exit_ip for ip in res.get("reflector_votes", {}))
            if failures >= FAILURE_THRESHOLD or reason == "child_not_running" or conflict:
                await state.redis.hset(state.worker_key(wid), mapping={"healthy": "0", "state": "quarantined",
                    "quarantine_until": str(time.time()+180)})
                async with admission:
                    children.pop(wid, None)
                await child.stop()
    results = await bounded_map(lambda item: one(*item), list(children.items()), concurrency, return_exceptions=True)
    for result in results:
        if isinstance(result, Exception):
            errors[type(result).__name__] += 1
    await status(state, "singbox", last_maintenance_at=time.time(), maintenance_checked=checked,
                 maintenance_errors=dict(errors), parallelism=parallelism_status(), network_resources=process_resources(), managed_children=len(children), fresh_managed_exits=len(_live_exits(children)))
    return dict(errors)


async def _maintenance_loop(state: EgressState, children: dict, admission: asyncio.Lock, *, concurrency: int, timeout: float) -> None:
    while True:
        try:
            await _maintain_once(state, children, admission, concurrency=concurrency, timeout=timeout)
        except Exception as exc:
            logger.warning("singbox maintenance failed type=%s", type(exc).__name__)
        await asyncio.sleep(5)


async def _refresh_singbox(state: EgressState, *, concurrency: int, timeout: float,
                          existing_children: dict | None = None, history: CandidateHistory | None = None,
                          admission: asyncio.Lock | None = None,
                          discovery_cache: DiscoveryCache | None = None) -> dict:
    from collections import Counter
    children = existing_children if existing_children is not None else {}
    history = history if history is not None else CandidateHistory(CANDIDATE_HISTORY_PATH)
    admission = admission if admission is not None else asyncio.Lock()
    started, report = time.time(), {}
    active = resolve_target_active()
    target = resolve_target_healthy(active)
    budget = discovery_batch(resolve_max_candidates(active, target), concurrency)
    scheduler = QualityScheduler(CURSOR_PATH.with_name("singbox_source_quality.json"))
    await status(state, "singbox", phase="fetching", pass_started_at=started, last_error_type="",
                 target_active=active, target_healthy=target, candidate_batch_limit=budget,
                 capacity_scope="per_backend", below_target=len(_live_exits(children)) < target)
    if len(_live_exits(children)) >= target:
        await status(state, "singbox", phase="idle", discovery_skipped_reason="target_met", probe_summary=ProbeSummary().report(), selected=0, attempted=0, added=0,
                     last_completed_at=time.time(), pass_duration_seconds=round(time.time()-started, 2),
                     managed_children=len(children), fresh_managed_exits=len(_live_exits(children)))
        return children
    if discovery_cache is None:
        per_source = await _discover_nodes(report)
    else:
        per_source, report = await discovery_cache.get(_discover_nodes)
    _, selected = _select_candidates(per_source, history, available_exits=_live_exits(children),
        registered_ids=set(children), max_candidates=budget, target_healthy=target, scheduler=scheduler)
    await status(state, "singbox", phase="probing", discovery_skipped_reason="", sources=report,
        candidate_universe=sum(map(len, per_source.values())), selected=len(selected), target_healthy=target,
        feed_cache=discovery_cache.describe() if discovery_cache else {}, source_scheduler=scheduler.report(),
        candidate_concurrency=concurrency_limit(concurrency), parallelism_mode="unbounded" if unbounded() else "bounded", current_pass_completed=0, current_pass_probe_summary=ProbeSummary().report())
    sem, ports_lock = concurrency_gate(concurrency), asyncio.Lock()
    pending_ports: set[int] = set()
    failures, per_yield, samples = Counter(), Counter(), []
    attempted, added = 0, 0
    summary = ProbeSummary()
    next_progress = 0.0
    async def one(source: str, ob: dict) -> None:
        nonlocal attempted, added, next_progress
        key = _node_key(ob); wid = _worker_id(source, key)
        child, keep, reserved = _SingboxChild(wid, ob), False, False
        observed = None
        async with sem:
            if len(_live_exits(children)) >= target:
                return
            old = await state.worker(wid)
            if old and old.quarantine_until > time.time():
                return
            attempted += 1
            try:
                async with ports_lock:
                    occupied = pending_ports | {c.port for c in children.values()}
                    for offset in range(SINGBOX_PORT_RANGE):
                        port = SINGBOX_PORT_BASE + ((child.port-SINGBOX_PORT_BASE+offset) % SINGBOX_PORT_RANGE)
                        if port not in occupied and not await _port_open(port):
                            child.port = port
                            child.proxy_url = f"socks5://{SINGBOX_PROXY_HOST}:{port}"
                            pending_ports.add(port); reserved = True
                            break
                    else:
                        raise RuntimeError("no_local_proxy_ports")
                await child.start()
                if not await child.wait_bound():
                    result = {"verified": False, "error": "child_start_failed", **child.error()}
                else:
                    result = await _verify_v4_exit(child.proxy_url, timeout=timeout)
                summary.observe(result)
                observed = dict(result)
                if time.monotonic() >= next_progress:
                    next_progress = time.monotonic() + 2
                    await status(state, "singbox", current_pass_completed=summary.completed,
                                 current_pass_probe_summary=summary.report(), parallelism=parallelism_status(), network_resources=process_resources())
                if result.get("verified") and result.get("exit_ip"):
                    async with admission:
                        current = await state.worker(wid)
                        if current and current.quarantine_until > time.time():
                            failures["quarantine_active"] += 1
                            return
                        if result["exit_ip"] not in _live_exits(children) and len(_live_exits(children)) < target:
                            await _register(state, child, result["exit_ip"], result.get("checked_at"), new=True)
                            children[wid] = child; keep = True; added += 1
                            per_yield[source] += 1
                            history.record_success(source, key, exit_ip=result["exit_ip"])
                            return
                    result = {"verified": False, "error": "duplicate_exit_or_target_met"}
                reason = str(result.get("error") or "verification_failed")
                failures[reason] += 1
                if reason != "duplicate_exit_or_target_met" and result.get("worker_penalty", True):
                    history.record_failure(source, key, reason=reason)
                if len(samples) < 8:
                    samples.append({"worker": wid, "source": source, "result": result, **child.error()})
            except Exception as exc:
                detail = exception_details(exc)
                reason = "local_resource_exhaustion" if detail["local_resource_error"] else type(exc).__name__
                failures[reason] += 1
                if not detail["local_resource_error"]:
                    history.record_failure(source, key, reason=reason)
                if len(samples) < 8:
                    samples.append({"worker":wid, "source":source, "result":{
                        "verified":False, "error":reason,
                        "worker_penalty":not detail["local_resource_error"], **detail}})
            finally:
                if observed is not None:
                    scheduler.observe(source, observed, admitted=keep)
                if not keep:
                    await child.stop()
                if reserved:
                    pending_ports.discard(child.port)
    with history.batch():
        results = await bounded_map(lambda item: one(*item), selected, concurrency, return_exceptions=True)
    scheduler.save()
    for result in results:
        if isinstance(result, Exception):
            failures[type(result).__name__] += 1
    await status(state, "singbox", phase="idle", last_completed_at=time.time(),
        pass_duration_seconds=round(time.time()-started, 2), attempted=attempted, added=added,
        probe_errors=dict(failures), probe_samples=samples, probe_summary=summary.report(), per_source_added=dict(per_yield),
        source_scheduler=scheduler.report(), parallelism=parallelism_status(), network_resources=process_resources(), current_pass_completed=summary.completed, current_pass_probe_summary=summary.report(),
        managed_children=len(children), fresh_managed_exits=len(_live_exits(children)),
        below_target=len(_live_exits(children)) < target)
    logger.info("singbox pass complete: attempted=%d added=%d managed=%d fresh_exits=%d errors=%s",
                attempted, added, len(children), len(_live_exits(children)), dict(failures))
    return children


async def _retire_singbox(state: EgressState, keep: set[str]) -> None:
    for w in await state.workers():
        if w.backend == BACKEND_SINGBOX and w.worker_id not in keep and w.state in {"active", "available"}:
            await state.mark_draining(w.worker_id)


async def _cleanup_children(children: dict, keep: set[str]) -> None:
    removed = [children.pop(wid) for wid in list(children) if wid not in keep]
    await asyncio.gather(*(child.stop() for child in removed))


async def run_singbox_controller(*, poll_interval: float = POLL_INTERVAL, concurrency: int = SPAWN_CONCURRENCY,
                                timeout: float = VERIFY_TIMEOUT, once: bool = False) -> None:
    if int(concurrency) < 0:
        raise ValueError("concurrency must be nonnegative")
    maintenance_concurrency = read_concurrency("EGRESS_MAINTENANCE_CONCURRENCY", 16)
    state, children, admission = EgressState(), {}, asyncio.Lock()
    history = CandidateHistory(CANDIDATE_HISTORY_PATH)
    discovery_cache, consecutive_errors = DiscoveryCache(), 0
    # One controller owns its child fleet. Old container's listeners do not survive
    # restart; keep historical records for diagnosis but never pretend they are live.
    await _retire_singbox(state, set())
    tasks = [asyncio.create_task(heartbeat(state, "singbox")),
             asyncio.create_task(_maintenance_loop(state, children, admission, concurrency=maintenance_concurrency, timeout=timeout))]
    try:
        while True:
            try:
                await _refresh_singbox(state, concurrency=concurrency, timeout=timeout,
                    existing_children=children, history=history, admission=admission, discovery_cache=discovery_cache)
                consecutive_errors = 0
                await state.sweep()
                await state.reconcile_exclusive_leases()
            except Exception as exc:
                consecutive_errors += 1
                logger.exception("singbox controller pass failed type=%s", type(exc).__name__)
                await status(state, "singbox", phase="error", last_error_type=type(exc).__name__)
            if once:
                break
            try:
                target = resolve_target_healthy(resolve_target_active())
            except Exception:
                target = 1
            fresh = len(_live_exits(children))
            delay = refill_delay(fresh, target, poll_interval, errors=consecutive_errors)
            await status(state, "singbox", next_discovery_delay_seconds=delay,
                         below_target=fresh < target, capacity_scope="per_backend")
            await asyncio.sleep(delay)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await _retire_singbox(state, set())
        finally:
            await _cleanup_children(children, set())
            await state.redis.aclose()


def main_singbox(argv: list[str] | None = None) -> int:
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll", type=float, default=POLL_INTERVAL)
    args = parser.parse_args(argv)
    asyncio.run(run_singbox_controller(poll_interval=args.poll, once=args.once))
    return 0

if __name__ == "__main__":
    raise SystemExit(main_singbox(sys.argv[1:]))
