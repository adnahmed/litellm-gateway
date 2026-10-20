from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from redis.asyncio import Redis

from uuid import uuid4

from . import ownership
from .provider_policy import denied_exit_key
from .provider_policy import required_countries as provider_countries
from .regions import COUNTRY_TTL, region_eligible
from .worker_state import DEFAULT_VERIFICATION_TTL, WorkerState


@dataclass(frozen=True)
class Worker:
    worker_id: str
    proxy_url: str
    healthy: bool
    state: str
    exit_ip: str | None
    colo: str | None
    last_health_at: float
    consecutive_failures: int
    external_exit_ip: str | None = None
    exit_verified: bool = False
    last_external_verify_at: float = 0.0
    trace_ip: str | None = None
    backend: str = ""
    verified_at: float = 0.0
    verification_ttl: float = 0.0
    expires_at: float = 0.0
    quarantine_until: float = 0.0
    generation: int = 0
    country_code: str = ""
    country_exit_ip: str = ""
    country_verified_at: float = 0.0
    country_checked_at: float = 0.0
    country_source: str = ""


_WORKER_FIELDS = tuple(field.name for field in fields(Worker))


@dataclass(frozen=True)
class Lease:
    credential_id: str
    worker_id: str
    proxy_url: str
    exit_ip: str | None
    generation: int
    assigned_at: float


def parse_workers(raw: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid egress worker entry {item!r}; expected worker-id=http://host:port")
        worker_id, proxy_url = item.split("=", 1)
        worker_id = worker_id.strip()
        proxy_url = proxy_url.strip()
        if not worker_id or not proxy_url.startswith(("http://", "https://", "socks5://", "socks5h://")):
            raise ValueError(f"invalid egress worker entry {item!r}")
        out[worker_id] = proxy_url
    return out


def _worker_score(credential_id: str, worker_id: str, generation: int) -> int:
    raw = f"{credential_id}\\0{generation}\\0{worker_id}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


SUPPORTED_BACKENDS = frozenset({"singbox", "raw_proxy", "openvpn"})


def backend_allowed(worker: Worker) -> bool:
    """Reject retired WARP and untyped legacy Redis registrations, including leases.

    Old package/Redis names are compatibility only. A controller must explicitly
    register one of the supported backend types; health/unique-IP flags alone
    must never reactivate a retired Cloudflare worker.
    """
    requested = {
        part.strip().lower() for part in os.getenv("EGRESS_ALLOWED_BACKENDS", "singbox").split(",") if part.strip()
    }
    allowed = requested & SUPPORTED_BACKENDS
    return worker.backend in allowed and not worker.worker_id.lower().startswith(("warp-", "wow-"))


def _is_available(worker: Worker) -> bool:
    return backend_allowed(worker) and worker.healthy and WorkerState.parse(worker.state) is WorkerState.AVAILABLE


def _stale_exit(worker: Worker, now: float) -> bool:
    """True when a worker's verified exit evidence is stale and must not be leased.

    Enforces an explicit ``expires_at`` and a ``verification_ttl`` anchored at
    ``verified_at``. A ``verification_ttl`` of 0 means unlimited (legacy default), so
    existing deployments and tests keep working unchanged.
    """
    if worker.expires_at and now > worker.expires_at:
        return True
    if worker.verification_ttl and worker.verified_at and (now - worker.verified_at) > worker.verification_ttl:
        return True
    return False


def choose_worker(
    credential_id: str,
    workers: list[Worker],
    generation: int = 0,
    exclude: str | None = None,
    *,
    excluded_worker_ids: set[str] | None = None,
    excluded_exit_ips: set[str] | None = None,
    require_verified_exit: bool = False,
    required_countries: frozenset[str] | None = None,
) -> Worker | None:
    """Choose a stable healthy worker using rendezvous hashing.

    Worker and public-exit exclusions are supplied by the Redis lease allocator. This is
    what enforces credential isolation: two credentials are never intentionally assigned
    the same WARP worker OR the same verified public exit IP.
    """
    excluded_worker_ids = set(excluded_worker_ids or ())
    excluded_exit_ips = set(excluded_exit_ips or ())
    if exclude:
        excluded_worker_ids.add(exclude)

    now = time.time()
    healthy = []
    for worker in workers:
        if not _is_available(worker):
            continue
        if _stale_exit(worker, now):
            continue
        if worker.worker_id in excluded_worker_ids:
            continue
        if require_verified_exit and (not worker.exit_ip or not worker.exit_verified):
            continue
        if worker.exit_ip and worker.exit_ip in excluded_exit_ips:
            continue
        if required_countries is not None and not region_eligible(worker, required_countries, now):
            continue
        healthy.append(worker)

    if not healthy:
        return None

    # A single discovery cycle can still contain duplicate workers with the same exit.
    # Keep one deterministic representative; reservation logic then prevents that public
    # exit from being leased to a second credential.
    deduped: list[Worker] = []
    seen_ips: set[str] = set()
    for worker in sorted(healthy, key=lambda w: w.worker_id):
        if worker.exit_ip:
            if worker.exit_ip in seen_ips:
                continue
            seen_ips.add(worker.exit_ip)
        deduped.append(worker)

    return max(deduped, key=lambda w: _worker_score(credential_id, w.worker_id, generation))


class EgressState:
    def __init__(self, redis: Redis | None = None) -> None:
        self.prefix = os.getenv("WARP_EGRESS_REDIS_PREFIX", "litellm:warp_egress:v1")
        self.failure_threshold = int(os.getenv("WARP_EGRESS_FAILURE_THRESHOLD", "3"))
        self.fail_open = os.getenv("WARP_EGRESS_FAIL_OPEN", "false").lower() in {"1", "true", "yes", "on"}
        self.require_unique_exit = os.getenv("WARP_EGRESS_REQUIRE_UNIQUE_EXIT", "true").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.redis = redis or self._make_redis()

    @staticmethod
    def _make_redis() -> Redis:
        from redis.asyncio import Redis

        url = os.getenv("WARP_EGRESS_REDIS_URL") or os.getenv("REDIS_URL")
        if url:
            return Redis.from_url(url, decode_responses=True)
        return Redis(
            host=os.getenv("REDIS_HOST", "redis"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            password=os.getenv("REDIS_PASSWORD") or None,
            db=int(os.getenv("REDIS_DB", "0")),
            decode_responses=True,
        )

    def worker_key(self, worker_id: str) -> str:
        return f"{self.prefix}:worker:{worker_id}"

    def lease_key(self, credential_id: str) -> str:
        return f"{self.prefix}:lease:{credential_id}"

    def worker_owner_key(self, worker_id: str) -> str:
        return f"{self.prefix}:worker_owner:{worker_id}"

    def exit_owner_key(self, exit_ip: str) -> str:
        # Redis permits IPv6 colons in keys, but hashing keeps keys compact and avoids
        # accidentally exposing raw network identifiers in key listings.
        digest = hashlib.sha256(exit_ip.encode()).hexdigest()[:32]
        return f"{self.prefix}:exit_owner:{digest}"

    async def upsert_worker(
        self,
        worker_id: str,
        proxy_url: str,
        healthy: bool,
        *,
        exit_ip: str | None = None,
        colo: str | None = None,
        state: str = "active",
        external_exit_ip: str | None = None,
        trace_ip: str | None = None,
        exit_verified: bool | None = None,
        last_external_verify_at: float | None = None,
        backend: str | None = None,
        verified_at: float | None = None,
        verification_ttl: float | None = None,
        expires_at: float | None = None,
        quarantine_until: float | None = None,
        generation: int | None = None,
    ) -> None:
        key = self.worker_key(worker_id)
        current = await self.redis.hgetall(key)
        failures = current.get("consecutive_failures", "0")
        if healthy:
            failures = "0"
        mapping: dict[str, str] = {
            "worker_id": worker_id,
            "proxy_url": proxy_url,
            "healthy": "1" if healthy else "0",
            "state": state,
            "exit_ip": exit_ip or "",
            "colo": colo or "",
            "last_health_at": f"{time.time():.6f}",
            "consecutive_failures": failures,
        }
        if external_exit_ip is not None:
            mapping["external_exit_ip"] = external_exit_ip
        elif "external_exit_ip" not in current:
            mapping["external_exit_ip"] = ""
        if trace_ip is not None:
            mapping["trace_ip"] = trace_ip
        elif "trace_ip" not in current:
            mapping["trace_ip"] = ""
        if exit_verified is not None:
            mapping["exit_verified"] = "1" if exit_verified else "0"
        elif "exit_verified" not in current:
            mapping["exit_verified"] = "0"
        if last_external_verify_at is not None:
            mapping["last_external_verify_at"] = f"{last_external_verify_at:.6f}"
        elif "last_external_verify_at" not in current:
            mapping["last_external_verify_at"] = "0"

        now = time.time()
        if backend is not None:
            mapping["backend"] = backend
        elif "backend" not in current:
            mapping["backend"] = ""
        if verified_at is not None:
            mapping["verified_at"] = f"{verified_at:.6f}"
        elif "verified_at" not in current:
            # Backfill from the legacy external-verify timestamp when absent.
            mapping["verified_at"] = f"{last_external_verify_at or now:.6f}"
        if verification_ttl is not None:
            mapping["verification_ttl"] = f"{verification_ttl:.6f}"
        elif "verification_ttl" not in current:
            mapping["verification_ttl"] = f"{DEFAULT_VERIFICATION_TTL:.6f}"
        if expires_at is not None:
            mapping["expires_at"] = f"{expires_at:.6f}"
        elif "expires_at" not in current:
            mapping["expires_at"] = "0"
        if quarantine_until is not None:
            mapping["quarantine_until"] = f"{quarantine_until:.6f}"
        elif "quarantine_until" not in current:
            mapping["quarantine_until"] = "0"
        if generation is not None:
            mapping["generation"] = str(generation)
        elif "generation" not in current:
            mapping["generation"] = "0"

        # An old country observation cannot follow a changed tunnel or exit.
        if current.get("exit_ip") != (exit_ip or "") or current.get("proxy_url") != proxy_url:
            mapping.update(
                country_code="", country_exit_ip="", country_verified_at="0", country_checked_at="0", country_source=""
            )
        import json

        await self.redis.eval(ownership.UPSERT_WORKER, 1, key, json.dumps(mapping))

    @staticmethod
    def _worker_from_hash(worker_id: str, d: dict[str, str]) -> Worker:
        return Worker(
            worker_id=d.get("worker_id") or worker_id,
            proxy_url=d.get("proxy_url", ""),
            healthy=d.get("healthy") == "1",
            state=d.get("state", "active"),
            exit_ip=d.get("exit_ip") or None,
            colo=d.get("colo") or None,
            last_health_at=float(d.get("last_health_at", "0") or 0),
            consecutive_failures=int(d.get("consecutive_failures", "0") or 0),
            external_exit_ip=d.get("external_exit_ip") or None,
            trace_ip=d.get("trace_ip") or None,
            exit_verified=d.get("exit_verified") == "1",
            last_external_verify_at=float(d.get("last_external_verify_at", "0") or 0),
            backend=d.get("backend", ""),
            verified_at=float(d.get("verified_at", "0") or 0),
            verification_ttl=float(d.get("verification_ttl", "0") or 0),
            expires_at=float(d.get("expires_at", "0") or 0),
            quarantine_until=float(d.get("quarantine_until", "0") or 0),
            generation=int(d.get("generation", "0") or 0),
            country_code=d.get("country_code", ""),
            country_exit_ip=d.get("country_exit_ip", ""),
            country_verified_at=float(d.get("country_verified_at", "0") or 0),
            country_checked_at=float(d.get("country_checked_at", "0") or 0),
            country_source=d.get("country_source", ""),
        )

    async def worker(self, worker_id: str) -> Worker | None:
        d = await self.redis.hgetall(self.worker_key(worker_id))
        if not d:
            return None
        return self._worker_from_hash(worker_id, d)

    async def workers(self) -> list[Worker]:
        keys = [k async for k in self.redis.scan_iter(f"{self.prefix}:worker:*", count=500)]
        out = []
        # Registry diagnostics are retained, but routing needs only Worker facts.
        # Bound each batch so a full registry read leaves Redis time for admission.
        for start in range(0, len(keys), 128):
            batch = keys[start : start + 128]
            pipe = self.redis.pipeline(transaction=False)
            for key in batch:
                pipe.hmget(key, _WORKER_FIELDS)
            for key, values in zip(batch, await pipe.execute()):
                record = {name: value for name, value in zip(_WORKER_FIELDS, values) if value is not None}
                if record:
                    out.append(self._worker_from_hash(key.rsplit(":", 1)[-1], record))
        return sorted(out, key=lambda x: x.worker_id)

    def _evidence(self, worker, record, *, countries=None):
        ends = [
            stamp
            for stamp in (
                worker.expires_at,
                worker.verified_at + worker.verification_ttl if worker.verified_at and worker.verification_ttl else 0,
                worker.country_verified_at + COUNTRY_TTL if countries is not None else 0,
            )
            if stamp > 0
        ]
        return {
            "worker": ownership.snapshot(record, ownership.ROUTING_FIELDS),
            "valid_until": min(ends, default=0),
            "not_before": worker.country_verified_at if countries is not None else 0,
            "has_exit": bool(worker.exit_ip),
        }

    async def _lease_from_hash(self, credential_id: str, d: dict[str, str]) -> Lease | None:
        if not d or not d.get("worker_id"):
            return None
        worker_id = d["worker_id"]
        record = await self.redis.hgetall(self.worker_key(worker_id))
        worker = self._worker_from_hash(worker_id, record) if record else None
        if (
            worker is None
            or not _is_available(worker)
            or _stale_exit(worker, time.time())
            or (self.require_unique_exit and (not worker.exit_ip or not worker.exit_verified))
            or (d.get("exit_ip", "") != (worker.exit_ip or ""))
        ):
            return None
        # Read validation is atomic too: never combine two owners observed on
        # opposite sides of a concurrent rotation/release.
        valid = await self.redis.eval(
            ownership.VALIDATE,
            4,
            self.lease_key(credential_id),
            self.worker_key(worker_id),
            self.worker_owner_key(worker_id),
            self.exit_owner_key(worker.exit_ip or ""),
            ownership.payload(credential_id, d, **self._evidence(worker, record)),
        )
        if valid != 1:
            return None
        return Lease(
            credential_id,
            worker_id,
            worker.proxy_url,
            worker.exit_ip,
            int(d.get("generation", "0") or 0),
            float(d.get("assigned_at", "0") or 0),
        )

    async def get_lease(self, credential_id: str) -> Lease | None:
        return await self._lease_from_hash(credential_id, await self.redis.hgetall(self.lease_key(credential_id)))

    async def _touch(self, credential_id, row):
        await self.redis.eval(
            ownership.TOUCH,
            1,
            self.lease_key(credential_id),
            ownership.payload(credential_id, row),
            f"{time.time():.6f}",
        )

    async def _reserved_by_others(self, credential_id: str, workers: list[Worker]) -> tuple[set[str], set[str]]:
        worker_ids: set[str] = set()
        exit_ips: set[str] = set()
        pipe = self.redis.pipeline(transaction=False)
        for worker in workers:
            pipe.get(self.worker_owner_key(worker.worker_id))
            pipe.get(self.exit_owner_key(worker.exit_ip)) if worker.exit_ip else pipe.get("__warp_egress_noop__")
        values = await pipe.execute()
        i = 0
        for worker in workers:
            worker_owner = values[i]
            exit_owner = values[i + 1]
            i += 2
            if worker_owner and worker_owner != credential_id:
                worker_ids.add(worker.worker_id)
            if worker.exit_ip and exit_owner and exit_owner != credential_id:
                exit_ips.add(worker.exit_ip)
        return worker_ids, exit_ips

    async def _release_snapshot(self, credential_id, row):
        wid, ip = row.get("worker_id", ""), row.get("exit_ip", "")
        return (
            await self.redis.eval(
                ownership.RELEASE,
                3,
                self.lease_key(credential_id),
                self.worker_owner_key(wid),
                self.exit_owner_key(ip),
                ownership.payload(credential_id, row, old_worker=bool(wid), old_exit=bool(ip)),
            )
            == 1
        )

    async def _commit_lease(
        self, credential_id, current, worker, record, generation, *, countries=None, provider=None, assigned_at=None
    ):
        now = time.time() if assigned_at is None else assigned_at
        mapping = {
            "worker_id": worker.worker_id,
            "exit_ip": worker.exit_ip or "",
            "generation": str(generation),
            "assigned_at": f"{now:.6f}",
            "last_used_at": (current.get("last_used_at") or f"{now:.6f}") if assigned_at is not None else f"{now:.6f}",
            "revision": uuid4().hex,
        }
        result = await self.redis.eval(
            ownership.ASSIGN,
            7,
            self.lease_key(credential_id),
            self.worker_key(worker.worker_id),
            self.worker_owner_key(worker.worker_id),
            self.exit_owner_key(worker.exit_ip or ""),
            self.worker_owner_key(current.get("worker_id", "")),
            self.exit_owner_key(current.get("exit_ip", "")),
            denied_exit_key(self.prefix, worker.exit_ip or "", provider) if provider else self.prefix + ":noop",
            ownership.payload(
                credential_id,
                current,
                **self._evidence(worker, record, countries=countries),
                lease=mapping,
                old_worker=bool(current.get("worker_id")),
                old_exit=bool(current.get("exit_ip")),
                check_denied=bool(provider),
            ),
        )
        lease = Lease(credential_id, worker.worker_id, worker.proxy_url, worker.exit_ip, generation, now)
        return result, lease

    async def assign_lease(
        self,
        credential_id: str,
        *,
        rotate: bool = False,
        required_countries: frozenset[str] | None = None,
        provider: str | None = None,
        expected_worker_id: str | None = None,
        expected_exit_ip: str | None = None,
    ) -> Lease | None:
        provider = provider or await self.redis.get(self.prefix + ":region_policy:" + credential_id)
        if provider is None and required_countries is not None:
            provider = "gemini"
        if required_countries is None and provider:
            required_countries = provider_countries(provider)
        current_hash = await self.redis.hgetall(self.lease_key(credential_id))
        current = await self._lease_from_hash(credential_id, current_hash)
        if expected_worker_id is not None and (
            current_hash.get("worker_id") != expected_worker_id
            or expected_exit_ip is not None
            and current_hash.get("exit_ip") != expected_exit_ip
        ):
            return current
        current_region_ok = current is not None and (
            required_countries is None or region_eligible(await self.worker(current.worker_id), required_countries)
        )
        if current_region_ok and provider:
            current_region_ok = not await self.redis.get(denied_exit_key(self.prefix, current.exit_ip or "", provider))
        if current is not None and not rotate and current_region_ok:
            await self._touch(credential_id, current_hash)
            return current
        old_worker_id = current_hash.get("worker_id")
        old_exit_ip = current_hash.get("exit_ip")
        generation = int(current_hash.get("generation", "0") or 0) + int(rotate)
        workers = await self.workers()
        reserved_workers, reserved_exits = await self._reserved_by_others(credential_id, workers)
        if provider:
            exits = sorted({w.exit_ip for w in workers if w.exit_ip})
            denied = (
                await self.redis.mget([denied_exit_key(self.prefix, ip, provider) for ip in exits]) if exits else []
            )
            reserved_exits.update(ip for ip, value in zip(exits, denied) if value)
        if rotate and old_worker_id:
            reserved_workers.add(old_worker_id)
        if rotate and old_exit_ip:
            reserved_exits.add(old_exit_ip)
        # A finite candidate traversal, not an elapsed-time/attempt allowance.
        # CAS loss to another credential simply tries the next candidate.
        while workers:
            selected = choose_worker(
                credential_id,
                workers,
                generation=generation,
                excluded_worker_ids=reserved_workers,
                excluded_exit_ips=reserved_exits,
                require_verified_exit=self.require_unique_exit,
                required_countries=required_countries,
            )
            if selected is None:
                break
            workers = [worker for worker in workers if worker.worker_id != selected.worker_id]
            record = await self.redis.hgetall(self.worker_key(selected.worker_id))
            candidate = self._worker_from_hash(selected.worker_id, record) if record else None
            if (
                candidate is None
                or choose_worker(
                    credential_id,
                    [candidate],
                    generation=generation,
                    excluded_worker_ids=reserved_workers,
                    excluded_exit_ips=reserved_exits,
                    require_verified_exit=self.require_unique_exit,
                    required_countries=required_countries,
                )
                is None
            ):
                continue
            result, lease = await self._commit_lease(
                credential_id,
                current_hash,
                candidate,
                record,
                generation,
                countries=required_countries,
                provider=provider,
            )
            if result == 1:
                return lease
            if result == 0:
                # Another request for THIS credential won. Do not overwrite it.
                winner = await self.get_lease(credential_id)
                if winner and (
                    required_countries is None
                    or region_eligible(await self.worker(winner.worker_id), required_countries)
                ):
                    if not provider or not await self.redis.get(
                        denied_exit_key(self.prefix, winner.exit_ip or "", provider)
                    ):
                        return winner
                return None
        if old_worker_id and (rotate or provider and not current_region_ok):
            await self._release_snapshot(credential_id, current_hash)
        return None

    async def proxy_for(
        self, credential_id: str, *, required_countries: frozenset[str] | None = None, provider: str | None = None
    ) -> Lease | None:
        policy_key = self.prefix + ":region_policy:" + credential_id
        provider = (
            provider or await self.redis.get(policy_key) or ("gemini" if required_countries is not None else None)
        )
        if provider:
            if await self.redis.get(policy_key) != provider:
                await self.redis.set(policy_key, provider)
            if required_countries is None:
                required_countries = provider_countries(provider)
        lease = await self.get_lease(credential_id)
        region_ok = lease is not None and (
            required_countries is None or region_eligible(await self.worker(lease.worker_id), required_countries)
        )
        if region_ok and provider:
            region_ok = not await self.redis.get(denied_exit_key(self.prefix, lease.exit_ip or "", provider))
        if lease is not None and region_ok:
            row = await self.redis.hgetall(self.lease_key(credential_id))
            if row.get("worker_id") == lease.worker_id and float(row.get("assigned_at", "0") or 0) == lease.assigned_at:
                await self._touch(credential_id, row)
            return lease
        return await self.assign_lease(credential_id, required_countries=required_countries, provider=provider)

    async def leases(self) -> list[Lease]:
        out: list[Lease] = []
        async for key in self.redis.scan_iter(f"{self.prefix}:lease:*"):
            cid = key.split(":lease:", 1)[-1]
            d = await self.redis.hgetall(key)
            worker_id = d.get("worker_id", "")
            worker = await self.worker(worker_id)
            if not worker:
                continue
            out.append(
                Lease(
                    credential_id=cid,
                    worker_id=worker_id,
                    proxy_url=worker.proxy_url,
                    exit_ip=worker.exit_ip,
                    generation=int(d.get("generation", "0") or 0),
                    assigned_at=float(d.get("assigned_at", "0") or 0),
                )
            )
        return sorted(out, key=lambda x: (x.assigned_at, x.credential_id))

    async def _prune_owner(self, key):
        owner = await self.redis.get(key)
        if not owner:
            return False
        lease = await self.redis.hgetall(self.lease_key(owner))
        needed = (lease.get("worker_id") and key == self.worker_owner_key(lease["worker_id"])) or (
            lease.get("exit_ip") and key == self.exit_owner_key(lease["exit_ip"])
        )
        if needed:
            return False
        # If either owner or lease changed after observation, pruning does nothing.
        return (
            await self.redis.eval(ownership.PRUNE, 2, self.lease_key(owner), key, ownership.payload(owner, lease)) == 1
        )

    async def reconcile_exclusive_leases(self, retired_credentials: set[str] | None = None) -> dict[str, Any]:
        """Repair observed rows with per-lease CAS, never a lock around SCAN.

        Oldest valid observations win legacy collisions in a quiescent registry.
        A concurrent new owner is NEVER overwritten to enforce that preference.
        Counts describe this reconciliation sample, not a global atomic snapshot.
        """
        keys = sorted({key async for key in self.redis.scan_iter(f"{self.prefix}:lease:*", count=500)})
        rows = []
        for start in range(0, len(keys), 128):
            batch = keys[start : start + 128]
            pipe = self.redis.pipeline(transaction=False)
            for key in batch:
                pipe.hgetall(key)
            rows.extend((key.split(":lease:", 1)[-1], row) for key, row in zip(batch, await pipe.execute()) if row)
        rows.sort(key=lambda item: (float(item[1].get("assigned_at", "0") or 0), item[0]))
        desired_workers, desired_exits = set(), set()
        winners, revoked = [], []
        changed = 0
        for cid, row in rows:
            wid = row.get("worker_id", "")
            worker = await self.worker(wid) if wid else None
            reason = (
                "retired_provider"
                if cid in (retired_credentials or ())
                else "worker_unavailable"
                if not worker or not _is_available(worker)
                else "verification_stale"
                if _stale_exit(worker, time.time())
                else "exit_unverified"
                if self.require_unique_exit and (not worker.exit_ip or not worker.exit_verified)
                else "worker_collision"
                if wid in desired_workers
                else "exit_ip_collision"
                if worker.exit_ip and worker.exit_ip in desired_exits
                else ""
            )
            if reason:
                if await self._release_snapshot(cid, row):
                    revoked.append(
                        {"credential_id": cid, "worker_id": wid, "exit_ip": row.get("exit_ip", ""), "reason": reason}
                    )
                else:
                    changed += 1
                continue
            desired_workers.add(wid)
            if worker.exit_ip:
                desired_exits.add(worker.exit_ip)
            winners.append((cid, row))
        active, exits = 0, set()
        for cid, row in winners:
            wid = row["worker_id"]
            record = await self.redis.hgetall(self.worker_key(wid))
            worker = self._worker_from_hash(wid, record) if record else None
            provider = await self.redis.get(self.prefix + ":region_policy:" + cid)
            countries = provider_countries(provider) if provider else None
            if (
                worker is None
                or choose_worker(
                    cid, [worker], require_verified_exit=self.require_unique_exit, required_countries=countries
                )
                is None
            ):
                changed += 1
                continue
            await self._prune_owner(self.worker_owner_key(wid))
            if worker.exit_ip:
                await self._prune_owner(self.exit_owner_key(worker.exit_ip))
            result, lease = await self._commit_lease(
                cid,
                row,
                worker,
                record,
                int(row.get("generation", "0") or 0),
                countries=countries,
                provider=provider,
                assigned_at=float(row.get("assigned_at", "0") or 0),
            )
            if result == 1:
                active += 1
                if lease.exit_ip:
                    exits.add(lease.exit_ip)
            else:
                changed += 1
        pruned = 0
        for kind in ("worker_owner", "exit_owner"):
            async for key in self.redis.scan_iter(f"{self.prefix}:{kind}:*", count=500):
                pruned += int(await self._prune_owner(key))
        return {
            "active_leases": active,
            "reserved_workers": active,
            "reserved_unique_exits": len(exits),
            "revoked": revoked,
            "concurrently_changed": changed,
            "orphan_claims_pruned": pruned,
            "snapshot_consistent": False,
            "ownership_mode": "atomic_per_lease",
        }

    async def isolation_audit(self) -> dict[str, Any]:
        leases = await self.leases()
        by_worker: dict[str, list[str]] = {}
        by_exit: dict[str, list[str]] = {}
        for lease in leases:
            by_worker.setdefault(lease.worker_id, []).append(lease.credential_id)
            if lease.exit_ip:
                by_exit.setdefault(lease.exit_ip, []).append(lease.credential_id)
        worker_collisions = {k: v for k, v in by_worker.items() if len(v) > 1}
        exit_collisions = {k: v for k, v in by_exit.items() if len(v) > 1}
        return {
            "ok": not worker_collisions and not exit_collisions,
            "leases": len(leases),
            "unique_workers": len(by_worker),
            "unique_exit_ips": len(by_exit),
            "worker_collisions": worker_collisions,
            "exit_ip_collisions": exit_collisions,
        }

    async def mark_success(
        self, worker_id: str, *, expected_exit_ip: str | None = None, expected_proxy_url: str | None = None
    ) -> None:
        await self.redis.eval(
            ownership.TRANSPORT_SUCCESS, 1, self.worker_key(worker_id), expected_exit_ip or "", expected_proxy_url or ""
        )

    async def mark_failure(
        self,
        credential_id: str,
        worker_id: str,
        reason: str,
        *,
        expected_exit_ip: str | None = None,
        expected_proxy_url: str | None = None,
    ) -> Lease | None:
        failures = int(
            await self.redis.eval(
                ownership.TRANSPORT_FAILURE,
                1,
                self.worker_key(worker_id),
                expected_exit_ip or "",
                expected_proxy_url or "",
                reason[:200],
                str(self.failure_threshold),
                str(max(60, self.failure_threshold * 60)),
            )
        )
        if not failures:
            return None
        # Stop reusing a failed path immediately; global quarantine still requires
        # repeated transport failures, not an account denial or a provider 429.
        return await self.assign_lease(
            credential_id, rotate=True, expected_worker_id=worker_id, expected_exit_ip=expected_exit_ip
        )

    async def mark_draining(self, worker_id: str) -> None:
        await self.redis.hset(self.worker_key(worker_id), "state", WorkerState.DRAINING.value)

    async def mark_dead(self, worker_id: str) -> None:
        key = self.worker_key(worker_id)
        if await self.redis.exists(key):
            await self.redis.hset(key, mapping={"healthy": "0", "state": WorkerState.DEAD.value})

    async def sweep(self, *, now: float | None = None) -> dict[str, Any]:
        """TTL/liveness sweep over all worker records.

        Escalates stale/expired/unverified workers through DRAINING -> QUARANTINED ->
        DEAD and records the public-exit evidence that the broker needs. Run
        periodically by a controller-side loop so the registry never leases stale state.
        """
        now = time.time() if now is None else now
        changed: list[dict[str, str]] = []
        async for key in self.redis.scan_iter(f"{self.prefix}:worker:*"):
            wid = key.rsplit(":", 1)[-1]
            d = await self.redis.hgetall(key)
            if not d:
                continue
            worker = self._worker_from_hash(wid, d)
            if _stale_exit(worker, now) or (worker.verified_at and not worker.exit_verified):
                if worker.state not in (WorkerState.QUARANTINED.value, WorkerState.DEAD.value):
                    await self.redis.hset(key, mapping={"state": WorkerState.DRAINING.value})
                    changed.append({"worker_id": wid, "state": WorkerState.DRAINING.value, "reason": "stale_exit"})
        return {"swept": len(changed), "changes": changed}

    async def rotate(self, credential_id: str) -> Lease | None:
        return await self.assign_lease(credential_id, rotate=True)

    async def set_worker_state(self, worker_id: str, state: str) -> None:
        await self.redis.hset(self.worker_key(worker_id), "state", state)

    async def _worker_record(self, worker_id: str) -> dict[str, str] | None:
        d = await self.redis.hgetall(self.worker_key(worker_id))
        return d or None

    async def release_lease(self, credential_id: str) -> None:
        """Revoke the observed lease and owned claims in one compare-and-delete."""
        row = await self.redis.hgetall(self.lease_key(credential_id))
        if row:
            await self._release_snapshot(credential_id, row)
