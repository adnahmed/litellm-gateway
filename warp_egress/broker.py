from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .state import EgressState, Lease
from .worker_state import WorkerState, leaseable


@dataclass
class EgressLease:
    """A backend-agnostic lease handed to a caller.

    The broker does not care whether ``proxy_url`` is WARP, VPNGate, VPNBook, a hosted
    VPS, or a raw proxy: it only guarantees the exclusivity invariant (one credential
    to one worker to one verified public exit under strict mode).
    """

    credential_id: str
    worker_id: str
    proxy_url: str
    exit_ip: str | None
    generation: int
    assigned_at: float
    backend: str = ""
    verified: bool = False

    @classmethod
    def from_lease(cls, lease: "Lease", *, backend: str = "", verified: bool = False) -> "EgressLease":
        return cls(
            credential_id=lease.credential_id,
            worker_id=lease.worker_id,
            proxy_url=lease.proxy_url,
            exit_ip=lease.exit_ip,
            generation=lease.generation,
            assigned_at=lease.assigned_at,
            backend=backend,
            verified=verified,
        )


@dataclass
class BrokerReport:
    active_leases: int = 0
    verified_workers: int = 0
    verified_unique_exit_ips: int = 0
    states: dict[str, int] = field(default_factory=dict)
    by_backend: dict[str, dict[str, int]] = field(default_factory=dict)
    collisions: dict[str, Any] = field(default_factory=dict)

    def iso(self) -> dict[str, Any]:
        return {
            "active_leases": self.active_leases,
            "verified_workers": self.verified_workers,
            "verified_unique_exit_ips": self.verified_unique_exit_ips,
            "states": self.states,
            "by_backend": self.by_backend,
            "collisions": self.collisions,
        }


class Broker:
    """Backend-agnostic credential <-> verified-exit exclusivity broker.

    The registry (``EgressState``) owns the facts: worker records, exit ownership keys,
    acquisition state. The broker owns the *contract*: it only ever leases a worker that
    is genuinely available and freshly verified, holds the credential<->worker<->exit
    invariant under strict mode, and reports verified unique exit IPs - never an implied
    count of provider-independent identities.
    """

    def __init__(self, registry: EgressState) -> None:
        self.registry = registry

    @property
    def require_unique_exit(self) -> bool:
        return self.registry.require_unique_exit

    async def acquire(self, credential_id: str, *, rotate: bool = False) -> EgressLease | None:
        lease = await self.registry.assign_lease(credential_id, rotate=rotate)
        if lease is None:
            return None
        worker = await self.registry.worker(lease.worker_id)
        verified = bool(worker and worker.exit_verified and worker.exit_ip)
        return EgressLease.from_lease(lease, backend=worker.backend if worker else "", verified=verified)

    async def current(self, credential_id: str) -> EgressLease | None:
        lease = await self.registry.get_lease(credential_id)
        if lease is None:
            return None
        worker = await self.registry.worker(lease.worker_id)
        verified = bool(worker and worker.exit_verified and worker.exit_ip)
        return EgressLease.from_lease(lease, backend=worker.backend if worker else "", verified=verified)

    async def is_available(self, credential_id: str) -> bool:
        """True when this credential already holds a currently-valid lease."""
        lease = await self.current(credential_id)
        if lease is None:
            return False
        record = await self.registry._worker_record(lease.worker_id)
        return leaseable(record) if record is not None else False

    async def release(self, credential_id: str) -> None:
        await self.registry.release_lease(credential_id)

    async def mark_success(self, worker_id: str) -> None:
        await self.registry.mark_success(worker_id)

    async def mark_failure(self, credential_id: str, worker_id: str, reason: str) -> EgressLease | None:
        lease = await self.registry.mark_failure(credential_id, worker_id, reason)
        if lease is None:
            return None
        worker = await self.registry.worker(lease.worker_id)
        verified = bool(worker and worker.exit_verified and worker.exit_ip)
        return EgressLease.from_lease(lease, backend=worker.backend if worker else "", verified=verified)

    async def report(self) -> BrokerReport:
        report = BrokerReport()
        workers = await self.registry.workers()
        report.verified_workers = len([w for w in workers if w.exit_verified and w.exit_ip])
        for w in workers:
            report.states[WorkerState.parse(w.state).value] = report.states.get(WorkerState.parse(w.state).value, 0) + 1
            backend = w.backend or "unknown"
            bucket = report.by_backend.setdefault(backend, {"verified": 0, "total": 0})
            bucket["total"] += 1
            if w.exit_verified and w.exit_ip:
                bucket["verified"] += 1
        audit = await self.registry.isolation_audit()
        report.active_leases = audit["leases"]
        # The guarantee is the count of verified unique public exit IPs, never an implied
        # count of provider-independent identities.
        report.verified_unique_exit_ips = audit["unique_exit_ips"]
        report.collisions = {"worker": audit["worker_collisions"], "exit_ip": audit["exit_ip_collisions"]}
        return report
