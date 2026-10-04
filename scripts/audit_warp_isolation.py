#!/usr/bin/env python3
from __future__ import annotations

import asyncio

from warp_egress.state import EgressState


async def main() -> None:
    state = EgressState()
    try:
        audit = await state.isolation_audit()
        leases = await state.leases()
        print(f"{'CREDENTIAL':<22} {'WORKER':<12} {'EXIT IP':<39} {'GEN':<5} ASSIGNED")
        for lease in leases:
            print(
                f"{lease.credential_id[:21]:<22} {lease.worker_id:<12} {str(lease.exit_ip or '-'): <39} "
                f"{lease.generation:<5} {lease.assigned_at:.3f}"
            )
        print(
            f"\nisolation_ok={audit['ok']} leases={audit['leases']} "
            f"unique_workers={audit['unique_workers']} unique_exit_ips={audit['unique_exit_ips']}"
        )
        if audit["worker_collisions"]:
            print("worker collisions:")
            for worker, credentials in audit["worker_collisions"].items():
                print(f"  {worker}: {', '.join(c[:16] for c in credentials)}")
        if audit["exit_ip_collisions"]:
            print("exit-IP collisions:")
            for ip, credentials in audit["exit_ip_collisions"].items():
                print(f"  {ip}: {', '.join(c[:16] for c in credentials)}")
        if not audit["ok"]:
            raise SystemExit(2)
    finally:
        await state.redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
