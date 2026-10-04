#!/usr/bin/env python3
from __future__ import annotations

import asyncio

from warp_egress.state import EgressState


async def main() -> None:
    state = EgressState()
    try:
        leases = await state.leases()
        print(f"{'CREDENTIAL':<22} {'WORKER':<12} {'EXIT IP':<39} {'GEN':<5} ASSIGNED")
        for lease in leases:
            print(
                f"{lease.credential_id[:21]:<22} {lease.worker_id:<12} {str(lease.exit_ip or '-'): <39} "
                f"{lease.generation:<5} {lease.assigned_at:.3f}"
            )
    finally:
        await state.redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
