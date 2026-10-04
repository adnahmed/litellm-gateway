#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os

import httpx

from warp_egress.identity import credential_id


def main() -> None:
    ap = argparse.ArgumentParser(description="Rotate the sticky WARP worker for one generated credential slot.")
    ap.add_argument("credential_slot", help="Example: GEMINI_KEY_1 or ZEN_KEY_4")
    ap.add_argument("--manager", default=os.getenv("WARP_EGRESS_MANAGER_URL", "http://warp-egress-manager:8088"))
    ap.add_argument("--token", default=os.getenv("WARP_EGRESS_ADMIN_TOKEN", ""))
    args = ap.parse_args()
    cid = credential_id(args.credential_slot)
    r = httpx.post(
        f"{args.manager.rstrip('/')}/v1/lease/{cid}/rotate",
        headers={"Authorization": f"Bearer {args.token}"},
        timeout=15,
    )
    r.raise_for_status()
    print(r.json())


if __name__ == "__main__":
    main()
