#!/usr/bin/env python3
"""Generate docker-compose.vpngate.yml with N worker services.

The workers share the OpenVPN+tinyproxy image, each mounting its own read-only
assignment. The manager container (VPNGate backend) and OpenVPN controller sidecar are
included. Run:

    python vpngate_egress/generate_compose.py --workers 64 > docker-compose.vpngate.yml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vpngate_egress.assign import render_compose_block
from vpngate_egress.pool import (
    resolve_target_active,
    resolve_target_healthy,
)


def _default_worker_count() -> int:
    target_active = resolve_target_active()
    return resolve_target_healthy(target_active)


def generate(
    worker_count: int | None = None,
    prefix: str = "vpn",
    image: str | None = None,
    compose_project: str = "vpngate",
    manager_env: list[str] | None = None,
) -> str:
    if worker_count is None:
        worker_count = _default_worker_count()
    worker_ids = [f"{prefix}-{i:02d}" for i in range(1, worker_count + 1)]
    workers_env = ",".join(f"{wid}=http://{wid}:8080" for wid in worker_ids)

    image_block = f"    image: {image}\n" if image else \
        "    build:\n      context: ./workers/vpngate\n"

    depends = "\n".join(f"      - {wid}" for wid in worker_ids)

    worker_block = render_compose_block(worker_ids, context="./workers/vpngate")

    env_entries = manager_env or [
        '      WARP_EGRESS_REDIS_URL: "${WARP_EGRESS_REDIS_URL:-redis://redis:6379/0}"',
        '      WARP_EGRESS_REDIS_PREFIX: "${WARP_EGRESS_REDIS_PREFIX:-litellm:warp_egress:v1}"',
        '      WARP_EGRESS_HEALTH_INTERVAL_SECONDS: "${WARP_EGRESS_HEALTH_INTERVAL_SECONDS:-30}"',
        '      WARP_EGRESS_REQUIRE_UNIQUE_EXIT: "${WARP_EGRESS_REQUIRE_UNIQUE_EXIT:-true}"',
        '      WARP_EGRESS_EXTERNAL_IP_URL: "${WARP_EGRESS_EXTERNAL_IP_URL:-https://ifconfig.co/json}"',
        '      WARP_EGRESS_REQUIRE_EXTERNAL_IP: "${WARP_EGRESS_REQUIRE_EXTERNAL_IP:-true}"',
        '      WARP_EGRESS_EXTERNAL_VERIFY_INTERVAL_SECONDS: "${WARP_EGRESS_EXTERNAL_VERIFY_INTERVAL_SECONDS:-300}"',
        f'      WARP_EGRESS_WORKERS: "{workers_env}"',
    ]
    env_block = "\n".join(env_entries)

    return f"""# Compose overlay for the VPNGate egress pool ({worker_count} workers).
# Each worker is an OpenVPN + tinyproxy container egressing through a distinct
# VPNGate volunteer server. Manager reuses the WARP-style Redis lease machinery,
# and the OpenVPN controller registers verified workers into the same Redis prefix
# the LiteLLM callback reads.
#
# Usage (alongside your LiteLLM compose, or standalone):
#   docker compose -f docker-compose.vpngate.yml up -d --build
#
# Worker assignments live in vpngate/assignments/vpn-*.ovpn (see
# `python vpngate_egress/assign.py --csv <file>`).
services:
  vpngate-manager:
    build:
      context: .
      dockerfile: Dockerfile.vpngate-manager
    restart: unless-stopped
    env_file:
      - "${{APPLYPILOT_DIR:-$USERPROFILE/.applypilot}}/.env"
    environment:
{env_block}
    depends_on:
{depends}

  egress-openvpn-controller:
    build:
      context: .
      dockerfile: Dockerfile.vpngate-controllers
    command:
      - python
      - -c
      - from vpngate_egress.controllers import main_openvpn; raise SystemExit(main_openvpn())
    restart: unless-stopped
    environment:
      WARP_EGRESS_REDIS_URL: "${{WARP_EGRESS_REDIS_URL:-redis://redis:6379/0}}"
      WARP_EGRESS_REDIS_PREFIX: "${{WARP_EGRESS_REDIS_PREFIX:-litellm:warp_egress:v1}}"
      EGRESS_OPENVPN_WORKERS: "{workers_env}"
      EGRESS_OPENVPN_VERIFICATION_TTL_SECONDS: "${{EGRESS_OPENVPN_VERIFICATION_TTL_SECONDS:-900}}"
      EGRESS_FAILURE_THRESHOLD: "${{EGRESS_FAILURE_THRESHOLD:-3}}"
      EGRESS_CONTROLLER_LOOP_SECONDS: "${{EGRESS_CONTROLLER_LOOP_SECONDS:-300}}"
    depends_on:
{depends}

{worker_block}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate docker-compose.vpngate.yml")
    ap.add_argument("--workers", type=int, default=None,
                    help="number of OpenVPN workers (default: dynamically derived healthy-exit target)")
    ap.add_argument("--prefix", type=str, default="vpn")
    ap.add_argument("--image", type=str, default=None,
                    help="use a prebuilt worker image instead of building from ./workers/vpngate")
    args = ap.parse_args(argv)
    print(generate(args.workers, args.prefix, args.image, compose_project="vpngate"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
