#!/usr/bin/env python3
"""Static audit of ApplyPilot's generated LiteLLM provider fabric (no API calls)."""
from __future__ import annotations
import json, os, re
from collections import Counter
from pathlib import Path

GUIDES = Path(__file__).resolve().parents[1]
quota = json.loads((GUIDES / "provider_quotas.generated.json").read_text(encoding="utf-8"))
compose = (GUIDES / "docker-compose.litellm.yml").read_text(encoding="utf-8")
config = (GUIDES / "litellm.yaml").read_text(encoding="utf-8")
credentials = set(quota.get("lane_credentials", {}).values())
providers = Counter(c.split("_", 1)[0].lower() for c in credentials)

def cap(provider: str) -> int:
    raw = os.getenv("PROVIDER_INFLIGHT_" + provider.upper())
    if raw is not None:
        return int(raw)
    return 1 if provider == "requesty" else 8

aggregate = sum(cap(provider) * count for provider, count in providers.items())
global_enabled = os.getenv("PROVIDER_ENABLE_GLOBAL_INFLIGHT", "false").lower() in {"1", "true", "yes", "on"}
global_cap = int(os.getenv("PROVIDER_GLOBAL_INFLIGHT", "0")) if global_enabled else 0
fallback = re.search(r"(?m)^\s*max_fallbacks:\s*(\d+)\s*$", config)
weighted = bool(re.search(r"(?m)^\s*enable_weighted_failover:\s*true\s*$", config))
proxy_global = re.search(r"(?m)^\s*global_max_parallel_requests:\s*(\d+)\s*$", config)

print(f"credentials={len(credentials)} providers={len(providers)}")
print("credential_capacity_sum=" + str(aggregate))
print("custom_global_guard=" + (str(global_cap) if global_cap else "disabled"))
print("proxy_global_max_parallel_requests=" + (proxy_global.group(1) if proxy_global else "unknown"))
print("weighted_intra_family_failover=" + str(weighted).lower())
print("max_fallbacks=" + (fallback.group(1) if fallback else "unknown"))
for provider, count in sorted(providers.items()):
    print(f"  {provider}: credentials={count} per_credential_cap={cap(provider)} aggregate={count * cap(provider)}")
if global_cap and global_cap < aggregate:
    print(f"WARNING: custom global guard limits the fabric to {global_cap}/{aggregate} credential slots")
