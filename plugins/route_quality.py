"""Bounded, content-free reliability observations for quality-first routing.

Recent success is evidence of reachability, not an intelligence benchmark.
Credential-specific observations keep independent accounts separate. Health
checks do not count as completed agent tasks. Unknown routes remain eligible;
no prompt text, response bodies or key values enter the ranking.
"""
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

_LOCK = threading.Lock()
_STAMP = 0.0
_CACHE = {}
_MAX_BYTES = 512 * 1024
_RECENT = 6 * 3600

def observations():
    global _STAMP, _CACHE
    with _LOCK:
        now = time.time()
        if now - _STAMP < 15:
            return _CACHE
        result = {}
        try:
            root = Path(os.getenv("PROVIDER_ERROR_DIRECTORY", "/app/provider-errors"))
            files = sorted(root.glob("provider-*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:3]
            for path in files:
                with path.open("rb") as f:
                    size = f.seek(0, 2)
                    f.seek(max(0, size - _MAX_BYTES))
                    if size > _MAX_BYTES:
                        f.readline()
                    for line in f:
                        try:
                            row = json.loads(line)
                            at = datetime.fromisoformat(row["at"]).timestamp()
                            if at < now - _RECENT or at > now + 60:
                                continue
                            provider, model = row["provider"], row["model"]
                            credential = row.get("credential_slot")
                            if not credential or "unknown" in (provider, model, credential):
                                continue
                            outcome = row.get("outcome")
                            if outcome == "succeeded":
                                signal = "success" if row.get("requested_alias") else "health_success"
                            elif outcome == "failed" and row.get("classification") in {
                                "provider_outage", "rate_limit", "credential_access", "credential_auth",
                                "billing_required", "account_access", "region_access", "client_access"
                            }:
                                signal = "failure"
                            else:
                                continue
                            key = (provider, model, credential)
                            old = result.setdefault(key, {})
                            old[signal] = max(at, old.get(signal, 0.0))
                        except (ValueError, TypeError, KeyError, UnicodeError):
                            continue
        except OSError:
            pass
        _CACHE, _STAMP = result, now
        return result

def family_ranks(config, candidates, profile, evidence):
    from plugins.provider_controls import exclusion, settings
    controls = settings()
    lanes = config.get("lane_profiles") or {}
    families = config.get("families") or {}
    ranks = {}
    providers = {}
    now = time.time()
    for family in candidates:
        options = []
        for member in families.get(family, [family]):
            lane = lanes.get(member) or {}
            if not lane or exclusion(lane, controls):
                continue
            provider = lane.get("provider", "unknown")
            model = lane.get("inventory_model_id", "")
            credential = lane.get("credential_slot") or lane.get("quota_credential")
            ev = evidence.get((provider, model, credential), {})
            success, failure = ev.get("success", 0.0), ev.get("failure", 0.0)
            reachable = max(success, ev.get("health_success", 0.0))
            # A background health check proves reachability, not tool execution.
            # Prefer real successful agent traffic; recent failures decay quickly.
            status = 2 if failure > reachable and now-failure < 900 else 0 if success and success >= failure else 1
            caps = lane.get("capabilities") or {}
            reasoning = (lane.get("route_contract") or {}).get("reasoning") or {}
            context = lane.get("context_window_tokens") or 0
            priority = lane.get("fabric_priority") or 999999
            # Do not treat giant context claims as quality scores.
            headroom = min(4, context // 131072) if isinstance(context, int) else 0
            rank = (
                status, priority,
                -int(reasoning.get("supported") is True),
                -int(caps.get("coding") is True),
                -int(caps.get("tools") is True),
                -headroom,
                -success,
                family,
            )
            options.append((rank, provider))
        if options:
            ranks[family], providers[family] = min(options)
        else:
            ranks[family], providers[family] = (3, 999999, 0, 0, 0, 0, 0, family), "unknown"
    return ranks, providers

def diverse_order(values, ranks, providers, source=None):
    """Prefer reliable candidates, then diversify providers before repeats."""
    ordered = sorted(values, key=lambda family: ranks.get(family, (3, 999999, 0, 0, 0, 0, 0, family)))
    first, rest, seen = [], [], set()
    if source is not None:
        seen.add(providers.get(source, "unknown"))
    for family in ordered:
        provider = providers.get(family, "unknown")
        if provider in seen:
            rest.append(family)
        else:
            seen.add(provider)
            first.append(family)
    return first + rest
