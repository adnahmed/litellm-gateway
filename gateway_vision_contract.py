"""Fail-closed native-schema and image-compatible failover for agent-vision.

No outbound calls, credentials, or provider probes. Evidence comes exclusively
from the current immutable revision's quota-lane metadata. A family is eligible
only if *all* its physical deployments can honor both contracts; selecting a
family with one incapable credential lane is not safe with native load balancing.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

NATIVE_SCHEMA_SUPPORT = frozenset({"verified", "documented"})
NATIVE_SCHEMA_ENFORCEMENT = frozenset({
    "strict", "constrained", "native_constrained", "provider_validated"
})


def native_vision_fallback_candidates(config: dict[str, Any], quotas: dict[str, Any]) -> list[str]:
    """Return configured agent-vision families with native image+schema evidence."""
    aliases = [row for row in config.get("model_list", [])
               if row.get("model_name") == "agent-vision"
               and (row.get("litellm_params") or {}).get("model") == "auto_router/complexity_router"]
    if len(aliases) != 1:
        raise ValueError("agent-vision must have exactly one existing auto-router alias")

    tiers = ((aliases[0].get("litellm_params") or {}).get("complexity_router_config") or {}).get("tiers") or {}
    candidates = list(dict.fromkeys(member for members in tiers.values()
                                    for member in (members if isinstance(members, list) else [])
                                    if isinstance(member, str)))
    physical: dict[str, list[dict]] = defaultdict(list)
    for row in config.get("model_list", []):
        params = row.get("litellm_params") or {}
        if params.get("model") != "auto_router/complexity_router":
            physical[row.get("model_name")].append(row)
    lanes = quotas.get("lane_profiles") or {}
    eligible = []
    for family in candidates:
        deployments = physical.get(family) or []
        if not deployments:
            continue
        supported = True
        for deployment in deployments:
            lane = (deployment.get("model_info") or {}).get("quota_lane")
            profile = lanes.get(lane) if lane else None
            if not isinstance(profile, dict):
                supported = False
                break
            caps = profile.get("capabilities") or {}
            structured = (profile.get("route_contract") or {}).get("structured_output") or {}
            schema = structured.get("json_schema") or {}
            if not (caps.get("vision") is True
                    and schema.get("support") in NATIVE_SCHEMA_SUPPORT
                    and schema.get("enforcement") in NATIVE_SCHEMA_ENFORCEMENT):
                supported = False
                break
        if supported:
            eligible.append(family)
    return eligible


def _set_alias_fallback(config: dict, section: str, targets: list[str]) -> bool:
    routing = config.setdefault("router_settings", {})
    mappings = routing.setdefault(section, [])
    if not isinstance(mappings, list):
        raise ValueError(f"router_settings.{section} must be a list")
    changed = False
    # Keep the first original position, avoid ambiguous duplicate alias mappings.
    first = None
    remove = []
    for i, entry in enumerate(mappings):
        if isinstance(entry, dict) and "agent-vision" in entry:
            if first is None:
                first = i
                if entry["agent-vision"] != targets:
                    entry["agent-vision"] = list(targets)
                    changed = True
            else:
                entry.pop("agent-vision")
                changed = True
                if not entry:
                    remove.append(i)
    for i in reversed(remove):
        del mappings[i]
    if first is None:
        mappings.append({"agent-vision": list(targets)})
        changed = True
    return changed


def configure_agent_vision_contract(config: dict[str, Any], quotas: dict[str, Any]) -> bool:
    """Apply the strict fallback policy to generated *or* persisted revisions.

    Leaves all other model groups, quotas, credentials and settings unchanged.
    Does not manufacture native support when no eligible candidates exist.
    """
    eligible = native_vision_fallback_candidates(config, quotas)
    if not eligible:
        raise ValueError("No native JSON-schema plus image-compatible agent-vision fallback family in inventory")
    changed = _set_alias_fallback(config, "fallbacks", eligible)
    # Context-window recovery is also a LiteLLM fallback, so it must obey the
    # same response_format and image-input contract.
    changed = _set_alias_fallback(config, "context_window_fallbacks", eligible) or changed
    for row in config.get("model_list", []):
        name = row.get("model_name")
        if name == "agent-vision" or name in eligible:
            params = row.get("litellm_params") or {}
            if params.get("drop_params") is not False:
                params["drop_params"] = False
                changed = True
    return changed


def agent_vision_contract_state(config: dict[str, Any], quotas: dict[str, Any]) -> dict:
    """Inspection-only result; no mutation and no provider call."""
    eligible = native_vision_fallback_candidates(config, quotas)
    routing = config.get("router_settings") or {}

    def found(section):
        entries = routing.get(section) or []
        return [row["agent-vision"] for row in entries
                if isinstance(row, dict) and "agent-vision" in row]

    normal = found("fallbacks")
    context = found("context_window_fallbacks")
    names = set(eligible)
    safe_targets = bool(normal and isinstance(normal[0], list) and normal[0]
                        and len(normal) == 1 and all(name in names for name in normal[0]))
    context_safe = bool(context and isinstance(context[0], list) and context[0]
                        and len(context) == 1 and all(name in names for name in context[0]))
    group_names = set(normal[0]) if safe_targets else set()
    relevant = [row for row in config.get("model_list", [])
                if row.get("model_name") == "agent-vision" or row.get("model_name") in group_names]
    no_drop = bool(relevant and any(row.get("model_name") == "agent-vision" for row in relevant)
                   and all((row.get("litellm_params") or {}).get("drop_params") is False
                           for row in relevant))
    return {
        "fallback_groups": len(normal[0]) if normal and isinstance(normal[0], list) else 0,
        "verified_candidate_groups": len(eligible),
        "fallbacks_schema_and_vision_compatible": safe_targets,
        "context_fallbacks_schema_and_vision_compatible": context_safe,
        "preserves_output_parameters": no_drop,
        "config_ready": bool(safe_targets and context_safe and no_drop),
    }
