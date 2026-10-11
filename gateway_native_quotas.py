"""Migrate the legacy custom provider quota guard to upstream LiteLLM routing.

This removes callbacks and plugin hooks, NOT inventory/route/credential metadata.
Native per-deployment RPM/TPM, max_parallel_requests, Redis routing state,
retry policies and cooldowns remain active. Native routing DOES NOT enforce
shared-account/IP, daily/hourly, credits, or overlapping quota pools.
"""
from __future__ import annotations

LEGACY_ROUTER = "plugins.provider_quota_guard.provider_quota_guard"
LEGACY_CALLBACK = "plugins.provider_quota_guard.provider_quota_callback"


def has_legacy_quota_hooks(config: dict) -> bool:
    """Check only callable hooks, never descriptive metadata or historic pool IDs."""
    callbacks = config.get("litellm_settings", {}).get("callbacks", [])
    if LEGACY_CALLBACK in callbacks:
        return True
    for row in config.get("model_list", []):
        params = row.get("litellm_params", {})
        if params.get("model") != "auto_router/complexity_router":
            continue
        plugins = params.get("complexity_router_config", {}).get("plugins", [])
        if LEGACY_ROUTER in plugins:
            return True
    return False


def configure_native_quota_routing(config: dict) -> bool:
    """Idempotent, safe for persisted revisions and future generated configs.

    Do not convert shared hourly/daily quotas into per-deployment RPM: that
    duplicates a provider-wide allowance for every model alias and key.
    Already-declared per-deployment RPM/TPM remain untouched.
    """
    changed = False
    callbacks = config.get("litellm_settings", {}).get("callbacks", [])
    if LEGACY_CALLBACK in callbacks:
        callbacks[:] = [callback for callback in callbacks if callback != LEGACY_CALLBACK]
        changed = True
    for row in config.get("model_list", []):
        params = row.get("litellm_params", {})
        if params.get("model") != "auto_router/complexity_router":
            continue
        plugins = params.get("complexity_router_config", {}).get("plugins", [])
        if LEGACY_ROUTER in plugins:
            plugins[:] = [plugin for plugin in plugins if plugin != LEGACY_ROUTER]
            changed = True

    router = config.setdefault("router_settings", {})
    if router.get("enable_pre_call_checks") is not True:
        router["enable_pre_call_checks"] = True
        changed = True
    checks = router.setdefault("optional_pre_call_checks", [])
    if "enforce_model_rate_limits" not in checks:
        checks.append("enforce_model_rate_limits")
        changed = True
    # Native router cooldown applies to the *physical deployment* after a 429;
    # unlike our retired guard it doesn't disable every model sharing the key.
    # A short cooldown avoids the custom guard's long cross-model lockouts.
    cooldown = router.get("cooldown_time")
    if not isinstance(cooldown, (float, int)) or cooldown > 30 or cooldown < 0:
        router["cooldown_time"] = 30
        changed = True
    policy = router.setdefault("allowed_fails_policy", {})
    if policy.get("RateLimitErrorAllowedFails") != 0:
        policy["RateLimitErrorAllowedFails"] = 0
        changed = True
    return changed
