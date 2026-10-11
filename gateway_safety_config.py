"""Idempotent native LiteLLM safety settings for generated and saved revisions."""
from __future__ import annotations

from plugins.request_limits import positive_int


def configure_request_safety(config, quotas):
    """Bound retry multiplication without changing pools, credentials or history.

    Keep full catalog candidates so post-compression request filtering can find
    a fitting target. The request hook caps each resulting list at three targets.
    Native depth is one: a failed alternate cannot start another catalog walk.
    """
    changed = False

    def put(target, name, value):
        nonlocal changed
        if target.get(name) != value:
            target[name] = value
            changed = True

    router = config.setdefault("router_settings", {})
    put(router, "enable_pre_call_checks", True)
    put(router, "enable_weighted_failover", False)
    put(router, "num_retries", min(int(router.get("num_retries", 1)), 1))
    put(router, "max_fallbacks", max(0, min(int(router.get("max_fallbacks", 1)), 1)))
    put(router, "stream_timeout", min(float(router.get("stream_timeout") or 60), 60))
    policy = router.setdefault("retry_policy", {})
    for name, ceiling in {
        "RateLimitErrorRetries": 0, "TimeoutErrorRetries": 0,
        "AuthenticationErrorRetries": 0, "BadRequestErrorRetries": 0,
        "ContentPolicyViolationErrorRetries": 0,
        "InternalServerErrorRetries": 1,
    }.items():
        current = policy.get(name)
        put(policy, name, min(int(current), ceiling) if current is not None else ceiling)

    lanes = quotas.get("lane_profiles", {})
    for row in config.get("model_list", []):
        params = row.get("litellm_params", {})
        if params.get("model") == "auto_router/complexity_router":
            continue
        timeout = params.get("timeout")
        stream = params.get("stream_timeout")
        candidates = [60.0]
        candidates.extend(float(value) for value in (timeout, stream)
                          if isinstance(value, (int, float)) and value > 0)
        put(params, "stream_timeout", min(candidates))
        # Router policy owns retries; do not multiply it inside provider clients.
        put(params, "max_retries", 0)
        info = row.get("model_info", {})
        context = positive_int(info.get("context_window_tokens")) or positive_int(info.get("max_tokens"))
        if context and not positive_int(info.get("max_input_tokens")):
            put(info, "max_input_tokens", context)
            lane = info.get("quota_lane") or info.get("id")
            if lane in lanes:
                put(lanes[lane], "max_input_tokens", context)
    return changed


def configure_optional_compression(config):
    """Register the upstream Headroom guardrail only after explicit opt-in.

    This reserved guardrail name belongs to this feature flag; other operator
    guardrails are untouched. The sidecar is declared in the main compose.yaml.
    """
    import os
    name = "gateway-headroom-compaction"
    enabled = os.getenv("GATEWAY_HEADROOM_ENABLED", "false").lower() in {"true", "1", "yes", "on"}
    current = config.get("guardrails", [])
    desired = [row for row in current if row.get("guardrail_name") != name]
    if enabled:
        desired.append({"guardrail_name": name, "litellm_params": {
            "guardrail": "headroom", "mode": "pre_call",
            "api_base": "os.environ/HEADROOM_API_BASE", "default_on": True,
        }})
    if current == desired:
        return False
    if desired:
        config["guardrails"] = desired
    else:
        config.pop("guardrails", None)
    return True
