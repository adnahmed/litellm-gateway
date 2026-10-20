"""Order the existing native pre-call callbacks, without patching LiteLLM.

The stock proxy walks its callback registry sequentially. Move this gateway's
request profiler after Headroom so admission/fallbacks see the rewritten body.
Other callbacks and guardrails keep their relative order.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("gateway.compaction")
HEADROOM_NAME = "gateway-headroom-compaction"


def headroom_enabled() -> bool:
    return os.getenv("GATEWAY_HEADROOM_ENABLED", "false").lower() in {"true", "1", "yes", "on"}


def configure_pre_call_order() -> None:
    if not headroom_enabled():
        return
    import litellm

    registry = litellm.callbacks
    profilers = [cb for cb in registry if getattr(cb, "gateway_request_profiler", False) is True]
    compressors = [cb for cb in registry if getattr(cb, "guardrail_name", None) == HEADROOM_NAME]
    if len(profilers) != 1 or len(compressors) != 1:
        raise RuntimeError("Expected one request profiler and one configured Headroom guardrail")
    if getattr(compressors[0], "run_in_parallel", False):
        raise RuntimeError("Headroom must run sequentially before capacity admission")
    profiler = profilers[0]
    registry[:] = [cb for cb in registry if cb is not profiler] + [profiler]
    assert_pre_call_order(profiler)
    log.info(
        "gateway_compaction_order=headroom_then_request_profile fallback_depth=1 targets_per_source=all_compatible"
    )


def assert_pre_call_order(profiler) -> None:
    """Fail visibly if dynamic configuration later breaks the required order."""
    if not headroom_enabled():
        return
    import litellm

    registry = litellm.callbacks
    profile_indices = [i for i, cb in enumerate(registry) if cb is profiler]
    compressor_indices = [i for i, cb in enumerate(registry) if getattr(cb, "guardrail_name", None) == HEADROOM_NAME]
    if len(profile_indices) != 1 or len(compressor_indices) != 1 or compressor_indices[0] >= profile_indices[0]:
        raise RuntimeError("Headroom must precede the gateway request profiler; redeploy using gateway_entrypoint.py")
    if getattr(registry[compressor_indices[0]], "run_in_parallel", False):
        raise RuntimeError("Parallel Headroom execution cannot precede capacity admission")
