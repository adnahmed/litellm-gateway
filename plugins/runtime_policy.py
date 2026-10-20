"""Content-free runtime error classification. No network, credentials, or imports of LiteLLM.

These are remediation categories, not assertions about provider catalog retirement.
Explicit local transport evidence wins over LiteLLM's generic HTTP 500 wrapper.
"""

import email.utils
import math
import re
import time
from typing import Any


def status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if value is None:
        value = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def primary_error_text(exc: BaseException) -> str:
    # Avoid attributing a nested fallback's billing/region error to its parent.
    text = str(exc)
    for marker in (". Received Model Group=", "\nAvailable Model Group", "Error doing the fallback:"):
        text = text.split(marker, 1)[0]
    return text[:16000].lower()


def exception_chain(exc: BaseException):
    """Walk causal wrappers once, without parsing appended fallback diagnostics."""
    seen = set()
    pending = [exc]
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        original = getattr(current, "original_exception", None)
        cause = current.__cause__
        context = current.__context__ if not current.__suppress_context__ else None
        parent = original if isinstance(original, BaseException) else cause if cause is not None else context
        if isinstance(parent, BaseException):
            pending.append(parent)


def transport_failure_kind(exc: BaseException) -> str | None:
    evidence = [
        (type(error).__name__.replace("_", "").lower(), primary_error_text(error)) for error in exception_chain(exc)
    ]
    client_state = (
        "responsenotread",
        "requestnotread",
        "streamconsumed",
        "streamclosed",
        "attempted to access streaming response content",
        "attempted to access streaming request content",
        "attempted to read or stream content, but the stream has been closed",
        "attempted to read or stream some content, but the content has already been streamed",
    )
    if any(marker in name or marker in text for name, text in evidence for marker in client_state):
        return "client_state"
    for name, text in evidence:
        if "upstream idle timeout" in text:
            continue
        if any(
            marker in name or marker in text
            for marker in (
                "readerror",
                "remoteprotocolerror",
                "brokenresourceerror",
                "broken pipe",
                "server disconnected",
                "incomplete chunked read",
                "peer closed connection",
            )
        ):
            return "read"
        if any(
            marker in name or marker in text
            for marker in (
                "connecterror",
                "proxyerror",
                "general socks server failure",
                "proxy server could not connect",
                "connection refused",
                "all connection attempts failed",
                "all attempts to connect",
                "proxy connect",
                "cannot connect",
                "connection reset",
                "network is unreachable",
            )
        ):
            return "connect"
        if any(
            marker in text
            for marker in ("name or service not known", "temporary failure in name resolution", "nodename nor servname")
        ):
            return "dns"
        if any(marker in name or marker in text for marker in ("connecttimeout", "connect timeout", "proxy timeout")):
            return "timeout"
    return None


def failed_before_transmission(exc: BaseException) -> bool:
    """Only positive local adapter/admission evidence can release estimated usage."""
    if getattr(exc, "_applypilot_pre_transmission", False):
        return True
    text = primary_error_text(exc)
    return "missing corresponding tool call for tool response message" in text or "[tool_history_" in text


def failure_class(exc: BaseException) -> str:
    if getattr(exc, "_runtime_guard_local", False):
        return "local_admission"
    code, text = status_code(exc), primary_error_text(exc)
    name = type(exc).__name__.replace("_", "").lower()
    if "outputcontracterror" in text:
        return "output_budget_exhausted" if "finish_reason=length" in text else "invalid_output"
    # Explicit request/adapter evidence outranks a wrapper's HTTP status.
    # These deterministic categories must not burn credentials or WARP exits.
    reason = str(getattr(exc, "_applypilot_error_code", ""))
    if (
        reason.startswith("tool_history_")
        or "[tool_history_" in text
        or "missing corresponding tool call for tool response message" in text
    ):
        return "request_configuration"
    if "[tool_stream_" in text:
        return "invalid_output"
    if (
        reason == "err_free_access_denied"
        or "err_free_access_denied" in text
        or "free models are not available to this account" in text
    ):
        return "account_access"
    if reason.startswith(("reasoning_signature_", "thinking_control_")) or any(
        marker in text
        for marker in ("thought_signature", "thoughtsignature", "reasoning_signature_", "thinking_control_")
    ):
        return "request_configuration"
    if (
        reason == "request_model_unconfigured"
        or "request_model_unconfigured" in text
        or any(
            term in text
            for term in (
                "invalid model",
                "unknown model",
                "model not found",
                "model does not exist",
                "model is not configured",
                "model/alias is not configured",
            )
        )
    ):
        return "request_configuration"
    if (
        reason.startswith("input_file_")
        or "input_file_" in text
        or (
            ("pdf" in text or "file input" in text or "document input" in text)
            and any(
                term in text
                for term in (
                    "unsupported",
                    "not support",
                    "not supported",
                    "invalid image",
                    "image format",
                    "cannot identify image",
                    "loading image data",
                )
            )
        )
    ):
        return "capability_mismatch"
    if (
        code == 413
        or reason.lower() == "err_free_prompt_cap"
        or "err_free_prompt_cap" in text
        or any(
            term in text
            for term in (
                "context length",
                "context window",
                "prompt is too long",
                "prompt too long",
                "prompt is longer than the free tier allows",
                "input is too long",
                "input token limit",
                "maximum prompt length",
                "prompt length limit",
            )
        )
        or ("free" in text and "prompt" in text and any(term in text for term in ("too long", "length", "exceed")))
    ):
        return "input_limit"
    if (
        "choices" in text
        and "message" in text
        and any(term in text for term in ("none", "null", "nonetype", "missing"))
    ) or ("message" in text and "nonetype" in text):
        return "invalid_output"
    if "valid credit card" in text or "add a card" in text or code == 402:
        return "billing_required"
    if "user location is not supported" in text or "unsupported region" in text:
        return "region_access"
    if re.search(r"free tier can only be used\s+(?:in|within|from within)\s+opencode\b", text):
        return "client_access"
    if code == 401:
        return "credential_auth"
    if (
        reason == "egress_provider_network_unavailable"
        or "access denied. please check your network settings" in text
        or (
            code == 403
            and "<html" in text
            and "google.com/images/errors/robot.png" in text
            and "your client does not have permission to get url" in text
            and "/v1beta/models/" in text
        )
    ):
        return "provider_network"
    if code == 403:
        return "credential_access"
    if code == 429 or "ratelimit" in name or "rate limit" in text:
        if re.search(
            r"daily limit (?:reached|exceeded)|daily quota|limit_rpd|requests per day.*(?:exceeded|reached)", text
        ):
            return "daily_quota"
        if "overloaded" in text or "server is busy" in text:
            return "provider_capacity"
        return "rate_limit"
    # These are explicit proxy/connect errors, NOT arbitrary provider read timeouts.
    if "upstream idle timeout" in text:
        return "timeout"
    if transport_failure_kind(exc) in {"connect", "read", "dns", "timeout"}:
        return "egress_transport_error"
    if "chat_template_kwargs" in text and "unsupported" in text:
        return "request_configuration"
    if ("structured-outputs" in text or "response_format" in text or "json_schema" in text) and any(
        x in text for x in ("unsupported", "not support", "not supported")
    ):
        return "capability_mismatch"
    if "timeout" in name or code == 408:
        return "timeout"
    if code is not None and 500 <= code <= 599:
        return "provider_outage"
    return "other"


def retry_after_seconds(exc: BaseException, now: float | None = None) -> int | None:
    headers = getattr(exc, "headers", None) or getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        raw = next((v for k, v in dict(headers).items() if str(k).lower() == "retry-after"), None)
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = email.utils.parsedate_to_datetime(str(raw)).timestamp() - (time.time() if now is None else now)
        return max(1, min(31 * 86400, math.ceil(value))) if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def identity(data: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Resolve the actual deployment, preferring generated model_info over request metadata."""
    llp = data.get("litellm_params") or {}
    llp = llp if isinstance(llp, dict) else {}
    info = data.get("model_info") or llp.get("model_info") or {}
    info = info if isinstance(info, dict) else {}
    md = llp.get("metadata") or data.get("metadata") or {}
    md = md if isinstance(md, dict) else {}
    profiles = config.get("lane_profiles") or {}
    lane = info.get("quota_lane") or info.get("id") or md.get("quota_lane")
    if lane not in profiles:
        model = data.get("model") or llp.get("model")
        if model in profiles:
            lane = model
    profile = profiles.get(lane) or info
    provider = str(profile.get("provider") or md.get("quota_provider") or "unknown")
    model = str(profile.get("inventory_model_id") or data.get("model") or llp.get("model") or "unknown")
    credential = str(
        profile.get("credential_slot") or profile.get("quota_credential") or md.get("quota_credential") or "unknown"
    )
    return {
        "lane": str(lane or "unknown"),
        "provider": provider,
        "model": model,
        "credential": credential,
        "profile": profile,
    }
