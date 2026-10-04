from __future__ import annotations

from enum import StrEnum
from typing import Any


class EgressEvent(StrEnum):
    ACCOUNT_ENFORCEMENT = "account_enforcement"
    ACCOUNT_ACCESS = "account_access"
    CREDENTIAL_AUTH = "credential_auth"
    PROVIDER_REGION = "provider_region"
    PROVIDER_NETWORK = "provider_network"
    PROVIDER_429 = "provider_429"
    PROVIDER_5XX = "provider_5xx"
    EGRESS_CONNECT_ERROR = "egress_connect_error"
    EGRESS_TIMEOUT = "egress_timeout"
    EGRESS_DNS_ERROR = "egress_dns_error"
    EGRESS_CLIENT_ERROR = "egress_client_error"
    OTHER_FAILURE = "other_failure"


class EgressAction(StrEnum):
    LET_LITELLM_HANDLE = "let_litellm_handle"
    MARK_WORKER_FAILURE = "mark_worker_failure"
    HOLD_CREDENTIAL = "hold_credential"
    HOLD_PROVIDER_EXIT = "hold_provider_exit"
    OBSERVE_ONLY = "observe_only"


def status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if value is None:
        response = getattr(exc, "response", None)
        value = getattr(response, "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def classify_failure(exc: BaseException) -> tuple[EgressEvent, EgressAction]:
    """Conservatively classify an upstream failure.

    Provider 429s are explicitly never WARP-rotation signals.
    Only clear transport/network failures count against a WARP worker.
    """
    if getattr(exc, "_runtime_guard_local", False) or getattr(exc, "_provider_quota_guard_local", False):
        return EgressEvent.OTHER_FAILURE, EgressAction.OBSERVE_ONLY
    code = status_code(exc)
    name = type(exc).__name__.lower()
    # LiteLLM can append errors from *other* fallbacks to this message. Those
    # failures must not be attributed to the worker serving this deployment.
    text = str(exc).split(". Received Model Group=", 1)[0].lower()
    enforcement = ("account_state_invalid", "bound service account is deleted or disabled",
                   "account suspended", "account has been suspended", "account disabled",
                   "blocked for abuse", "abuse detected", "abusive traffic", "suspended for",
                   "violated our terms", "terms of service violation")
    if any(marker in text for marker in enforcement):
        return EgressEvent.ACCOUNT_ENFORCEMENT, EgressAction.HOLD_CREDENTIAL
    # Request shape and malformed output are not evidence against an account
    # or its exit, even when an SDK wraps them in HTTP 401/429/500.
    from plugins.runtime_policy import failure_class
    if failure_class(exc) == "account_access":
        return EgressEvent.ACCOUNT_ACCESS, EgressAction.HOLD_CREDENTIAL
    if failure_class(exc) in {
        "request_configuration", "input_limit", "capability_mismatch",
        "invalid_output", "output_budget_exhausted",
    }:
        return EgressEvent.OTHER_FAILURE, EgressAction.OBSERVE_ONLY
    if code == 401 or "authenticationerror" in name or "invalid api key" in text:
        return EgressEvent.CREDENTIAL_AUTH, EgressAction.HOLD_CREDENTIAL
    if code == 429:
        return EgressEvent.PROVIDER_429, EgressAction.LET_LITELLM_HANDLE
    if any(marker in text for marker in ("user location is not supported", "unsupported_country_region_territory",
                                          "country is not supported", "region is not supported")):
        return EgressEvent.PROVIDER_REGION, EgressAction.HOLD_PROVIDER_EXIT
    if "access denied. please check your network settings" in text:
        return EgressEvent.PROVIDER_NETWORK, EgressAction.HOLD_PROVIDER_EXIT


    # LiteLLM may wrap a local HTTPX stream-state bug as APIConnectionError.
    # That wrapper does not prove proxy failure, and must not quarantine an exit.
    stream_state_markers = (
        "responsenotread", "requestnotread", "streamconsumed", "streamclosed",
        "attempted to access streaming response content",
        "attempted to access streaming request content",
        "attempted to read or stream content, but the stream has been closed",
        "attempted to read or stream some content, but the content has already been streamed",
    )
    if any(marker in name or marker in text for marker in stream_state_markers):
        return EgressEvent.EGRESS_CLIENT_ERROR, EgressAction.OBSERVE_ONLY

    connect_markers = (
        "connecterror",
        "proxyerror",
        "general socks server failure",
        "proxy server could not connect",
        "connection refused",
        # Groq/OpenAILike wraps httpx.ConnectError in a synthetic status=500
        # exception, retaining this message but not its original class name.
        "all connection attempts failed",
        "all attempts to connect",
        "proxy connect",
        "cannot connect",
        "connection reset",
        "network is unreachable",
    )
    if "upstream idle timeout" in text:
        return EgressEvent.PROVIDER_5XX, EgressAction.LET_LITELLM_HANDLE
    if any(marker in name or marker in text for marker in connect_markers):
        return EgressEvent.EGRESS_CONNECT_ERROR, EgressAction.MARK_WORKER_FAILURE

    dns_markers = ("name or service not known", "temporary failure in name resolution", "nodename nor servname")
    if any(marker in text for marker in dns_markers):
        return EgressEvent.EGRESS_DNS_ERROR, EgressAction.MARK_WORKER_FAILURE

    timeout_markers = ("connecttimeout", "connect timeout", "proxy timeout")
    if any(marker in name or marker in text for marker in timeout_markers):
        return EgressEvent.EGRESS_TIMEOUT, EgressAction.MARK_WORKER_FAILURE

    if code is not None and 500 <= code <= 599:
        return EgressEvent.PROVIDER_5XX, EgressAction.LET_LITELLM_HANDLE

    return EgressEvent.OTHER_FAILURE, EgressAction.OBSERVE_ONLY
