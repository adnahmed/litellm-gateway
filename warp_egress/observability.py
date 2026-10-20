"""Redacted evidence at the proxy client's send/response boundary.

Lease selections are not network attempts. Request events count attempts (including
retries/redirects); response events count received headers, not completed inference.
Labels deliberately exclude worker IDs, destinations and credentials.
"""
from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import urlsplit

from .error_body import prepare_async_error_body, prepare_sync_error_body
from .context import current_egress
from .identity import short_credential_id

logger = logging.getLogger("egress.debug")


def safe_proxy_endpoint(value: str) -> str:
    """Strip userinfo, paths, query strings and fragments from a diagnostic URL."""
    try:
        url = urlsplit(value)
        host = url.hostname or "unknown"
        if ":" in host:
            host = f"[{host}]"
        return f"{url.scheme}://{host}" + (f":{url.port}" if url.port else "")
    except (TypeError, ValueError):
        return "invalid-proxy-url"


def _counter(name: str, description: str, labels: list[str]) -> Any:
    try:
        from prometheus_client import Counter, REGISTRY
    except ImportError:
        return None
    try:
        return Counter(name, description, labels)
    except ValueError:
        return getattr(REGISTRY, "_names_to_collectors", {}).get(name)


_ATTEMPTS = _counter("egress_proxy_http_attempts_total", "HTTP attempts using an explicitly proxied client; not completed inference", ["mode"])
_RESPONSES = _counter("egress_proxy_http_responses_total", "HTTP response headers received by an explicitly proxied client", ["mode", "status_class"])


def _request(request: Any, proxy_url: str, mode: str) -> None:
    ctx = current_egress.get()
    enabled = os.getenv("EGRESS_ENABLED", os.getenv("WARP_EGRESS_ENABLED", "false")).lower() in {"true", "1", "yes", "on"}
    if enabled and (ctx is None or ctx.proxy_url != proxy_url):
        from .transport_patch import MissingEgressContext
        raise MissingEgressContext("Proxy send requires its matching request-scoped egress lease")
    route = {
        "worker": ctx.worker_id if ctx is not None and ctx.proxy_url == proxy_url else "unresolved",
        "credential": short_credential_id(ctx.credential_id) if ctx else "unresolved",
        "proxy": safe_proxy_endpoint(proxy_url),
        "host": request.url.host,
        "mode": mode,
    }
    request.extensions["applypilot_egress_route"] = route
    if _ATTEMPTS is not None:
        _ATTEMPTS.labels(mode).inc()
    logger.debug("egress_transport_attempt mode=%s worker=%s cid=%s proxy=%s method=%s host=%s",
                 mode, route["worker"], route["credential"], route["proxy"], request.method, route["host"])


def _response(response: Any, mode: str) -> None:
    route = response.request.extensions.get("applypilot_egress_route", {})
    if _RESPONSES is not None:
        _RESPONSES.labels(mode, f"{response.status_code // 100}xx").inc()
    logger.debug("egress_transport_response mode=%s worker=%s cid=%s host=%s status=%s",
                 mode, route.get("worker", "unresolved"), route.get("credential", "unresolved"),
                 response.request.url.host, response.status_code)


async def _observe_provider_rejection(response: Any) -> None:
    # Deferred Gemini streams can fail after SDK completion logging returned.
    # Observe the already-buffered error before that exception leaves HTTPX.
    if response.status_code not in {400, 403}:
        return
    ctx = current_egress.get()
    route = response.request.extensions.get("applypilot_egress_route") or {}
    if ctx is None or route.get("worker") != ctx.worker_id:
        return
    from .provider_policy import provider_for_request
    provider = provider_for_request({}, ctx.credential_slot)
    hosts = {"gemini": "generativelanguage.googleapis.com", "groq": "api.groq.com"}
    if hosts.get(provider) != response.request.url.host:
        return
    import httpx
    from .policy import EgressAction, classify_failure
    error = httpx.HTTPStatusError(response.text, request=response.request, response=response)
    event, action = classify_failure(error)
    if action == EgressAction.HOLD_PROVIDER_EXIT:
        from .callback import warp_egress_callback
        try:
            await warp_egress_callback.hold_provider_exit(ctx, provider, event.value)
        except Exception:
            logger.warning("egress_provider_exit_observation_failed provider=%s", provider)


def proxy_event_hooks(proxy_url: str, existing: Any = None, *, asynchronous: bool) -> dict[str, list[Any]]:
    """Copy, rather than mutate, hooks belonging to a shared LiteLLM handler."""
    hooks = {name: list(callbacks) for name, callbacks in (existing or {}).items()}
    if asynchronous:
        async def on_request(request: Any) -> None:
            _request(request, proxy_url, "async")

        async def on_response(response: Any) -> None:
            _response(response, "async")
            await prepare_async_error_body(response)
            await _observe_provider_rejection(response)
    else:
        def on_request(request: Any) -> None:
            _request(request, proxy_url, "sync")

        def on_response(response: Any) -> None:
            _response(response, "sync")
            prepare_sync_error_body(response)
    hooks.setdefault("request", []).insert(0, on_request)
    hooks.setdefault("response", []).insert(0, on_response)
    return hooks
