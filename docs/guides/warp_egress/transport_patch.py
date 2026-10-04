from __future__ import annotations

import os
import threading
from typing import Any

from .context import current_egress
from .observability import proxy_event_hooks

_PATCHED = False


class MissingEgressContext(RuntimeError):
    _runtime_guard_local = True


def _direct_request_guard(request) -> None:
    enabled = os.getenv("EGRESS_ENABLED", os.getenv("WARP_EGRESS_ENABLED", "false")).lower() in {"true", "1", "yes", "on"}
    if enabled:
        # The standard (non-proxied) client must NEVER contact public providers,
        # even if a request ContextVar happened to survive a retry. Local health
        # calls are the only exception. Docker isolation independently enforces
        # this for SDKs which do not use LiteLLM's common HTTP handler.
        if request.url.host not in {"localhost", "127.0.0.1", "::1", "litellm"}:
            raise MissingEgressContext("Direct HTTP egress is disabled; a verified request-scoped proxy is required")


async def _async_direct_request_guard(request) -> None:
    _direct_request_guard(request)


def _guard_default(client, *, asynchronous: bool):
    hooks = client.event_hooks.setdefault("request", [])
    hook = _async_direct_request_guard if asynchronous else _direct_request_guard
    if hook not in hooks:
        hooks.insert(0, hook)
    return client



def _strict_version_enabled() -> bool:
    return os.getenv("WARP_EGRESS_STRICT_LITELLM_VERSION", "true").lower() in {"1", "true", "yes", "on"}


def install_transport_patch() -> None:
    """Install a request-scoped proxy shim into LiteLLM 1.98.0 HTTP handlers.

    The patch is runtime-only: no LiteLLM source files are replaced. It swaps the handler's
    `client` property based on a ContextVar set after deployment selection. This covers the
    common LiteLLM HTTPHandler/AsyncHTTPHandler transport path and leaves the default client
    guarded at send-time when no egress context is active.
    """
    global _PATCHED
    if _PATCHED:
        return

    import httpx
    import litellm
    from litellm.llms.custom_httpx import http_handler as hh

    installed_version = getattr(litellm, "__version__", None)
    if installed_version is None:
        try:
            from litellm._version import version as installed_version  # type: ignore
        except Exception:
            installed_version = "unknown"

    if str(installed_version) != "1.98.0" and _strict_version_enabled():
        raise RuntimeError(
            f"litellm-warp-egress transport shim was validated for LiteLLM 1.98.0, "
            f"but {installed_version!r} is installed. Set WARP_EGRESS_STRICT_LITELLM_VERSION=false "
            "only after running the bundled transport compatibility tests."
        )

    AsyncHTTPHandler = hh.AsyncHTTPHandler
    HTTPHandler = hh.HTTPHandler

    original_async_client_prop = AsyncHTTPHandler.client
    original_async_create_client = AsyncHTTPHandler.create_client
    original_async_close = AsyncHTTPHandler.close

    def _new_async_proxy_client(self: Any, proxy_url: str, timeout: Any = None, event_hooks: Any = None):
        ssl_config = hh.get_ssl_configuration(self.ssl_verify)
        cert = os.getenv("SSL_CERTIFICATE", litellm.ssl_certificate)
        if timeout is None:
            timeout = self.timeout if self.timeout is not None else hh._DEFAULT_TIMEOUT
        return httpx.AsyncClient(
            proxy=proxy_url,
            trust_env=False,
            event_hooks=proxy_event_hooks(
                proxy_url, event_hooks if event_hooks is not None else self.event_hooks,
                asynchronous=True,
            ),
            timeout=timeout,
            verify=ssl_config,
            cert=cert,
            headers=hh.get_default_headers(),
            cookies=hh.blocked_cookie_jar(),
            follow_redirects=True,
        )

    def async_client_getter(self: Any):
        ctx = current_egress.get()
        if ctx is None:
            return _guard_default(original_async_client_prop.fget(self), asynchronous=True)
        cache = getattr(self, "_warp_proxy_clients", None)
        if cache is None:
            cache = {}
            setattr(self, "_warp_proxy_clients", cache)
            setattr(self, "_warp_proxy_clients_lock", threading.Lock())
        client = cache.get(ctx.proxy_url)
        if client is None or client.is_closed:
            lock = getattr(self, "_warp_proxy_clients_lock")
            with lock:
                client = cache.get(ctx.proxy_url)
                if client is None or client.is_closed:
                    client = _new_async_proxy_client(self, ctx.proxy_url)
                    cache[ctx.proxy_url] = client
        return client

    def async_client_setter(self: Any, client: Any) -> None:
        if original_async_client_prop.fset is not None:
            original_async_client_prop.fset(self, client)

    def patched_async_create_client(self: Any, timeout: Any, event_hooks: Any, ssl_verify: Any = None, shared_session: Any = None):
        ctx = current_egress.get()
        if ctx is None:
            return _guard_default(original_async_create_client(self, timeout, event_hooks, ssl_verify, shared_session), asynchronous=True)
        # Retry paths call create_client() and close the returned one immediately, so this must
        # be a fresh proxied client rather than one of the cached steady-state clients.
        return _new_async_proxy_client(self, ctx.proxy_url, timeout=timeout, event_hooks=event_hooks)

    async def patched_async_close(self: Any) -> None:
        await original_async_close(self)
        for client in list(getattr(self, "_warp_proxy_clients", {}).values()):
            try:
                await client.aclose()
            except Exception:
                pass
        getattr(self, "_warp_proxy_clients", {}).clear()

    AsyncHTTPHandler.client = property(async_client_getter, async_client_setter)  # type: ignore[assignment]
    AsyncHTTPHandler.create_client = patched_async_create_client  # type: ignore[assignment]
    AsyncHTTPHandler.close = patched_async_close  # type: ignore[assignment]

    original_sync_client_prop = HTTPHandler.client
    original_sync_create_client = HTTPHandler.create_client
    original_sync_close = HTTPHandler.close

    def _new_sync_proxy_client(self: Any, proxy_url: str):
        ssl_config = hh.get_ssl_configuration(self.ssl_verify)
        cert = os.getenv("SSL_CERTIFICATE", litellm.ssl_certificate)
        default_headers = hh.get_default_headers() if not self.disable_default_headers else None
        return httpx.Client(
            proxy=proxy_url,
            trust_env=False,
            event_hooks=proxy_event_hooks(proxy_url, asynchronous=False),
            timeout=self.timeout if self.timeout is not None else hh._DEFAULT_TIMEOUT,
            verify=ssl_config,
            cert=cert,
            headers=default_headers,
            cookies=hh.blocked_cookie_jar(),
            follow_redirects=True,
        )

    def sync_client_getter(self: Any):
        ctx = current_egress.get()
        if ctx is None:
            return _guard_default(original_sync_client_prop.fget(self), asynchronous=False)
        cache = getattr(self, "_warp_proxy_clients", None)
        if cache is None:
            cache = {}
            setattr(self, "_warp_proxy_clients", cache)
            setattr(self, "_warp_proxy_clients_lock", threading.Lock())
        client = cache.get(ctx.proxy_url)
        if client is None or client.is_closed:
            lock = getattr(self, "_warp_proxy_clients_lock")
            with lock:
                client = cache.get(ctx.proxy_url)
                if client is None or client.is_closed:
                    client = _new_sync_proxy_client(self, ctx.proxy_url)
                    cache[ctx.proxy_url] = client
        return client

    def sync_client_setter(self: Any, client: Any) -> None:
        if original_sync_client_prop.fset is not None:
            original_sync_client_prop.fset(self, client)

    def patched_sync_create_client(self: Any):
        ctx = current_egress.get()
        if ctx is None:
            return _guard_default(original_sync_create_client(self), asynchronous=False)
        return _new_sync_proxy_client(self, ctx.proxy_url)

    def patched_sync_close(self: Any) -> None:
        original_sync_close(self)
        for client in list(getattr(self, "_warp_proxy_clients", {}).values()):
            try:
                client.close()
            except Exception:
                pass
        getattr(self, "_warp_proxy_clients", {}).clear()

    HTTPHandler.client = property(sync_client_getter, sync_client_setter)  # type: ignore[assignment]
    HTTPHandler.create_client = patched_sync_create_client  # type: ignore[assignment]
    HTTPHandler.close = patched_sync_close  # type: ignore[assignment]

    _PATCHED = True
