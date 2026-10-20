from __future__ import annotations

import inspect
import os
from contextlib import contextmanager
from functools import wraps
import threading
from types import CoroutineType
from typing import Any, Awaitable, Callable, ParamSpec, TypeVar

from .context import current_egress, request_egress
from .observability import proxy_event_hooks

_PATCHED = False
_P = ParamSpec("_P")
_T = TypeVar("_T")


class MissingEgressContext(RuntimeError):
    _runtime_guard_local = True


def _direct_request_guard(request) -> None:
    enabled = os.getenv("EGRESS_ENABLED", os.getenv("WARP_EGRESS_ENABLED", "false")).lower() in {"true", "1", "yes", "on"}
    if enabled:
        # The optional compressor is an internal, fixed-origin sidecar, not a
        # provider route. Do not broaden this to arbitrary operator URLs, private
        # networks or redirect targets; model egress still requires a lease.
        headroom = os.getenv("GATEWAY_HEADROOM_ENABLED", "false").lower() in {"true", "1", "yes", "on"}
        if (headroom and request.url.scheme == "http"
                and request.url.host == "headroom" and request.url.port == 8787):
            if request.method == "POST" and request.url.path == "/v1/compress":
                return
            # Native Headroom releases can retrieve originals by an issued
            # content hash. Permit only this fixed-origin read endpoint; the
            # upstream guardrail validates the hash against the current call.
            prefix = "/v1/retrieve/"
            digest = request.url.path[len(prefix):] if request.url.path.startswith(prefix) else ""
            if (request.method == "GET" and 12 <= len(digest) <= 24
                    and all(char in "0123456789abcdef" for char in digest)):
                return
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


@contextmanager
def _logging_egress_scope(logging_obj):
    bindings = request_egress.get()
    binding = getattr(logging_obj, "_applypilot_egress_binding", None)
    if binding is None:
        call_id = getattr(logging_obj, "litellm_call_id", None)
        candidate = "call:" + call_id if isinstance(call_id, str) and call_id else None
        if bindings is not None and candidate in bindings:
            binding = candidate
    if binding is None:
        yield
        return
    lease = bindings.get(binding) if bindings is not None and isinstance(binding, str) else None
    if lease is None:
        raise MissingEgressContext("Deferred HTTP send requires its original verified request lease")
    token = current_egress.set(lease)
    try:
        yield
    finally:
        current_egress.reset(token)


def _bind_async_post_egress(post: Callable[_P, Awaitable[_T]]) -> Callable[_P, CoroutineType[Any, Any, _T]]:
    signature = inspect.signature(post)

    @wraps(post)
    async def scoped_post(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        logging_obj = signature.bind(*args, **kwargs).arguments.get("logging_obj")
        with _logging_egress_scope(logging_obj):
            return await post(*args, **kwargs)
    return scoped_post


def _bind_sync_post_egress(post: Callable[_P, _T]) -> Callable[_P, _T]:
    signature = inspect.signature(post)

    @wraps(post)
    def scoped_post(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        logging_obj = signature.bind(*args, **kwargs).arguments.get("logging_obj")
        with _logging_egress_scope(logging_obj):
            return post(*args, **kwargs)
    return scoped_post



def validate_transport_contract() -> None:
    """Check required interfaces, never an upstream version or source hash.

    This is a compatibility check, not proof that every future upstream release
    has identical networking semantics. Refuse incompatible handler shapes rather
    than silently disabling verified proxy routing.
    """
    import httpx
    from litellm.llms.custom_httpx import http_handler as hh

    def require(ok: bool, label: str) -> None:
        if not ok:
            raise RuntimeError("Incompatible LiteLLM proxy-egress interface: " + label)

    for class_name in ("AsyncHTTPHandler", "HTTPHandler"):
        cls = getattr(hh, class_name, None)
        require(cls is not None, class_name)
        prop = inspect.getattr_static(cls, "client", None)
        require(isinstance(prop, property) and prop.fget is not None and prop.fset is not None,
                class_name + ".client must be a readable/writable property")
        for method in ("create_client", "close"):
            require(callable(getattr(cls, method, None)), class_name + "." + method)
        post = getattr(cls, "post", None)
        if not callable(post):
            raise RuntimeError("Incompatible LiteLLM proxy-egress interface: " + class_name + ".post")
        require("logging_obj" in inspect.signature(post).parameters,
                class_name + ".post logging_obj")
    require(inspect.iscoroutinefunction(hh.AsyncHTTPHandler.close), "async close")
    require(not inspect.iscoroutinefunction(hh.HTTPHandler.close), "sync close")
    for name in ("get_ssl_configuration", "get_default_headers", "blocked_cookie_jar"):
        require(callable(getattr(hh, name, None)), name)
    require(hasattr(hh, "_DEFAULT_TIMEOUT"), "default timeout")
    try:
        inspect.signature(hh.AsyncHTTPHandler.create_client).bind(
            None, timeout=None, event_hooks=None, ssl_verify=None, shared_session=None)
        inspect.signature(hh.HTTPHandler.create_client).bind(None)
        for cls in (httpx.Client, httpx.AsyncClient):
            inspect.signature(cls).bind(proxy="http://127.0.0.1:9", trust_env=False,
                                      event_hooks={}, timeout=1, verify=True, cert=None,
                                      headers={}, cookies=None, follow_redirects=True)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Incompatible LiteLLM/httpx proxy-client signature") from exc


def install_transport_patch() -> None:
    """Install a backend-neutral request-scoped HTTP/SOCKS proxy adapter.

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

    # Check both handler classes before changing either one. The deprecated
    # WARP_EGRESS_STRICT_LITELLM_VERSION setting is deliberately not consulted.
    validate_transport_contract()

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
            follow_redirects=getattr(self, "follow_redirects", True),
        )

    def async_client_getter(self: Any):
        ctx = current_egress.get()
        if ctx is None:
            default_getter = original_async_client_prop.fget
            if default_getter is None:
                raise RuntimeError("Async HTTP handler client getter is unavailable")
            return _guard_default(default_getter(self), asynchronous=True)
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
            return _guard_default(original_async_create_client(
                self, timeout=timeout, event_hooks=event_hooks,
                ssl_verify=ssl_verify, shared_session=shared_session), asynchronous=True)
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
            follow_redirects=getattr(self, "follow_redirects", True),
        )

    def sync_client_getter(self: Any):
        ctx = current_egress.get()
        if ctx is None:
            default_getter = original_sync_client_prop.fget
            if default_getter is None:
                raise RuntimeError("Sync HTTP handler client getter is unavailable")
            return _guard_default(default_getter(self), asynchronous=False)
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

    AsyncHTTPHandler.post = _bind_async_post_egress(AsyncHTTPHandler.post)
    HTTPHandler.post = _bind_sync_post_egress(HTTPHandler.post)
    _PATCHED = True

# Backend-neutral spelling; the original name remains an import compatibility alias.
install_proxy_transport = install_transport_patch
