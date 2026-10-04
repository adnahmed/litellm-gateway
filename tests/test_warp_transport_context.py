from __future__ import annotations

import asyncio
import importlib
import sys
import types

import httpx

from warp_egress.context import EgressContext, clear_egress, set_egress


def test_transport_patch_uses_context_local_proxy(monkeypatch):
    class FakeAsyncClient:
        def __init__(self, *, proxy=None, **kwargs):
            self.proxy_url = proxy
            self.is_closed = False
        async def aclose(self):
            self.is_closed = True

    class FakeSyncClient:
        def __init__(self, *, proxy=None, **kwargs):
            self.proxy_url = proxy
            self.is_closed = False
        def close(self):
            self.is_closed = True

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(httpx, "Client", FakeSyncClient)

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.__version__ = "1.98.0"
    fake_litellm.ssl_certificate = None

    fake_version = types.ModuleType("litellm._version")
    fake_version.version = "1.98.0"

    hh = types.ModuleType("litellm.llms.custom_httpx.http_handler")
    hh._DEFAULT_TIMEOUT = 30
    hh.get_ssl_configuration = lambda value=None: True
    hh.get_default_headers = lambda: {"User-Agent": "test"}
    hh.blocked_cookie_jar = lambda: None

    class AsyncHTTPHandler:
        def __init__(self):
            self.timeout = 30
            self.event_hooks = None
            self.ssl_verify = True
            self.shared_session = None
            self._owns_client = True
            self._client = self.create_client(30, None, True, None)
        def create_client(self, timeout, event_hooks, ssl_verify=None, shared_session=None):
            return FakeAsyncClient(proxy=None)
        @property
        def client(self):
            return self._client
        @client.setter
        def client(self, value):
            self._client = value
        async def close(self):
            await self._client.aclose()

    class HTTPHandler:
        def __init__(self):
            self.timeout = 30
            self.ssl_verify = True
            self.disable_default_headers = False
            self._owns_client = True
            self._client = self.create_client()
        def create_client(self):
            return FakeSyncClient(proxy=None)
        @property
        def client(self):
            return self._client
        @client.setter
        def client(self, value):
            self._client = value
        def close(self):
            self._client.close()

    hh.AsyncHTTPHandler = AsyncHTTPHandler
    hh.HTTPHandler = HTTPHandler

    llms = types.ModuleType("litellm.llms")
    custom_httpx = types.ModuleType("litellm.llms.custom_httpx")
    custom_httpx.http_handler = hh

    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)
    monkeypatch.setitem(sys.modules, "litellm._version", fake_version)
    monkeypatch.setitem(sys.modules, "litellm.llms", llms)
    monkeypatch.setitem(sys.modules, "litellm.llms.custom_httpx", custom_httpx)
    monkeypatch.setitem(sys.modules, "litellm.llms.custom_httpx.http_handler", hh)

    import warp_egress.transport_patch as tp
    tp._PATCHED = False
    tp.install_transport_patch()

    async def one(proxy: str):
        set_egress(EgressContext("cred", "slot", "worker", proxy))
        try:
            handler = hh.AsyncHTTPHandler()
            return handler.client.proxy_url
        finally:
            clear_egress()

    async def run():
        return await asyncio.gather(
            one("http://warp-01:8080"),
            one("http://warp-02:8080"),
        )

    assert asyncio.run(run()) == ["http://warp-01:8080", "http://warp-02:8080"]
