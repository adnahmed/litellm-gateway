"""Public-feed HTTP transport with retries, HTTPS mirrors and redacted evidence.

This is control-plane traffic only. An optional operator-supplied source proxy never
becomes an inference proxy, worker, or lease. Environment proxy inheritance stays off.
"""
from __future__ import annotations
import asyncio
from contextvars import ContextVar
import os
import random
import time
import weakref
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit
import httpx
from ..parallelism import http_limits
from ..network_diagnostics import exception_details

_TRACE: ContextVar[list | None] = ContextVar('egress_source_trace', default=None)
_BACKOFF: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def github_mirror(url: str) -> str | None:
    p = urlsplit(url)
    if p.scheme != 'https' or p.hostname != 'raw.githubusercontent.com' or p.username or p.password or p.query or p.fragment:
        return None
    parts = p.path.strip('/').split('/')
    if len(parts) < 4:
        return None
    owner, repo, *rest = parts
    if rest[:2] == ['refs','heads']:
        rest = rest[2:]
    if len(rest) < 2 or any(x in {'.','..',''} for x in [owner, repo, *rest]):
        return None
    ref, *path = rest
    return f'https://cdn.jsdelivr.net/gh/{owner}/{repo}@{ref}/' + '/'.join(path)


class FeedClient:
    """The adapters' .get interface backed by an explicit, verified HTTPX client."""
    def __init__(self, *, transport: Any = None) -> None:
        self.timeout = float(os.getenv('EGRESS_FEED_REQUEST_TIMEOUT_SECONDS', '12'))
        self.attempts = int(os.getenv('EGRESS_FEED_ATTEMPTS', '2'))
        if self.timeout <= 0 or not 1 <= self.attempts <= 4:
            raise ValueError('feed timeout must be positive; attempts must be 1..4')
        self.proxy = os.getenv('EGRESS_SOURCE_PROXY_URL', '').strip() or None
        if self.proxy and urlsplit(self.proxy).scheme not in {'http','https','socks5','socks5h'}:
            raise ValueError('unsupported source-proxy scheme')
        kwargs = dict(trust_env=False, verify=True, follow_redirects=True, proxy=self.proxy,
                      timeout=self.timeout, limits=http_limits(64, 32),
                      headers={'User-Agent':'ApplyPilot-egress-feeds/6.0'})
        if transport is not None:
            kwargs['transport'] = transport
        self.client = httpx.AsyncClient(**kwargs)

    async def __aenter__(self):
        await self.client.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.client.__aexit__(*args)

    async def get(self, url: str, **kwargs) -> httpx.Response:
        timeout = min(float(kwargs.pop('timeout', self.timeout)), self.timeout)
        mirror = github_mirror(url)
        choices = [url, mirror] if mirror else [url]
        # Never retry a 401/403/429 or disable certificate verification. Source
        # retries repair transient retrieval, not provider quota/region handling.
        for attempt in range(self.attempts):
            target = choices[attempt % len(choices)]
            begin = time.monotonic()
            event = {'host':urlsplit(target).hostname, 'attempt':attempt+1,
                     'mirror':target != url, 'route':'explicit_source_proxy' if self.proxy else 'direct'}
            try:
                backoffs = _BACKOFF.setdefault(asyncio.get_running_loop(), {})
                host = urlsplit(target).hostname
                remaining = backoffs.get(host, 0) - time.monotonic()
                if remaining > 0:
                    event['retry_after_skipped'] = True
                    event['status'] = 429
                    response = httpx.Response(429, headers={'Retry-After':str(round(remaining))}, request=httpx.Request('GET',target))
                    response.raise_for_status()
                async with asyncio.timeout(timeout):
                    async with self.client.stream('GET', target, timeout=timeout, **kwargs) as response:
                        event['status'] = response.status_code
                        if response.status_code == 429:
                            retry = response.headers.get('retry-after', '60')
                            try:
                                seconds = float(retry)
                            except ValueError:
                                try:
                                    seconds = parsedate_to_datetime(retry).timestamp() - time.time()
                                except (ValueError, TypeError, OverflowError):
                                    seconds = 60
                            import math
                            seconds = max(1.0, seconds) if math.isfinite(seconds) else 60.0
                            backoffs[host] = time.monotonic() + seconds
                            event['retry_after_seconds'] = seconds
                        response.raise_for_status()
                        body = bytearray()
                        async for chunk in response.aiter_bytes():
                            if len(body) + len(chunk) > 32 * 1024 * 1024:
                                raise ValueError('feed_body_too_large')
                            body.extend(chunk)
                        # Return an ordinary, already-read response for all legacy
                        # adapters (.text, .content, .json). Remove transfer encoding
                        # because HTTPX has already decoded this stream.
                        headers = dict(response.headers)
                        for key in ('content-encoding', 'content-length', 'transfer-encoding'):
                            headers.pop(key, None)
                        result = httpx.Response(response.status_code, headers=headers,
                            content=bytes(body), request=response.request)
                event.update(ok=True, bytes=len(body))
                return result
            except Exception as exc:
                event.update(ok=False, error_type=type(exc).__name__, **exception_details(exc))
                retryable = isinstance(exc, (httpx.TransportError, TimeoutError)) or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500)
                if not retryable or attempt+1 >= self.attempts:
                    raise
            finally:
                event['elapsed_ms'] = round((time.monotonic()-begin)*1000,1)
                trace = _TRACE.get()
                if trace is not None:
                    trace.append(event)
            await asyncio.sleep(random.uniform(.15, .4) * (attempt+1))
        raise RuntimeError('feed retry loop exhausted')
