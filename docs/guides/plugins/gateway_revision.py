"""One immutable routing/configuration generation per ASGI request and stream."""
from contextvars import ContextVar
from functools import lru_cache
from functools import wraps

_request = ContextVar('gateway_revision', default=None)
_active = None


def current():
    return _request.get() or _active


def publish(snapshot):
    global _active
    _active = snapshot


def revision_cached(function):
    legacy = lru_cache(maxsize=1)(function)

    @wraps(function)
    def read():
        snapshot = current()
        if snapshot is None:
            return legacy()
        if function.__name__ not in snapshot.cache:
            snapshot.cache[function.__name__] = function()
        return snapshot.cache[function.__name__]

    return read


class RevisionMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] not in {'http', 'websocket'}:
            return await self.app(scope, receive, send)
        snapshot = _active
        token = _request.set(snapshot)
        if snapshot:
            snapshot.inflight += 1

        async def send_revision(message):
            if snapshot and message['type'] == 'http.response.start':
                message = dict(message)
                message['headers'] = [*message.get('headers', []),
                                      (b'x-applypilot-gateway-revision', snapshot.revision.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_revision)
        finally:
            if snapshot:
                snapshot.inflight -= 1
            _request.reset(token)
