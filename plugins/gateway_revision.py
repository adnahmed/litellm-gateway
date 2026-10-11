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
        from plugins.request_lifecycle import RequestLifecycleMiddleware
        self.app = RequestLifecycleMiddleware(app)

    async def __call__(self, scope, receive, send):
        if scope['type'] not in {'http', 'websocket'}:
            return await self.app(scope, receive, send)
        snapshot = _active
        token = _request.set(snapshot)
        if snapshot:
            snapshot.inflight += 1

        catalog = bool(snapshot and scope['type'] == 'http' and scope.get('method') == 'GET'
                       and scope.get('path') in {'/models', '/v1/models'})
        response_start = None
        body_parts = []

        async def send_revision(message):
            nonlocal response_start, catalog
            if snapshot and message['type'] == 'http.response.start':
                message = dict(message)
                message['headers'] = [*message.get('headers', []),
                                      (b'x-applypilot-gateway-revision', snapshot.revision.encode())]
                content_type = dict(message['headers']).get(b'content-type', b'')
                catalog = catalog and message['status'] == 200 and b'application/json' in content_type
                if catalog:
                    response_start = message
                    return
            if catalog and message['type'] == 'http.response.body':
                body_parts.append(message.get('body', b''))
                if message.get('more_body'):
                    return
                import json
                from plugins.model_catalog import enrich_models
                body = b''.join(body_parts)
                try:
                    payload = enrich_models(json.loads(body), snapshot.config)
                    body = json.dumps(payload, separators=(',', ':')).encode('utf-8')
                except (ValueError, TypeError):
                    pass
                response_start['headers'] = [(key, value) for key, value in response_start['headers']
                                             if key.lower() not in {b'content-length', b'etag'}]
                response_start['headers'].append((b'content-length', str(len(body)).encode()))
                await send(response_start)
                await send({**message, 'body': body})
                return
            await send(message)

        try:
            await self.app(scope, receive, send_revision)
        finally:
            if snapshot:
                snapshot.inflight -= 1
            _request.reset(token)
