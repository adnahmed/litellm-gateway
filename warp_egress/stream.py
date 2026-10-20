from __future__ import annotations

from .context import current_egress


def stream_lease(request_data):
    from .context import request_egress
    from .transport_patch import MissingEgressContext

    bindings = request_egress.get()
    metadata = request_data.get("metadata") or (request_data.get("litellm_params") or {}).get("metadata") or {}
    binding = metadata.get("_applypilot_egress_binding")
    if binding is not None and not isinstance(binding, str):
        raise MissingEgressContext("Invalid request-scoped egress binding")
    lease = bindings.get(binding) if bindings is not None and binding is not None else None
    if binding is None and bindings:
        unique = set(bindings.values())
        if len(unique) == 1:
            lease = next(iter(unique))
    observed = metadata.get("_applypilot_egress_observation")
    if binding is not None and lease is None:
        raise MissingEgressContext("Stream requires its original verified request lease")
    if (
        lease is not None
        and observed is not None
        and (
            not isinstance(observed, dict)
            or any(
                observed.get(key) != getattr(lease, key)
                for key in ("credential_id", "credential_slot", "worker_id", "exit_ip")
            )
        )
    ):
        raise MissingEgressContext("Stream requires a matching verified request lease")
    return lease


def bind_stream_egress(response, lease, on_complete):
    from plugins.request_lifecycle import close_stream
    from plugins.stream_support import delegate_stream

    iterator = response.__aiter__()

    class ScopedIterator:
        closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.closed:
                raise StopAsyncIteration
            token = current_egress.set(lease)
            try:
                try:
                    return await iterator.__anext__()
                except StopAsyncIteration:
                    self.closed = True
                    await on_complete()
                    raise
            finally:
                current_egress.reset(token)

        async def aclose(self):
            self.closed = True
            token = current_egress.set(lease)
            try:
                await close_stream(iterator)
                if iterator is not response:
                    await close_stream(response)
            finally:
                current_egress.reset(token)

    scoped = ScopedIterator()
    return delegate_stream(response, scoped, scoped.aclose)
