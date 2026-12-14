"""Select the installed upstream router interface, preserving stream admission."""
from __future__ import annotations

import litellm


def uses_host_router():
    return (
        callable(getattr(litellm.Router, "from_config", None))
        and not callable(getattr(litellm.Router, "_ageneric_api_call_with_fallbacks_helper", None))
    )


def reconciliation_lock(proxy):
    lock = getattr(proxy, "DB_RECONCILE_LOCK", None)
    if lock is None:
        lock = getattr(proxy, "MODEL_RECONCILE_LOCK", None)
    if lock is None or not hasattr(lock, "__aenter__"):
        raise RuntimeError("Incompatible upstream gateway interface: model reconciliation lock")
    return lock


async def admitted_provider_call(endpoint, args, kwargs):
    from plugins.stream_admission import admission_failure, admit_stream
    try:
        response = await endpoint(*args, **kwargs)
    except Exception as error:
        recovery = await admission_failure(error, kwargs)
        if recovery is not error:
            raise recovery from error
        raise
    return await admit_stream(response, kwargs)


def admission_endpoint(endpoint):
    """Keep the native host's synchronous utility calls and non-stream calls unchanged."""
    def call(*args, **kwargs):
        if kwargs.get("stream"):
            return admitted_provider_call(endpoint, args, kwargs)
        return endpoint(*args, **kwargs)
    return call


def new_host_router(**kwargs):
    from litellm.router import build_router_config, router_arguments
    from litellm.router_python_host import PythonHost

    class GatewayPythonHost(PythonHost):
        def invoke(self, op):
            endpoint = super().invoke(op)
            # These async inference endpoints can yield lazy protocol streams.
            # The host invocation is inside the native retry/attempt boundary.
            if op in {"acompletion", "aresponses", "aanthropic_messages",
                      "anthropic_messages", "atext_completion", "aadapter_completion"}:
                return admission_endpoint(endpoint)
            return endpoint

    return litellm.Router.from_config(
        build_router_config(router_arguments(**kwargs)), host=GatewayPythonHost()
    )


def retire_router(router):
    if uses_host_router():
        router.retire()
