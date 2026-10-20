"""Credential-affine per-model outbound proxy callback for LiteLLM Proxy.

Implements per-deployment outbound routing (the LiteLLM #25563 ask): requests are routed
through a request-scoped proxy selected per credential/model. Provider 429 responses are
observed but never trigger proxy rotation.

Self-contained: resolves the egress identity purely from the request metadata
(``quota_credential`` / ``credential_slot`` / ``quota_lane`` / ``model``), so it has no
dependency on any external quota/selection pipeline.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from litellm.exceptions import BadRequestError, RateLimitError
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import CallTypes

logger = logging.getLogger("egress.debug")
logger.setLevel(logging.DEBUG if os.getenv("WARP_EGRESS_DEBUG", "false").lower() == "true" else logging.INFO)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("DEBUG_CB %(message)s"))
    logger.addHandler(_h)

from .context import EgressContext, clear_egress, current_egress, set_egress
from .identity import credential_id, credential_slot_from_request, short_credential_id
from .observability import safe_proxy_endpoint
from .policy import EgressAction, classify_failure
from .provider_policy import denied_exit_key, provider_for_request, required_countries
from .state import EgressState
from .transport_patch import install_transport_patch

try:
    from prometheus_client import Counter, Gauge
except Exception:
    Counter = Gauge = None  # type: ignore[assignment]


def _enabled() -> bool:
    return os.getenv("EGRESS_ENABLED", os.getenv("WARP_EGRESS_ENABLED", "false")).lower() in {"1", "true", "yes", "on"}


def _metric(metric_cls: Any, name: str, documentation: str, labels: list[str] | None = None):
    if metric_cls is None:
        return None
    try:
        return metric_cls(name, documentation, labels or [])
    except ValueError:
        from prometheus_client import REGISTRY

        return getattr(REGISTRY, "_names_to_collectors", {}).get(name)


_LEASE_HITS = _metric(Counter, "warp_credential_lease_hits_total", "Verified egress credential lease selections")
_PROVIDER_429 = _metric(
    Counter, "warp_provider_429_total", "Provider 429 responses observed without proxy rotation", ["provider"]
)
_TRANSPORT_FAILURES = _metric(Counter, "warp_transport_errors_total", "Verified egress transport failures", ["type"])
_ACTIVE = _metric(Gauge, "warp_egress_enabled", "Whether credential-affine verified egress is enabled")


class EgressAllocationDeferred(RateLimitError):
    _runtime_guard_local = True
    _applypilot_pre_transmission = True
    retry_after = 1


class WarpEgressCallback(CustomLogger):
    def __init__(self, lane_credentials: dict[str, str] | None = None) -> None:
        super().__init__()
        self.enabled = _enabled()
        self.lane_credentials = lane_credentials or {}
        self.state: EgressState | None = None
        if _ACTIVE is not None:
            _ACTIVE.set(1 if self.enabled else 0)
        if self.enabled:
            install_transport_patch()
            self.state = EgressState()

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, Any], call_type: CallTypes | None) -> None:
        # Auto Router is a local selector, not a physical provider deployment.
        # Its selected completion crosses this hook again with a credential.
        if str(kwargs.get("model", "")) == "auto_router/complexity_router":
            return
        clear_egress()
        slot = credential_slot_from_request(kwargs, self.lane_credentials)
        provider = provider_for_request(kwargs, slot)
        countries = required_countries(provider)
        gemini = countries is not None
        if gemini and (not self.enabled or self.state is None):
            self._region_block(kwargs, "Gemini requires enabled, verified supported-region proxy egress")
        if not self.enabled or self.state is None:
            clear_egress()
            return

        slot = credential_slot_from_request(kwargs, self.lane_credentials)
        if not slot:
            if gemini:
                self._region_block(
                    kwargs, "Gemini deployment has no resolved credential identity; direct egress is forbidden"
                )
            # Requests that reach the provider boundary without a resolvable egress identity
            # fail closed by default so traffic never accidentally uses direct egress.
            if not self.state.fail_open:
                raise RuntimeError("Verified egress could not resolve a credential slot for the selected deployment")
            clear_egress()
            return

        cid = credential_id(slot)
        from redis.exceptions import LockError

        try:
            lease = await self.state.proxy_for(cid, required_countries=countries, provider=provider)
        except LockError as error:
            if "Unable to acquire lock within" not in str(error):
                raise
            exc = EgressAllocationDeferred(
                message="Egress allocation busy; retry after capacity admission [egress_allocation_deferred]",
                model=str(kwargs.get("model", "unknown")),
                llm_provider="egress_admission",
            )
            exc.headers = {**dict(getattr(exc, "headers", {}) or {}), "Retry-After": "1"}
            raise exc from error
        logger.debug(
            "egress lease slot=%s cid=%s worker=%s proxy=%s",
            slot,
            short_credential_id(cid),
            lease.worker_id if lease else None,
            safe_proxy_endpoint(lease.proxy_url) if lease else None,
        )
        if lease is None:
            if gemini:
                self._region_block(
                    kwargs,
                    "No fresh, verified Google-supported Gemini exit is available; use another eligible free provider",
                )
            if self.state.fail_open:
                clear_egress()
                return
            raise RuntimeError(
                f"Verified non-WARP egress has no allowed, healthy worker for {short_credential_id(cid)}"
            )

        selected = EgressContext(
            credential_id=cid,
            credential_slot=slot,
            worker_id=lease.worker_id,
            proxy_url=lease.proxy_url,
            exit_ip=lease.exit_ip,
        )
        set_egress(selected)
        kwargs.setdefault("metadata", {})["_applypilot_egress_observation"] = {
            "credential_id": cid,
            "credential_slot": slot,
            "worker_id": lease.worker_id,
            "exit_ip": lease.exit_ip,
        }
        from uuid import uuid4

        from .context import request_egress

        bindings = request_egress.get()
        if bindings is not None:
            binding = uuid4().hex
            bindings[binding] = selected
            call_id = kwargs.get("litellm_call_id")
            if isinstance(call_id, str) and call_id:
                bindings["call:" + call_id] = selected
            kwargs["metadata"]["_applypilot_egress_binding"] = binding
            logging_obj = kwargs.get("litellm_logging_obj")
            if logging_obj is not None:
                logging_obj._applypilot_egress_binding = binding
        if _LEASE_HITS is not None:
            _LEASE_HITS.inc()

    @staticmethod
    def _region_block(data: dict[str, Any], message: str) -> None:
        exc = BadRequestError(
            message=message, model=str(data.get("model", "gemini")), llm_provider="egress_region_policy"
        )
        exc._runtime_guard_local = True
        raise exc

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        source = response
        if self.enabled and self.state is not None:
            from .stream import bind_stream_egress, stream_lease

            lease = stream_lease(request_data)
            if lease is not None:
                state = self.state

                async def completed(selected=lease):
                    await state.mark_success(
                        selected.worker_id, expected_exit_ip=selected.exit_ip, expected_proxy_url=selected.proxy_url
                    )

                source = bind_stream_egress(response, lease, completed)
        try:
            async for chunk in source:
                yield chunk
        except Exception as error:
            try:
                await self.async_post_call_failure_deployment_hook(request_data, error, "stream")
            except Exception as observation_error:
                logger.warning("egress_stream_failure_observation_failed type=%s", type(observation_error).__name__)
            raise
        finally:
            if source is not response:
                await source.aclose()

    async def async_post_call_success_deployment_hook(
        self,
        request_data: dict[str, Any],
        response: Any,
        call_type: CallTypes | None,
    ) -> None:
        metadata = request_data.get("metadata") or (request_data.get("litellm_params") or {}).get("metadata") or {}
        observed = metadata.get("_applypilot_egress_observation")
        ctx = EgressContext(**observed, proxy_url="") if observed else current_egress.get()
        try:
            if self.enabled and self.state is not None and ctx is not None:
                await self.state.mark_success(
                    ctx.worker_id, expected_exit_ip=ctx.exit_ip, expected_proxy_url=ctx.proxy_url or None
                )
        finally:
            clear_egress()

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        error = kwargs.get("exception")
        if isinstance(error, BaseException):
            await self.async_post_call_failure_deployment_hook(kwargs, error, kwargs.get("call_type", "acompletion"))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if kwargs.get("stream") and kwargs.get("call_type") not in {"aresponses", "responses"}:
            response = kwargs.get("async_complete_streaming_response")
            if response is None:
                response = kwargs.get("complete_streaming_response")
            if response is not None:
                await self.async_post_call_success_deployment_hook(
                    kwargs, response, kwargs.get("call_type", "acompletion")
                )

    async def hold_provider_exit(self, ctx: EgressContext, provider: str, event: str) -> None:
        if self.enabled and self.state is not None and ctx.exit_ip:
            ttl = 900 if event == "provider_region" else 300
            await self.state.redis.set(denied_exit_key(self.state.prefix, ctx.exit_ip, provider), "1", ex=ttl)

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: dict[str, Any],
        exception: BaseException,
        call_type: str,
        fallback_depth: int | None = None,
    ) -> None:
        from plugins.runtime_policy import exception_chain

        metadata = request_data.get("metadata") or (request_data.get("litellm_params") or {}).get("metadata") or {}
        observed = metadata.get("_applypilot_egress_observation")
        ctx = EgressContext(**observed, proxy_url="") if observed else current_egress.get()
        marked = []
        marker = None
        applied = False
        try:
            if not self.enabled or self.state is None or ctx is None:
                return
            event, action = classify_failure(exception)
            provider = provider_for_request(request_data, ctx.credential_slot)
            if action in {EgressAction.HOLD_PROVIDER_EXIT, EgressAction.MARK_WORKER_FAILURE}:
                chain = tuple(exception_chain(exception))
                marker = (ctx.credential_id, ctx.worker_id, ctx.exit_ip)
                if any(marker in getattr(error, "_applypilot_egress_failures", ()) for error in chain):
                    return
                for error in chain:
                    failures = getattr(error, "_applypilot_egress_failures", None)
                    if failures is None:
                        failures = set()
                        error._applypilot_egress_failures = failures
                    failures.add(marker)
                    marked.append(error)
            if action == EgressAction.HOLD_PROVIDER_EXIT:
                await self.hold_provider_exit(ctx, provider, event.value)
                applied = True
                return
            if action == EgressAction.HOLD_CREDENTIAL:
                return
            if event.value == "provider_429":
                if _PROVIDER_429 is not None:
                    _PROVIDER_429.labels(provider or "unknown").inc()
                return
            if action == EgressAction.MARK_WORKER_FAILURE:
                if provider != "unknown":
                    await self.hold_provider_exit(ctx, provider, event.value)
                logger.warning(
                    "egress_worker_transport_failure worker=%s cid=%s event=%s",
                    ctx.worker_id,
                    short_credential_id(ctx.credential_id),
                    event.value,
                )
                if _TRANSPORT_FAILURES is not None:
                    _TRANSPORT_FAILURES.labels(event.value).inc()
                await self.state.mark_failure(
                    ctx.credential_id,
                    ctx.worker_id,
                    event.value,
                    expected_exit_ip=ctx.exit_ip,
                    expected_proxy_url=ctx.proxy_url or None,
                )
                applied = True
        finally:
            if not applied:
                for error in marked:
                    error._applypilot_egress_failures.discard(marker)
            clear_egress()


warp_egress_callback = WarpEgressCallback()
