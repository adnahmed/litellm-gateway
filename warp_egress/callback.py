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

from litellm.integrations.custom_logger import CustomLogger

logger = logging.getLogger("egress.debug")
logger.setLevel(logging.DEBUG if os.getenv("WARP_EGRESS_DEBUG", "false").lower() == "true" else logging.INFO)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("DEBUG_CB %(message)s"))
    logger.addHandler(_h)

from .context import EgressContext, clear_egress, current_egress, set_egress
from .identity import credential_id, credential_slot_from_request, short_credential_id
from .policy import EgressAction, classify_failure
from .observability import safe_proxy_endpoint
from .state import EgressState
from .provider_policy import denied_exit_key, required_countries, provider_for_request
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
_PROVIDER_429 = _metric(Counter, "warp_provider_429_total", "Provider 429 responses observed without proxy rotation", ["provider"])
_TRANSPORT_FAILURES = _metric(Counter, "warp_transport_errors_total", "Verified egress transport failures", ["type"])
_ACTIVE = _metric(Gauge, "warp_egress_enabled", "Whether credential-affine verified egress is enabled")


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

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, Any], call_type: str) -> None:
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
                self._region_block(kwargs, "Gemini deployment has no resolved credential identity; direct egress is forbidden")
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
            import litellm
            exc = litellm.RateLimitError(message="Egress allocation busy; retry after capacity admission [egress_allocation_deferred]",
                                       model=str(kwargs.get("model", "unknown")), llm_provider="egress_admission")
            exc._runtime_guard_local = True
            exc._applypilot_pre_transmission = True
            exc.retry_after = 1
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
                self._region_block(kwargs, "No fresh, verified Google-supported Gemini exit is available; use another eligible free provider")
            if self.state.fail_open:
                clear_egress()
                return
            raise RuntimeError(f"Verified non-WARP egress has no allowed, healthy worker for {short_credential_id(cid)}")

        set_egress(
            EgressContext(
                credential_id=cid,
                credential_slot=slot,
                worker_id=lease.worker_id,
                proxy_url=lease.proxy_url,
                exit_ip=lease.exit_ip,
            )
        )
        kwargs.setdefault("metadata", {})["_applypilot_egress_observation"] = {
            "credential_id": cid, "credential_slot": slot, "worker_id": lease.worker_id,
            "exit_ip": lease.exit_ip}
        if _LEASE_HITS is not None:
            _LEASE_HITS.inc()

    @staticmethod
    def _region_block(data: dict[str, Any], message: str) -> None:
        import litellm
        exc = litellm.BadRequestError(message=message, model=str(data.get("model", "gemini")), llm_provider="egress_region_policy")
        setattr(exc, "_runtime_guard_local", True)
        raise exc

    async def async_post_call_success_deployment_hook(
        self,
        request_data: dict[str, Any],
        response: Any,
        call_type: str,
    ) -> None:
        metadata = request_data.get("metadata") or (request_data.get("litellm_params") or {}).get("metadata") or {}
        observed = metadata.get("_applypilot_egress_observation")
        ctx = EgressContext(**observed, proxy_url="") if observed else current_egress.get()
        try:
            if self.enabled and self.state is not None and ctx is not None:
                await self.state.mark_success(ctx.worker_id)
        finally:
            clear_egress()

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        error = kwargs.get("exception")
        if isinstance(error, BaseException):
            await self.async_post_call_failure_deployment_hook(
                kwargs, error, kwargs.get("call_type", "acompletion"))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if kwargs.get("stream") and kwargs.get("call_type") not in {"aresponses", "responses"}:
            response = kwargs.get("async_complete_streaming_response")
            if response is None:
                response = kwargs.get("complete_streaming_response")
            if response is not None:
                await self.async_post_call_success_deployment_hook(
                    kwargs, response, kwargs.get("call_type", "acompletion"))

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: dict[str, Any],
        exception: BaseException,
        call_type: str,
        fallback_depth: int | None = None,
    ) -> None:
        metadata = request_data.get("metadata") or (request_data.get("litellm_params") or {}).get("metadata") or {}
        observed = metadata.get("_applypilot_egress_observation")
        ctx = EgressContext(**observed, proxy_url="") if observed else current_egress.get()
        try:
            if not self.enabled or self.state is None or ctx is None:
                return

            event, action = classify_failure(exception)
            provider = provider_for_request(request_data, ctx.credential_slot)
            if action == EgressAction.HOLD_PROVIDER_EXIT:
                if ctx.exit_ip:
                    ttl = 900 if event.value == "provider_region" else 300
                    await self.state.redis.set(denied_exit_key(self.state.prefix, ctx.exit_ip, provider), "1", ex=ttl)
                return
            # The quota callback owns physical credential health. Never penalize
            # or rotate an exit in response to account/authentication enforcement.
            if action == EgressAction.HOLD_CREDENTIAL:
                return

            if event.value == "provider_429":
                if _PROVIDER_429 is not None:
                    _PROVIDER_429.labels(provider or "unknown").inc()
                return

            if action == EgressAction.MARK_WORKER_FAILURE:
                logger.warning("egress_worker_transport_failure worker=%s cid=%s event=%s",
                               ctx.worker_id, short_credential_id(ctx.credential_id), event.value)
                if _TRANSPORT_FAILURES is not None:
                    _TRANSPORT_FAILURES.labels(event.value).inc()
                await self.state.mark_failure(ctx.credential_id, ctx.worker_id, event.value)
        finally:
            clear_egress()


warp_egress_callback = WarpEgressCallback()
