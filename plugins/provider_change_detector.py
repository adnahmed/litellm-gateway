"""Classify runtime deployment failures that likely mean provider inventory drift.

This intentionally does not replace LiteLLM Prometheus metrics. LiteLLM already counts every
per-deployment success/failure. This callback adds one narrow signal: does the failure look like
"the catalog/model contract changed, rerun the provider updater" versus quota/auth/transient noise?

State is Redis-backed so multiple LiteLLM workers agree on suspects. If prometheus_client is
available, two small custom metrics are also exported through LiteLLM's normal /metrics registry.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Any

from litellm.integrations.custom_logger import CustomLogger
from redis.asyncio import Redis
from plugins.runtime_policy import failure_class

try:
    from prometheus_client import Counter, Gauge, REGISTRY
except Exception:  # pragma: no cover - optional outside proxy image
    Counter = Gauge = REGISTRY = None  # type: ignore[assignment]

PREFIX = os.getenv("PROVIDER_CHANGE_PREFIX", "litellm:catalog_change")
WINDOW_SECONDS = int(os.getenv("PROVIDER_CHANGE_WINDOW_SECONDS", "900"))
STATE_TTL_SECONDS = int(os.getenv("PROVIDER_CHANGE_STATE_TTL_SECONDS", str(7 * 86400)))

MODEL_ERROR_PATTERNS = re.compile(
    r"(?:model(?:[_ -]?(?:not[_ -]?found|does not exist|unknown|invalid|unsupported|unavailable|removed|deprecated))"
    r"|unknown model|invalid model|model not found|no such model|unsupported model|deprecated model|model is not available)",
    re.I,
)
COMPAT_ERROR_PATTERNS = re.compile(
    r"(?:malformed response|invalid response|unexpected response|response schema|tool[_ -]?call.*invalid|invalid.*tool[_ -]?call)",
    re.I,
)


def _redis() -> Redis:
    url = os.getenv("REDIS_URL")
    if url:
        return Redis.from_url(url, decode_responses=True)
    return Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        password=os.getenv("REDIS_PASSWORD") or None,
        db=int(os.getenv("REDIS_DB", "0")),
        decode_responses=True,
    )


def _status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if value is None:
        response = getattr(exc, "response", None)
        value = getattr(response, "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _metadata(request_data: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for container in [request_data, request_data.get("litellm_params") or {}, request_data.get("model_info") or {}]:
        if not isinstance(container, dict):
            continue
        md = container.get("metadata") or {}
        if isinstance(md, dict):
            merged.update(md)
        for key in ["quota_lane", "quota_provider", "quota_credential", "inventory_model_id", "provider", "credential_slot"]:
            if container.get(key) is not None:
                merged.setdefault(key, container.get(key))
    return merged


def _identity(request_data: dict[str, Any]) -> tuple[str, str, str, str]:
    md = _metadata(request_data)
    lane = str(md.get("quota_lane") or request_data.get("model") or "unknown")
    provider = str(md.get("quota_provider") or md.get("provider") or "unknown")
    credential = str(md.get("quota_credential") or md.get("credential_slot") or "unknown")
    # The real provider route is more useful than the public requested alias for catalog changes.
    llp = request_data.get("litellm_params") or {}
    routed = llp.get("model") if isinstance(llp, dict) else None
    model = str(md.get("inventory_model_id") or routed or request_data.get("model") or lane)
    return provider, model, lane, credential


def classify(exception: BaseException) -> tuple[str, float, bool]:
    """Return (classification, event_weight, refresh_candidate)."""
    status = _status_code(exception)
    text = f"{type(exception).__name__}: {exception}"
    low = text.lower()
    category = failure_class(exception)
    if category != "other":
        # Request/region/billing/transport/output failures are not model retirements.
        return category, 0.0, False

    # Explicit transport/account/quota status wins over error wording. Providers
    # often include phrases such as "model unavailable" in 403/429/5xx bodies;
    # those must not become false catalog-refresh signals.
    if status == 401:
        return "credential_auth", 0.0, False
    if status == 403:
        return "credential_access", 0.0, False
    if status == 429:
        return "quota_or_rate_limit", 0.0, False
    if status == 408 or "timeout" in type(exception).__name__.lower():
        return "timeout", 0.0, False
    if status is not None and 500 <= status <= 599:
        return "provider_outage", 0.0, False
    if "ratelimit" in type(exception).__name__.replace("_", "").lower() or "rate limit" in low:
        return "quota_or_rate_limit", 0.0, False

    if status == 410:
        return "gone", 1.0, True
    if status == 404:
        return "model_not_found", 0.55, True
    if status == 400 and MODEL_ERROR_PATTERNS.search(text):
        return "invalid_or_unknown_model", 0.45, True
    if MODEL_ERROR_PATTERNS.search(text):
        return "model_contract_changed", 0.4, True
    if COMPAT_ERROR_PATTERNS.search(text):
        return "compatibility_changed", 0.3, True
    return "other", 0.0, False


def _get_metric(metric_cls: Any, name: str, documentation: str, labels: list[str]):
    if metric_cls is None or REGISTRY is None:
        return None
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
    if existing is not None:
        return existing
    try:
        return metric_cls(name, documentation, labels)
    except ValueError:
        return getattr(REGISTRY, "_names_to_collectors", {}).get(name)


_EVENTS = _get_metric(
    Counter,
    "litellm_catalog_change_events",
    "Deployment failure events classified by the provider catalog-change detector.",
    ["provider", "classification", "status"],
)
_SCORE = _get_metric(
    Gauge,
    "litellm_catalog_refresh_score",
    "Current catalog-refresh suspicion score for an exact deployment lane (0-1).",
    ["provider", "model", "lane", "credential"],
)


class ProviderChangeDetector(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.redis = _redis()

    def _events_key(self, lane: str) -> str:
        return f"{PREFIX}:events:{lane}"

    def _state_key(self, lane: str) -> str:
        return f"{PREFIX}:state:{lane}"

    @property
    def suspects_key(self) -> str:
        return f"{PREFIX}:suspects"

    async def _clear(self, provider: str, model: str, lane: str, credential: str) -> None:
        pipe = self.redis.pipeline(transaction=False)
        pipe.delete(self._events_key(lane))
        pipe.delete(self._state_key(lane))
        pipe.zrem(self.suspects_key, lane)
        await pipe.execute()
        if _SCORE is not None:
            _SCORE.labels(provider, model, lane, credential).set(0.0)

    async def _record_suspect(
        self,
        provider: str,
        model: str,
        lane: str,
        credential: str,
        exception: BaseException,
        classification: str,
        event_weight: float,
    ) -> None:
        now = time.time()
        status = _status_code(exception)
        events_key = self._events_key(lane)
        event = f"{time.time_ns()}:{uuid.uuid4().hex}"
        pipe = self.redis.pipeline(transaction=False)
        pipe.zremrangebyscore(events_key, "-inf", now - WINDOW_SECONDS)
        pipe.zadd(events_key, {event: now})
        pipe.expire(events_key, STATE_TTL_SECONDS)
        pipe.zcard(events_key)
        results = await pipe.execute()
        failures = int(results[-1] or 0)

        # 410 is explicit removal. 404/invalid-model becomes high confidence after repetition.
        if classification == "gone":
            score = 1.0
        elif classification == "model_not_found":
            score = min(0.98, 0.45 + 0.18 * failures)
        elif classification == "invalid_or_unknown_model":
            score = min(0.92, 0.30 + 0.18 * failures)
        elif classification == "model_contract_changed":
            score = min(0.88, 0.25 + 0.16 * failures)
        else:
            score = min(0.75, 0.20 + 0.15 * failures)
        score = max(score, event_weight)

        state = {
            "provider": provider,
            "model": model,
            "lane": lane,
            "credential": credential,
            "refresh_score": f"{score:.3f}",
            "classification": classification,
            "status": "" if status is None else str(status),
            "exception_class": type(exception).__name__,
            "failures_in_window": str(failures),
            "window_seconds": str(WINDOW_SECONDS),
            "last_seen_epoch": f"{now:.6f}",
            "last_error": "Details withheld; inspect the correlated provider response locally",
        }
        old = await self.redis.hgetall(self._state_key(lane))
        state["first_seen_epoch"] = old.get("first_seen_epoch") or f"{now:.6f}"
        pipe = self.redis.pipeline(transaction=False)
        pipe.hset(self._state_key(lane), mapping=state)
        pipe.expire(self._state_key(lane), STATE_TTL_SECONDS)
        pipe.zadd(self.suspects_key, {lane: score})
        pipe.expire(self.suspects_key, STATE_TTL_SECONDS)
        await pipe.execute()

        if _SCORE is not None:
            _SCORE.labels(provider, model, lane, credential).set(score)

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, Any], response: Any, call_type: str
    ) -> None:
        provider, model, lane, credential = _identity(request_data)
        try:
            # A real successful call is strong evidence that the route/model still exists.
            if await self.redis.exists(self._state_key(lane)):
                await self._clear(provider, model, lane, credential)
        except Exception:
            # Monitoring must never break inference.
            return

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        error = kwargs.get("exception")
        if isinstance(error, BaseException):
            await self.async_post_call_failure_deployment_hook(
                kwargs, error, kwargs.get("call_type", "acompletion"))

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: dict[str, Any],
        exception: BaseException,
        call_type: str,
        fallback_depth: int | None = None,
    ) -> None:
        if getattr(exception, "_runtime_guard_local", False) or getattr(exception, "_provider_quota_guard_local", False):
            return
        provider, model, lane, credential = _identity(request_data)
        classification, weight, refresh_candidate = classify(exception)
        status = _status_code(exception)
        if _EVENTS is not None:
            _EVENTS.labels(provider, classification, "none" if status is None else str(status)).inc()
        if not refresh_candidate:
            return
        try:
            await self._record_suspect(provider, model, lane, credential, exception, classification, weight)
        except Exception:
            return


provider_change_detector = ProviderChangeDetector()
