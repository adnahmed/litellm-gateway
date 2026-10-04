"""Passive performance frontier for LiteLLM (5.4).

Two instances are exported for config.yaml:

  performance_frontier        - Routing Plugin; trims the availability frontier to the
                                best-observed shortlist (num_candidates passthrough).
  performance_frontier_callback - CustomLogger; records real-traffic latency/error
                                  telemetry per deployment lane. Passive: never sends
                                  synthetic probes; it observes what users send.

Chain contract: this plugin MUST run after the quota guard. Availability and
fabric priority are hard gates owned by provider_quota_guard; this layer only
expresses *preference* within the set the quota guard already blessed. It never
adds a candidate back, so an exhausted credential can not be reached through here.

Fail-open posture differs from the quota guard on purpose: quota/availability
violations must fail closed (hard), while a shortlist is pure preference and a
metrics/Redis hiccup must never drop traffic. Every exception here fails open to
the full incoming list.

Configuration is operator policy, not evidence:
  FRONTIER_MAX_CANDIDATES   num_candidates passthrough cap (default 4, matches QUOTA_MAX_FAMILIES)
  FRONTIER_ERROR_SLO        max error fraction before evidence-based removal (default 0.30)
  FRONTIER_P90_SLO_SEC      max p90 latency seconds before removal (default 60)
  FRONTIER_MIN_SAMPLES      samples required for a metrics decision (default 5)
  FRONTIER_COOLDOWN_SEC     ban length after removal (default 600)
  FRONTIER_STALE_SEC        treat older-than-this history as untrusted/cold (default 86400)
  FRONTIER_PREFIX           Redis key prefix (default "litellm:perf")

Canary principle: candidates with zero samples (or stale history) are never
removed on absence of data -- negative evidence requires positive samples. They
stay in the shortlist to earn traffic. A fully-compromised band is clamped back
to one candidate so the surface still answers.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from litellm.integrations.custom_logger import CustomLogger
from redis.asyncio import Redis

try:
    from prometheus_client import Gauge, REGISTRY
except Exception:  # optional outside the proxy image
    Gauge = REGISTRY = None  # type: ignore[assignment]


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


_FRONTIER_SIZE = _get_metric(
    Gauge, "litellm_perf_frontier_size",
    "Shortlist length handed to the picker after performance trimming.",
    ["surface"],
)
_PERF_ERROR_FRACTION = _get_metric(
    Gauge, "litellm_perf_error_fraction",
    "Observed error fraction per candidate used by the performance frontier.",
    ["candidate"],
)


def _load_families() -> dict[str, list[str]]:
    """Reuse the quota config for the family -> lane membership map."""
    configured = os.getenv("PROVIDER_QUOTA_CONFIG")
    path = Path(configured) if configured else Path(__file__).resolve().parents[1] / "provider_quotas.generated.json"
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if int(cfg.get("schema_version", 0)) >= 8:
        return {str(k): [str(x) for x in v] for k, v in (cfg.get("families") or {}).items()}
    return {}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _int_env(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(pct / 100.0 * len(ordered))) - 1))
    return ordered[index]


class PerfBackend:
    def __init__(self) -> None:
        self.prefix = os.getenv("FRONTIER_PREFIX", "litellm:perf")
        self.max_candidates = max(1, _int_env("FRONTIER_MAX_CANDIDATES", 4))
        self.error_slo = _float_env("FRONTIER_ERROR_SLO", 0.30)
        self.p90_slo_sec = _float_env("FRONTIER_P90_SLO_SEC", 60)
        self.min_samples = max(1, _int_env("FRONTIER_MIN_SAMPLES", 5))
        self.cooldown_sec = max(1, _int_env("FRONTIER_COOLDOWN_SEC", 600))
        self.stale_sec = max(1, _int_env("FRONTIER_STALE_SEC", 86400))
        self._initial_families = _load_families()
        self.redis = self._make_redis()

    @staticmethod
    def _make_redis() -> Redis:
        redis_url = os.getenv("REDIS_URL")
        if redis_url:
            return Redis.from_url(redis_url, decode_responses=True)
        return Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            password=os.getenv("REDIS_PASSWORD") or None,
            db=int(os.getenv("REDIS_DB", "0")),
            decode_responses=True,
        )

    def lanes_for(self, candidate: str) -> list[str]:
        from plugins.gateway_revision import current
        snapshot = current()
        families = snapshot.quotas.get('families', {}) if snapshot else self._initial_families
        return families.get(candidate) or [candidate]

    def _lng_key(self, lane: str) -> str:
        return f"{self.prefix}:lng:{lane}"

    def _err_key(self, lane: str) -> str:
        return f"{self.prefix}:err:{lane}"

    def _samples_key(self, lane: str) -> str:
        return f"{self.prefix}:samples:{lane}"

    def _last_key(self, lane: str) -> str:
        return f"{self.prefix}:last:{lane}"

    def _ban_key(self, candidate: str) -> str:
        return f"{self.prefix}:ban:{candidate}"

    async def _candidate_stats(self, candidate: str, now: float) -> dict[str, Any]:
        lanes = self.lanes_for(candidate)
        keys: list[str] = []
        for lane in lanes:
            keys += [self._last_key(lane), self._samples_key(lane), self._err_key(lane), self._lng_key(lane)]
        raw = []
        if keys:
            async with self.redis.pipeline(transaction=False) as pipe:
                for key in keys:
                    pipe.get(key)
            raw = await pipe.execute()

        samples = 0
        errors = 0
        latencies: list[float] = []
        last: float = 0.0
        idx = 0
        for lane in lanes:
            last = max(last, _float(raw[idx], 0.0)); idx += 1
            lane_samples = int(_float(raw[idx], 0.0)); idx += 1
            lane_errors = int(_float(raw[idx], 0.0)); idx += 1
            lane_lng = raw[idx]; idx += 1
            samples += lane_samples
            errors += lane_errors
            if isinstance(lane_lng, list):
                for member in lane_lng:
                    try:
                        latencies.append(float(str(member)))
                    except (TypeError, ValueError):
                        continue
            elif isinstance(lane_lng, str) and lane_lng:
                try:
                    latencies.append(float(lane_lng))
                except ValueError:
                    pass
        return {
            "samples": samples,
            "errors": errors,
            "error_fraction": errors / samples if samples else 0.0,
            "p90": _percentile(latencies, 90) if latencies else None,
            "last_observed": last,
            "cold": samples == 0 or (now - last) > self.stale_sec,
        }

    async def _is_banned(self, candidate: str, now: float) -> bool:
        value = await self.redis.get(self._ban_key(candidate))
        return _float(value, 0.0) > now

    async def frontier(
        self,
        candidates: list[str],
        now: float,
        surface: str = "unknown",
    ) -> tuple[list[str], dict[str, list[str]]]:
        """Return (shortlist, removed_reasons).

        Operates only on the incoming list (the quota guard's availability
        frontier). Never adds candidates; never reduces below one.
        """
        if not candidates:
            return [], {}
        removed: dict[str, list[str]] = {}
        trusted: dict[str, dict[str, Any]] = {}
        stats_by_candidate: dict[str, dict[str, Any]] = {}

        for candidate in candidates:
            banned = await self._is_banned(candidate, now)
            stats = await self._candidate_stats(candidate, now)
            stats["banned"] = banned
            stats_by_candidate[candidate] = stats
            reasons: list[str] = []
            if banned:
                reasons.append("cooldown")
            if not stats["cold"] and stats["samples"] >= self.min_samples:
                if stats["error_fraction"] > self.error_slo:
                    reasons.append(f"error_fraction {stats['error_fraction']:.2f} > slo {self.error_slo:g}")
                if stats["p90"] is not None and stats["p90"] > self.p90_slo_sec:
                    reasons.append(f"p90 {stats['p90']:.1f}s > slo {self.p90_slo_sec:g}s")
            if reasons:
                removed[candidate] = reasons
                if not banned:
                    await self.redis.set(self._ban_key(candidate), f"{now + self.cooldown_sec:.6f}", ex=self.cooldown_sec + 5)
                continue
            trusted[candidate] = stats

        kept = list(trusted)
        if not kept and candidates:
            # Whole band looks bad or has no trusted data. Clamp: the surface must
            # still answer, so restore the least-bad candidate (lowest error+p90).
            def rank_score(stats: dict[str, Any]) -> float:
                if stats.get("cold"):
                    return 0.0
                return stats["error_fraction"] + (stats["p90"] if stats["p90"] is not None else 0.0)

            fallback = min(candidates, key=lambda c: (rank_score(stats_by_candidate[c]), c))
            kept = [fallback]
            removed.pop(fallback, None)
            removed[fallback] = ["clamped_minimum_after_full_removal"]

        # num_candidates passthrough: trim to the bounded shortlist, cold/canary
        # candidates first (they must earn samples), then lowest error, then lowest
        # p90. This is the only place the count is capped.
        if len(kept) > self.max_candidates:
            def keyfun(c: str) -> tuple[float, float, float, str]:
                st = trusted[c]
                if st.get("cold"):
                    return (-1.0, 0.0, 0.0, c)
                return (
                    st["error_fraction"],
                    st["p90"] if st["p90"] is not None else self.p90_slo_sec + 1,
                    -float(st["samples"]),
                    c,
                )

            ordered = sorted(kept, key=keyfun)
            trimmed = ordered[self.max_candidates :]
            kept = ordered[: self.max_candidates]
            for c in trimmed:
                removed[c] = ["num_candidates_cap"]

        if _FRONTIER_SIZE is not None:
            _FRONTIER_SIZE.labels(surface).set(len(kept))
        if _PERF_ERROR_FRACTION is not None:
            for candidate, stats in trusted.items():
                _PERF_ERROR_FRACTION.labels(candidate).set(stats["error_fraction"])
        return kept, removed


_frontend_backend = PerfBackend()


class PerformanceFrontier:
    async def run(self, context: Any) -> Any:
        original = list(context.candidate_models)
        surface = str(context.metadata.get("model") or context.metadata.get("model_name") or "unknown")
        try:
            now = time.time()
            kept, removed = await _frontend_backend.frontier(original, now, surface)
            context.candidate_models = kept
            context.signals["performance-frontier"] = {
                "shortlist": kept,
                "removed_perf": removed,
                "num_candidates": _frontend_backend.max_candidates,
                "error_slo": _frontend_backend.error_slo,
                "p90_slo_sec": _frontend_backend.p90_slo_sec if _frontend_backend.p90_slo_sec else None,
            }
            return context
        except Exception as exc:
            # Preference layer: any failure fails open to the incoming list. Two
            # reasons: this plugin must never drop traffic, and its data is non-truthy.
            context.signals["performance-frontier"] = {
                "fail_open": True,
                "error": f"{type(exc).__name__}: {exc}",
                "shortlist": original,
            }
            return context


class PerformanceFrontierCallback(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self._starts: dict[str, float] = {}

    @staticmethod
    def _request_key(request_data: dict[str, Any]) -> str | None:
        call_id = request_data.get("litellm_call_id") or request_data.get("litellm_request_id")
        if call_id:
            return str(call_id)
        return str(id(request_data))

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, Any], call_type: str) -> None:
        key = self._request_key(kwargs)
        self._starts[key] = time.time()
        if len(self._starts) > 100_000:
            now = time.time()
            self._starts = {k: v for k, v in self._starts.items() if now - v < 600}

    @staticmethod
    def _observed_lanes(kwargs: dict[str, Any]) -> list[str]:
        lanes: list[str] = []

        def add(value: Any) -> None:
            if isinstance(value, str) and value and value not in lanes:
                lanes.append(value)

        add(kwargs.get("model"))
        llp = kwargs.get("litellm_params") or {}
        if isinstance(llp, dict):
            add(llp.get("model"))
            metadata = llp.get("metadata") or {}
            if isinstance(metadata, dict):
                add(metadata.get("quota_lane"))
        metadata = kwargs.get("metadata") or {}
        if isinstance(metadata, dict):
            add(metadata.get("quota_lane"))
        model_info = kwargs.get("model_info") or {}
        if isinstance(model_info, dict):
            add(model_info.get("quota_lane"))
        return lanes

    async def _record(self, kwargs: dict[str, Any], success: bool) -> None:
        lanes = self._observed_lanes(kwargs)
        if not lanes:
            return
        elapsed: float | None = None
        key = self._request_key(kwargs)
        started = self._starts.pop(key, None)
        if started is not None:
            elapsed = max(0.0, time.time() - started)
        now = time.time()
        async with _frontend_backend.redis.pipeline(transaction=False) as pipe:
            for lane in lanes:
                pipe.incr(_frontend_backend._samples_key(lane))
                if not success:
                    pipe.incr(_frontend_backend._err_key(lane))
                if elapsed is not None:
                    pipe.lpush(_frontend_backend._lng_key(lane), f"{elapsed:.6f}")
                    pipe.ltrim(_frontend_backend._lng_key(lane), 0, 63)
                pipe.set(_frontend_backend._last_key(lane), f"{now:.6f}")
            await pipe.execute()

    async def async_post_call_success_deployment_hook(
        self, request_data: dict[str, Any], response: Any, call_type: str
    ) -> None:
        try:
            await self._record(request_data, True)
        except Exception:
            pass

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
            # No upstream request occurred; don't poison provider performance statistics.
            self._starts.pop(self._request_key(request_data), None)
            return
        try:
            await self._record(request_data, False)
        except Exception:
            pass


performance_frontier = PerformanceFrontier()
performance_frontier_callback = PerformanceFrontierCallback()
