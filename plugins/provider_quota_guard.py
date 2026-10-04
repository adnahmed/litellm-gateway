"""Redis-backed provider quota guard for LiteLLM.

Two instances are exported for config.yaml:

  provider_quota_guard     - Routing Plugin; removes exhausted/expired lanes and enforces the best available priority band.
  provider_quota_callback  - CustomLogger; records actual deployment attempts/usage
                             and applies 429 cooldown evidence to the exact quota domain.

Admission is atomic: the pre-call deployment hook checks capacity and increments
the request counter under a single atomic Redis script across all overlapping pool keys, so concurrent
fallbacks cannot collectively overshoot a request quota.

Terminal accounting is also atomic per receipt: actual usage, reservation release,
and the settled marker commit together, so a transient Redis failure can be retried
without losing or duplicating usage. A bounded local spool on the mounted provider
state directory preserves the settlement payload across proxy restarts.

The quota definitions live in ../provider_quotas.generated.json by default. Set
PROVIDER_QUOTA_CONFIG to override that path.
"""
from __future__ import annotations

import asyncio
import email.utils
import errno
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from litellm import RateLimitError
from litellm.integrations.custom_logger import CustomLogger
from redis.asyncio import Redis
from plugins.gateway_revision import current as current_revision
from plugins.runtime_policy import failure_class, retry_after_seconds
from warp_egress.provider_policy import credential_hold_key
from warp_egress.policy import classify_failure, EgressAction, EgressEvent

log = logging.getLogger(__name__)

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


_QUOTA_USED = _get_metric(
    Gauge, "litellm_provider_quota_used",
    "Observed quota usage from the inventory-derived quota guard.",
    ["provider", "pool", "credential", "metric", "window"],
)
_QUOTA_LIMIT = _get_metric(
    Gauge, "litellm_provider_quota_limit",
    "Configured hard quota limit from the provider inventories.",
    ["provider", "pool", "credential", "metric", "window"],
)
_quota_limit_labels = set()
_QUOTA_COOLDOWN = _get_metric(
    Gauge, "litellm_provider_quota_cooldown_seconds",
    "Remaining per-credential provider quota cooldown seconds.",
    ["provider", "pool", "credential"],
)
_ACCOUNTING_PENDING = _get_metric(
    Gauge, "litellm_provider_quota_accounting_pending",
    "Provider receipts awaiting terminal quota accounting.",
    [],
)
_ACCOUNTING_LAG = _get_metric(
    Gauge, "litellm_provider_quota_accounting_oldest_seconds",
    "Age in seconds of the oldest provider receipt awaiting quota accounting.",
    [],
)


def _rule_window_label(rule: dict[str, Any]) -> str:
    window = str(rule.get("window") or "unknown")
    if window == "rolling":
        return f"rolling_{int(_float(rule.get('window_seconds'), 0))}s"
    if window == "calendar":
        return f"calendar_{rule.get('calendar','day')}@{rule.get('timezone','UTC')}"
    if window == "anchored":
        return f"anchored_{int(_float(rule.get('window_seconds'), 0))}s"
    return window


def _load_config() -> dict[str, Any]:
    configured = os.getenv("PROVIDER_QUOTA_CONFIG")
    path = Path(configured) if configured else Path(__file__).resolve().parents[1] / "provider_quotas.generated.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _obj_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if value is None:
        value = getattr(getattr(exc, "response", None), "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _is_rate_limit(exc: BaseException) -> bool:
    if _status_code(exc) == 429:
        return True
    if "ratelimit" in type(exc).__name__.replace("_", "").lower():
        return True
    text = str(exc).lower()
    return "429" in text and ("rate" in text or "quota" in text or "too many" in text)


def _headers_from_exception(exc: BaseException) -> dict[str, Any]:
    headers = getattr(exc, "headers", None)
    if headers:
        try:
            return dict(headers)
        except Exception:
            pass
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        try:
            return dict(headers)
        except Exception:
            pass
    return {}


def _duration_seconds(raw: Any) -> int | None:
    """Parse provider reset-countdown strings such as ``2m59.56s`` or ``1h3m``."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    try:
        return max(1, min(31 * 86400, int(math.ceil(float(text)))))
    except (TypeError, ValueError, OverflowError):
        pass
    matches = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(d|h|m|s)", text)
    if not matches:
        return None
    # Refuse a partial parse of an unrelated value. Groq's documented countdown format is
    # a compact sequence of day/hour/minute/second components.
    remainder = re.sub(r"([0-9]+(?:\.[0-9]+)?)\s*(d|h|m|s)", "", text).strip()
    if remainder:
        return None
    scale = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}
    seconds = sum(float(value) * scale[unit] for value, unit in matches)
    return max(1, min(86400 * 31, int(math.ceil(seconds))))


def _retry_after_seconds(exc: BaseException, default: int = 60) -> int:
    headers = {str(k).lower(): v for k, v in _headers_from_exception(exc).items()}
    raw = headers.get("retry-after")
    if raw is not None:
        try:
            return max(1, min(86400, int(math.ceil(float(raw)))))
        except (TypeError, ValueError):
            try:
                dt = email.utils.parsedate_to_datetime(str(raw))
                seconds = (dt.timestamp() - time.time())
                return max(1, min(86400, int(math.ceil(seconds))))
            except Exception:
                pass
    return default


def _is_connection_error(exc: BaseException) -> bool:
    """Classify failures for the fail-open policy (7.4).

    Only Redis/telemetry unavailability may fail open — a Redis outage must not
    take the whole fabric down. Anything else (contract, privacy, policy,
    programming errors, quota-evaluation bugs) must fail closed so it surfaces
    instead of silently bypassing the guard.
    """
    network_errnos = {
        errno.ECONNABORTED, errno.ECONNREFUSED, errno.ECONNRESET,
        errno.EHOSTUNREACH, errno.ENETDOWN, errno.ENETRESET,
        errno.ENETUNREACH, errno.EPIPE, errno.ETIMEDOUT,
    }
    current: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(8):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        if isinstance(current, (ConnectionError, TimeoutError)):
            return True
        if isinstance(current, OSError) and current.errno in network_errnos:
            return True
        name = type(current).__name__.replace("_", "").lower()
        if name in {"connectionerror", "connecterror", "connecttimeout", "timeouterror"}:
            return True
        text = str(current).lower()
        if (("connection" in text and ("refused" in text or "reset" in text or "aborted" in text))
                or "timed out" in text or "cannot connect" in text
                or "network is unreachable" in text or "name or service not known" in text):
            return True
        current = getattr(current, "__cause__", None)
    return False


def _attempt_keys(data: dict[str, Any]) -> list[str]:
    """Return all identifiers that may map an actual deployment attempt to quota pools."""
    keys: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value and value not in keys:
            keys.append(value)

    llp = data.get("litellm_params") or {}
    for info in (data.get("model_info"), llp.get("model_info") if isinstance(llp, dict) else None):
        if isinstance(info, dict) and isinstance(info.get("quota_lane"), str):
            return [info["quota_lane"]]
    add(data.get("model"))
    llp = data.get("litellm_params") or {}
    if isinstance(llp, dict):
        add(llp.get("model"))
        metadata = llp.get("metadata") or {}
        if isinstance(metadata, dict):
            add(metadata.get("quota_lane"))
    metadata = data.get("metadata") or {}
    if isinstance(metadata, dict):
        add(metadata.get("quota_lane"))
    model_info = data.get("model_info") or {}
    if isinstance(model_info, dict):
        add(model_info.get("quota_lane"))
    return keys


def _rule_span_seconds(rule: dict[str, Any]) -> float:
    """Approximate window span in seconds for a pool rule."""
    if rule.get("window") in ("rolling", "anchored"):
        return _float(rule.get("window_seconds"), 0.0)
    if rule.get("calendar") in ("month",):
        return 30 * 86400.0
    if rule.get("window") == "calendar":
        return 86400.0
    return 86400.0


class QuotaBackend:
    def __init__(self, config=None, redis=None, publish_metrics=True) -> None:
        self.config = config if config is not None else _load_config()
        self.prefix = str(self.config.get("redis_prefix", "litellm:provider_quota"))
        self.fail_open = os.getenv("PROVIDER_QUOTA_FAIL_OPEN", "false").lower() in {"true", "1", "yes"}
        self.lane_credentials: dict[str, str] = self.config.get("lane_credentials", {})
        self.lane_priorities: dict[str, int] = {
            str(k): int(v) for k, v in (self.config.get("lane_priorities", {}) or {}).items()
        }
        self.lane_profiles: dict[str, dict[str, Any]] = self.config.get("lane_profiles", {})
        # Schema >= 8: family model_names consolidate behavior-equivalent keys.
        # Each family maps to member deployment lanes (one per credential). The
        # routing plugin sees family names; quota accounting stays per deployment.
        schema = int(self.config.get("schema_version", 0))
        if schema >= 8:
            self.families: dict[str, list[str]] = {
                str(k): [str(x) for x in v] for k, v in (self.config.get("families") or {}).items()
            }
            self.family_priorities: dict[str, int] = {
                str(k): int(v) for k, v in (self.config.get("family_priorities") or {}).items()
            }
        else:
            self.families = {lane: [lane] for lane in self.lane_credentials}
            self.family_priorities = dict(self.lane_priorities)
        self.model_pools: dict[str, list[str]] = self.config.get("model_pools", {})
        self.pools: dict[str, dict[str, Any]] = self.config.get("pools", {})
        self.model_pricing: dict[str, dict[str, Any]] = self.config.get("model_pricing", {})
        self._validate_credential_independence()
        self.redis = redis if redis is not None else self._make_redis()
        if publish_metrics:
            self.publish_metrics()

    def publish_metrics(self):
        global _quota_limit_labels
        if _QUOTA_LIMIT is not None:
            labels = set()
            for pool_id, pool in self.pools.items():
                provider = pool_id.split(":", 1)[0]
                credential = str(pool.get("credential") or "unknown")
                for rule in pool.get("limits", []):
                    label = (provider, pool_id, credential, str(rule.get("metric") or "unknown"), _rule_window_label(rule))
                    labels.add(label)
                    _QUOTA_LIMIT.labels(*label).set(_float(rule.get("limit")))
            for removed in _quota_limit_labels - labels:
                _QUOTA_LIMIT.remove(*removed)
            _quota_limit_labels = labels

    def resolve_deployments(self, candidate: str) -> list[str]:
        """Map a candidate model name to its per-credential deployment lanes."""
        return self.families.get(candidate) or [candidate]

    def candidate_priority(self, candidate: str) -> int:
        if candidate in self.family_priorities:
            return self.family_priorities[candidate]
        lanes = self.resolve_deployments(candidate)
        if lanes:
            return min(self.lane_priorities.get(x, 1_000_000_000) for x in lanes)
        return 1_000_000_000

    def candidate_failure_domains(self, candidate: str) -> set[str]:
        """Behavior failure domains covered by a candidate's deployments."""
        domains: set[str] = set()
        for lane in self.resolve_deployments(candidate):
            profile = self.lane_profiles.get(lane) or {}
            domain = profile.get("failure_domain_id")
            if domain:
                domains.add(str(domain))
        return domains

    def _validate_credential_independence(self) -> None:
        """Fail startup if any quota/cooldown pool crosses API credentials."""
        schema = int(self.config.get("schema_version", 0))
        if schema >= 4 and not self.lane_credentials:
            raise ValueError("provider quota config requires lane_credentials")
        if schema >= 5:
            missing_priority = sorted(set(self.lane_credentials) - set(self.lane_priorities))
            if missing_priority:
                raise ValueError(f"provider quota config missing lane_priorities for {missing_priority[:10]}")
        if schema >= 6:
            missing_profiles = sorted(set(self.lane_credentials) - set(self.lane_profiles))
            if missing_profiles:
                raise ValueError(f"provider quota config missing lane_profiles for {missing_profiles[:10]}")

        pool_credentials: dict[str, set[str]] = {}
        for lane, pool_ids in self.model_pools.items():
            credential = self.lane_credentials.get(lane)
            if not credential:
                raise ValueError(f"missing credential identity for quota lane {lane!r}")
            for pool_id in pool_ids:
                pool_credentials.setdefault(pool_id, set()).add(credential)

        for pool_id, credentials in pool_credentials.items():
            if len(credentials) != 1:
                raise ValueError(
                    f"quota pool {pool_id!r} crosses credentials {sorted(credentials)}; "
                    "this setup requires every key/account/org/IP scope to be independent"
                )
            configured = (self.pools.get(pool_id) or {}).get("credential")
            only = next(iter(credentials))
            if configured != only:
                raise ValueError(
                    f"quota pool {pool_id!r} declares credential {configured!r}, "
                    f"but its lanes use {only!r}"
                )

    @staticmethod
    def _make_redis() -> Redis:
        redis_url = os.getenv("REDIS_URL")
        if redis_url:
            return Redis.from_url(redis_url, decode_responses=True,
                                  socket_connect_timeout=2, socket_timeout=5)
        return Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379")),
            password=os.getenv("REDIS_PASSWORD") or None,
            db=int(os.getenv("REDIS_DB", "0")),
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=5,
        )

    def priority_frontier(self, candidates: Iterable[str]) -> tuple[list[str], int | None, list[str]]:
        """Keep the best priority window with independent failure-domain diversity.

        Replaces the exact-best-priority monoculture: instead of letting a
        one-point static score monopolize all traffic, every candidate within
        ``prio_window`` of the best band is eligible, then we trim to a
        failure-domain-diverse frontier so one broken model/gateway cannot take
        down the whole hot pool.

        Window and diversity bounds are operator policy, not quota evidence.
        """
        items = list(candidates)
        if not items:
            return [], None, []
        window = int(os.getenv("QUOTA_PRIORITY_WINDOW", "2"))
        minimum_domains = max(1, int(os.getenv("QUOTA_MIN_FAMILIES", "2")))
        maximum_domains = max(minimum_domains, int(os.getenv("QUOTA_MAX_FAMILIES", "4")))

        prioritized = sorted(
            ((self.candidate_priority(c), c) for c in items),
            key=lambda pc: (pc[0], pc[1]),
        )
        if not prioritized:
            return [], None, []
        best = prioritized[0][0]
        frontier = [c for p, c in prioritized if p <= best + window]
        if not frontier:
            frontier = [prioritized[0][1]]
        deferred = [c for p, c in prioritized if p > best + window]

        # Diversity trim: keep independent behavior failure domains, smallest
        # priority first, honoring the configured [minimum, maximum] bounds.
        chosen: list[str] = []
        seen_domains: set[str] = set()
        for c in frontier:
            domains = self.candidate_failure_domains(c)
            if domains & seen_domains:
                continue
            chosen.append(c)
            seen_domains |= domains
            if len(chosen) >= maximum_domains:
                break
        # Minimum bound: a fully exhausted hot band with < minimum domains falls
        # back to the next priorities within the window (capacity over diversity).
        for c in frontier:
            if len(chosen) >= minimum_domains:
                break
            if c not in chosen:
                chosen.append(c)
        return chosen, best, deferred

    def static_available(self, candidate: str) -> tuple[bool, str | None]:
        profile = self.lane_profiles.get(candidate) or {}
        expiration = profile.get("expiration_date")
        if expiration:
            try:
                exp = datetime.fromisoformat(str(expiration).replace("Z", "+00:00"))
                # Date-only expirations are considered valid through that calendar day UTC.
                if "T" not in str(expiration):
                    exp = exp.replace(hour=23, minute=59, second=59, tzinfo=ZoneInfo("UTC"))
                elif exp.tzinfo is None:
                    exp = exp.replace(tzinfo=ZoneInfo("UTC"))
                if datetime.now(ZoneInfo("UTC")) > exp:
                    return False, f"inventory expiration passed: {expiration}"
            except (TypeError, ValueError):
                pass
        return True, None

    def pools_for(self, keys: Iterable[str]) -> list[str]:
        out: list[str] = []
        for key in keys:
            for pool in self.model_pools.get(key, []):
                if pool not in out:
                    out.append(pool)
        return out

    def _cooldown_key(self, pool_id: str) -> str:
        return f"{self.prefix}:cooldown:{pool_id}"

    def _rolling_key(self, pool_id: str, rule: dict[str, Any]) -> str:
        return f"{self.prefix}:rolling:{pool_id}:{rule['metric']}:{int(rule['window_seconds'])}"

    @staticmethod
    def _calendar_bucket(rule: dict[str, Any], now: float) -> tuple[str, int]:
        tz = ZoneInfo(rule.get("timezone") or "UTC")
        dt = datetime.fromtimestamp(now, tz=tz)
        calendar = rule.get("calendar", "day")
        if calendar == "month":
            label = dt.strftime("%Y-%m")
            if dt.month == 12:
                end = dt.replace(year=dt.year + 1, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
            else:
                end = dt.replace(month=dt.month + 1, day=1, hour=0, minute=0, second=0, microsecond=0)
        else:
            label = dt.strftime("%Y-%m-%d")
            end = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        ttl = max(60, int(end.timestamp() - now) + 3600)
        return label, ttl

    def _calendar_key(self, pool_id: str, rule: dict[str, Any], now: float) -> tuple[str, int]:
        label, ttl = self._calendar_bucket(rule, now)
        key = f"{self.prefix}:calendar:{pool_id}:{rule['metric']}:{rule.get('calendar','day')}:{label}"
        return key, ttl

    def _anchor_key(self, pool_id: str, rule: dict[str, Any]) -> str:
        return f"{self.prefix}:anchor:{pool_id}:{rule['metric']}:{int(rule['window_seconds'])}"

    def _anchored_usage_key(self, pool_id: str, rule: dict[str, Any]) -> str:
        return f"{self.prefix}:anchored:{pool_id}:{rule['metric']}:{int(rule['window_seconds'])}"

    async def _anchored_usage(self, pool_id: str, rule: dict[str, Any], now: float) -> float:
        anchor_key = self._anchor_key(pool_id, rule)
        usage_key = self._anchored_usage_key(pool_id, rule)
        anchor, used = await self.redis.mget(anchor_key, usage_key)
        if anchor is None:
            return 0.0
        window = int(rule["window_seconds"])
        if now >= _float(anchor) + window:
            return 0.0
        return _float(used)

    async def _record_anchored(self, pool_id: str, rule: dict[str, Any], amount: float, now: float) -> None:
        anchor_key = self._anchor_key(pool_id, rule)
        usage_key = self._anchored_usage_key(pool_id, rule)
        window = int(rule["window_seconds"])
        anchor = _float(await self.redis.get(anchor_key), 0.0)
        ttl = window + 3600
        pipe = self.redis.pipeline(transaction=True)
        if anchor <= 0 or now >= anchor + window:
            pipe.set(anchor_key, f"{now:.6f}", ex=ttl)
            pipe.set(usage_key, f"{amount:.12g}", ex=ttl)
        else:
            pipe.incrbyfloat(usage_key, amount)
            pipe.expire(usage_key, ttl)
            pipe.expire(anchor_key, ttl)
        await pipe.execute()

    async def _rolling_usage(self, pool_id: str, rule: dict[str, Any], now: float) -> float:
        window = int(rule["window_seconds"])
        key = self._rolling_key(pool_id, rule)
        cutoff = now - window
        pipe = self.redis.pipeline(transaction=False)
        pipe.zremrangebyscore(key, "-inf", cutoff)
        pipe.zrange(key, 0, -1)
        _, members = await pipe.execute()
        total = 0.0
        for member in members or []:
            try:
                total += float(str(member).rsplit("|", 1)[1])
            except (IndexError, TypeError, ValueError):
                continue
        return total

    async def _calendar_usage(self, pool_id: str, rule: dict[str, Any], now: float) -> float:
        key, _ = self._calendar_key(pool_id, rule, now)
        return _float(await self.redis.get(key))

    async def _usage(self, pool_id: str, rule: dict[str, Any], now: float) -> float:
        if rule.get("window") == "calendar":
            return await self._calendar_usage(pool_id, rule, now)
        if rule.get("window") == "anchored":
            return await self._anchored_usage(pool_id, rule, now)
        return await self._rolling_usage(pool_id, rule, now)

    async def pool_available(self, pool_id: str) -> tuple[bool, str | None]:
        pool = self.pools.get(pool_id)
        if not pool:
            return True, None
        now = time.time()
        provider = pool_id.split(":", 1)[0]
        credential = str(pool.get("credential") or "unknown")
        cooldown = _float(await self.redis.get(self._cooldown_key(pool_id)))
        remaining_cooldown = max(0.0, cooldown - now)
        if _QUOTA_COOLDOWN is not None:
            _QUOTA_COOLDOWN.labels(provider, pool_id, credential).set(remaining_cooldown)
        if cooldown > now:
            return False, f"quota-domain cooldown until {int(cooldown)}"
        for rule in pool.get("limits", []):
            used = await self._usage(pool_id, rule, now)
            limit = _float(rule.get("limit"))
            if _QUOTA_USED is not None:
                _QUOTA_USED.labels(
                    provider, pool_id, credential, str(rule.get("metric") or "unknown"), _rule_window_label(rule)
                ).set(used)
            if limit > 0 and used >= limit:
                return False, f"{rule.get('metric')} {used:g}/{limit:g}"
        return True, None

    async def candidate_available(self, candidate: str) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        static_ok, static_reason = self.static_available(candidate)
        if not static_ok and static_reason:
            reasons.append(static_reason)
        for pool_id in self.pools_for([candidate]):
            ok, reason = await self.pool_available(pool_id)
            if not ok:
                reasons.append(f"{pool_id}: {reason}")
        return not reasons, reasons

    async def candidates_available_bulk(self, candidates: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Read quota availability in one pipeline, without reserving or resetting it.

        Rolling usage is a sorted set of ``event|amount`` members, NOT a string
        counter. Read only scores newer than the window cutoff; calendar and
        anchored counters remain strings. The admission path still prunes old
        rolling entries and reserves each actual request.

        Rule positions, rather than metric names, identify the readings: a pool
        can have requests/minute AND requests/day (and tokens/minute/day).
        This is an advisory snapshot, not an atomic quota reservation.
        """
        candidates = list(candidates)
        if not candidates:
            return {}
        now = time.time()
        lanes_by_candidate = {c: self.resolve_deployments(c) for c in candidates}
        credentials = sorted({self.lane_credentials[lane] for lanes in lanes_by_candidate.values()
                              for lane in lanes if lane in self.lane_credentials})
        health = await self.redis.mget([credential_hold_key(self.prefix, c) for c in credentials]) if credentials else []
        held_credentials = {c for c, held in zip(credentials, health, strict=True) if held}
        pool_ids = list(dict.fromkeys(
            pool_id
            for lanes in lanes_by_candidate.values()
            for lane in lanes
            for pool_id in self.model_pools.get(lane, [])
        ))
        # Exactly one descriptor per Redis reply, including both anchored GETs.
        read_plan: list[tuple[str, str, int | None]] = []
        raw: list[Any] = []
        if pool_ids:
            async with self.redis.pipeline(transaction=False) as pipe:
                for pool_id in pool_ids:
                    pipe.get(self._cooldown_key(pool_id))
                    read_plan.append(("cooldown", pool_id, None))
                    for index, rule in enumerate((self.pools.get(pool_id) or {}).get("limits", [])):
                        window = rule.get("window")
                        if window == "calendar":
                            key, _ = self._calendar_key(pool_id, rule, now)
                            pipe.get(key)
                            read_plan.append(("calendar", pool_id, index))
                        elif window == "anchored":
                            # Separate typed GETs, not a redundant MGET plus GET.
                            # MGET would silently report a wrong-type key as nil.
                            pipe.get(self._anchor_key(pool_id, rule))
                            read_plan.append(("anchor", pool_id, index))
                            pipe.get(self._anchored_usage_key(pool_id, rule))
                            read_plan.append(("anchored_used", pool_id, index))
                        else:
                            cutoff = now - int(rule["window_seconds"])
                            pipe.zrange(self._rolling_key(pool_id, rule), f"({cutoff}", "+inf", byscore=True)
                            read_plan.append(("rolling", pool_id, index))
                raw = await pipe.execute()

        pools_state: dict[str, dict[str, Any]] = {
            pid: {"cooldown": 0.0, "rules": {}, "anchors": {}} for pid in pool_ids
        }
        for (kind, pool_id, index), value in zip(read_plan, raw, strict=True):
            state = pools_state[pool_id]
            if kind == "cooldown":
                state["cooldown"] = _float(value)
            elif kind == "anchor":
                state["anchors"][index] = value
            elif kind == "anchored_used":
                rule = self.pools[pool_id]["limits"][index]
                anchor = state["anchors"].get(index)
                active = anchor is not None and now < _float(anchor) + int(rule["window_seconds"])
                state["rules"][index] = _float(value) if active else 0.0
            elif kind == "rolling":
                total = 0.0
                for member in value or []:
                    if isinstance(member, bytes):
                        member = member.decode("utf-8", errors="replace")
                    try:
                        total += float(str(member).rsplit("|", 1)[1])
                    except (IndexError, TypeError, ValueError):
                        # Same malformed-member policy as the admission reader.
                        continue
                state["rules"][index] = total
            else:
                state["rules"][index] = _float(value)

        pool_verdict: dict[str, tuple[bool, str | None, float]] = {}
        for pool_id, state in pools_state.items():
            pool = self.pools.get(pool_id) or {}
            provider = pool_id.split(":", 1)[0]
            credential = str(pool.get("credential") or "unknown")
            cooldown = state["cooldown"]
            if _QUOTA_COOLDOWN is not None:
                _QUOTA_COOLDOWN.labels(provider, pool_id, credential).set(max(0.0, cooldown - now))
            reasons: list[str] = []
            min_fraction = 1.0
            if cooldown > now:
                reasons.append(f"quota-domain cooldown until {int(cooldown)}")
                min_fraction = 0.0
            for index, rule in enumerate(pool.get("limits", [])):
                used = state["rules"].get(index, 0.0)
                limit = _float(rule.get("limit"))
                if _QUOTA_USED is not None:
                    _QUOTA_USED.labels(
                        provider, pool_id, credential, str(rule.get("metric") or "unknown"), _rule_window_label(rule)
                    ).set(used)
                if limit > 0:
                    min_fraction = min(min_fraction, 1.0 - min(1.0, used / limit))
                    if used >= limit:
                        reasons.append(f"{rule.get('metric')} {used:g}/{limit:g} ({_rule_window_label(rule)})")
            pool_verdict[pool_id] = (not reasons, "; ".join(reasons) if reasons else None, max(0.0, min_fraction))

        outcome: dict[str, dict[str, Any]] = {}
        for candidate in candidates:
            reasons: list[str] = []
            headroom: dict[str, float] = {}
            any_usable = False
            for lane in lanes_by_candidate[candidate]:
                static_ok, static_reason = self.static_available(lane)
                lane_pools = self.model_pools.get(lane, [])
                held = self.lane_credentials.get(lane) in held_credentials
                lane_ok = static_ok and not held and all(pool_verdict[pid][0] for pid in lane_pools)
                if held:
                    reasons.append(f"{lane}: credential requires operator review")
                if lane_ok:
                    any_usable = True
                elif static_reason:
                    reasons.append(f"{lane}: {static_reason}")
                for pid in lane_pools:
                    headroom[pid] = pool_verdict[pid][2]
                    if not pool_verdict[pid][0] and pool_verdict[pid][1]:
                        reasons.append(f"{pid}: {pool_verdict[pid][1]}")
            # Static expiration must also apply to lanes with no Redis pools.
            outcome[candidate] = {"available": any_usable, "reasons": reasons, "headroom": headroom}
        return outcome

    def headroom_signals(self, outcome: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Publish normalized quota headroom per candidate family (7.3).

        Quota stays a hard gate (availability). Headroom becomes an objective
        the performance/request-profile layers may use to prefer families with
        room to run. Fractions are (1 - used/limit) per rule, clamped to [0,1];
        per-pool value is the minimum across its rules. Family signal aggregates
        across its usable member pools.
        """
        signals: dict[str, dict[str, Any]] = {}
        for candidate, info in outcome.items():
            per_pool = info.get("headroom") or {}
            best_fraction = 0.0
            rpm = 0.0
            tpm = 0.0
            for pool_id, fraction in per_pool.items():
                if fraction <= 0:
                    continue
                best_fraction = max(best_fraction, fraction)
                pool = self.pools.get(pool_id) or {}
                for rule in pool.get("limits", []):
                    metric = str(rule.get("metric") or "")
                    limit = _float(rule.get("limit"))
                    span = max(_rule_span_seconds(rule), 1.0)
                    if metric == "requests":
                        rpm += limit * fraction * (60.0 / span)
                    elif metric in {"tokens", "input_tokens"}:
                        tpm += limit * fraction * (60.0 / span)
            signals[candidate] = {
                "remaining_fraction": round(min(1.0, best_fraction), 4),
                "sustainable_rpm": round(rpm, 2),
                "sustainable_tpm": round(tpm, 2),
                "reset_seconds": None,
            }
        return signals

    async def record(self, pool_id: str, metric: str, amount: float) -> None:
        if amount <= 0:
            return
        pool = self.pools.get(pool_id) or {}
        now = time.time()
        for rule in pool.get("limits", []):
            if rule.get("metric") != metric:
                continue
            if rule.get("window") == "calendar":
                key, ttl = self._calendar_key(pool_id, rule, now)
                pipe = self.redis.pipeline(transaction=False)
                pipe.incrbyfloat(key, amount)
                pipe.expire(key, ttl)
                await pipe.execute()
            elif rule.get("window") == "anchored":
                await self._record_anchored(pool_id, rule, amount, now)
            else:
                key = self._rolling_key(pool_id, rule)
                member = f"{time.time_ns()}:{uuid.uuid4().hex}|{amount:.12g}"
                ttl = int(rule["window_seconds"]) + 3600
                pipe = self.redis.pipeline(transaction=False)
                pipe.zadd(key, {member: now})
                pipe.expire(key, ttl)
                await pipe.execute()

    async def record_for_keys(self, keys: Iterable[str], metric: str, amount: float) -> None:
        for pool_id in self.pools_for(keys):
            await self.record(pool_id, metric, amount)

    async def reserve_request(self, keys: Iterable[str], amount: float = 1.0) -> tuple[bool, str | None]:
        """Compatibility entry point; physical hooks also reserve token/in-flight capacity."""
        from plugins.quota_admission import admit, release
        ok, reason, receipt = await admit(self, list(keys), {"requests": amount})
        if receipt:
            await release(self, receipt)
        return ok, reason

    async def _release_if_owned(self, key: str, token: str) -> None:
        """Release an admission lock only if we still own it (compare-and-delete)."""
        try:
            await self.redis.eval(
                "if redis.call('get', KEYS[1]) == ARGV[1] "
                "then return redis.call('del', KEYS[1]) else return 0 end",
                1, key, token,
            )
        except Exception:
            pass  # TTL will clear a stray lock; admission is best-effort

    def _cooldown_seconds_for_pool(self, pool: dict[str, Any], exception: BaseException) -> int:
        headers = {str(k).lower(): v for k, v in _headers_from_exception(exception).items()}
        resets: list[int] = []
        for spec in pool.get("runtime_reset_headers", []) or []:
            remaining = headers.get(str(spec.get("remaining") or "").lower())
            try:
                if remaining is None or float(remaining) > 0:
                    continue
            except (TypeError, ValueError):
                continue
            seconds = _duration_seconds(headers.get(str(spec.get("reset") or "").lower()))
            if seconds is not None:
                resets.append(seconds)
        retry = retry_after_seconds(exception)
        if failure_class(exception) == "daily_quota":
            # A generic token/minute reset is not evidence for a daily reset.
            # Explicit Retry-After or a daily request reset is preferable to our
            # conservative 24h backoff. The fallback is NOT a claimed reset time.
            daily_resets = []
            for spec in pool.get("runtime_reset_headers", []) or []:
                if "requests" in str(spec.get("remaining", "")):
                    try:
                        exhausted = float(headers.get(str(spec.get("remaining")).lower(), 1)) <= 0
                    except (TypeError, ValueError):
                        exhausted = False
                    if exhausted:
                        value = _duration_seconds(headers.get(str(spec.get("reset", "")).lower()))
                        if value is not None:
                            daily_resets.append(value)
            if retry is not None or daily_resets:
                return max([retry or 1, *daily_resets])
            for rule in pool.get("limits", []):
                if rule.get("window") == "calendar" and rule.get("calendar") == "day":
                    _, ttl = self._calendar_bucket(rule, time.time())
                    return max(1, ttl - 3600 + 1)
            return 86400
        return max([retry or 60, *resets])

    async def set_quota_domain_cooldown_for_keys(self, keys: Iterable[str], exception: BaseException) -> None:
        now = time.time()
        for pool_id in self.pools_for(keys):
            pool = self.pools.get(pool_id) or {}
            if not pool.get("share_429"):
                continue
            seconds = self._cooldown_seconds_for_pool(pool, exception)
            until = now + seconds
            # Atomic maximum across workers. A subsequent short throttle may
            # extend a hold but cannot shorten an existing daily quota hold.
            await self.redis.eval(
                "local old=tonumber(redis.call('get',KEYS[1])) or 0; "
                "local value=math.max(old,tonumber(ARGV[1])); "
                "redis.call('set',KEYS[1],tostring(value),'EX',math.max(1,math.ceil(value-tonumber(ARGV[2]))+5)); return tostring(value)",
                1, self._cooldown_key(pool_id), str(until), str(now),
            )

    def pricing_for_keys(self, keys: Iterable[str]) -> dict[str, Any]:
        for key in keys:
            if key in self.model_pricing:
                return self.model_pricing[key]
        return {}


_initial_backend = QuotaBackend()


def backend():
    from plugins.gateway_revision import current
    snapshot = current()
    return snapshot.quota_backend if snapshot else _initial_backend


@lru_cache(maxsize=8)
def accounting_backend(revision):
    if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{64}', revision):
        raise ValueError('Invalid accounting gateway revision')
    from gateway_runtime import documents, revision_path
    root = Path(os.getenv('GATEWAY_RUNTIME_DIR', '/gateway'))
    _, config = documents(revision_path(root, revision))
    return QuotaBackend(config=config, redis=_initial_backend.redis, publish_metrics=False)


class ProviderQuotaGuard:
    async def run(self, context: Any) -> Any:
        original = list(context.candidate_models)
        try:
            outcome = await backend().candidates_available_bulk(original)
            quota_available = [c for c in original if outcome.get(c, {}).get("available", False)]
            removed_quota = {
                c: outcome[c]["reasons"] for c in outcome if not outcome[c].get("available", False)
            }

            # Auto Router list pools are random pools. Enforce the intended burn order here:
            # first remove exhausted credentials, then expose only the best priority window
            # that still has capacity, with failure-domain diversity. Lower capability tiers
            # are already present in the candidate list as higher-numbered degradation bands.
            allowed, selected_priority, deferred = backend().priority_frontier(quota_available)
            context.candidate_models = allowed
            context.signals["provider-quota-guard"] = {
                "allowed": allowed,
                "selected_priority": selected_priority,
                "priority_window": int(os.getenv("QUOTA_PRIORITY_WINDOW", "2")),
                "quota_available": quota_available,
                "removed_quota": removed_quota,
                "deferred_priority": deferred,
            }
            context.signals["quota"] = backend().headroom_signals(outcome)
            return context
        except Exception as exc:
            # Fail-open is classified (7.4): only Redis/telemetry unavailability may
            # fail open — and only when the operator configured fail_open. A contract,
            # privacy, policy, or evaluation bug must fail closed and surface. The
            # static priority frontier is still enforced without Redis so an outage
            # does not randomize across expensive/last-resort bands.
            if not (backend().fail_open and _is_connection_error(exc)):
                raise
            allowed, selected_priority, deferred = backend().priority_frontier(original)
            context.candidate_models = allowed
            context.signals["provider-quota-guard"] = {
                "fail_open": True,
                "error": f"{type(exc).__name__}: {exc}",
                "allowed": allowed,
                "selected_priority": selected_priority,
                "deferred_priority": deferred,
            }
            return context


def _metadata_envelopes(data: dict[str, Any]) -> list[dict[str, Any]]:
    litellm_params = data.get("litellm_params")
    values = [
        data.get("metadata"),
        data.get("litellm_metadata"),
        litellm_params.get("metadata") if isinstance(litellm_params, dict) else None,
    ]
    return [value for value in values if isinstance(value, dict)]


def _receipt(data):
    for metadata in _metadata_envelopes(data):
        if isinstance(metadata.get("_provider_admission"), dict):
            return metadata["_provider_admission"]
    return None


_SETTLE_RECEIPT = r'''
local spec=cjson.decode(ARGV[1])
local now=tonumber(ARGV[2])
local receipt=ARGV[3]
for _,item in ipairs(spec.types) do
    local actual=redis.call('TYPE',KEYS[item[1]])
    if type(actual)=='table' then actual=actual.ok end
    if actual~='none' and actual~=item[2] then
        return redis.error_reply('invalid settlement key type')
    end
end
if redis.call('EXISTS',KEYS[spec.settled])==1 then return 0 end
for _,index in ipairs(spec.numeric) do
    local value=redis.call('GET',KEYS[index])
    if value and not tonumber(value) then
        return redis.error_reply('invalid numeric settlement value')
    end
end
for index,row in ipairs(spec.records) do
    local amount=tonumber(row.amount)
    if row.kind=='rolling' then
        redis.call('ZADD',KEYS[row.k],now,receipt..':'..index..'|'..row.amount)
        redis.call('EXPIRE',KEYS[row.k],row.ttl)
    elseif row.kind=='anchored' then
        local anchor=tonumber(redis.call('GET',KEYS[row.a])) or 0
        if anchor<=0 or now>=anchor+row.seconds then
            redis.call('SET',KEYS[row.a],tostring(now),'EX',row.ttl)
            redis.call('SET',KEYS[row.k],row.amount,'EX',row.ttl)
        else
            redis.call('INCRBYFLOAT',KEYS[row.k],amount)
            redis.call('EXPIRE',KEYS[row.k],row.ttl)
            redis.call('EXPIRE',KEYS[row.a],row.ttl)
        end
    else
        redis.call('INCRBYFLOAT',KEYS[row.k],amount)
        redis.call('EXPIRE',KEYS[row.k],row.ttl)
    end
end
for _,row in ipairs(spec.release) do
    redis.call('ZREM',KEYS[row.k],row.member)
end
redis.call('SET',KEYS[spec.settled],'1','EX',spec.ttl)
return 1
'''


def _settlement_plan(
    receipt: dict[str, Any], keys: Iterable[str], amounts: dict[str, float]
) -> tuple[list[str], dict[str, Any]]:
    quota = accounting_backend(receipt['gateway_revision']) if receipt.get('gateway_revision') else backend()
    receipt_id = str(receipt.get("id") or "")
    if not receipt_id:
        raise ValueError("Provider admission receipt is missing its id")
    event_at = _float(receipt.get("accounting_created_at"), time.time())
    redis_keys: list[str] = []
    key_types: dict[int, str] = {}

    def key(name: str, kind: str) -> int:
        if name not in redis_keys:
            redis_keys.append(name)
        index = redis_keys.index(name) + 1
        previous = key_types.get(index)
        if previous is not None and previous != kind:
            raise ValueError("Settlement keys have incompatible Redis types")
        key_types[index] = kind
        return index

    settled_ttl = max(3600, min(40 * 86400, int(os.getenv("PROVIDER_SETTLEMENT_TTL_SECONDS", "2764800"))))
    spec: dict[str, Any] = {
        "settled": key(quota.prefix + ":settled:" + receipt_id, "string"),
        "ttl": settled_ttl,
        "event_at": event_at,
        "records": [],
        "release": [],
        "numeric": [],
    }
    for pool_id in quota.pools_for(keys):
        pool = quota.pools.get(pool_id) or {}
        for rule in pool.get("limits", []):
            metric = str(rule.get("metric") or "")
            amount = _float(amounts.get(metric))
            if amount <= 0:
                continue
            if not math.isfinite(amount):
                raise ValueError("Settlement amount must be finite")
            configured_kind = str(rule.get("window") or "rolling")
            kind = configured_kind if configured_kind in {"calendar", "anchored"} else "rolling"
            row: dict[str, Any] = {"kind": kind, "amount": f"{amount:.12g}"}
            if kind == "calendar":
                name, ttl = quota._calendar_key(pool_id, rule, event_at)
                row.update(k=key(name, "string"), ttl=ttl)
                spec["numeric"].append(row["k"])
            elif kind == "anchored":
                ttl = int(rule["window_seconds"]) + 3600
                row.update(
                    k=key(quota._anchored_usage_key(pool_id, rule), "string"),
                    a=key(quota._anchor_key(pool_id, rule), "string"),
                    seconds=int(rule["window_seconds"]),
                    ttl=ttl,
                )
                spec["numeric"].extend((row["k"], row["a"]))
            else:
                ttl = int(rule["window_seconds"]) + 3600
                row.update(k=key(quota._rolling_key(pool_id, rule), "zset"), ttl=ttl)
            spec["records"].append(row)
            spec["ttl"] = max(spec["ttl"], row["ttl"])
    for pending_key, member in receipt.get("pending", []) or []:
        spec["release"].append({"k": key(str(pending_key), "zset"), "member": str(member)})
    spec["types"] = [[index, kind] for index, kind in key_types.items()]
    return redis_keys, spec


async def _settle_receipt(
    receipt: dict[str, Any] | None,
    keys: Iterable[str],
    amounts: dict[str, float],
) -> bool:
    if not receipt:
        # Compatibility for responses whose request began before receipts were
        # deployed. These cannot release a reservation or be deduplicated.
        for metric, amount in amounts.items():
            if metric != "requests" and amount > 0:
                await backend().record_for_keys(keys, metric, amount)
        return True
    redis_keys, spec = _settlement_plan(receipt, keys, amounts)
    result = await backend().redis.eval(
        _SETTLE_RECEIPT,
        len(redis_keys),
        *redis_keys,
        json.dumps(spec, separators=(",", ":"), allow_nan=False),
        str(spec["event_at"]),
        str(receipt["id"]),
    )
    return bool(result)


def _accounting_spool_dir() -> Path:
    configured = os.getenv("PROVIDER_ACCOUNTING_SPOOL_DIRECTORY")
    if configured:
        return Path(configured)
    return Path(os.getenv("PROVIDER_ERROR_DIRECTORY", "/app/provider-errors")) / "accounting-spool"


def _spool_path(receipt_id: str) -> Path:
    digest = hashlib.sha256(receipt_id.encode()).hexdigest()
    return _accounting_spool_dir() / f"{digest}.json"


def _spool_files(directory: Path) -> list[Path]:
    # os.replace() is the commit point. Hidden temporary files may be partial
    # writes from another worker or a crashed process and are never replayable.
    return list(directory.glob("*.json"))


def _refresh_spool_metrics() -> None:
    if _ACCOUNTING_PENDING is None and _ACCOUNTING_LAG is None:
        return
    directory = _accounting_spool_dir()
    try:
        paths = _spool_files(directory)
    except Exception:
        return
    modified: list[float] = []
    for path in paths:
        try:
            modified.append(path.stat().st_mtime)
        except FileNotFoundError:
            # Normal settlement may acknowledge an entry while metrics scan it.
            continue
        except OSError:
            return
    oldest = min(modified, default=time.time())
    if _ACCOUNTING_PENDING is not None:
        _ACCOUNTING_PENDING.set(len(modified))
    if _ACCOUNTING_LAG is not None:
        _ACCOUNTING_LAG.set(max(0.0, time.time() - oldest) if modified else 0.0)


def _spool_payload(
    receipt: dict[str, Any], keys: list[str], amounts: dict[str, float]
) -> dict[str, Any]:
    receipt_id = str(receipt.get("id") or "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", receipt_id):
        raise ValueError("Invalid provider settlement receipt id")
    pending = receipt.get("pending") or []
    if not isinstance(pending, list) or len(pending) > 512:
        raise ValueError("Invalid provider settlement reservations")
    normalized_pending: list[list[str]] = []
    for item in pending:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Invalid provider settlement reservation")
        redis_key, member = str(item[0]), str(item[1])
        if not redis_key.startswith(backend().prefix + ":") or len(redis_key) > 1024 or len(member) > 512:
            raise ValueError("Provider settlement reservation is outside its quota namespace")
        normalized_pending.append([redis_key, member])
    normalized_amounts: dict[str, float] = {}
    for metric, amount in amounts.items():
        metric_name = str(metric)
        if not metric_name or len(metric_name) > 100:
            raise ValueError("Invalid provider settlement metric")
        value = float(amount)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Provider settlement amount must be finite and nonnegative")
        normalized_amounts[metric_name] = value
    if len(keys) > 128 or any(not isinstance(key, str) or not key or len(key) > 1024 for key in keys):
        raise ValueError("Invalid provider settlement quota keys")
    normalized_keys = list(keys)
    created_at = _float(receipt.get("accounting_created_at"), time.time())
    if not math.isfinite(created_at) or created_at <= 0:
        raise ValueError("Invalid provider settlement timestamp")
    return {
        "version": 1,
        "created_at": created_at,
        "receipt": {
            "id": receipt_id,
            "pending": normalized_pending,
            "estimates": receipt.get("estimates") if isinstance(receipt.get("estimates"), dict) else {},
            "accounting_created_at": created_at,
            "gateway_revision": receipt.get('gateway_revision') or (
                current_revision().revision if current_revision() else None),
        },
        "keys": normalized_keys,
        "amounts": normalized_amounts,
    }


def _write_spool(payload: dict[str, Any]) -> Path:
    directory = _accounting_spool_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = _spool_path(payload["receipt"]["id"])
    maximum = max(1, min(100_000, int(os.getenv("PROVIDER_ACCOUNTING_SPOOL_MAX_FILES", "10000"))))
    if not path.exists() and len(_spool_files(directory)) >= maximum:
        raise RuntimeError("Provider accounting spool capacity exhausted")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(encoded) > 262_144:
        raise ValueError("Provider settlement payload exceeds spool limit")
    descriptor, temporary = tempfile.mkstemp(prefix=".accounting-", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        try:
            directory_fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
        _refresh_spool_metrics()
        return path
    finally:
        Path(temporary).unlink(missing_ok=True)


def _read_spool(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) > 262_144:
        raise ValueError("Provider settlement spool entry exceeds size limit")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("Invalid provider settlement spool version")
    receipt = payload.get("receipt")
    keys = payload.get("keys")
    amounts = payload.get("amounts")
    if not isinstance(receipt, dict) or not isinstance(keys, list) or not isinstance(amounts, dict):
        raise ValueError("Invalid provider settlement spool shape")
    # Re-normalization validates receipt namespace, identifiers, and numbers.
    return _spool_payload(receipt, keys, amounts)


def _acknowledge_spool(receipt_id: str) -> None:
    _spool_path(receipt_id).unlink(missing_ok=True)
    _refresh_spool_metrics()


def _acknowledge_spool_path(path: Path) -> None:
    path.unlink(missing_ok=True)
    _refresh_spool_metrics()


async def _durable_settle_receipt(
    receipt: dict[str, Any] | None,
    keys: list[str],
    amounts: dict[str, float],
) -> bool:
    if not receipt:
        return await _settle_receipt(receipt, keys, amounts)
    payload = _spool_payload(receipt, keys, amounts)
    await asyncio.to_thread(_write_spool, payload)
    result = await _settle_receipt(payload["receipt"], payload["keys"], payload["amounts"])
    await asyncio.to_thread(_acknowledge_spool, str(receipt["id"]))
    return result


_spool_replay_task: asyncio.Task | None = None


def _ensure_spool_replay() -> None:
    global _spool_replay_task
    if _spool_replay_task is not None and not _spool_replay_task.done():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return

    async def replay() -> None:
        delay = 1.0
        while True:
            directory = _accounting_spool_dir()
            try:
                paths = await asyncio.to_thread(lambda: sorted(_spool_files(directory))[:128])
                await asyncio.to_thread(_refresh_spool_metrics)
            except OSError as exc:
                log.error("Provider quota accounting spool unavailable: %s", type(exc).__name__)
                return
            if not paths:
                return
            progressed = False
            connection_blocked = False
            for path in paths:
                try:
                    payload = await asyncio.to_thread(_read_spool, path)
                    receipt = payload["receipt"]
                    await _settle_receipt(receipt, payload["keys"], payload["amounts"])
                    await asyncio.to_thread(_acknowledge_spool_path, path)
                    progressed = True
                    log.info("Replayed durable provider quota accounting for receipt %s", receipt["id"])
                except asyncio.CancelledError:
                    raise
                except FileNotFoundError:
                    # The normal completion path settled and acknowledged this
                    # committed entry after replay listed it. Idempotent Redis
                    # receipts make either winner safe; the missing file is done.
                    progressed = True
                    continue
                except Exception as exc:
                    if _is_connection_error(exc):
                        connection_blocked = True
                        log.warning("Provider quota accounting replay delayed: %s", type(exc).__name__)
                        break
                    log.error("Provider quota accounting spool entry blocked (%s): %s", path.name, type(exc).__name__)
            if connection_blocked or not progressed:
                await asyncio.sleep(delay)
                delay = min(60.0, delay * 2)
            else:
                delay = 1.0

    _spool_replay_task = loop.create_task(replay())


def _mark_usage_unknown(response: Any) -> None:
    if isinstance(response, dict):
        response["_applypilot_usage_unknown"] = True
        return
    try:
        setattr(response, "_applypilot_usage_unknown", True)
    except Exception:
        pass


def _success_amounts(response: Any, receipt: dict[str, Any] | None, keys: list[str]) -> dict[str, float]:
    usage = _obj_get(response, "usage", {}) or {}
    if _obj_get(response, "_applypilot_usage_unknown", False):
        estimates = (receipt or {}).get("estimates") or {}
        return {str(metric): _float(amount) for metric, amount in estimates.items()
                if metric != "requests" and _float(amount) > 0}

    anthropic_cached = _float(_obj_get(usage, "cache_read_input_tokens", 0))
    anthropic_created = _float(_obj_get(usage, "cache_creation_input_tokens", 0))
    prompt = _float(
        _obj_get(usage, "prompt_tokens", None),
        _float(_obj_get(usage, "input_tokens", 0)) + anthropic_cached + anthropic_created,
    )
    completion = _float(
        _obj_get(usage, "completion_tokens", None),
        _float(_obj_get(usage, "output_tokens", 0)),
    )
    total = _float(_obj_get(usage, "total_tokens", None), prompt + completion)
    if total <= 0 and prompt + completion > 0:
        total = prompt + completion

    known = any(_obj_get(usage, field, None) is not None for field in (
        "total_tokens", "prompt_tokens", "completion_tokens", "input_tokens", "output_tokens",
    ))
    if not known:
        _mark_usage_unknown(response)
        estimates = (receipt or {}).get("estimates") or {}
        return {str(metric): _float(amount) for metric, amount in estimates.items()
                if metric != "requests" and _float(amount) > 0}

    amounts = {
        "tokens": total,
        "input_tokens": prompt,
        "output_tokens": completion,
    }
    details = _obj_get(usage, "prompt_tokens_details", {}) or {}
    cached = _float(_obj_get(details, "cached_tokens", None), anthropic_cached)
    uncached = max(0.0, prompt - cached)
    pricing = backend().pricing_for_keys(keys)
    if pricing:
        neurons = (
            uncached * _float(pricing.get("input_neurons_per_m_tokens"))
            + cached * _float(pricing.get("cached_input_neurons_per_m_tokens"))
            + completion * _float(pricing.get("output_neurons_per_m_tokens"))
        ) / 1_000_000.0
        usd = (
            prompt * _float(pricing.get("input_usd_per_m_tokens"))
            + completion * _float(pricing.get("output_usd_per_m_tokens"))
        ) / 1_000_000.0
        amounts.update(neurons=neurons, usd=usd)
    return {metric: amount for metric, amount in amounts.items() if amount > 0}


class ProviderQuotaCallback(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        _refresh_spool_metrics()
        _ensure_spool_replay()

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, Any], call_type: str) -> None:
        _ensure_spool_replay()
        # Re-check at the actual deployment boundary. Routing plugins run once per logical
        # request, while LiteLLM fallbacks can dispatch later lanes without re-running the
        # plugin. This hook prevents a fallback from slipping into an already exhausted pool.
        keys = _attempt_keys(kwargs)
        try:
            credentials = { backend().lane_credentials[k] for k in keys if k in backend().lane_credentials }
            for credential in credentials:
                if await backend().redis.get(credential_hold_key(backend().prefix, credential)):
                    exc = RateLimitError(message="physical credential is quarantined; operator review required",
                                         model=keys[0], llm_provider="provider_credential_guard")
                    setattr(exc, "_provider_quota_guard_local", True)
                    raise exc
            for candidate in keys:
                ok, reason = backend().static_available(candidate)
                if not ok:
                    exc = RateLimitError(
                        message=f"provider inventory guard blocked {candidate}: {reason}",
                        model=candidate,
                        llm_provider="provider_quota_guard",
                    )
                    setattr(exc, "_provider_quota_guard_local", True)
                    raise exc
            # One atomic Redis script checks every overlapping pool and
            # reserves request, token and concurrency budgets before dispatch.
            # Different pool sets cannot bypass a shared account/model limit.
            metadata = kwargs.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
                kwargs["metadata"] = metadata
            llp_meta = (kwargs.get("litellm_params") or {}).get("metadata") or {}
            from plugins.quota_admission import admit, estimates
            workload = metadata.get("applypilot_workload", llp_meta.get("applypilot_workload", "background"))
            ok, reason, receipt = await admit(backend(), keys, estimates(kwargs), workload=workload)
            if receipt:
                metadata["_provider_admission"] = receipt
                # LiteLLM adapters vary in which metadata envelope they retain.
                llp = kwargs.get("litellm_params")
                if isinstance(llp, dict):
                    llp.setdefault("metadata", {})["_provider_admission"] = receipt
                if isinstance(kwargs.get("litellm_metadata"), dict):
                    kwargs["litellm_metadata"]["_provider_admission"] = receipt
            if not ok:
                exc = RateLimitError(
                    message=f"provider quota guard blocked admission: {reason}",
                    model=keys[0] if keys else "quota-guard",
                    llm_provider="provider_quota_guard",
                )
                setattr(exc, "_provider_quota_guard_local", True)
                raise exc
        except RateLimitError:
            raise
        except Exception as exc:
            # Match the router plugin: only a configured connection/timeout
            # failure may fail open, never a type/contract/evaluation error.
            if not (backend().fail_open and _is_connection_error(exc)):
                raise

    async def async_post_call_success_deployment_hook(
        self,
        request_data: dict[str, Any],
        response: Any,
        call_type: str,
    ) -> None:
        _ensure_spool_replay()
        receipt = _receipt(request_data)
        keys = _attempt_keys(request_data)
        amounts = _success_amounts(response, receipt, keys)
        try:
            await _durable_settle_receipt(receipt, keys, amounts)
        except Exception as exc:
            if receipt and _is_connection_error(exc):
                log.warning(
                    "Provider quota accounting delayed for receipt %s: %s",
                    receipt.get("id"), type(exc).__name__,
                )
                _ensure_spool_replay()
                return
            if receipt:
                raise
            if not backend().fail_open:
                raise
            log.warning("Provider quota accounting skipped after %s", type(exc).__name__)

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: dict[str, Any],
        exception: BaseException,
        call_type: str,
        fallback_depth: int | None = None,
    ) -> None:
        _ensure_spool_replay()
        if (getattr(exception, "_provider_quota_guard_local", False)
                or getattr(exception, "_runtime_guard_local", False)) and not _receipt(request_data):
            return
        receipt = _receipt(request_data)
        received = getattr(exception, "_applypilot_received_response", None)
        if receipt and received is not None:
            await self.async_post_call_success_deployment_hook(request_data, received, call_type)
        elif receipt:
            # Definitive pre-generation rejection costs no completion tokens.
            # Ambiguous transport/timeouts may have generated a billable reply.
            message = str(exception).lower()
            from plugins.runtime_policy import failed_before_transmission
            definitely_not_sent = failed_before_transmission(exception) or any(marker in message for marker in (
                "general socks server failure", "proxy server could not connect", "connection refused",
                "name or service not known", "temporary failure in name resolution", "network is unreachable",
                "all connection attempts failed", "connect timeout"))
            amounts: dict[str, float] = {}
            if not definitely_not_sent and _status_code(exception) not in {400, 401, 403, 404, 429}:
                for metric, amount in receipt.get("estimates", {}).items():
                    if metric != "requests":
                        value = _float(amount)
                        if value > 0:
                            amounts[str(metric)] = value
            keys = _attempt_keys(request_data)
            try:
                await _durable_settle_receipt(receipt, keys, amounts)
            except Exception as exc:
                if _is_connection_error(exc):
                    log.warning(
                        "Provider quota failure accounting delayed for receipt %s: %s",
                        receipt.get("id"), type(exc).__name__,
                    )
                    _ensure_spool_replay()
                elif receipt or not backend().fail_open:
                    raise
                else:
                    log.warning("Provider quota failure accounting skipped after %s", type(exc).__name__)
        classification = failure_class(exception)
        if classification in {
            "input_limit", "request_configuration", "capability_mismatch", "invalid_output", "client_access",
        }:
            # Request/adapter defects still settle their receipt above, but they
            # are not evidence of exhausted quota, unhealthy credentials, or a
            # provider outage. An explicit client restriction is route evidence,
            # not a reason to quarantine/rotate an account or its egress.
            return
        event, action = classify_failure(exception)
        if action == EgressAction.HOLD_CREDENTIAL:
            # Public family names can contain many keys. Quarantine ONLY the
            # positively resolved physical credential; never expand the family.
            keys = _attempt_keys(request_data)
            credentials = {backend().lane_credentials[k] for k in keys if k in backend().lane_credentials}
            if len(credentials) == 1:
                evidence = getattr(exception, "_applypilot_evidence_id", None)
                if evidence:
                    await backend().redis.set(credential_hold_key(backend().prefix, next(iter(credentials))) + ":evidence",
                                             evidence, ex=3 * 86400)
                account = event in {EgressEvent.ACCOUNT_ENFORCEMENT, EgressEvent.ACCOUNT_ACCESS}
                if account:
                    # Account enforcement stays held until the operator explicitly
                    # repairs/unholds it. No timed rotation/retry through other exits.
                    await backend().redis.set(credential_hold_key(backend().prefix, next(iter(credentials))),
                                             event.value)
                else:
                    ttl = max(60, int(os.getenv("PROVIDER_CREDENTIAL_HOLD_SECONDS", "1800")))
                    await backend().redis.set(credential_hold_key(backend().prefix, next(iter(credentials))),
                                             event.value, ex=ttl)
            return
        if not _is_rate_limit(exception):
            return
        try:
            await backend().set_quota_domain_cooldown_for_keys(
                _attempt_keys(request_data),
                exception,
            )
        except Exception:
            if not backend().fail_open:
                raise


    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        # The SDK returns streaming wrappers before the deployment-success hook.
        # Only its completed-stream event may settle a receipt, never each chunk.
        if kwargs.get("stream") and _receipt(kwargs):
            response = kwargs.get("async_complete_streaming_response")
            if response is None:
                response = kwargs.get("complete_streaming_response")
            if response is not None:
                await self.async_post_call_success_deployment_hook(kwargs, response, kwargs.get("call_type", "acompletion"))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        """Observe native LiteLLM failures without intercepting Router execution."""
        error = kwargs.get("exception")
        if isinstance(error, BaseException):
            await self.async_post_call_failure_deployment_hook(
                kwargs, error, kwargs.get("call_type", "acompletion"))


provider_quota_guard = ProviderQuotaGuard()
provider_quota_callback = ProviderQuotaCallback()
