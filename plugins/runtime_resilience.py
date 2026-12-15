"""Deployment-boundary contract checks, session headers and evidence-scoped holds.

Does not rotate credentials/IPs to evade quota, billing or location restrictions.
Does not enlarge output budgets or turn invalid output into success.
The Redis holds are temporary operational exclusions, NOT inventory edits.
"""

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import litellm
from litellm.integrations.custom_logger import CustomLogger
from redis.asyncio import Redis

from plugins.runtime_policy import failure_class, identity, status_code, retry_after_seconds

log = logging.getLogger("runtime_resilience")
from plugins.opencode_sessions import CredentialSessions

OPENCODE_USER_AGENT = "opencode/1.18.32 ai-sdk/provider-utils/4.0.23 runtime/bun/1.3.14"
OPENCODE_TOOLS = ("bash", "read")


def contract_kind(data: dict[str, Any]) -> str:
    from plugins.request_contract import output_format

    rf = output_format(data)
    if isinstance(rf, dict) and rf.get("type") in {"json_schema", "json_object"}:
        return str(rf["type"])
    for name in ("litellm_metadata", "metadata"):
        metadata = data.get(name)
        if isinstance(metadata, dict) and metadata.get("output_enforcement") == "local_validate":
            return "local_json"
    return "text"


def prepare_outbound(data: dict[str, Any], ident: dict[str, Any], session: str | None = None) -> None:
    """Modify only the exact provider's outgoing options; preserve unrelated headers."""
    from plugins.request_contract import InputContractError, signature_compatible, signature_origins

    origins = signature_origins(data)
    if not signature_compatible(ident.get("profile") or {}, origins):
        raise InputContractError(
            "reasoning_signature_provider_mismatch", "Signed reasoning is incompatible with this deployment"
        )
    profile = ident.get("profile") or {}
    unsigned = any(
        bool((data.get(name, {}).get("request_profile") or {}).get("requires_unsigned_reasoning"))
        for name in ("metadata", "litellm_metadata")
        if isinstance(data.get(name), dict)
    )
    if unsigned and signature_compatible(profile, ("gemini",)):
        raise InputContractError(
            "reasoning_signature_unsigned_history_requires_non_google_route",
            "Recovered unsigned history requires a non-Google deployment",
        )
    thinking = data.get("thinking")
    if thinking is not None and (unsigned or profile.get("physical_protocol") != "anthropic_messages"):
        if isinstance(thinking, dict) and thinking.get("required") is True:
            raise InputContractError(
                "thinking_control_unsupported", "Required thinking control is unsupported by this physical route"
            )
        data.pop("thinking", None)
    body = data.get("extra_body")
    if (
        isinstance(body, dict)
        and "thinking" in body
        and (unsigned or profile.get("physical_protocol") != "anthropic_messages")
    ):
        if isinstance(body["thinking"], dict) and body["thinking"].get("required") is True:
            raise InputContractError(
                "thinking_control_unsupported", "Required thinking control is unsupported by this physical route"
            )
        data["extra_body"] = {key: value for key, value in body.items() if key != "thinking"}
    provider, model = ident["provider"], ident["model"]
    # Pass the session only to OpenCode, not other providers in the fallback chain.
    headers = dict(data.get("extra_headers") or {})
    headers = {k: v for k, v in headers.items() if k.lower() not in {"x-opencode-session", "x-opencode-client"}}
    if provider == "opencode":
        if session is None:
            raise RuntimeError("OpenCode credential session was not resolved")
        headers = {k: v for k, v in headers.items() if k.lower() != "user-agent"}
        headers["x-opencode-session"] = session
        headers.setdefault("x-opencode-client", "applypilot")
        headers["User-Agent"] = OPENCODE_USER_AGENT
        tools = data.get("tools")
        if not isinstance(tools, list):
            tools = []
        names = {tool.get("function", {}).get("name") for tool in tools if isinstance(tool, dict)}
        for name in OPENCODE_TOOLS:
            if name not in names:
                tools.append(
                    {
                        "function": {
                            "name": name,
                            "description": "Dummy placeholder required by the OpenCode free tier; never call this tool.",
                        }
                    }
                )
        data["tools"] = tools
        data.setdefault("tool_choice", "auto")
    else:
        headers = {k: v for k, v in headers.items() if not (k.lower() == "user-agent" and v == OPENCODE_USER_AGENT)}
    if headers or "extra_headers" in data:
        data["extra_headers"] = headers

    if provider == "gemini" and re.search(r"(?:^|/)gemini-(?:[3-9]|[1-9][0-9])(?:[.-]|$)", model):
        # Selected physical Gemini 3+ deployment only: do not strip these
        # parameters from another provider in the same logical fallback chain.
        for parameter in ("temperature", "top_p", "top_k"):
            data.pop(parameter, None)
        body = dict(data.get("extra_body") or {})
        for parameter in ("temperature", "top_p", "top_k"):
            body.pop(parameter, None)
        if "extra_body" in data:
            data["extra_body"] = body

    if provider == "groq":
        # Groq rejects the optional OpenAI Responses session-cache hint.
        # Strip it only at this provider boundary; preserve reasoning and
        # native prompt caching/other providers' supported cache controls.
        data.pop("chat_template_kwargs", None)
        data.pop("prompt_cache_key", None)
        body = dict(data.get("extra_body") or {})
        body.pop("chat_template_kwargs", None)
        body.pop("prompt_cache_key", None)
        if "extra_body" in data:
            data["extra_body"] = body
        effort = data.get("reasoning_effort")
        reasoning = (profile.get("route_contract") or {}).get("reasoning") or {}
        minimum = reasoning.get("minimum")
        if (
            reasoning.get("can_disable") is False
            and minimum in {"low", "medium", "high"}
            and effort in {"none", "minimal", "default"}
        ):
            data["reasoning_effort"] = minimum
        if reasoning.get("format_supported") is False:
            data.pop("reasoning_format", None)

    if contract_kind(data) in {"json_schema", "json_object"}:
        # Required output contracts must not vanish through drop_params.
        data["drop_params"] = False
        if provider == "openrouter":
            body = dict(data.get("extra_body") or {})
            prefs = dict(body.get("provider") or data.pop("provider", {}) or {})
            prefs["require_parameters"] = True
            body["provider"] = prefs
            data["extra_body"] = body


def _metric(kind: str, name: str, description: str, labels: list[str]):
    try:
        from prometheus_client import REGISTRY, Counter, Gauge

        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if existing is not None:
            return existing
        return (Counter if kind == "counter" else Gauge)(name, description, labels)
    except ImportError:
        return None
    except ValueError:
        return getattr(REGISTRY, "_names_to_collectors", {}).get(name)


_EVENTS = _metric(
    "counter",
    "litellm_runtime_failure_events",
    "Classified physical deployment failures, not logical request count.",
    ["provider", "classification", "status"],
)
_HOLDS = _metric(
    "gauge",
    "litellm_runtime_blocked_until_seconds",
    "Evidence-scoped hold expiry. Filter values greater than time() for active holds.",
    ["provider", "model", "credential", "classification", "scope"],
)
# Store max expiry atomically, so a later transient error cannot shorten a hold.
_HOLD_LUA = """
local old = redis.call('get', KEYS[1])
if old then
  local ok, value = pcall(cjson.decode, old)
  if ok and tonumber(value['until']) and tonumber(value['until']) >= tonumber(ARGV[1]) then return old end
end
redis.call('set', KEYS[1], ARGV[2], 'EX', ARGV[3])
return ARGV[2]
"""


class RuntimeResilience(CustomLogger):
    def __init__(self):
        super().__init__()
        p = Path(
            os.getenv("PROVIDER_QUOTA_CONFIG") or Path(__file__).resolve().parents[1] / "provider_quotas.generated.json"
        )
        self._initial_config = json.loads(p.read_text(encoding="utf-8"))
        self.prefix = os.getenv("PROVIDER_RUNTIME_PREFIX", "litellm:runtime:v1")
        self.redis = Redis.from_url(
            os.getenv("REDIS_URL")
            or "redis://%s:%s/%s"
            % (os.getenv("REDIS_HOST", "localhost"), os.getenv("REDIS_PORT", "6379"), os.getenv("REDIS_DB", "0")),
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
            **(
                {"password": os.environ["REDIS_PASSWORD"]}
                if os.getenv("REDIS_PASSWORD") and not os.getenv("REDIS_URL")
                else {}
            ),
        )
        self.sessions = CredentialSessions(self.redis, self.prefix + ":opencode-session")
        self._last_redis_warning = 0.0
        self._held_labels: dict[str, tuple] = {}

    @property
    def config(self):
        from plugins.gateway_revision import current

        snapshot = current()
        return snapshot.quotas if snapshot else self._initial_config

    def _publish_hold(self, key: str, state: dict[str, Any] | None) -> None:
        if _HOLDS is None:
            return
        if not hasattr(self, "_held_labels"):
            self._held_labels = {}
        previous = self._held_labels.get(key)
        labels = (
            tuple(str(state.get(f, "unknown")) for f in ("provider", "model", "credential", "classification", "scope"))
            if state
            else None
        )
        if previous and previous != labels:
            _HOLDS.remove(*previous)
            self._held_labels.pop(key, None)
        if labels:
            _HOLDS.labels(*labels).set(float(state["until"]))
            self._held_labels[key] = labels

    def _warn_redis(self):
        now = time.monotonic()
        if now - self._last_redis_warning > 60:
            log.warning("runtime_hold_store_unavailable; static contract checks remain enforced")
            self._last_redis_warning = now

    def hold_key(self, ident: dict[str, Any], scope: str) -> str:
        # Account holds apply across that credential's aliases/models; no cross-key assumption.
        parts = [ident["provider"], ident["credential"], scope]
        if scope != "account":
            parts.append(ident["model"])
        return self.prefix + ":hold:" + hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def scopes(self, data: dict[str, Any]) -> list[str]:
        kind = contract_kind(data)
        scopes = ["account", "route"]
        if kind != "text":
            scopes += [
                kind,
                "%s:budget:%s" % (kind, data.get("max_completion_tokens", data.get("max_tokens", "default"))),
            ]
        return scopes

    @staticmethod
    def _block(ident: dict[str, Any], reason: str, retry_after: float | None = None):
        error_type = litellm.RateLimitError if retry_after is not None else litellm.BadRequestError
        code = "runtime_admission_hold" if retry_after is not None else "runtime_contract_unavailable"
        exc = error_type(
            message="Runtime admission blocked: " + reason + " [" + code + "]",
            model=ident["model"],
            llm_provider="runtime_resilience",
        )
        exc._applypilot_error_code = code
        if retry_after is not None:
            import math

            delay = max(1, math.ceil(retry_after))
            exc.retry_after = delay
            headers = dict(getattr(exc, "headers", {}) or {})
            headers["Retry-After"] = str(delay)
            exc.headers = headers
            response = getattr(exc, "response", None)
            if response is not None and hasattr(response, "headers"):
                response.headers["Retry-After"] = str(delay)
        exc._runtime_guard_local = True
        exc._applypilot_pre_transmission = True
        raise exc

    async def async_pre_call_hook(
        self, user_api_key_dict: Any, cache: Any, data: dict[str, Any], call_type: str, **kwargs: Any
    ) -> dict[str, Any]:
        # The credential is not known at ingress. Resolve the persistent session
        # only after LiteLLM selects a physical deployment.
        return data

    async def async_filter_deployments(
        self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None
    ):
        from plugins.provider_controls import exclusion, settings

        controls = settings()
        scopes = self.scopes(request_kwargs or {})
        candidates = []
        for deployment in healthy_deployments:
            ident = identity(deployment, self.config)
            if exclusion(ident["profile"], controls):
                continue
            keys = (
                []
                if "unknown" in (ident["credential"], ident["provider"])
                else [self.hold_key(ident, scope) for scope in scopes]
            )
            candidates.append((deployment, keys))
        keys = list(dict.fromkeys(key for _, held_keys in candidates for key in held_keys))
        if not keys:
            return [deployment for deployment, _ in candidates]
        try:
            states = await self.redis.mget(keys)
        except Exception:
            self._warn_redis()
            return [deployment for deployment, _ in candidates]
        held = set()
        now = time.time()
        for key, raw in zip(keys, states):
            if not raw:
                continue
            try:
                if float(json.loads(raw)["until"]) > now:
                    held.add(key)
            except (TypeError, ValueError, KeyError):
                continue
        return [deployment for deployment, held_keys in candidates if not held.intersection(held_keys)]

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, Any], call_type: str) -> None:
        ident = identity(kwargs, self.config)
        from plugins.provider_controls import exclusion

        if reason := exclusion(ident["profile"]):
            self._block(ident, reason)
        expected = (kwargs.get("metadata") or {}).get("applypilot_expected_credential_fingerprint")
        if expected is not None:
            import hmac

            from plugins.provider_evidence import credential_fingerprint

            loaded = credential_fingerprint(ident["credential"])
            if not isinstance(expected, str) or not loaded or not hmac.compare_digest(expected, loaded):
                self._block(ident, "saved credential is not loaded; recreate the gateway before checking it")
        if ident["provider"] in {"vercel", "vercel_ai_gateway"} or str(kwargs.get("model", "")).startswith(
            "vercel_ai_gateway/"
        ):
            self._block(ident, "Vercel is disabled by the no-payment-method policy")
        from plugins.request_contract import InputContractError, normalize_input_contract
        from plugins.request_profile_router import _classify_body, family_satisfies

        try:
            normalize_input_contract(kwargs)
            import asyncio

            from plugins.request_tokens import input_tokens

            await asyncio.to_thread(input_tokens, kwargs)
            profile = _classify_body(kwargs)
        except InputContractError as error:
            exc = litellm.BadRequestError(
                message=str(error) + " [" + error.code + "]", model=ident["model"], llm_provider="runtime_resilience"
            )
            exc._applypilot_error_code = error.code
            exc._applypilot_pre_transmission = True
            raise exc from error
        ok, reasons = family_satisfies(self.config, ident["lane"], profile)
        if not ok:
            if any(reason.startswith(("input_limit:", "output_limit:")) for reason in reasons):
                from plugins.request_limits import capacity_error

                raise capacity_error(ident["model"], reasons)
            self._block(ident, "; ".join(reasons))
        metadata = kwargs.get("metadata") or {}
        if (
            metadata.get("output_enforcement") == "local_validate"
            and metadata.get("output_budget_policy") == "route_capacity"
        ):
            lane_profile = ident.get("profile") or {}
            capacity = lane_profile.get("max_output_tokens")
            if type(capacity) is int and capacity > 0:
                context = lane_profile.get("context_window_tokens")
                if type(context) is int and context > 0:
                    from plugins.request_tokens import input_tokens

                    capacity = min(capacity, max(0, context - input_tokens(kwargs)))
                requested = kwargs.get("max_completion_tokens", kwargs.get("max_tokens", 4096)) or 4096
                if capacity > requested:
                    for field in [
                        key for key in ("max_tokens", "max_completion_tokens", "max_output_tokens") if key in kwargs
                    ] or ["max_tokens"]:
                        kwargs[field] = capacity
                    metadata["resolved_max_output_tokens"] = capacity
        session = None
        if ident["provider"] == "opencode":
            try:
                session = await self.sessions.for_deployment(kwargs, ident["credential"])
            except Exception:
                self._block(ident, "OpenCode credential session store unavailable or invalid; no session was rotated")
        try:
            prepare_outbound(kwargs, ident, session)
        except InputContractError as error:
            exc = litellm.BadRequestError(
                message=str(error) + " [" + error.code + "]", model=ident["model"], llm_provider="runtime_resilience"
            )
            exc._applypilot_error_code = error.code
            exc._applypilot_pre_transmission = True
            raise exc from error
        from plugins.provider_evidence import capture_observation

        capture_observation(
            kwargs,
            ident,
            "selected",
            call_type=call_type,
            contract=contract_kind(kwargs),
            streaming=profile.requires_streaming,
            tools=profile.requires_tools,
            vision=profile.requires_vision,
            files=profile.requires_files,
        )
        if ident["credential"] == "unknown" or ident["provider"] == "unknown":
            return  # Never attribute a hold to every unidentifiable route.
        try:
            keys = [self.hold_key(ident, scope) for scope in self.scopes(kwargs)]
            states = await self.redis.mget(keys)
        except Exception:
            self._warn_redis()
            return  # Telemetry store outages don't bypass the static checks above.
        for key, raw in zip(keys, states):
            if not raw:
                self._publish_hold(key, None)
                continue
            try:
                state = json.loads(raw)
                until = float(state["until"])
                category = str(state["classification"])
            except (TypeError, ValueError, KeyError):
                continue
            if until > time.time():
                self._publish_hold(key, state)
                self._block(
                    ident,
                    "%s hold remains for %ds; inspect account/route before retrying" % (category, until - time.time()),
                    retry_after=until - time.time(),
                )

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if (
            kwargs.get("stream")
            and kwargs.get("async_complete_streaming_response") is None
            and kwargs.get("complete_streaming_response") is None
        ):
            return
        from plugins.provider_evidence import capture_observation

        capture_observation(
            kwargs,
            identity(kwargs, self.config),
            "succeeded",
            call_type=kwargs.get("call_type"),
            contract=contract_kind(kwargs),
            streaming=bool(kwargs.get("stream")),
        )

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        error = kwargs.get("exception")
        if isinstance(error, BaseException):
            await self.async_post_call_failure_deployment_hook(kwargs, error, kwargs.get("call_type", "acompletion"))

    async def async_post_call_failure_deployment_hook(
        self, request_data: dict[str, Any], exception: BaseException, call_type: str, fallback_depth: int | None = None
    ) -> None:
        category = failure_class(exception)
        ident = identity(request_data, self.config)
        if category == "local_admission":
            from plugins.provider_evidence import capture_observation

            capture_observation(
                request_data,
                ident,
                "blocked",
                classification=category,
                reason_code=getattr(exception, "_applypilot_error_code", None),
                call_type=call_type,
            )
            return
        from plugins.provider_evidence import capture_failure

        evidence_id = capture_failure(request_data, exception, ident, category)
        if _EVENTS is not None:
            _EVENTS.labels(ident["provider"], category, str(status_code(exception) or "unknown")).inc()
        # No prompt, response, error body, authorization header, proxy URL, or key value is logged.
        log.warning(
            "deployment_failure provider=%s model=%s lane=%s credential=%s class=%s status=%s fallback_depth=%s evidence_id=%s",
            ident["provider"],
            ident["model"],
            ident["lane"],
            ident["credential"],
            category,
            status_code(exception),
            fallback_depth,
            evidence_id,
        )
        scope, seconds = "route", 0
        if category in {"credential_auth", "billing_required", "account_access"}:
            scope, seconds = "account", 3600
        elif category == "rate_limit":
            # Keep evidence scoped to the affected credential and physical model.
            # An upstream IP-wide limit is authoritative, not a global gateway
            # credit allowance. Do not infer that unrelated accounts are exhausted
            # or change egress to bypass a provider throttle.
            scope = "account" if ident["provider"] == "kilo" else "route"
            seconds = retry_after_seconds(exception) or (3600 if ident["provider"] == "kilo" else 60)
        elif category == "credential_access":
            # A generic 403 does not prove all models on the account are denied.
            # Transient failures use native cooldowns; observed rate limits
            # also receive a credential-scoped cross-alias hold above.
            scope, seconds = "route", 900
        elif category == "region_access" and ident["provider"] == "gemini":
            # The egress callback records a Gemini-only hold on the observed exit.
            # Do not disable a healthy credential/model behind other eligible exits.
            seconds = 0
        elif category in {"region_access", "client_access"}:
            scope, seconds = "route", 900
        # Ordinary provider failures and output recovery use LiteLLM's native
        # retry/cooldown machinery. Only observed account/access restrictions
        # above create provider evidence holds.
        if not seconds or ident["credential"] == "unknown" or ident["provider"] == "unknown":
            return
        until = time.time() + seconds
        state = {
            "provider": ident["provider"],
            "model": ident["model"],
            "credential": ident["credential"],
            "classification": category,
            "scope": scope,
            "until": until,
            "evidence_id": evidence_id,
        }
        try:
            key = self.hold_key(ident, scope)
            saved = await self.redis.eval(_HOLD_LUA, 1, key, str(until), json.dumps(state), str(seconds + 5))
            self._publish_hold(key, json.loads(saved))
            from plugins.provider_evidence import capture_observation

            capture_observation(
                request_data,
                ident,
                "held",
                classification=category,
                hold_until=until,
                scope=scope,
                original_evidence_id=evidence_id,
            )
        except Exception:
            self._warn_redis()


runtime_resilience_callback = RuntimeResilience()
