"""Request-profile router for LiteLLM (blueprint §4/§6).

Two instances are exported for config.yaml:

  request_profile_router      - Routing Plugin; performs hard request
                                classification and candidate narrowing before
                                native LiteLLM deployment admission runs. Publishes
                                ``context.signals["request_profile"]`` and
                                ``context.signals["eligible_families"]``.
  request_profile_callback    - CustomLogger async_pre_call; reads the real
                                request body (response_format, tools, images,
                                files, streaming, output limit) and annotates
                                ``request_profile`` onto request metadata so the
                                routing plugin (which only sees family names and
                                RoutingContext) can narrow without body access.

Narrowing policy: hard-filter only on PROVEN inability (capability explicitly
false/unsupported), never on missing/unknown evidence, so a conservative
classifier never silently empties a tier. File input and signed-history compatibility require positive route evidence.
Strict structured output retains the existing positive capability checks.

The request hook maps structured public requests to structured aliases; it never drops the output contract.
"""
# Keep annotations concrete: LiteLLM's file-based callback loader may execute
# this module without registering it in sys.modules. Postponed annotations
# make dataclasses look up that missing module during class creation.

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

from plugins.gateway_revision import current as current_revision
from plugins.gateway_revision import revision_cached


@revision_cached
def _load_config() -> dict[str, Any]:
    snapshot = current_revision()
    if snapshot:
        return snapshot.quotas
    configured = os.getenv("PROVIDER_QUOTA_CONFIG")
    path = Path(configured) if configured else Path(__file__).resolve().parents[1] / "provider_quotas.generated.json"
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class RequestProfile:
    """Hard request classification (blueprint §6)."""

    task: str = "general"
    protocol: str = "chat"
    expected_input_tokens: int | None = None
    requested_max_output_tokens: int | None = None
    requires_json_schema: bool = False
    requires_json_object: bool = False
    requires_tools: bool = False
    requires_reasoning: bool = False
    requires_tool_schema_unions: bool = False
    required_tool_choice: str | None = None
    requires_vision: bool = False
    requires_files: bool = False
    required_file_mimes: tuple[str, ...] = ()
    signature_origins: tuple[str, ...] = ()
    requires_unsigned_reasoning: bool = False
    requires_streaming: bool = False
    data_class: str = "unknown"
    allowed_regions: tuple[str, ...] = ()
    latency_slo_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["allowed_regions"] = list(self.allowed_regions)
        return d


def family_satisfies(config: dict[str, Any], family: str, profile: RequestProfile) -> tuple[bool, list[str]]:
    from plugins.request_contract import signature_compatible

    members = (config.get("families") or {}).get(family, [family])
    lanes = config.get("lane_profiles") or {}
    reasons: list[str] = []
    from plugins.provider_controls import exclusion, settings
    controls = settings()
    available = 0
    # The native router can select ANY deployment in a family. A single
    # compatible slot is insufficient for native schemas or image/file inputs.
    require_all = (
        profile.requires_json_schema
        or profile.requires_json_object
        or profile.requires_vision
        or profile.requires_files
    )
    for member in members:
        lane = lanes.get(member) or {}
        # Excluded slots cannot satisfy a family, even if their metadata
        # advertises a larger context. Count only admitted physical lanes.
        if exclusion(lane, controls):
            continue
        available += 1
        from plugins.request_limits import capacity_reasons

        rejected = capacity_reasons(lane, profile.expected_input_tokens, profile.requested_max_output_tokens)
        capabilities = lane.get("capabilities") or {}
        structured = (lane.get("route_contract") or {}).get("structured_output") or {}
        for required, field in (
            (profile.requires_json_schema, "json_schema"),
            (profile.requires_json_object, "json_object"),
        ):
            if not required:
                continue
            contract = structured.get(field) or {}
            # Mirror generator admission: unverified/reported native schema
            # support is not enough, and unknown support must not turn a
            # schema-constrained fallback into an unconstrained chat response.
            # Gateway-only post-validation and best-effort JSON must not
            # masquerade as *native* schema-constrained generation. Keep the
            # original response_format/schema on every physical fallback.
            native_enforcements = {"strict", "constrained", "native_constrained", "provider_validated"}
            if field == "json_object":
                native_enforcements.add("json_syntax")
            native = (
                contract.get("support") in {"verified", "documented"}
                and contract.get("enforcement") in native_enforcements
            )
            # Legacy capability booleans alone cannot verify native output
            # semantics: do not silently weaken a strict response_format.
            if not native:
                rejected.append(f"native_{field}_unsupported_or_unverified")
        if profile.requires_vision and capabilities.get("vision") is not True:
            rejected.append("vision_input_unsupported_or_unverified")
        if profile.requires_files and capabilities.get("file_input") is not True:
            rejected.append("file_input_unsupported_or_unverified")
        if profile.requires_reasoning and (
            capabilities.get("reasoning") is not True
            or (lane.get("reasoning_transform") or {}).get("applied") is True
        ):
            rejected.append("reasoning_unavailable_or_disabled")
        if profile.requires_tools and capabilities.get("tools") is False:
            rejected.append("tools_unsupported")
        if profile.required_tool_choice not in (None, "none", "auto") and capabilities.get("tool_choice") is False:
            rejected.append("required_tool_choice_unsupported")
        if profile.requires_streaming and capabilities.get("streaming") is False:
            rejected.append("streaming_unsupported")
        if profile.requires_unsigned_reasoning and signature_compatible(lane, ("gemini",)):
            rejected.append("reasoning_signature_unsigned_history_requires_non_google_route")
        if profile.signature_origins and not signature_compatible(lane, profile.signature_origins):
            rejected.append("reasoning_signature_provider_mismatch")
        if (
            profile.allowed_regions
            and lane.get("regions")
            and not set(profile.allowed_regions).intersection(lane["regions"])
        ):
            rejected.append("no allowed region")
        if not rejected and not require_all:
            return True, []
        reasons.extend(reason for reason in rejected if reason not in reasons)
    if require_all and available and not reasons:
        return True, []
    return False, reasons or ["no eligible deployment"]


def _routing_capacity_profile(profile):
    # Startup orders our native pre-call callback AFTER Headroom. Its annotation
    # now describes the rewritten payload. Do not discard the input estimate
    # merely because compression is enabled: that admitted impossible fallbacks.
    return profile


class RequestProfileRouter:
    """Routing plugin that narrows tier candidates by the request profile.

    Runs inside the Auto Router plugin chain after the tier is chosen, so
    ``candidate_models`` are family names. Reads the profile annotation left by
    ``RequestProfileCallback`` (request body) or an explicit trusted override.
    """

    @property
    def config(self):
        return _load_config()

    async def run(self, context: Any) -> Any:
        override = (context.metadata or {}).get("reroute") or {}
        explicit = override.get("request_profile")
        annotated = (context.metadata or {}).get("request_profile")

        if isinstance(annotated, dict):
            profile = RequestProfile(**{k: v for k, v in annotated.items() if k in RequestProfile.__dataclass_fields__})
        elif isinstance(explicit, dict):
            profile = RequestProfile(**{k: v for k, v in explicit.items() if k in RequestProfile.__dataclass_fields__})
        else:
            # Conservative safe default: no hard filtering beyond proven inability
            # on the signals we can still derive from the prompt footprint.
            input_tokens = _estimate_input_tokens(context.structured_messages)
            profile = RequestProfile(expected_input_tokens=input_tokens)

        routing_profile = _routing_capacity_profile(profile)
        current = list(context.candidate_models)
        eligible: list[str] = []
        excluded: dict[str, list[str]] = {}
        for candidate in current:
            ok, reasons = family_satisfies(self.config, candidate, routing_profile)
            if ok:
                eligible.append(candidate)
            else:
                excluded[candidate] = reasons

        from plugins.provider_evidence import capture_routing

        capture_routing(
            {"metadata": context.metadata or {}},
            profile,
            eligible,
            [{"scope": family, "reason": reason} for family, reasons in excluded.items() for reason in reasons],
        )
        if (
            not eligible
            and excluded
            and all(
                any(reason.startswith(("input_limit:", "output_limit:")) for reason in reasons)
                for reasons in excluded.values()
            )
        ):
            from plugins.request_limits import capacity_error

            limits = list(
                dict.fromkeys(
                    reason
                    for reasons in excluded.values()
                    for reason in reasons
                    if reason.startswith(("input_limit:", "output_limit:"))
                )
            )
            raise capacity_error("auto_router", limits)
        if not eligible and (profile.signature_origins or profile.requires_unsigned_reasoning):
            from litellm.exceptions import BadRequestError

            code = "reasoning_signature_provider_mismatch"
            exc = BadRequestError(
                message="No configured candidate supports this input contract [" + code + "]",
                model="auto_router",
                llm_provider="applypilot",
            )
            exc._applypilot_error_code = code
            raise exc
        if not eligible and (profile.requires_json_schema or profile.requires_json_object):
            from litellm.exceptions import BadRequestError

            code = "native_structured_output_route_unavailable"
            exc = BadRequestError(
                message="No configured candidate supports the requested native JSON output "
                "contract together with its other input requirements [" + code + "]",
                model="auto_router",
                llm_provider="gateway_routing",
            )
            exc._applypilot_error_code = code
            raise exc
        alias = (context.metadata or {}).get("applypilot_requested_alias")
        if eligible and (profile.requires_reasoning or alias in {"agent-reasoning", "quality", "agent-code"}):
            # The installed upstream router picks uniformly at random from
            # the remaining candidates. Choose one ranked initial family;
            # preserve the full compatible fallback map at ingress.
            import asyncio
            from plugins.route_quality import observations, family_ranks

            evidence = await asyncio.to_thread(observations)
            ranks, _ = family_ranks(self.config, eligible, profile, evidence)
            selected = min(eligible, key=lambda family: ranks[family])
            context.signals["quality_selected_family"] = selected
            context.candidate_models = [selected]
        else:
            context.candidate_models = eligible
        context.signals["request_profile"] = profile.to_dict()
        context.signals["eligible_families"] = eligible
        context.signals["request_profile_filtered"] = excluded
        return context


def _estimate_input_tokens(messages: list[dict[str, Any]] | None) -> int | None:
    """Rough token estimate from the normalized message text (inference fallback)."""
    if not messages:
        return None
    chars = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    chars += len(block["text"])
    return max(1, chars // 4) if chars else None


class RequestProfileCallback(CustomLogger):
    """Annotates the request profile from the real body onto request metadata.

    Precedence per blueprint §6: explicit metadata first, then request body
    signals, then conservative inference is handled by the router itself.
    """

    gateway_request_profiler = True

    def __init__(self) -> None:
        super().__init__()

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict[str, Any],
        call_type: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Implement the proxy hook, not the SDK/deployment hook signature.

        LiteLLM calls this with named user_api_key_dict/cache/data/call_type
        arguments. Only annotate the request's metadata; never copy the auth
        object, cache, or extra callback arguments into the provider payload.
        Returning data also supports proxy versions that use the return value
        rather than relying solely on in-place mutation.
        """
        from gateway_hook_order import assert_pre_call_order

        try:
            assert_pre_call_order(self)
        except RuntimeError as exc:
            from fastapi import HTTPException

            raise HTTPException(
                status_code=503,
                detail={
                    "error": {
                        "type": "gateway_configuration_error",
                        "code": "compression_hook_order_invalid",
                        "message": str(exc),
                    }
                },
            ) from exc
        try:
            from plugins.request_contract import normalize_input_contract

            normalize_input_contract(data)
            requested_model = data.get("model")
            if requested_model not in _configured_model_names():
                from plugins.request_contract import InputContractError

                raise InputContractError(
                    "request_model_unconfigured", "Requested model or alias is not configured on this gateway"
                )
            # Tokenization of a large coding session must not block the one
            # serving event loop. The request-scoped cache also avoids doing it
            # again for every fallback credential. No tokenizer is downloaded.
            import asyncio

            from plugins.request_tokens import input_tokens

            await asyncio.to_thread(input_tokens, data)
            profile = _classify_body(data)
            profile_data = profile.to_dict()
            metadata = data.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            import re
            import uuid

            logical_id = metadata.get("logical_task_id")
            if logical_id is not None and (
                not isinstance(logical_id, str) or not re.fullmatch(r"[a-f0-9]{32}", logical_id)
            ):
                raise ValueError("Invalid logical task identity")
            metadata["_applypilot_request_id"] = logical_id or uuid.uuid4().hex
            metadata["logical_task_id"] = metadata["_applypilot_request_id"]
            metadata["applypilot_requested_alias"] = requested_model
            if metadata.get("output_enforcement") == "local_validate":
                from plugins.request_contract import output_format

                task_kind = metadata.get("task_kind")
                if not isinstance(task_kind, str) or not task_kind.strip():
                    raise ValueError("Local JSON validation requires a task kind")
                if output_format(data):
                    raise ValueError("A local contract cannot weaken a native output request")
                schema = metadata.get("local_json_schema")
                if not isinstance(schema, dict):
                    raise ValueError("Local JSON validation requires a schema")
                from jsonschema import Draft202012Validator

                Draft202012Validator.check_schema(schema)
                track = metadata.get("local_json_track", requested_model)
                if track != requested_model:
                    raise ValueError("Local JSON track must match the requested model")
                if metadata.get("output_budget_policy", "bounded") not in {"bounded", "route_capacity"}:
                    raise ValueError("Invalid local JSON output budget policy")
                # Validation and workload are independent: preserve fast,
                # reasoning and long-context tracks and their declared fallbacks.
                metadata["local_json_track"] = track
            request = data.get("proxy_server_request") or {}
            headers = request.get("headers") or {} if isinstance(request, dict) else {}
            headers = {str(k).lower(): str(v) for k, v in headers.items()} if isinstance(headers, dict) else {}
            application_id = headers.get("x-applypilot-application-id")
            if application_id and re.fullmatch(r"[a-f0-9]{32}", application_id):
                metadata["application_id"] = application_id
            requested = headers.get("x-applypilot-workload", metadata.get("applypilot_workload", "background"))
            metadata["applypilot_workload"] = (
                "apply"
                if requested in {"apply", "referral", "referrals"}
                else "finish"
                if requested == "finish"
                else "background"
            )
            metadata["request_profile"] = profile_data
            from plugins.request_contract import output_format

            contract = output_format(data)
            if contract:
                metadata["_applypilot_output_contract"] = contract
            data["metadata"] = metadata
            # Hard output contracts must survive every adapter hop.  In
            # particular, synthetic aliases use drop_params=true for ordinary
            # compatibility, but silently dropping a required/named tool choice
            # turns a valid HTTP 200 into unusable prose.  Let an incompatible
            # physical route fail explicitly so LiteLLM can try the next
            # eligible route using its native fallback policy.
            if (
                profile_data["requires_tools"]
                or profile_data.get("required_tool_choice") not in (None, "none")
                or profile_data["requires_json_schema"]
                or profile_data["requires_json_object"]
            ):
                data["drop_params"] = False
            # Cache is module-owned (see helper), not recreated per request.
            configured = _configured_fallbacks()
            from plugins.request_tokens import clamp_fallback_depth

            data["max_fallbacks"] = clamp_fallback_depth(data.get("max_fallbacks"), _configured_fallback_depth())
            model = str(data.get("model"))
            max_targets = None
            quality_ranks = None
            if profile.requires_reasoning or model in {"agent-reasoning", "quality", "agent-code"}:
                from plugins.route_quality import observations, family_ranks
                catalog = _load_config()
                quality_ranks = family_ranks(
                    catalog, list((catalog.get("families") or {}).keys()), profile,
                    await asyncio.to_thread(observations),
                )
            retry_policies = credential_retry_policies(_load_config())
            retry_policies.update(data.get("model_group_retry_policy") or {})
            data["model_group_retry_policy"] = retry_policies
            public = _configured_public_pools()
            explicit_family = any(
                lane.get("family_model_name") == requested_model
                for lane in (_load_config().get("lane_profiles") or {}).values()
            )
            if explicit_family:
                # Prefer the explicitly requested family for ordinary calls, but
                # let native context-window recovery use the declared larger pool.
                # A caller/key's explicit disable_fallbacks still takes precedence.
                if data.get("fallbacks") is None:
                    data["fallbacks"] = []
                if data.get("content_policy_fallbacks") is None:
                    data["content_policy_fallbacks"] = []
            if data.get("fallbacks") is not None or (configured and (model in configured or model in public)):
                # Auto Router resolves a public alias to a family only later.
                # Filter the whole per-request map, not configured[public_alias]
                # (usually absent). Nested family fallbacks retain the same hard
                # output/schema requirements; no global config is mutated.
                source = data.get("fallbacks")
                if source is None:
                    source = [{name: targets} for name, targets in configured.items()]
                allowed_families = public.get(model)
                if allowed_families is None and model in configured:
                    allowed_families = frozenset([model, *configured[model]])
                data["fallbacks"] = compatible_fallbacks(
                    source,
                    _load_config(),
                    profile,
                    allowed_families=allowed_families,
                    max_targets=max_targets,
                    quality_ranks=quality_ranks,
                )
            # Apply the same region/signature and public-pool restrictions to
            # native context fallbacks. Do not implement another dispatch loop.
            context_source = data.get("context_window_fallbacks")
            if context_source is None:
                context_source = _configured_context_fallbacks()
            allowed_context = public.get(model)
            if allowed_context is None and model in configured:
                allowed_context = frozenset([model, *configured[model]])
            data["context_window_fallbacks"] = compatible_fallbacks(
                context_source,
                _load_config(),
                profile,
                allowed_families=allowed_context,
                max_targets=max_targets,
            )
            if data.get("content_policy_fallbacks") is not None:
                data["content_policy_fallbacks"] = compatible_fallbacks(
                    data["content_policy_fallbacks"],
                    _load_config(),
                    profile,
                    allowed_families=allowed_context,
                    max_targets=max_targets,
                )
            litellm_metadata = data.get("litellm_metadata")
            if isinstance(litellm_metadata, dict):
                for name in (
                    "_applypilot_request_id",
                    "logical_task_id",
                    "application_id",
                    "applypilot_requested_alias",
                    "applypilot_workload",
                ):
                    if name in metadata:
                        litellm_metadata[name] = metadata[name]
                litellm_metadata["request_profile"] = dict(profile_data)
                if contract:
                    from copy import deepcopy

                    litellm_metadata["_applypilot_output_contract"] = deepcopy(contract)
        except Exception as exc:
            from plugins.request_tokens import TokenizerUnavailableError

            if isinstance(exc, TokenizerUnavailableError):
                from fastapi import HTTPException

                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": {
                            "type": "gateway_configuration_error",
                            "code": "tokenizer_unavailable",
                            "message": str(exc),
                        }
                    },
                ) from exc
            from litellm.exceptions import BadRequestError

            from plugins.provider_evidence import _redact

            # Schema errors often include the submitted schema/values in str().
            # Report the failing constraint path without echoing those values.
            if hasattr(exc, "schema_path"):
                detail = "Invalid schema constraint at " + "/".join(map(str, exc.schema_path))
            elif isinstance(exc, json.JSONDecodeError):
                detail = f"Invalid configuration JSON at line {exc.lineno}, column {exc.colno}"
            elif isinstance(exc, OSError):
                detail = str(exc.strerror or "Configuration file could not be read")
            else:
                detail = _redact(str(exc).splitlines()[0] if str(exc) else "No exception detail")[:240]
            code = getattr(exc, "code", "request_configuration_invalid")
            payload = {
                "origin": "configuration_admission",
                "exception_type": type(exc).__name__,
                "reason": detail,
                "reason_code": code,
            }
            failure = BadRequestError(
                message="Request admission metadata/configuration is invalid: " + json.dumps(payload),
                model=str(data.get("model", "")),
                llm_provider="applypilot",
            )
            failure._applypilot_error_code = code
            failure._applypilot_pre_transmission = True
            raise failure from exc
        return data


@revision_cached
def _configured_fallbacks() -> dict:
    import yaml

    default = Path("/app/config.yaml")
    path = Path(
        os.getenv("LITELLM_CONFIG_PATH")
        or (default if default.exists() else Path(__file__).resolve().parents[1] / "litellm.yaml")
    )
    config = (
        current_revision().config
        if current_revision()
        else (yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {})
    )
    result = {}
    for row in config.get("router_settings", {}).get("fallbacks", []):
        if isinstance(row, dict):
            for source, targets in row.items():
                if isinstance(targets, list):
                    result[source] = list(dict.fromkeys(target for target in targets if isinstance(target, str)))
    for row in config.get("model_list", []):
        params = row.get("litellm_params", {})
        if params.get("model") != "auto_router/complexity_router":
            continue
        alias = row["model_name"]
        if alias in result:
            continue
        tiers = (params.get("complexity_router_config") or {}).get("tiers") or {}
        pool = list(dict.fromkeys(family for families in tiers.values() for family in families))
        default_family = params.get("complexity_router_default_model")
        allowed = set(pool)
        candidates = [*result.get(default_family, []), *pool]
        result[alias] = list(dict.fromkeys(family for family in candidates if family in allowed))
    return result


@revision_cached
def _configured_fallback_depth() -> int:
    import yaml

    snapshot = current_revision()
    if snapshot:
        config = snapshot.config
    else:
        default = Path("/app/config.yaml")
        path = Path(
            os.getenv("LITELLM_CONFIG_PATH")
            or (default if default.exists() else Path(__file__).resolve().parents[1] / "litellm.yaml")
        )
        config = yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    from plugins.request_tokens import clamp_fallback_depth

    return clamp_fallback_depth(config.get("router_settings", {}).get("max_fallbacks"), 1)


@revision_cached
def _configured_context_fallbacks() -> list:
    import yaml

    snapshot = current_revision()
    if snapshot:
        config = snapshot.config
    else:
        default = Path("/app/config.yaml")
        path = Path(
            os.getenv("LITELLM_CONFIG_PATH")
            or (default if default.exists() else Path(__file__).resolve().parents[1] / "litellm.yaml")
        )
        config = yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    return config.get("router_settings", {}).get("context_window_fallbacks") or []


@revision_cached
def _configured_model_names() -> frozenset[str]:
    import yaml

    default = Path("/app/config.yaml")
    path = Path(
        os.getenv("LITELLM_CONFIG_PATH")
        or (default if default.exists() else Path(__file__).resolve().parents[1] / "litellm.yaml")
    )
    configuration = (
        current_revision().config
        if current_revision()
        else (yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {})
    )
    names = {
        row["model_name"]
        for row in configuration.get("model_list", [])
        if isinstance(row, dict) and isinstance(row.get("model_name"), str)
    }
    aliases = configuration.get("router_settings", {}).get("model_group_alias") or {}
    names.update(aliases)
    return frozenset(names)


@revision_cached
def _configured_public_pools() -> dict[str, frozenset[str]]:
    import yaml

    default = Path("/app/config.yaml")
    path = Path(
        os.getenv("LITELLM_CONFIG_PATH")
        or (default if default.exists() else Path(__file__).resolve().parents[1] / "litellm.yaml")
    )
    configuration = (
        current_revision().config
        if current_revision()
        else (yaml.load(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {})
    )
    pools = {}
    for row in configuration.get("model_list", []):
        tiers = (row.get("litellm_params", {}).get("complexity_router_config") or {}).get("tiers")
        if isinstance(tiers, dict):
            pools[row["model_name"]] = frozenset(family for families in tiers.values() for family in families)
    return pools


def credential_retry_policies(config):
    """Do not multiply authentication retries by credential count."""
    credentials = {}
    for lane in (config.get("lane_profiles") or {}).values():
        family = lane.get("family_model_name")
        slot = lane.get("credential_slot") or lane.get("quota_credential")
        if family and slot:
            credentials.setdefault(family, set()).add(slot)
    # Reject missing/denied accounts and use independent eligible fallback routes.
    # Do not repeatedly retry credentials on authentication failure.
    return {family: {"AuthenticationErrorRetries": 0} for family in credentials}


def compatible_fallbacks(fallbacks, config, profile, *, allowed_families=None, max_targets: int | None = None, quality_ranks=None):
    """Preserve source keys (including empty results); narrow, never widen.

    Both LiteLLM supported shapes are retained: flat family strings, or a list
    of source->target-list mappings. Refuse opaque target forms rather than
    silently sending an unvalidated request to a different provider.
    """
    if not isinstance(fallbacks, list):
        raise ValueError("fallbacks must be a list")
    eligibility = {}
    profile = _routing_capacity_profile(profile)

    def eligible(family):
        if family not in eligibility:
            eligibility[family] = (allowed_families is None or family in allowed_families) and family_satisfies(
                config, family, profile
            )[0]
        return eligibility[family]

    physical_sets = {}
    controls = None
    if quality_ranks:
        from plugins.provider_controls import exclusion, settings
        controls = settings()
    lanes = config.get("lane_profiles") or {}
    families = config.get("families") or {}

    def physical_set(family):
        if family not in physical_sets:
            rows = []
            for member in families.get(family, [family]):
                lane = lanes.get(member)
                if lane and not exclusion(lane, controls):
                    rows.append((
                        lane.get("provider"), lane.get("inventory_model_id"),
                        lane.get("credential_slot") or lane.get("quota_credential"),
                        lane.get("physical_protocol"),
                        bool((lane.get("reasoning_transform") or {}).get("applied")),
                    ))
            physical_sets[family] = frozenset(rows)
        return physical_sets[family]

    def targets(values, source=None):
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError("fallback targets must be family names")
        # Filter before limiting; structured reasoning retains every compatible target.
        selected = [value for value in dict.fromkeys(values) if eligible(value)]
        if quality_ranks:
            from plugins.route_quality import diverse_order
            selected = diverse_order(selected, *quality_ranks, source=source)
            # Aliases can name the exact same model, protocol, and credential
            # set. Avoid spending fallback attempts repeating identical routes.
            # Distinct credentials and differing physical contracts are retained.
            seen = set()
            if source is not None:
                origin = physical_set(source)
                if origin:
                    seen.add(origin)
            deduped = []
            for family in selected:
                signature = physical_set(family)
                if signature and signature in seen:
                    continue
                if signature:
                    seen.add(signature)
                deduped.append(family)
            selected = deduped
        return selected if max_targets is None else selected[:max_targets]

    if all(isinstance(value, str) for value in fallbacks):
        return targets(fallbacks)
    result = []
    for row in fallbacks:
        if not isinstance(row, dict) or not all(isinstance(name, str) for name in row):
            raise ValueError("invalid fallback mapping")
        result.append({name: targets(values, source=name) for name, values in row.items()})
    return result


def _classify_body(kwargs: dict[str, Any]) -> RequestProfile:
    request_data = kwargs.get("request_data") or kwargs
    from plugins.request_contract import recover_invalid_signatures

    recover_invalid_signatures(request_data)
    messages = request_data.get("messages") or []
    metadata = request_data.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    # Metadata may add restrictions, never weaken requirements present in the body.
    explicit = metadata.get("reroute") or {}
    explicit = explicit if isinstance(explicit, dict) else {}
    override = explicit.get("request_profile") or {}
    override = override if isinstance(override, dict) else {}
    inherited = (
        metadata.get("request_profile") or (request_data.get("litellm_metadata") or {}).get("request_profile") or {}
    )
    if isinstance(inherited, dict):
        override = {**inherited, **override}
        for name in (
            "requires_json_schema",
            "requires_json_object",
            "requires_tools",
            "requires_reasoning",
            "requires_tool_schema_unions",
            "requires_vision",
            "requires_files",
            "requires_streaming",
            "requires_unsigned_reasoning",
        ):
            override[name] = inherited.get(name) is True or override.get(name) is True
        for name in ("required_file_mimes", "signature_origins"):
            override[name] = tuple(sorted(set(inherited.get(name) or []) | set(override.get(name) or [])))

    from plugins.request_contract import output_format

    response_format = output_format(request_data)
    requires_json_schema = isinstance(response_format, dict) and response_format.get("type") == "json_schema"
    requires_json_object = isinstance(response_format, dict) and response_format.get("type") == "json_object"

    tools = request_data.get("tools") or request_data.get("functions")
    requires_tools = bool(tools)
    reasoning = request_data.get("reasoning")
    effort = request_data.get("reasoning_effort")
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort") or effort
    thinking = request_data.get("thinking")
    requires_reasoning = (
        effort in ("high", "xhigh", "max")
        or isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")
    )
    from plugins.request_contract import tool_schema_uses_union_types

    requires_tool_schema_unions = tool_schema_uses_union_types(request_data)
    tool_choice = request_data.get("tool_choice")
    required_tool_choice: str | None = None
    if isinstance(tool_choice, dict):
        fc = tool_choice.get("function")
        required_tool_choice = fc.get("name") if isinstance(fc, dict) else None
        if tool_choice.get("type") == "tool":
            required_tool_choice = tool_choice.get("name")
        elif tool_choice.get("type") == "any":
            required_tool_choice = "required"
        elif tool_choice.get("type") == "none":
            required_tool_choice = "none"
    elif isinstance(tool_choice, str) and tool_choice != "auto":
        required_tool_choice = tool_choice

    from plugins.request_contract import media_requirements, signature_origins

    requires_vision, requires_files, required_file_mimes = media_requirements(request_data)
    signed_origins = signature_origins(request_data)

    stream = request_data.get("stream")
    requires_streaming = stream is True or (isinstance(stream, str) and stream.lower() == "true")

    from plugins.request_limits import requested_output_tokens
    from plugins.request_tokens import input_tokens as estimate_tokens

    requested_max_output_tokens = requested_output_tokens(request_data)
    # Count the actual envelope: system/instructions, tools, tool results and
    # schemas matter even when the latest user message is only "continue".
    input_tokens = estimate_tokens(request_data)
    data_class = str(metadata.get("data_class") or explicit.get("data_class") or "unknown")
    allowed_regions_raw = metadata.get("allowed_regions") or explicit.get("allowed_regions")
    allowed_regions: tuple[str, ...] = ()
    if isinstance(allowed_regions_raw, (list, tuple)):
        allowed_regions = tuple(str(x) for x in allowed_regions_raw)

    lifecycle = explicit
    latency_slo_ms = lifecycle.get("latency_slo_ms")
    if latency_slo_ms is not None:
        latency_slo_ms = int(latency_slo_ms) if str(latency_slo_ms).isdigit() else None

    task = str(metadata.get("task") or explicit.get("task") or "general")
    protocol = str(metadata.get("protocol") or explicit.get("protocol") or "chat")

    result = RequestProfile(
        task=task,
        protocol=protocol,
        expected_input_tokens=input_tokens,
        requested_max_output_tokens=requested_max_output_tokens,
        requires_json_schema=requires_json_schema,
        requires_json_object=requires_json_object,
        requires_tools=requires_tools,
        requires_reasoning=requires_reasoning,
        requires_tool_schema_unions=requires_tool_schema_unions,
        required_tool_choice=required_tool_choice,
        requires_vision=requires_vision,
        requires_files=requires_files,
        required_file_mimes=required_file_mimes,
        signature_origins=signed_origins,
        requires_streaming=requires_streaming,
        data_class=data_class,
        allowed_regions=allowed_regions,
        latency_slo_ms=latency_slo_ms,
    )
    additions = {k: v for k, v in override.items() if k in RequestProfile.__dataclass_fields__}
    for field_name in (
        "requires_json_schema",
        "requires_json_object",
        "requires_tools",
        "requires_reasoning",
        "requires_tool_schema_unions",
        "requires_vision",
        "requires_files",
        "requires_streaming",
        "requires_unsigned_reasoning",
    ):
        additions[field_name] = getattr(result, field_name) or additions.get(field_name) is True
    additions["required_file_mimes"] = tuple(
        sorted(set(result.required_file_mimes) | set(additions.get("required_file_mimes") or []))
    )
    additions["signature_origins"] = tuple(
        sorted(set(result.signature_origins) | set(additions.get("signature_origins") or []))
    )
    if result.required_tool_choice:
        additions["required_tool_choice"] = result.required_tool_choice
    if result.requested_max_output_tokens:
        additions["requested_max_output_tokens"] = result.requested_max_output_tokens
    if result.expected_input_tokens:
        # A native compression guardrail may run after the ingress annotation.
        # Recount the current payload; an inherited pre-compression estimate is
        # not a user constraint. Only an explicit reroute override may add one.
        explicit_profile = explicit.get("request_profile") or {}
        estimated = explicit_profile.get("expected_input_tokens") if isinstance(explicit_profile, dict) else None
        additions["expected_input_tokens"] = max(
            result.expected_input_tokens, estimated if type(estimated) is int else 0
        )
    return dataclasses.replace(result, **additions)


def _has_media(messages: list[Any], kinds: str | tuple[str, ...]) -> bool:
    if isinstance(kinds, str):
        kinds = (kinds,)
    from plugins.request_contract import media_requirements

    vision, files, _ = media_requirements({"messages": messages})
    return (vision and bool(set(kinds) & {"image_url", "image", "input_image"})) or (
        files and bool(set(kinds) & {"file", "document", "input_file", "file_path", "notebook"})
    )


request_profile_router = RequestProfileRouter()
request_profile_callback = RequestProfileCallback()
