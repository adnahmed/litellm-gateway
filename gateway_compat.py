"""Version-independent checks for the gateway's remaining upstream interfaces.

No provider calls, Redis writes, source mutation, or version equality assertions.
The CLI is also used by the derived :latest image build. A passing structural
check does not certify all provider behavior or a future moving-tag release.
"""
from __future__ import annotations

import argparse
import asyncio
from importlib.metadata import version
import inspect
import os
from pathlib import Path
import sys


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError("Incompatible upstream gateway interface: " + message)


def check_gateway_interfaces() -> None:
    from warp_egress.transport_patch import validate_transport_contract
    validate_transport_contract()
    import litellm
    from litellm.proxy import proxy_server as proxy
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.types.router import RouterGeneralSettings
    from litellm.router_strategy.complexity_router.config import ComplexityRouterConfig

    from litellm.integrations.custom_logger import CustomLogger
    for name in ("async_filter_deployments", "async_pre_call_deployment_hook", "async_post_call_streaming_iterator_hook"):
        _require(callable(getattr(CustomLogger, name, None)), "CustomLogger." + name)

    # Check basic routing only. Do not require optional context features that
    # may be absent from the image currently published as :latest.
    ComplexityRouterConfig(
        tiers={key: "interface-check" for key in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")},
    )

    process = ProxyBaseLLMRequestProcessing.base_process_llm_request
    _require(inspect.iscoroutinefunction(process), "async request processing")
    _require("llm_router" in inspect.signature(process).parameters, "request llm_router")
    _require(inspect.iscoroutinefunction(proxy.ProxyConfig.add_deployment), "async model reconciliation")
    from gateway_router_adapter import reconciliation_lock, uses_host_router
    reconciliation_lock(proxy)
    inspect.signature(proxy.ReconcileOutcome).bind(still_desired=frozenset(), live_after=frozenset())
    inspect.signature(proxy.resolve_complexity_router_plugins).bind("alias", {}, None)
    inspect.signature(proxy.resolve_routing_plugins).bind(
        plugin_paths=[], config_file_path=None, source_label="compatibility")
    _require(callable(proxy.app.router.lifespan_context), "FastAPI lifespan")
    RouterGeneralSettings(async_only_mode=True)
    for name in ("get_valid_args", "get_model_list", "get_model_ids"):
        _require(callable(getattr(litellm.Router, name, None)), "Router." + name)
    if uses_host_router():
        from litellm.router import build_router_config, router_arguments
        from litellm.router_python_host import PythonHost
        for name in ("registry", "apply", "observe", "retire", "from_config"):
            _require(callable(getattr(litellm.Router, name, None)), "host Router." + name)
        inspect.signature(litellm.Router.from_config).bind(None, host=PythonHost())
        inspect.signature(PythonHost.invoke).bind(PythonHost(), "acompletion")
        _require(callable(build_router_config) and callable(router_arguments), "host router configuration")
    else:
        helper = getattr(litellm.Router, "_ageneric_api_call_with_fallbacks_helper", None)
        _require(inspect.iscoroutinefunction(helper), "async generic deployment boundary")
        inspect.signature(helper).bind(None, model="interface-check", original_generic_function=None)
    for name, registry in {
        "deployment_callback_on_success": "_async_success_callback",
        "sync_deployment_callback_on_success": "success_callback",
        "async_deployment_callback_on_failure": "_async_failure_callback",
        "deployment_callback_on_failure": "failure_callback",
    }.items():
        _require(callable(getattr(litellm.Router, name, None)), "Router." + name)
        _require(isinstance(getattr(litellm, registry, None), list), registry)


def check_config(path: Path) -> None:
    """Validate generated policy without resolving credentials or calling models."""
    import litellm
    import yaml
    from litellm.router_strategy.complexity_router.config import ComplexityRouterConfig
    with path.open(encoding="utf-8") as handle:
        config = yaml.load(handle, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    _require(isinstance(config, dict), "configuration mapping")
    unknown = set(config.get("router_settings", {})) - set(litellm.Router.get_valid_args())
    _require(not unknown, "unsupported router settings: " + ", ".join(sorted(unknown)))
    _require(config.get("router_settings", {}).get("enable_pre_call_checks") is True,
             "enable_pre_call_checks must remain enabled")
    count = 0
    for row in config.get("model_list", []):
        params = row.get("litellm_params", {})
        if params.get("model") != "auto_router/complexity_router":
            continue
        policy = params.get("complexity_router_config", {})
        # Dotted-path plugins are resolved by the proxy; validate the remaining
        # native router settings here without importing application callbacks.
        native_policy = {key: value for key, value in policy.items() if key != "plugins"}
        ComplexityRouterConfig.model_validate(native_policy)
        count += 1
    from litellm.types.router import RetryPolicy
    policy = config.get("router_settings", {}).get("retry_policy", {})
    fields = getattr(RetryPolicy, "model_fields", None) or getattr(RetryPolicy, "__fields__", {})
    _require(not (set(policy) - set(fields)), "unsupported retry policy fields")
    RetryPolicy(**policy)
    if any((row.get("litellm_params") or {}).get("guardrail") == "headroom"
           for row in config.get("guardrails", [])):
        from importlib.util import find_spec
        _require(find_spec("litellm.proxy.guardrails.guardrail_hooks.headroom") is not None,
                 "installed image does not include the optional Headroom guardrail")
    _require(count > 0, "no auto-router aliases found")
    print(f"PASS: {count} generated router policies; credentials were not resolved")


async def _transport_smoke() -> None:
    """Construct both proxied clients and exercise guards without sending traffic."""
    import httpx
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    from warp_egress.context import EgressContext, current_egress
    from warp_egress.transport_patch import (
        MissingEgressContext, _direct_request_guard, install_proxy_transport,
    )
    install_proxy_transport()
    old = os.environ.get("EGRESS_ENABLED")
    os.environ["EGRESS_ENABLED"] = "true"
    token = current_egress.set(None)
    asynchronous = synchronous = retry_client = None
    try:
        asynchronous = AsyncHTTPHandler(timeout=1)
        synchronous = HTTPHandler(timeout=1)
        for handler in (asynchronous, synchronous):
            _require(bool(handler.client.event_hooks.get("request")), "default-client send guard")
        try:
            _direct_request_guard(httpx.Request("GET", "https://example.invalid/"))
        except MissingEgressContext:
            pass
        else:
            raise RuntimeError("Direct public egress guard did not reject the request")
        _direct_request_guard(httpx.Request("GET", "http://127.0.0.1/"))
        request = httpx.Request("GET", "https://example.invalid/")
        # HTTP and SOCKS endpoints are constructor fixtures only. No socket is opened.
        for proxy in ("http://127.0.0.1:9", "socks5://127.0.0.1:9"):
            current_egress.set(EgressContext("check", "CHECK", "check", proxy))
            ac, sc = asynchronous.client, synchronous.client
            _require(ac is asynchronous.client and sc is synchronous.client, "proxy client reuse")
            _require(ac is not asynchronous._client and sc is not synchronous._client,
                     "separate default and proxy clients")
            for hook in ac.event_hooks.get("request", []):
                await hook(request)
            for hook in sc.event_hooks.get("request", []):
                hook(request)
            retry_client = asynchronous.create_client(timeout=1, event_hooks=None)
            _require(retry_client is not ac, "retry must get a fresh proxied client")
            await retry_client.aclose()
            retry_client = None
        current_egress.set(None)
        rejected = False
        for hook in sc.event_hooks.get("request", []):
            try:
                hook(request)
            except MissingEgressContext:
                rejected = True
        _require(rejected, "a stale proxy client must reject a missing lease")
    finally:
        current_egress.set(None)
        try:
            if retry_client is not None:
                await retry_client.aclose()
            if asynchronous is not None:
                await asynchronous.close()
            if synchronous is not None:
                synchronous.close()
        finally:
            current_egress.reset(token)
            if old is None:
                os.environ.pop("EGRESS_ENABLED", None)
            else:
                os.environ["EGRESS_ENABLED"] = old
    print("PASS: HTTP/SOCKS client construction, reuse, retry isolation and send guards (no traffic)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--smoke", action="store_true", help="also construct guarded proxy clients; no network calls")
    args = parser.parse_args()
    try:
        check_gateway_interfaces()
        print("PASS: gateway integration interfaces; installed LiteLLM " + version("litellm") + " (informational only)")
        if args.config:
            check_config(args.config)
        if args.smoke:
            asyncio.run(_transport_smoke())
    except Exception as exc:
        # Do not dump environment values, request content, credentials or stack locals.
        detail = str(exc) if str(exc).startswith("Incompatible ") else type(exc).__name__
        print("FAIL: upstream compatibility check: " + detail + "; "
              "review the installed image and gateway interfaces before deploying", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
