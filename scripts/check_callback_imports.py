"""Import the bundle's configured plugins through the *installed* LiteLLM loader.

Run in a disposable container, not in the running proxy process:
  docker compose -f docker-compose.litellm.yml run --rm --no-deps -T \
      --entrypoint python litellm /app/scripts/check_callback_imports.py

This checks imports, overridden callback signatures against the installed SDK,
and real keyword invocations of the local request-profile/output-validator hooks.
It is not a full proxy, Redis, provider, Prisma or HTTP lifecycle check. Other
stateful deployment hooks are signature-checked, not executed. Network attempts
are blocked. Built-ins remain outside this local-plugin check.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import inspect
import dataclasses
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def configured_targets(config: dict[str, Any]) -> tuple[list[tuple[str, str]], list[str]]:
    """Return ordered unique local callbacks/router plugins and skipped built-ins."""
    result: list[tuple[str, str]] = []
    skipped: list[str] = []
    settings = config.get("litellm_settings") or {}
    callbacks = settings.get("callbacks") or []
    if not isinstance(callbacks, list):
        raise ValueError("litellm_settings.callbacks must be a list")
    for value in callbacks:
        if isinstance(value, str) and value.startswith("plugins."):
            result.append((value, "callback"))
        else:
            skipped.append(value if isinstance(value, str) else "non-string callback configuration")

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "plugins" and isinstance(value, list):
                    for target in value:
                        if isinstance(target, str) and target.startswith("plugins."):
                            result.append((target, "router"))
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(config)
    return list(dict.fromkeys(result)), skipped


def _block_network(event: str, args: tuple[Any, ...]) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
        raise RuntimeError("Network access is disabled during the callback import check")


def _check_dataclass_contracts(instances: dict[str, Any]) -> None:
    """Inspect loaded functions' globals; do not hide the bug with a normal import."""
    target = instances.get("plugins.output_contract_validator.output_contract_validator")
    if target is not None:
        globals_ = target.async_post_call_success_deployment_hook.__func__.__globals__
        validation = globals_["Validation"]
        verdict = globals_["Verdict"]
        first, second = validation(verdict.ACCEPT, "ok"), validation(verdict.ACCEPT, "ok")
        assert first.diagnostics is not second.diagnostics
        try:
            first.reason = "changed"
        except dataclasses.FrozenInstanceError:
            pass
        else:
            raise AssertionError("Validation must remain frozen")
        schema = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
        request = {"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='{"ok": true}'), finish_reason="stop")])
        classify = globals_["validate_structured_completion"]
        assert classify(request, response).verdict is verdict.ACCEPT
        response.choices[0].message.content = '{"ok": "wrong-type"}'
        assert classify(request, response).verdict is verdict.SCHEMA_MISMATCH
        response.choices[0].message.content = None
        assert classify(request, response).verdict is verdict.RETRYABLE_INVALID_COMPLETION

    target = instances.get("plugins.request_profile_router.request_profile_callback")
    if target is not None:
        globals_ = target.async_pre_call_hook.__func__.__globals__
        profile = globals_["RequestProfile"](allowed_regions=("PK",))
        assert profile.to_dict()["allowed_regions"] == ["PK"]
        try:
            profile.task = "changed"
        except dataclasses.FrozenInstanceError:
            pass
        else:
            raise AssertionError("RequestProfile must remain frozen")
        result = globals_["_classify_body"]({"response_format": {"type": "json_schema"}, "stream": True})
        assert result.requires_json_schema and result.requires_streaming


# Local helpers called by the supported async_log_failure_event observer.
# Binding these documents local consistency, NOT an installed deployment hook.
_LOCAL_ONLY_HOOK_SHAPES = {
    "async_post_call_failure_deployment_hook": (
        "request_data", "exception", "call_type", "fallback_depth"
    ),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _check_callback_signatures(
    instances: dict[str, Any], custom_logger: type
) -> tuple[int, int]:
    """Bind installed SDK argument names, rather than assuming import == usable.

    Check required-only and all-named arguments, so accidental new required
    parameters and renamed optional ones are both caught. Do not run quota,
    Redis, egress or monitoring methods with synthetic traffic.
    """
    checked = 0
    local_only = 0
    errors = []
    for ref, instance in instances.items():
        if not isinstance(instance, custom_logger):
            continue
        names = set()
        for cls in type(instance).__mro__:
            if cls is custom_logger:
                break
            names.update(name for name, value in vars(cls).items()
                         if name.startswith("async_") and callable(value))
        for name in sorted(names):
            override = getattr(instance, name)
            base = getattr(custom_logger, name, None)
            sig = inspect.signature(override)
            if base is None:
                keys = _LOCAL_ONLY_HOOK_SHAPES.get(name)
                if keys:
                    try:
                        sig.bind(**dict.fromkeys(keys, None))
                        sig.bind(**dict.fromkeys(keys[:-1], None))
                    except TypeError as exc:
                        errors.append(f"{ref}.{name}: {exc}")
                    local_only += 1
                print(f"NOT VERIFIED by installed SDK (local shape only): {ref}.{name}", flush=True)
                continue
            parameters = [p for p in inspect.signature(base).parameters.values()
                          if p.name not in {"self", "cls"}]
            positional = [None for p in parameters if p.kind is p.POSITIONAL_ONLY]
            named = {p.name: None for p in parameters
                     if p.kind in {p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY}}
            required = {p.name: None for p in parameters
                        if p.kind in {p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY}
                        and p.default is p.empty}
            try:
                if inspect.iscoroutinefunction(base) and not inspect.iscoroutinefunction(override):
                    raise TypeError("SDK coroutine overridden by a non-coroutine")
                sig.bind(*positional, **required)
                sig.bind(*positional, **named)
                checked += 1
            except TypeError as exc:
                errors.append(f"{ref}.{name}: {exc}")
    if errors:
        raise TypeError("Callback signature mismatch:\n" + "\n".join(errors))
    _require(checked > 0, "No installed callback signatures were checked")
    return checked, local_only


async def _check_request_hook_calls(instances: dict[str, Any], sdk: Any) -> int:
    """Call the exact exported hooks, with the proxy's named arguments.

    Uses the real ModelResponse/InternalServerError when run in the image.
    No Router request is dispatched and no quota/egress/Redis state is changed.
    The failure probe enters the SDK but always stops in its pre-call hook.
    """
    target = instances.get("plugins.request_profile_router.request_profile_callback")
    _require(target is not None, "Request-profile callback is not configured; cannot test this failure")
    auth, cache = object(), object()
    request = {
        "model": "agent-structured",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "fixture"}}]}],
        "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        "stream": True,
        "max_tokens": 256,
        "metadata": {"trace": "keep"},
        "litellm_metadata": {"trace": "keep-other"},
    }
    original = copy.deepcopy(request)
    result = await target.async_pre_call_hook(
        user_api_key_dict=auth, cache=cache, data=request, call_type="acompletion"
    )
    _require(result is request, "Request hook must return the request dictionary")
    p = request["metadata"]["request_profile"]
    _require(all(p[k] for k in ("requires_json_schema", "requires_tools", "requires_vision", "requires_streaming")),
             "Request-body capability signals were not preserved")
    _require(p["requested_max_output_tokens"] == 256 and p["required_tool_choice"] == "lookup",
             "Output budget/tool choice was not classified")
    _require(request["litellm_metadata"]["request_profile"] == p, "Metadata buckets disagree")
    expected = copy.deepcopy(original)
    expected["drop_params"] = False
    expected["metadata"]["request_profile"] = p
    request_id = request["metadata"].get("_applypilot_request_id")
    _require(isinstance(request_id, str) and len(request_id) == 32, "Logical attempt identity missing")
    expected["metadata"]["_applypilot_request_id"] = request_id
    expected["metadata"]["logical_task_id"] = request_id
    expected["metadata"]["applypilot_requested_alias"] = "agent-structured"
    expected["metadata"]["applypilot_workload"] = "background"
    for name in ("_applypilot_request_id", "logical_task_id", "applypilot_requested_alias", "applypilot_workload"):
        expected["litellm_metadata"][name] = expected["metadata"][name]
    expected["litellm_metadata"]["request_profile"] = p
    expected["metadata"]["_applypilot_output_contract"] = request["metadata"]["_applypilot_output_contract"]
    expected["litellm_metadata"]["_applypilot_output_contract"] = request["metadata"]["_applypilot_output_contract"]
    expected["fallbacks"] = request["fallbacks"]
    _require(request == expected, "Request content outside profile metadata changed")

    explicit = {"model": "agent-general", "metadata": {"reroute": {"request_profile": {"task": "explicit", "requires_tools": True}}}}
    result = await target.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=explicit, call_type="acompletion")
    _require(result["metadata"]["request_profile"]["task"] == "explicit", "Explicit annotation lost precedence")

    plain = {"model": "agent-general", "messages": [{"role": "user", "content": "Hello"}]}
    result = await target.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=plain, call_type="acompletion")
    _require(result is plain and not plain["metadata"]["request_profile"]["requires_json_schema"],
             "Plain chat must not become a schema request")

    local_schema = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
    local_request = {
        "model": "agent-fast",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "metadata": {
            "output_enforcement": "local_validate",
            "task_kind": "outreach_draft",
            "local_json_schema": local_schema,
        },
    }
    result = await target.async_pre_call_hook(
        user_api_key_dict=auth, cache=cache, data=local_request, call_type="acompletion"
    )
    _require(result["model"] == "agent-fast" and result["metadata"]["local_json_track"] == "agent-fast",
             "Local JSON admission must preserve the requested workload track")

    output = instances.get("plugins.output_contract_validator.output_contract_validator")
    _require(output is not None, "Output validator is not configured; cannot test response contract")
    request = {"model": "callback-contract-test", "response_format": {
        "type": "json_schema", "json_schema": {"schema": {
            "type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}
        }}
    }}
    good = sdk.ModelResponse(model="callback-contract-test", choices=[{
        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}
    }])
    result = await output.async_post_call_success_deployment_hook(
        request_data=request, response=good, call_type="acompletion")
    _require(result is None, "Validator must continue later success observers")
    bad = sdk.ModelResponse(model="callback-contract-test", choices=[{
        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": "wrong"}'}
    }])
    try:
        await output.async_post_call_success_deployment_hook(
            request_data=request, response=bad, call_type="acompletion")
    except sdk.InternalServerError as error:
        _require(error._applypilot_received_response is bad, "Rejected output lost provider usage evidence")
    else:
        raise AssertionError("Validator silently accepted a schema-invalid response")
    # Exercise the installed SDK dispatcher, not just direct hook signatures.
    from litellm.integrations.custom_logger import CustomLogger
    class Observer(CustomLogger):
        async def async_post_call_success_deployment_hook(self, request_data, response, call_type):
            seen.append(response)
    seen = []
    old_callbacks = sdk.callbacks
    try:
        sdk.callbacks = [output, Observer()]
        from litellm.utils import async_post_call_success_deployment_hook
        returned = await async_post_call_success_deployment_hook(request, good, "acompletion")
        _require(returned is good and seen == [good], "Valid output skipped downstream observers")
    finally:
        sdk.callbacks = old_callbacks
    # Exercise failure delivery through the installed SDK itself. The probe's
    # pre-hook ALWAYS raises before any provider request; the process-wide
    # network audit guard remains active as a second layer of protection.
    failures = []
    delivered = asyncio.Event()
    sentinel = sdk.InternalServerError(message="applypilot-lifecycle-fixture",
                                       model="openai/gpt-4o-mini", llm_provider="openai")
    class FailureProbe(CustomLogger):
        async def async_pre_call_deployment_hook(self, kwargs, call_type):
            kwargs.setdefault("metadata", {})["lifecycle_fixture"] = "physical-attempt"
            raise sentinel

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            failures.append(kwargs.get("exception"))
            delivered.set()

    old_callbacks = sdk.callbacks
    try:
        sdk.callbacks = [FailureProbe()]
        try:
            await sdk.acompletion(model="openai/gpt-4o-mini", api_key="offline-fixture-not-a-key",
                                  messages=[{"role": "user", "content": "fixture"}],
                                  metadata={"lifecycle_fixture": "not-yet-admitted"}, num_retries=0)
        except Exception as raised:
            await asyncio.wait_for(delivered.wait(), timeout=5)
            _require(len(failures) == 1 and failures[0] is raised,
                     "Native async_log_failure_event did not deliver the SDK failure once")
            _require("applypilot-lifecycle-fixture" in str(raised),
                     "SDK failed before the physical deployment probe ran")
        else:
            raise AssertionError("Failure probe unexpectedly succeeded")
    finally:
        sdk.callbacks = old_callbacks
    return 8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/app/config.yaml"))
    args = parser.parse_args()
    config_file = args.config.resolve(strict=True)
    if sys.flags.optimize:
        raise RuntimeError("Run the callback contract check without python -O/PYTHONOPTIMIZE")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(config_file.parent))
    # The smoke process uses the installed cost map, never its remote updater.
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    sys.addaudithook(_block_network)

    import yaml
    import litellm
    import importlib.metadata
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.types_utils.utils import get_instance_fn

    config = yaml.safe_load(config_file.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Expected a mapping in the LiteLLM configuration")
    targets, skipped = configured_targets(config)
    if not targets:
        raise ValueError("No bundle plugin references found; this is not a valid smoke check")
    print(f"LiteLLM {importlib.metadata.version('litellm')} | real get_instance_fn | network blocked", flush=True)
    instances: dict[str, Any] = {}
    failures: list[str] = []
    for value, kind in targets:
        try:
            instance = get_instance_fn(value=value, config_file_path=str(config_file))
            if kind == "callback" and not isinstance(instance, CustomLogger):
                raise TypeError("Configured callback is not a CustomLogger")
            if kind == "router" and not callable(getattr(instance, "run", None)):
                raise TypeError("Configured routing plugin has no callable run method")
            instances[value] = instance
            print(f"PASS {value}", flush=True)
        except Exception as exc:
            failures.append(value)
            print(f"FAIL {value}: {type(exc).__name__}: {exc}", flush=True)
    for value in skipped:
        print(f"NOT TESTED (built-in/non-local callback): {value}", flush=True)
    if failures:
        print(f"FAILED: {len(failures)} of {len(targets)} local plugin imports", flush=True)
        return 1
    try:
        _check_dataclass_contracts(instances)
        checked, local_only = _check_callback_signatures(instances, CustomLogger)
        calls = asyncio.run(_check_request_hook_calls(instances, litellm))
    except Exception as exc:
        print(f"FAIL callback contract: {type(exc).__name__}: {exc}", flush=True)
        return 1
    print(f"PASS: {len(targets)} local plugin imports + {checked} installed-SDK signatures "
          f"+ {calls} request/response hook scenarios", flush=True)
    if local_only:
        print(f"{local_only} local helper signatures checked; failure observation uses native async_log_failure_event.", flush=True)
    print("This is not a full HTTP gateway, Redis/egress, or provider-connectivity test.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
