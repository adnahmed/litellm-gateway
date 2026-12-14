"""Native LiteLLM Router generations; publish only a complete validated snapshot."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path

import litellm
from gateway_runtime import activate, documents, read_json, revision_path, write_json
from gateway_router_adapter import uses_host_router, new_host_router, reconciliation_lock, retire_router
from litellm.types.router import RouterGeneralSettings
from plugins import gateway_revision

log = logging.getLogger("applypilot.gateway_reload")
ROOT = Path(os.getenv("GATEWAY_RUNTIME_DIR", "/gateway"))


@dataclass(eq=False)
class Snapshot:
    revision: str
    config: dict
    quotas: dict
    router: litellm.Router
    inflight: int = 0
    cache: dict = field(default_factory=dict)


HOST_ROUTER = uses_host_router()


if HOST_ROUTER:
    GenerationRouter = None
else:
    class GenerationRouter(litellm.Router):
        async def _ageneric_api_call_with_fallbacks_helper(self, model, original_generic_function, **kwargs):
            from plugins.stream_admission import admission_failure, admit_stream

            async def admitted_call(**deployment_kwargs):
                try:
                    response = await original_generic_function(**deployment_kwargs)
                except Exception as error:
                    recovery = await admission_failure(error, deployment_kwargs)
                    if recovery is not error:
                        raise recovery from error
                    raise
                return await admit_stream(response, deployment_kwargs)

            return await super()._ageneric_api_call_with_fallbacks_helper(model, admitted_call, **kwargs)

def _routing_callback(name):
    method = getattr(litellm.Router, name)
    if asyncio.iscoroutinefunction(method):

        async def callback(*args, **kwargs):
            return await method(gateway_revision.current().router, *args, **kwargs)
    else:

        def callback(*args, **kwargs):
            return method(gateway_revision.current().router, *args, **kwargs)

    callback.__name__ = name
    return callback


CALLBACKS = {
    "deployment_callback_on_success": "_async_success_callback",
    "sync_deployment_callback_on_success": "success_callback",
    "async_deployment_callback_on_failure": "_async_failure_callback",
    "deployment_callback_on_failure": "failure_callback",
}
if not HOST_ROUTER:
    for _name in CALLBACKS:
        setattr(GenerationRouter, _name, staticmethod(_routing_callback(_name)))


def validate_membership(router, config):
    actual = {str(row.get("model_info", {}).get("id")) for row in router.get_model_list()}
    # Synthetic router IDs are assigned deterministically by LiteLLM.
    physical = {str(row["model_info"]["id"]) for row in config["model_list"] if row.get("model_info", {}).get("id")}
    names = {row["model_name"] for row in router.get_model_list()}
    if not physical <= actual or len(router.get_model_list()) != len(config["model_list"]):
        raise ValueError("Native router did not register the entire candidate revision")
    if not {row["model_name"] for row in config["model_list"]} <= names:
        raise ValueError("Candidate revision lost a public model name")
    for row in config["model_list"]:
        if row["litellm_params"]["model"] == "auto_router/complexity_router":
            if row["model_name"] not in router.complexity_routers:
                raise ValueError("Candidate revision lost a complexity router")
            tiers = row["litellm_params"].get("complexity_router_config", {}).get("tiers", {})
            if any(member not in names for members in tiers.values() for member in members):
                raise ValueError("Complexity router references an absent family")


def prepare(revision, previous):
    from gateway_native_quotas import has_legacy_quota_hooks
    from litellm.proxy import proxy_server as proxy
    from litellm.secret_managers.main import get_secret

    path = revision_path(ROOT, revision)
    config, quotas = documents(path)
    for section in ("general_settings", "litellm_settings", "guardrails"):
        if config.get(section) != previous.config.get(section):
            raise ValueError(f"{section} changed: requires an explicit service deployment, not catalog refresh")
    if has_legacy_quota_hooks(config):
        raise ValueError("Legacy quota hooks found in new revision; regenerate with native routing")
    models = deepcopy(config["model_list"])
    for row in models:
        params = row["litellm_params"]
        for name, value in list(params.items()):
            if isinstance(value, str) and value.startswith("os.environ/"):
                params[name] = get_secret(value)
        complexity = params.get("complexity_router_config")
        if complexity:
            proxy.resolve_complexity_router_plugins(row["model_name"], complexity, str(path / "litellm.yaml"))
    settings = deepcopy(config.get("router_settings", {}))
    for name, value in list(settings.items()):
        if isinstance(value, str) and value.startswith("os.environ/"):
            settings[name] = get_secret(value)
    if isinstance(settings.get("plugins"), list):
        settings["plugins"] = proxy.resolve_routing_plugins(
            plugin_paths=settings["plugins"],
            config_file_path=str(path / "litellm.yaml"),
            source_label="router_settings.plugins",
        )
    unknown = set(settings) - set(litellm.Router.get_valid_args())
    if unknown:
        raise ValueError("Unsupported native router settings: " + ", ".join(sorted(unknown)))
    factory = new_host_router if HOST_ROUTER else GenerationRouter
    router = factory(
        model_list=models,
        **settings,
        cache_responses=litellm.cache is not None,
        router_general_settings=RouterGeneralSettings(async_only_mode=True),
        ignore_invalid_deployments=False,
    )
    try:
        validate_membership(router, config)
        old = {row["model_info"]["id"]: row for row in previous.router.get_model_list()}
        for row in router.get_model_list():
            identifier = row["model_info"]["id"]
            prior = old.get(identifier)
            if prior and prior["litellm_params"].get("max_parallel_requests") == row["litellm_params"].get(
                "max_parallel_requests"
            ):
                key = identifier + "_max_parallel_requests_client"
                semaphore = previous.router.cache.get_cache(key=key, local_only=True)
                if semaphore is not None:
                    router.cache.set_cache(key=key, value=semaphore, local_only=True)
        return Snapshot(revision, config, quotas, router)
    except BaseException:
        retire_router(router)
        raise


async def watch():
    from litellm.proxy import proxy_server as proxy

    retired = []
    while True:
        await asyncio.sleep(5)
        for snapshot in retired[:]:
            if snapshot.inflight == 0:
                retire_router(snapshot.router)
                retired.remove(snapshot)
        desired = None
        candidate = None
        try:
            desired = read_json(ROOT / "requested.json")["revision"]
            previous = gateway_revision.current()
            if desired == previous.revision:
                if (
                    read_json(ROOT / "applied.json", {}).get("revision") != desired
                    or read_json(ROOT / "serving.json", {}).get("revision") != desired
                ):
                    await asyncio.to_thread(record_applied, previous)
                continue
            failure = read_json(ROOT / "application-failure.json", {})
            if failure.get("revision") == desired and failure.get("retry_at", 0) > time.time():
                continue
            # Parsing and client construction do not block the serving event loop.
            candidate = await asyncio.to_thread(prepare, desired, previous)
            async with reconciliation_lock(proxy):
                if read_json(ROOT / "requested.json")["revision"] != desired:
                    retire_router(candidate.router)
                    continue
                await asyncio.to_thread(activate, ROOT, desired)
                # No await between these assignments: one event-loop commit point.
                gateway_revision.publish(candidate)
                proxy.llm_router = candidate.router
                proxy.llm_model_list = candidate.router.get_model_list()
                proxy.user_config_file_path = str(ROOT / "revisions" / desired / "litellm.yaml")
                if HOST_ROUTER:
                    retired.append(previous)
            await asyncio.to_thread(record_applied, candidate)
            (ROOT / "application-failure.json").unlink(missing_ok=True)
            log.warning("Gateway revision applied online: %s; previous inflight=%s", desired, previous.inflight)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            from plugins.provider_evidence import _redact

            detail = _redact(str(exc))[:500]
            if candidate is not None and gateway_revision.current() is candidate:
                log.error("Gateway revision serves online; status publication will retry: %s", type(exc).__name__)
                continue
            if candidate is not None:
                retire_router(candidate.router)
            log.error("Gateway live revision rejected; serving revision unchanged: %s: %s", type(exc).__name__, detail)
            try:
                write_json(
                    ROOT / "application-failure.json",
                    {
                        "revision": desired,
                        "failed_at": time.time(),
                        "retry_at": time.time() + 3600,
                        "error_type": type(exc).__name__,
                        "error": detail,
                    },
                )
            except OSError:
                log.error("Could not persist reload failure; live router remains available")


def record_applied(snapshot):
    write_json(
        ROOT / "applied.json",
        {"revision": snapshot.revision, "applied_at": time.time(), "mode": "live", "pid": os.getpid()},
    )
    write_json(
        ROOT / "serving.json", {"revision": snapshot.revision, "ready": True, "mode": "live", "pid": os.getpid()}
    )
    source_revision = os.getenv("GATEWAY_DEPLOYMENT_SOURCE_REVISION")
    if source_revision:
        write_json(
            ROOT / "deployment-source.json",
            {"source_revision": source_revision, "applied_revision": snapshot.revision, "applied_at": time.time()},
        )


def install():
    from litellm.proxy import proxy_server as proxy
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    process = ProxyBaseLLMRequestProcessing.base_process_llm_request

    @wraps(process)
    async def pinned_request(self, *args, **kwargs):
        snapshot = gateway_revision.current()
        if snapshot is not None and kwargs.get("llm_router") is not None:
            kwargs["llm_router"] = snapshot.router
        return await process(self, *args, **kwargs)

    ProxyBaseLLMRequestProcessing.base_process_llm_request = pinned_request
    reconcile = proxy.ProxyConfig.add_deployment

    @wraps(reconcile)
    async def file_owned_reconcile(self, *args, **kwargs):
        snapshot = gateway_revision.current()
        if snapshot is not None:
            ids = frozenset(snapshot.router.get_model_ids())
            return proxy.ReconcileOutcome(still_desired=ids, live_after=ids)
        return await reconcile(self, *args, **kwargs)

    proxy.ProxyConfig.add_deployment = file_owned_reconcile
    original = proxy.app.router.lifespan_context
    proxy.app.add_middleware(gateway_revision.RevisionMiddleware)

    @asynccontextmanager
    async def lifespan(app):
        async with original(app) as state:
            from gateway_hook_order import configure_pre_call_order

            configure_pre_call_order()
            revision = os.environ["GATEWAY_STARTUP_REVISION"]
            config, quotas = documents(revision_path(ROOT, revision))
            if proxy.store_model_in_db:
                raise ValueError("This file-owned atomic adapter cannot coexist with DB-owned model reconciliation")
            validate_membership(proxy.llm_router, config)
            startup_router = proxy.llm_router
            snapshot = prepare(revision, Snapshot(revision, config, quotas, startup_router))
            proxy.llm_router = snapshot.router
            proxy.llm_model_list = snapshot.router.get_model_list()
            gateway_revision.publish(snapshot)
            if HOST_ROUTER:
                retire_router(startup_router)
            else:
                for name, registry in CALLBACKS.items():
                    callbacks = getattr(litellm, registry)
                    callbacks[:] = [
                        callback
                        for callback in callbacks
                        if getattr(callback, "__self__", None) not in (startup_router, snapshot.router)
                    ]
                    callback = getattr(GenerationRouter, name)
                    if callback not in callbacks:
                        callbacks.append(callback)
            del startup_router
            record_applied(snapshot)
            task = asyncio.create_task(watch(), name="gateway-live-reload")
            try:
                yield state
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                write_json(ROOT / "serving.json", {"revision": gateway_revision.current().revision, "ready": False})

    proxy.app.router.lifespan_context = lifespan
