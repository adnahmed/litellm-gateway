"""Offline build contracts for the image-specific selected-tier/retry backports.

Default: import the real installed LiteLLM and test its actual Router methods.
Provider execution, pre-router decisions, healthy deployment lists, cooldown
lookups and logging sinks are mocked. No provider credentials or inference.
Host tests reuse this suite on AST-extracted methods from the hash-verified
image export; that is source-level testing, NOT a complete SDK/Docker run.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch


def build_suite(api):
    llm, Router, fh = api.litellm, api.Router, api.fallback_module
    record = fh.record_pre_routing_selection
    get_selection = fh.get_pre_routing_selection
    resolve = fh.get_fallback_model_group_for_lookup_groups

    class BackportContracts(unittest.TestCase):
        def setUp(self):
            # Side effects, not control-flow methods, are replaced.
            for module, name in (
                (api.router_module, "_async_get_cooldown_deployments_with_debug_info"),
                (fh, "log_success_fallback_event"), (fh, "log_failure_fallback_event"),
            ):
                p = patch.object(module, name, new_callable=AsyncMock)
                mock = p.start()
                mock.return_value = []
                self.addCleanup(p.stop)

        def error(self, cls=None, model="test"):
            return (cls or llm.InternalServerError)(message="offline contract failure", model=model, llm_provider="openai")

        def router(self, fallbacks=None, *, selections=None, failures=None, passthrough=False):
            # Avoid real constructor services/clients. The methods tested below
            # are the actual class methods; only their external dependencies are mocked.
            r = object.__new__(Router)
            r.fallbacks = fallbacks if fallbacks is not None else []
            r.context_window_fallbacks = None
            r.content_policy_fallbacks = None
            r.max_fallbacks = 6
            r.num_retries = 0
            r.retry_policy = None
            r.model_group_retry_policy = {}
            r.enable_weighted_failover = False
            r.previous_models = []
            r.routing_strategy = "simple-shuffle"
            r.get_model_list = Mock(return_value=[])
            r._get_routing_context = Mock(return_value=("simple-shuffle", None))
            r._handle_mock_testing_fallbacks = Mock()
            r._handle_mock_testing_rate_limit_error = Mock()
            r._time_to_sleep_before_retry = Mock(return_value=0)
            r._async_get_healthy_deployments = AsyncMock(return_value=([{}, {}], [{}, {}]))
            selections = selections or {}
            failures = failures or {}
            calls = []

            async def pre_hook(model, **kwargs):
                selected = selections.get(model)
                return SimpleNamespace(model=selected, messages=kwargs.get("messages")) if selected else None

            async def healthy(model, **kwargs):
                return {"model_info": {"id": model}, "litellm_params": {"use_in_pass_through": True}}

            r.async_pre_routing_hook = AsyncMock(side_effect=pre_hook)
            r.async_get_healthy_deployments = AsyncMock(side_effect=healthy)

            async def transport(original_function, *args, **kwargs):
                select = r.async_get_available_deployment_for_pass_through if passthrough else r.async_get_available_deployment
                deployment = await select(model=kwargs["model"], request_kwargs=kwargs, messages=kwargs.get("messages"))
                selected = deployment["model_info"]["id"]
                calls.append((kwargs["model"], selected, kwargs.copy()))
                failure = failures.get(selected)
                if failure is not None:
                    raise failure
                return llm.ModelResponse(model=selected, choices=[{"message": {"role": "assistant", "content": f"ok:{selected}"}}])

            r.make_call = AsyncMock(side_effect=transport)
            return r, calls

        def call(self, r, model="public", **kwargs):
            kwargs.setdefault("metadata", {"model_group": model})
            kwargs.setdefault("messages", [{"role": "user", "content": "offline"}])
            original = lambda: None
            original.__name__ = "_ageneric_api_call_with_fallbacks_helper" if "litellm_metadata" in kwargs else "_acompletion"
            return asyncio.run(r.async_function_with_fallbacks(model=model, original_function=original, **kwargs))

        def test_shallow_copy_records_only_internal_bucket(self):
            for bucket in ("metadata", "litellm_metadata"):
                with self.subTest(bucket=bucket):
                    request = {"model": "public", bucket: {"model_group": "routed"}}
                    if bucket == "litellm_metadata":
                        request["metadata"] = {"user_field": "retained"}
                    record(dict(request), "selected")
                    self.assertEqual(fh.fallback_lookup_groups(request, "public"), ("selected", "routed", "public"))
                    if bucket == "litellm_metadata":
                        self.assertEqual(request["metadata"], {"user_field": "retained"})

        def test_clear_both_buckets_and_deduplicate(self):
            request = {"metadata": {"pre_routing_selected_model": "forged"}, "litellm_metadata": {"pre_routing_selected_model": "stale", "model_group": "public"}}
            fh.clear_pre_routing_selection(request)
            self.assertIsNone(get_selection(request))
            record(request, "public")
            self.assertEqual(fh.fallback_lookup_groups(request, "public"), ("public",))

        def test_absent_or_malformed_metadata_is_tolerated(self):
            for request in (None, {}, {"metadata": None}, {"metadata": "text"}, {"metadata": {"pre_routing_selected_model": 123}}):
                with self.subTest(request=request):
                    record(request, "chosen")
                    fh.clear_pre_routing_selection(request)
                    if request is not None:
                        self.assertIsNone(get_selection(request))

        def test_specific_lookup_precedence_and_wildcard(self):
            cases = [
                ([{"*": ["generic"]}, {"public": ["specific"]}], ("selected", "public"), ["specific"]),
                ([{"selected": ["first"]}, {"public": ["last"]}], ("selected", "public"), ["first"]),
                ([{"*": ["generic"]}], ("selected", "public"), ["generic"]),
                ([{"selected": []}, {"*": ["generic"]}], ("selected", "public"), []),
                ([{"selected": ["stripped"]}], ("openai/selected", "public"), ["stripped"]),
                ([], ("selected",), None), ([], (), None),
            ]
            for fallbacks, groups, expected in cases:
                with self.subTest(groups=groups, fallbacks=fallbacks):
                    self.assertEqual(resolve(fallbacks, groups)[0], expected)

        def test_yaml_alias_list_identity_does_not_change_precedence(self):
            shared = ["same-list"]
            fallbacks = [{"*": shared}, {"selected": shared}, {"public": ["wrong"]}]
            self.assertIs(resolve(fallbacks, ("selected", "public"))[0], shared)

        def test_selected_lane_fallback_through_real_entrypoint(self):
            for bucket in ("metadata", "litellm_metadata"):
                for passthrough in (False, True):
                    with self.subTest(bucket=bucket, passthrough=passthrough):
                        r, calls = self.router([{"lane-a": ["lane-b"]}], selections={"public": "lane-a"}, failures={"lane-a": self.error()}, passthrough=passthrough)
                        result = self.call(r, **{bucket: {"model_group": "public"}})
                        self.assertEqual([c[:2] for c in calls], [("public", "lane-a"), ("lane-b", "lane-b")])
                        self.assertEqual(result.choices[0].message.content, "ok:lane-b")
                        self.assertEqual(fh.log_success_fallback_event.call_args.kwargs["original_model_group"], "public")

        def test_ordinary_non_router_group_is_unchanged(self):
            r, calls = self.router([{"plain": ["backup"]}], failures={"plain": self.error()})
            self.call(r, "plain")
            self.assertEqual([c[0] for c in calls], ["plain", "backup"])

        def test_caller_cannot_inject_selected_tier(self):
            r, calls = self.router([{"public": ["backup"]}, {"forged": ["wrong"]}], failures={"public": self.error()})
            self.call(r, metadata={"model_group": "public", "pre_routing_selected_model": "forged"}, litellm_metadata={"model_group": "public", "pre_routing_selected_model": "forged"})
            self.assertEqual([c[0] for c in calls], ["public", "backup"])

        def test_recursive_hop_uses_its_own_selected_tier(self):
            r, calls = self.router([{"lane-a": ["bridge"]}, {"lane-b": ["final"]}], selections={"public": "lane-a", "bridge": "lane-b"}, failures={"lane-a": self.error(), "lane-b": self.error()})
            self.call(r)
            self.assertEqual([c[:2] for c in calls], [("public", "lane-a"), ("bridge", "lane-b"), ("final", "final")])

        def test_recursive_plain_hop_does_not_reuse_previous_tier(self):
            r, calls = self.router([{"lane-a": ["bridge"]}, {"bridge": ["final"]}], selections={"public": "lane-a"}, failures={"lane-a": self.error(), "bridge": self.error()})
            self.call(r)
            self.assertEqual([c[0] for c in calls], ["public", "bridge", "final"])

        def test_failed_selected_tier_not_retried_as_bare_fallback(self):
            for first in ("lane-a", {"model": "lane-a"}):
                with self.subTest(first=first):
                    r, calls = self.router([{"lane-a": [first, "backup"]}], selections={"public": "lane-a"}, failures={"lane-a": self.error()})
                    self.call(r)
                    self.assertEqual([c[0] for c in calls], ["public", "backup"])

        def test_cycle_is_not_rewalked(self):
            r, calls = self.router([{"a": ["b"]}, {"b": ["a", "c"]}], failures={"a": self.error(), "b": self.error()})
            self.call(r, "a")
            self.assertEqual([c[0] for c in calls], ["a", "b", "c"])

        def test_special_error_fallbacks_use_selected_tier(self):
            for cls, attr in ((llm.ContextWindowExceededError, "context_window_fallbacks"), (llm.ContentPolicyViolationError, "content_policy_fallbacks")):
                with self.subTest(error=cls.__name__):
                    r, calls = self.router(selections={"public": "lane-a"}, failures={"lane-a": self.error(cls)})
                    setattr(r, attr, [{"public": ["wrong"]}, {"lane-a": ["special-backup"]}])
                    self.call(r)
                    self.assertEqual([c[0] for c in calls], ["public", "special-backup"])

        def test_disabled_fallbacks_remain_disabled(self):
            error = self.error()
            r, calls = self.router([{"lane-a": ["backup"]}], selections={"public": "lane-a"}, failures={"lane-a": error})
            with self.assertRaises(type(error)):
                self.call(r, disable_fallbacks=True)
            self.assertEqual(len(calls), 1)

        def test_max_depth_is_respected(self):
            r, calls = self.router([{"a": ["b"]}, {"b": ["c"]}], failures={"a": self.error(), "b": self.error()})
            r.max_fallbacks = 1
            with self.assertRaises(llm.InternalServerError):
                self.call(r, "a")
            self.assertEqual([c[0] for c in calls], ["a", "b"])

        def test_nonstandard_fallbacks_still_override_params(self):
            r, calls = self.router([{"model": "backup", "temperature": 0.25}], failures={"public": self.error()})
            self.call(r)
            self.assertEqual([c[0] for c in calls], ["public", "backup"])
            self.assertEqual(calls[-1][2]["temperature"], 0.25)

        def test_provider_scoped_files_do_not_cross_groups(self):
            r, calls = self.router([{"public": ["other-provider"]}], failures={"public": self.error()})
            with self.assertRaises(llm.InternalServerError):
                self.call(r, input_file_id="file-test")
            self.assertEqual([c[0] for c in calls], ["public"])

        def test_internal_server_policy_models_and_mappings(self):
            error = self.error()
            for count in (0, 1, 3):
                for policy in ({"InternalServerErrorRetries": count}, api.RetryPolicy(InternalServerErrorRetries=count)):
                    with self.subTest(count=count, policy=type(policy).__name__):
                        self.assertEqual(api.retry(error, retry_policy=policy), count)
            self.assertIsNone(api.retry(error, retry_policy=None))
            self.assertIsNone(api.retry(error, retry_policy=api.RetryPolicy()))

        def test_model_group_retry_policy_takes_precedence(self):
            self.assertEqual(api.retry(self.error(), retry_policy={"InternalServerErrorRetries": 5}, model_group="lane-a", model_group_retry_policy={"lane-a": api.RetryPolicy(InternalServerErrorRetries=0)}), 0)

        def test_existing_error_policies_are_unchanged(self):
            for name, field in (("AuthenticationError", "AuthenticationErrorRetries"), ("Timeout", "TimeoutErrorRetries"), ("RateLimitError", "RateLimitErrorRetries"), ("ContentPolicyViolationError", "ContentPolicyViolationErrorRetries"), ("BadRequestError", "BadRequestErrorRetries")):
                with self.subTest(name=name):
                    policy = api.RetryPolicy(**{field: 2, "InternalServerErrorRetries": 0})
                    self.assertEqual(api.retry(self.error(getattr(llm, name)), retry_policy=policy), 2)

        def test_zero_server_retries_avoids_global_retry_loop(self):
            r, calls = self.router([{"public": ["backup"]}], failures={"public": self.error()})
            r.num_retries = 4
            r.retry_policy = api.RetryPolicy(InternalServerErrorRetries=0)
            self.call(r)
            self.assertEqual([c[0] for c in calls], ["public", "backup"])

        def test_positive_server_retries_obey_budget(self):
            r, calls = self.router(failures={"public": self.error()})
            r.retry_policy = api.RetryPolicy(InternalServerErrorRetries=3)
            with self.assertRaises(llm.InternalServerError):
                self.call(r)
            self.assertEqual(len(calls), 4)  # initial attempt + three retries

    return unittest.defaultTestLoader.loadTestsFromTestCase(BackportContracts)


def main() -> None:
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    if importlib.metadata.version("litellm") != "1.98.0":
        raise SystemExit("This verifier requires the pinned LiteLLM 1.98.0 image.")
    # Fail rather than contact a model/catalog endpoint from a build test.
    with patch("socket.socket.connect", side_effect=RuntimeError("Network disabled in build contract")), patch("socket.socket.connect_ex", side_effect=RuntimeError("Network disabled in build contract")):
        import litellm
        import fastjsonschema
        from litellm.router_utils.get_retry_from_policy import get_num_retries_from_retry_policy
        from litellm.types.router import RetryPolicy
        fastjsonschema.compile({"type": "object"})({})
        api = SimpleNamespace(litellm=litellm, Router=litellm.Router,
            router_module=importlib.import_module("litellm.router"),
            fallback_module=importlib.import_module("litellm.router_utils.fallback_event_handlers"),
            retry=get_num_retries_from_retry_policy, RetryPolicy=RetryPolicy)
        result = unittest.TextTestRunner(verbosity=2).run(build_suite(api))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f"Verified LiteLLM 1.98.0: {result.testsRun} offline Router/fallback/retry contracts passed", flush=True)


if __name__ == "__main__":
    main()
