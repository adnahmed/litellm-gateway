"""Provider-free regressions for native admission, key selection and stream integrity."""

from __future__ import annotations

import json
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import litellm
from gateway_live import GenerationRouter
from plugins.request_profile_router import RequestProfile, compatible_fallbacks, credential_retry_policies
from plugins.runtime_resilience import RuntimeResilience, runtime_resilience_callback
from plugins.stream_admission import _prelude, admit_stream
from warp_egress.callback import warp_egress_callback
from warp_egress.context import EgressContext, current_egress, request_egress
from warp_egress.stream import stream_lease
from warp_egress.transport_patch import MissingEgressContext


class Source:
    def __init__(self, chunks, error=None):
        self.chunks = iter(chunks)
        self.error = error
        self.reads = 0
        self.closed = False
        self.leases = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.reads += 1
        self.leases.append(current_egress.get())
        try:
            return next(self.chunks)
        except StopIteration:
            if self.error is not None:
                raise self.error
            raise StopAsyncIteration

    async def aclose(self):
        self.closed = True


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch("warp_egress.callback._enabled", return_value=False))
        self.runtime_failure = self.stack.enter_context(
            patch.object(runtime_resilience_callback, "async_post_call_failure_deployment_hook", new_callable=AsyncMock)
        )
        self.egress_failure = self.stack.enter_context(
            patch.object(warp_egress_callback, "async_post_call_failure_deployment_hook", new_callable=AsyncMock)
        )
        token = request_egress.set({})
        self.addCleanup(request_egress.reset, token)

    async def test_lazy_auth_error_reaches_native_boundary_unchanged(self):
        error = litellm.AuthenticationError("account disabled", model="example", llm_provider="gemini")
        source = Source([{"type": "message_start", "message": {"content": []}}], error)
        with self.assertRaises(litellm.AuthenticationError) as caught:
            await admit_stream(source, {"stream": True})
        self.assertIs(caught.exception, error)
        self.assertTrue(source.closed)
        runtime_call = self.runtime_failure.await_args
        egress_call = self.egress_failure.await_args
        assert runtime_call is not None and egress_call is not None
        self.assertIs(runtime_call.args[1], error)
        self.assertIs(egress_call.args[1], error)

    async def test_original_chunks_and_type_survive_prefetch(self):
        chunks = [
            {"type": "message_start", "message": {"content": []}},
            {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "message_stop"},
        ]
        source = Source(chunks)
        admitted = await admit_stream(source, {"stream": True})
        self.assertIsInstance(admitted, Source)
        self.assertEqual(source.reads, 3)
        received = [chunk async for chunk in admitted]
        self.assertEqual(received, chunks)
        self.assertTrue(all(left is right for left, right in zip(received, chunks)))
        self.assertTrue(source.closed)
        self.runtime_failure.assert_not_awaited()

    async def test_failure_after_content_is_not_hidden_or_replayed(self):
        error = RuntimeError("stream read failed")
        first = {"type": "content_block_delta", "delta": {"text": "started"}}
        source = Source([first], error)
        admitted = await admit_stream(source, {"stream": True})
        iterator = admitted.__aiter__()
        self.assertIs(await iterator.__anext__(), first)
        with self.assertRaisesRegex(RuntimeError, "stream read failed"):
            await iterator.__anext__()
        self.assertTrue(source.closed)
        self.runtime_failure.assert_not_awaited()

    async def test_prefetch_uses_original_verified_lease(self):
        lease = EgressContext("credential", "SLOT_1", "worker", "http://proxy.invalid", "192.0.2.1")
        bindings = request_egress.get()
        assert bindings is not None
        bindings["binding"] = lease
        source = Source([{"type": "message_stop"}])
        response = await admit_stream(source, {"stream": True, "metadata": {"_applypilot_egress_binding": "binding"}})
        self.assertEqual(source.leases, [lease])
        await response.aclose()
        self.assertTrue(source.closed)

    @unittest.skipIf(GenerationRouter is None, 'legacy router only; host equivalent tested below')
    async def test_native_generic_deployment_call_includes_admission(self):
        error = litellm.AuthenticationError("account disabled", model="example", llm_provider="gemini")
        source = Source([], error)
        provider = AsyncMock(return_value=source)
        observed = []

        async def native_helper(router, model, original_generic_function, **kwargs):
            try:
                return await original_generic_function(model=model, **kwargs)
            except litellm.AuthenticationError as failure:
                observed.append(failure)
                raise

        with patch.object(litellm.Router, "_ageneric_api_call_with_fallbacks_helper", native_helper):
            router = object.__new__(GenerationRouter)
            with self.assertRaises(litellm.AuthenticationError):
                await router._ageneric_api_call_with_fallbacks_helper("family", provider, stream=True)
        self.assertEqual(observed, [error])
        provider.assert_awaited_once()

    async def test_host_provider_stream_admission(self):
        from gateway_router_adapter import admission_endpoint

        error = litellm.AuthenticationError("account disabled", model="example", llm_provider="gemini")
        source = Source([], error)
        provider = AsyncMock(return_value=source)
        endpoint = admission_endpoint(provider)
        with self.assertRaises(litellm.AuthenticationError) as caught:
            await endpoint(model="family", stream=True)
        self.assertIs(caught.exception, error)
        self.assertTrue(source.closed)
        provider.assert_awaited_once()

    async def test_host_endpoint_preserves_nonstream_call(self):
        from gateway_router_adapter import admission_endpoint
        response = object()
        provider = AsyncMock(return_value=response)
        self.assertIs(await admission_endpoint(provider)(model="family", stream=False), response)
        self.runtime_failure.assert_not_awaited()

    @unittest.skipUnless(GenerationRouter is None, "native host-router integration only")
    async def test_host_router_retries_lazy_stream_on_fallback(self):
        from gateway_router_adapter import new_host_router
        router = new_host_router(
            model_list=[
                {"model_name": "fixture-high", "litellm_params": {"model": "openai/gpt-4o", "api_key": "fixture"},
                 "model_info": {"id": "fixture-high"}},
                {"model_name": "fixture-low", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "fixture"},
                 "model_info": {"id": "fixture-low"}},
            ],
            num_retries=0, fallbacks=[{"fixture-high": ["fixture-low"]}],
        )
        original = litellm.acompletion
        source = Source([{"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}],
                        litellm.AuthenticationError("fixture failure", model="gpt-4o", llm_provider="openai"))
        attempts = []

        async def provider(*args, **kwargs):
            model = kwargs.get("model")
            attempts.append(model)
            if model == "gpt-4o" or model == "openai/gpt-4o":
                return source
            kwargs["mock_response"] = "fixture ok"
            return await original(*args, **kwargs)

        try:
            with patch.object(litellm, "acompletion", provider):
                stream = await router.acompletion(model="fixture-high",
                    messages=[{"role": "user", "content": "hello"}], stream=True)
                chunks = [chunk async for chunk in stream]
            self.assertTrue(chunks)
            self.assertTrue(source.closed)
            self.assertEqual(len(attempts), 2)
            self.assertIn("gpt-4o", attempts[0])
            self.assertIn("gpt-4o-mini", attempts[1])
        finally:
            router.retire()

    async def test_held_key_is_filtered_before_native_shuffle(self):
        callback = object.__new__(RuntimeResilience)
        callback.prefix = "isolated-regression"
        profiles = {
            f"lane-{i}": {
                "family_model_name": "family",
                "provider": "gemini",
                "inventory_model_id": "example",
                "credential_slot": f"SLOT_{i}",
            }
            for i in (1, 2)
        }
        callback._initial_config = {"lane_profiles": profiles}
        rows = [{"model_info": {"id": lane}} for lane in profiles]
        held_identity = {"provider": "gemini", "credential": "SLOT_1", "model": "example"}
        held_key = callback.hold_key(held_identity, "account")

        async def mget(keys):
            return [json.dumps({"until": time.time() + 300}) if key == held_key else None for key in keys]

        controls = {"disabled_providers": [], "disabled_credentials": {}}
        with (
            patch.object(callback, "redis", SimpleNamespace(mget=AsyncMock(side_effect=mget)), create=True),
            patch("plugins.provider_controls.settings", return_value=controls),
        ):
            result = await callback.async_filter_deployments("family", rows, [], {})
        self.assertEqual(result, [rows[1]])


class PolicyTests(unittest.TestCase):
    def test_protocol_preludes_do_not_commit_a_stream(self):
        self.assertTrue(_prelude({"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}))
        self.assertTrue(_prelude(b'event: ping\ndata: {"type":"ping"}\n\n'))
        self.assertFalse(_prelude({"choices": [{"delta": {"tool_calls": [{"id": "call"}]}}]}))
        self.assertFalse(_prelude({"type": "unknown"}))

    def test_all_compatible_families_remain_reachable(self):
        values = [f"family-{i}" for i in range(8)]
        with patch(
            "plugins.request_profile_router.family_satisfies",
            side_effect=lambda config, family, profile: (family != "family-2", []),
        ):
            selected = compatible_fallbacks(values + values, {}, RequestProfile(), allowed_families=set(values))
        self.assertEqual(selected, [family for family in values if family != "family-2"])
        self.assertGreater(len(selected), 3)

    def test_retry_allowance_uses_distinct_credential_count(self):
        config = {
            "lane_profiles": {
                str(i): {"family_model_name": "family", "credential_slot": slot}
                for i, slot in enumerate(["SLOT_1", "SLOT_2", "SLOT_2", "SLOT_3"])
            }
        }
        self.assertEqual(credential_retry_policies(config), {"family": {"AuthenticationErrorRetries": 2}})

    def test_mismatched_or_missing_lease_is_rejected(self):
        token = request_egress.set({})
        try:
            with self.assertRaises(MissingEgressContext):
                stream_lease({"metadata": {"_applypilot_egress_binding": "missing"}})
        finally:
            request_egress.reset(token)


if __name__ == "__main__":
    unittest.main(verbosity=2)
