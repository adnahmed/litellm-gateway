"""Quality routing and independent credential regression checks.

These use synthetic model metadata and no provider calls.
"""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from plugins.model_catalog import enrich_models
from plugins.provider_controls import exclusion
from plugins.request_profile_router import RequestProfile, compatible_fallbacks, family_satisfies
from plugins.route_quality import family_ranks
from plugins.runtime_resilience import RuntimeResilience, prepare_outbound


def lane(slot, model="strong", reasoning=True, provider="example"):
    return {
        "provider": provider, "inventory_model_id": model, "credential_slot": slot,
        "credential_required": True, "access_class": "zero_cost",
        "physical_protocol": "openai_chat_completions", "fabric_priority": 101,
        "context_window_tokens": 262144, "max_output_tokens": 32768,
        "capabilities": {"reasoning": reasoning, "tools": True, "streaming": True},
        "route_contract": {"reasoning": {"supported": reasoning}},
    }


class QualityGateway(unittest.TestCase):
    def setUp(self):
        self.controls = {"disabled_providers": [], "disabled_credentials": {}, "preferred_providers": []}
        for target in ("plugins.provider_controls.settings",):
            p = patch(target, return_value=self.controls)
            p.start()
            self.addCleanup(p.stop)
        p = patch.dict("os.environ", {"KEY_A": "test-a", "KEY_B": "test-b", "KEY_C": "test-c"})
        p.start()
        self.addCleanup(p.stop)
        self.cfg = {
            "families": {"a": ["one"], "a_alias": ["one_alias"], "b": ["two"], "weak": ["three"]},
            "lane_profiles": {
                "one": lane("KEY_A"),
                "one_alias": lane("KEY_A"),
                "two": lane("KEY_B"),
                "three": lane("KEY_C", model="weak", reasoning=False),
            },
        }
        self.profile = RequestProfile(requires_reasoning=True, requires_tools=True,
                                      expected_input_tokens=20000, requested_max_output_tokens=16384)

    def test_credentials_and_cost(self):
        self.assertIsNone(exclusion(lane("KEY_A")))
        self.assertIn("credential", exclusion(lane("DOES_NOT_EXIST")))
        self.assertIn("zero-cost", exclusion(dict(lane("KEY_A"), access_class="included_credit")))
        self.controls["disabled_credentials"]["example"] = ["KEY_A"]
        self.assertFalse(family_satisfies(self.cfg, "a", self.profile)[0])
        self.assertTrue(family_satisfies(self.cfg, "b", self.profile)[0])

    def test_reasoning_required(self):
        self.assertFalse(family_satisfies(self.cfg, "weak", self.profile)[0])
        self.assertTrue(family_satisfies(self.cfg, "a", self.profile)[0])
        self.cfg["lane_profiles"]["one"]["reasoning_transform"] = {"applied": True}
        self.assertFalse(family_satisfies(self.cfg, "a", self.profile)[0])

    def test_account_specific_ranking(self):
        now = time.time()
        ev = {("example", "strong", "KEY_A"): {"failure": now},
              ("example", "strong", "KEY_B"): {"success": now}}
        ranks = family_ranks(self.cfg, ["a", "b"], self.profile, ev)[0]
        self.assertLess(ranks["b"], ranks["a"])

    def test_duplicate_aliases_not_accounts(self):
        ranked = family_ranks(self.cfg, ["a", "a_alias", "b", "weak"], self.profile, {})
        result = compatible_fallbacks([{"a": ["a_alias", "b", "weak"]}],
                                      self.cfg, self.profile, quality_ranks=ranked)
        self.assertEqual(result, [{"a": ["b"]}])

    def test_holds_are_independent(self):
        obj = SimpleNamespace(prefix="synthetic")
        a = {"provider": "kilo", "model": "one", "credential": "KEY_A"}
        b = dict(a, credential="KEY_B")
        self.assertNotEqual(RuntimeResilience.hold_key(obj, a, "account"),
                            RuntimeResilience.hold_key(obj, b, "account"))
        self.assertEqual(RuntimeResilience.hold_key(obj, a, "account"),
                         RuntimeResilience.hold_key(obj, dict(a, model="two"), "account"))
        self.assertNotEqual(RuntimeResilience.hold_key(obj, a, "route"),
                            RuntimeResilience.hold_key(obj, dict(a, model="two"), "route"))

    def test_groq_optional_cache_hint(self):
        data = {"prompt_cache_key": "session", "extra_body": {"prompt_cache_key": "session"},
                "reasoning_effort": "high", "tools": [{"type": "function", "function": {"name": "test"}}]}
        other = dict(data, extra_body=dict(data["extra_body"]))
        prepare_outbound(data, {"provider": "groq", "model": "openai/gpt-oss-120b", "profile": {}})
        self.assertNotIn("prompt_cache_key", data)
        self.assertNotIn("prompt_cache_key", data["extra_body"])
        self.assertEqual(data["reasoning_effort"], "high")
        self.assertTrue(data["tools"])
        prepare_outbound(other, {"provider": "openrouter", "model": "test", "profile": {}})
        self.assertEqual(other["prompt_cache_key"], "session")

    def test_discovery_budget_is_not_physical_ceiling(self):
        config = {"model_list": [
            {"model_name": "agent-reasoning", "litellm_params": {
                "model": "auto_router/complexity_router",
                "complexity_router_config": {"tiers": {"REASONING": ["one"]}}}},
            {"model_name": "one", "model_info": {
                "context_window_tokens": 4194304, "max_input_tokens": 4194304,
                "max_output_tokens": 4194304, "capabilities": {"reasoning": True}}},
        ]}
        row = enrich_models({"data": [{"id": "agent-reasoning"}]}, config)["data"][0]
        self.assertEqual(row["max_output_tokens"], 16384)
        self.assertEqual(row["max_available_output_tokens"], 4194304)


if __name__ == "__main__":
    unittest.main()
