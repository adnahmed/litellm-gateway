"""Regression cases for the gateway-only compaction patch.

No provider requests are made. Native error/callback checks need LiteLLM from
this gateway's runtime; the pure helper cases do not. These cases were authored
with the patch but were not executed in the authoring environment.
"""
import copy
import os
import sys
from types import SimpleNamespace

import pytest

from gateway_safety_config import configure_optional_compression, configure_request_safety
from plugins.request_limits import capacity_reasons, requested_output_tokens
from plugins.request_tokens import begin_request_cache, end_request_cache, input_tokens


@pytest.mark.parametrize("lane,prompt,output,prefix", [
    ({"context_window_tokens": 1000}, 900, 200, "input_limit:"),
    ({"max_input_tokens": 800, "context_window_tokens": 2000}, 900, 100, "input_limit:"),
    ({"max_output_tokens": 100}, 10, 200, "output_limit:"),
])
def test_capacity_counts_input_and_output(lane, prompt, output, prefix):
    assert any(reason.startswith(prefix) for reason in capacity_reasons(lane, prompt, output))


def test_capacity_does_not_invent_missing_limits():
    assert capacity_reasons({}, 613600, 4096) == []
    assert capacity_reasons({"context_window_tokens": 1000000}, 613600, 4096) == []


def test_equal_boundary_fits():
    assert capacity_reasons({"context_window_tokens": 1000}, 900, 100) == []


def test_output_fields_and_bool_are_handled():
    assert requested_output_tokens({"max_tokens": True}) is None
    assert requested_output_tokens({"max_tokens": 10, "max_completion_tokens": 20}) == 20
    assert requested_output_tokens({"max_output_tokens": 512}) == 512


def sample_config():
    lane = {"id": "physical:key-1", "quota_lane": "physical:key-1",
            "context_window_tokens": 1000000, "max_input_tokens": None}
    config = {
        "router_settings": {"num_retries": 2, "max_fallbacks": 900,
                            "enable_weighted_failover": True,
                            "fallbacks": [{"source": ["target"]}]},
        "model_list": [
            {"model_name": "physical", "model_info": copy.deepcopy(lane),
             "litellm_params": {"model": "openai/example", "timeout": 240,
                                "api_key": "os.environ/TEST_KEY"}},
            {"model_name": "agent-code", "model_info": {"id": "virtual"},
             "litellm_params": {"model": "auto_router/complexity_router"}},
        ],
    }
    quotas = {"lane_profiles": {"physical:key-1": copy.deepcopy(lane)},
              "pools": {"quota-pool": {"rpm": 10}}, "redis_prefix": "unchanged"}
    return config, quotas


def test_native_settings_are_bounded_idempotent_and_keep_identities():
    config, quotas = sample_config()
    old_pools = copy.deepcopy(quotas["pools"])
    synthetic = copy.deepcopy(config["model_list"][1])
    assert configure_request_safety(config, quotas)
    assert not configure_request_safety(config, quotas)
    router = config["router_settings"]
    assert router["max_fallbacks"] == 3
    assert router["num_retries"] == 1
    assert router["enable_pre_call_checks"] is True
    assert router["enable_weighted_failover"] is False
    assert router["retry_policy"]["BadRequestErrorRetries"] == 0
    assert router["retry_policy"]["RateLimitErrorRetries"] == 0
    assert router["retry_policy"]["TimeoutErrorRetries"] == 0
    assert router["fallbacks"] == [{"source": ["target"]}]
    assert quotas["pools"] == old_pools
    assert quotas["redis_prefix"] == "unchanged"
    physical = config["model_list"][0]
    assert physical["model_info"]["id"] == "physical:key-1"
    assert physical["model_info"]["max_input_tokens"] == 1000000
    assert physical["litellm_params"]["max_retries"] == 0
    assert physical["litellm_params"]["stream_timeout"] == 60
    assert physical["litellm_params"]["timeout"] == 240
    assert config["model_list"][1] == synthetic


def test_tighter_operator_retry_limits_are_preserved():
    config, quotas = sample_config()
    config["router_settings"].update(num_retries=0, max_fallbacks=0)
    configure_request_safety(config, quotas)
    assert config["router_settings"]["num_retries"] == 0
    assert config["router_settings"]["max_fallbacks"] == 0


def test_headroom_is_explicit_and_does_not_remove_other_guardrails(monkeypatch):
    other = {"guardrail_name": "operator-owned", "litellm_params": {"guardrail": "other"}}
    config = {"guardrails": [other]}
    monkeypatch.delenv("GATEWAY_HEADROOM_ENABLED", raising=False)
    assert configure_optional_compression(config) is False
    monkeypatch.setenv("GATEWAY_HEADROOM_ENABLED", "true")
    assert configure_optional_compression(config)
    assert len(config["guardrails"]) == 2
    assert config["guardrails"][1]["litellm_params"]["guardrail"] == "headroom"
    assert not configure_optional_compression(config)
    monkeypatch.setenv("GATEWAY_HEADROOM_ENABLED", "false")
    assert configure_optional_compression(config)
    assert config["guardrails"] == [other]


def test_estimate_includes_tools_instructions_and_responses_schema(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(encoding=None))
    base = {"messages": [{"role": "user", "content": "continue"}]}
    expanded = {**base, "instructions": "keep this exact path " * 100,
                "tools": [{"type": "function", "function": {"name": "read", "description": "tool " * 100}}],
                "text": {"format": {"type": "json_schema", "schema": {"description": "schema " * 100}}}}
    assert input_tokens(expanded) > input_tokens(base) + 1000
    assert input_tokens({"prompt": "long prompt " * 100}) > input_tokens({"prompt": "hi"})


def test_cache_recounts_after_payload_changes_and_is_request_scoped(monkeypatch):
    class Encoding:
        calls = 0
        def encode(self, text, **kwargs):
            self.calls += 1
            return text.split()
    encoding = Encoding()
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(encoding=encoding))
    request = {"messages": [{"role": "user", "content": "long context " * 1000}]}
    token = begin_request_cache()
    try:
        initial = input_tokens(request)
        assert input_tokens(request) == initial
        assert encoding.calls == 1
        request["messages"][0]["content"] = "compressed"
        assert input_tokens(request) < initial
        assert encoding.calls == 2
    finally:
        end_request_cache(token)
    input_tokens(request)
    assert encoding.calls == 3


def test_native_context_error_type(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = pytest.importorskip("litellm")
    from plugins.request_limits import capacity_error
    error = capacity_error("family", ["input_limit: too large"])
    assert isinstance(error, litellm.ContextWindowExceededError)
    assert error._applypilot_pre_transmission is True


def test_compression_defers_only_early_size_filter(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("litellm")
    from plugins.request_profile_router import RequestProfile, _routing_capacity_profile, family_satisfies
    monkeypatch.setenv("GATEWAY_HEADROOM_ENABLED", "true")
    profile = RequestProfile(expected_input_tokens=613600, requested_max_output_tokens=100,
                             allowed_regions=("eu",), requires_tools=True)
    early = _routing_capacity_profile(profile)
    assert early.expected_input_tokens is None
    assert early.requires_tools and early.allowed_regions == ("eu",)
    config = {"lane_profiles": {"lane": {"context_window_tokens": 130000, "regions": ["eu"]}}}
    assert family_satisfies(config, "lane", early)[0]
    assert not family_satisfies(config, "lane", profile)[0]


def test_optional_sidecar_does_not_open_arbitrary_egress(monkeypatch):
    import httpx
    from warp_egress.transport_patch import _direct_request_guard, MissingEgressContext
    monkeypatch.setenv("EGRESS_ENABLED", "true")
    monkeypatch.setenv("GATEWAY_HEADROOM_ENABLED", "true")
    _direct_request_guard(httpx.Request("POST", "http://headroom:8787/v1/compress"))
    _direct_request_guard(httpx.Request("GET", "http://headroom:8787/v1/retrieve/0123456789abcdef"))
    for url in ("http://example.com/v1/compress", "http://headroom:8787/admin", "http://headroom:8787/v1/retrieve/not-a-hash"):
        with pytest.raises(MissingEgressContext):
            _direct_request_guard(httpx.Request("GET", url))
    monkeypatch.setenv("GATEWAY_HEADROOM_ENABLED", "false")
    with pytest.raises(MissingEgressContext):
        _direct_request_guard(httpx.Request("POST", "http://headroom:8787/v1/compress"))
