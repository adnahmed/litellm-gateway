"""Use upstream NVIDIA Switchyard for agent recovery after existing admission.

The existing request-profile router remains the authority on model contracts,
cost policy, credentials and allowed families. This adapter only selects an
already admitted family. No extra model calls, no replay of tool actions.
"""
import asyncio
from functools import lru_cache
import logging

from plugins.request_profile_router import RequestProfile, RequestProfileRouter
from plugins.route_quality import family_ranks, observations
from plugins.model_intelligence import ranked_families, model_identities

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def upstream_stage():
    from litellm.router_strategy.switchyard_router.config import (
        SwitchyardRouterConfig, build_algorithm,
    )
    # The upstream efficient/capable labels represent baseline/recovery here.
    # Both are already free, capability-compatible candidates. No cheaper-model
    # preference, paid judge, or assumption that the alternative is smarter.
    config = SwitchyardRouterConfig.model_validate({
        "models": {"efficient": "baseline", "capable": "recovery"},
        "options": {"picker": "efficient_first", "confidence_threshold": 0.5},
    })
    return config, build_algorithm(config)


async def recovery_decision(messages):
    from litellm.router_strategy.switchyard_router.translation import request_to_switchyard
    from switchyard_rust.libsy import Step
    config, algorithm = upstream_stage()
    async for step in algorithm.run_stream(
        request_to_switchyard(messages), config.runtime_models()
    ):
        if isinstance(step, Step.Done):
            return step.outcome.selected_model_ids[0] == "recovery"
        # No intermediate model calls are configured or authorized.
        return False
    return False


class AgentProgressRouter(RequestProfileRouter):
    async def run(self, context):
        original = set(context.candidate_models)
        context = await super().run(context)
        signals = context.signals
        baseline = signals.get("quality_selected_family")
        if not baseline:
            return context
        eligible = [f for f in signals.get("eligible_families", [])
                    if f in original]
        if baseline not in eligible:
            return context
        profile_data = signals.get("request_profile") or {}
        profile = RequestProfile(**{k: v for k, v in profile_data.items()
                                   if k in RequestProfile.__dataclass_fields__})
        evidence = await asyncio.to_thread(observations)
        ranks, _ = family_ranks(self.config, eligible, profile, evidence)
        ordered, scored = ranked_families(
            self.config, eligible, ranks, profile,
            (context.metadata or {}).get("applypilot_requested_alias"),
        )
        baseline = ordered[0]
        selected = baseline
        decision = "baseline"
        if profile.requires_tools:
            primary_ids = model_identities(self.config, baseline)
            alternative = next((f for f in ordered[1:]
                                if ranks[f][0] < 2
                                and primary_ids
                                and model_identities(self.config, f)
                                and primary_ids.isdisjoint(model_identities(self.config, f))), None)
            messages = context.structured_messages or []
            if alternative and any(m.get("role") == "tool" for m in messages):
                try:
                    if await asyncio.wait_for(recovery_decision(messages), timeout=2):
                        selected = alternative
                        decision = "switchyard_recovery"
                except Exception as exc:
                    # Unsupported modality or upstream classifier failure must
                    # never change the model contract or break existing routing.
                    decision = "baseline_classifier_unavailable"
                    log.debug("Switchyard decision unavailable: %s", type(exc).__name__)
        context.candidate_models = [selected]
        signals["quality_selected_family"] = selected
        signals["agent_progress"] = decision
        signals["arena_comparable_models"] = scored
        if decision == "switchyard_recovery":
            log.info("Agent progress recovery: %s -> %s", baseline, selected)
        return context


agent_progress_router = AgentProgressRouter()
