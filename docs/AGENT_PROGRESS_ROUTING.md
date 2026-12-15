# Upstream agent progress routing

Keep the existing LiteLLM Responses endpoint and `agent-reasoning` model.
No provider credentials, free-access classification, quota identities, egress,
request budgets, reasoning effort, or physical deployment definitions change.

## Switchyard

The request-profile plugin is now extended by
`plugins.agent_progress_router.agent_progress_router`. Existing admission
runs first and still determines the eligible families. The adapter calls
LiteLLM's native Switchyard configuration, translation, and algorithm
interfaces (NVIDIA NeMo Switchyard, Apache 2.0). The upstream stage picker
sees the conversation's tool trajectory locally. Its two labels mean
baseline and recovery in this integration, not paid versus cheap.
It starts with the existing quality-ranked candidate, and can select a
different eligible underlying model on a recovery decision. No judge or
extra inference calls are configured. It does not replay tools. If no
distinct alternative fits, or the upstream classifier cannot decode a
request, normal routing remains in effect. This is not a claim that an
alternate is always smarter or that every stall is detected.

The Dockerfile installs the optional Switchyard dependency declared by
the installed upstream LiteLLM distribution, without changing its source.
For LiteLLM 1.113.4 that dependency is nemo-switchyard==0.4.0a1.
An isolated compatibility probe confirmed initial and failed-tool
trajectories selected baseline and recovery respectively.

## Model intelligence

Use the official public Arena AI leaderboard dataset
(https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset, CC BY 4.0)
through the same dataset-server source documented by OmniRoute:
https://github.com/cheaper-inference/OmniRoute/blob/main/src/lib/arenaEloHfSource.ts

The refresh workflow syncs only public metadata; no requests, tool outputs,
credentials, or account identifiers are sent to that source. Ratings with
at least 1,000 votes are compared for exact model-version matches.
No fuzzy version matching or harness-specific rating transfer is used.
Unmatched models remain eligible. When at least two distinct admitted
non-failing models match, prefer the rated candidates by rating, otherwise
retain existing ranking. Ratings are human-preference evidence, not tool-use
or autonomous-task benchmarks. The existing compatible native fallback map
is preserved. The last good snapshot expires after seven days without
refresh; a failed download does not replace it. Offline, check-only and
generate-only operations do not make leaderboard calls.

## Pi agent harness

Install the existing upstream extension rather than a tool-specific loop
implementation:

    pi install npm:pi-anti-doom-loop@0.0.17

Source: https://github.com/irfndi/pi-anti-doom-loop/tree/7c53a6af57a9343175c05650b9627ffb65adfdc8
The three installed extension files were verified against that revision.
The extension handles repeated calls, repeated errors and repeated or
near-identical assistant text across tools, including nested calls.
It uses its upstream bounded steer/abort/resume behavior; it does not
guarantee task completion. Existing permissions still apply. Verify uncertain
external side effects before another attempt. New Pi sessions load the package.

Pydantic AI Harness is a different agent runtime, not a drop-in Pi plugin.
The existing Pi extension provides general loop control without replacing Pi.
OmniRoute's separate gateway is not deployed and no keys are copied to it.

## Deployment

The standard online immutable revision publication is used; no implicit
service restart or provider-inventory rewrite is required. The running
container needs the optional upstream dependency installed before requesting
this revision; future image builds include it. Rollback is the existing
online revision procedure. A live autonomous-task acceptance run is separate
from the local algorithm compatibility probe.
