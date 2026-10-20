> Update: [Headroom cache and fallback repair](COMPACTION_CACHE_FIX.md) supersedes
> the earlier callback-order workaround and scalar-only fallback cap.

# Gateway-only compaction recovery patch

## What this patch does and does not establish

This patch addresses the gateway request path: capacity admission, multiplied
retries, whole-request cancellation, and stalled stream termination. It does not
modify Pi, CLM, the Windows LIVE_CONTEXT.md file, or any upstream LiteLLM source.

The supplied log explicitly reports context-length errors for Requesty's
Nemotron Lightning route, repeated attempts across credential lanes, requests
larger than a quota window, access holds, and daily quota exhaustion. The supplied
Nemotron SUPER entries instead include `class=other status=400` without the
provider response body. This patch does not assert that those 400s have a known
root cause. A successful short greeting does not exercise the large-context path.

The reported 130k CLM budget is not evidence that every upstream route has a 130k
limit. Existing inventory-derived context limits are retained. No arbitrary 130k
provider cap, larger advertised context, quota increase, or access bypass is added.

**Failing promptly and completing compaction successfully are different outcomes.**
The default patch prevents avoidable retry amplification and bounds cooperative
asynchronous request work. Headroom compression can reduce suitable payloads. It
cannot guarantee that a 613.6k-token session fits 130k, or edit the agent's local
context on its behalf. Full live recovery has not been verified here.

## Changes

| Area | Implementation |
| --- | --- |
| Native router limits | `enable_pre_call_checks: true`; `enable_weighted_failover: false`; `num_retries` capped at 1; `max_fallbacks` capped at 3. |
| Native retry policy | Bad request, authentication, content-policy, timeout and rate-limit retries set to 0; internal-server retries capped at 1. Existing tighter settings are retained. |
| Native deployment clients | `max_retries: 0` prevents nested client retries. First-chunk `stream_timeout` capped at 60 seconds or a tighter existing timeout. |
| Input metadata | Missing positive `model_info.max_input_tokens` is populated from that deployment's already-declared context capacity; corresponding lane metadata is kept aligned. |
| Capacity admission | Includes explicit input ceilings, total context plus output reservation, and output ceiling. Uses a typed native `ContextWindowExceededError` for input mismatch. Native context fallback maps remain enabled and request-contract/pool restrictions remain intact. |
| Token estimation | Counts messages, instructions, system content, tools, tool results and schemas. Heavy estimation runs in a worker thread and is cached per request by payload fingerprint; changed compressed payloads are recounted. |
| Provider quota limits | The old provider quota guard is retired in the native-only migration. LiteLLM deployment RPM/TPM/cooldowns remain; shared, hourly/daily and credit pools are informational only. |
| HTTP lifecycle | A gateway ASGI envelope, inside existing revision pinning, covers routing, retries and stream consumption with one deadline; client disconnect cancels outstanding request work. |
| Streams | The existing official CustomLogger iterator hook bounds upstream waits and closes iterators in `finally`. Chunk contents, tool-call IDs and output validation are not replaced. |
| Saved runtime catalogs | Deployment bootstrap migrates the saved immutable catalog rather than overwriting it with an older checked-in catalog. Routine refresh applies the same native settings. |

Fallback count is a native depth/attempt-policy limit, not a promise that all
nested gateway paths make exactly three HTTP calls. The ASGI deadline is the
outer bound. Lower retry limits intentionally trade some transient-failure
recovery for predictable failure latency; ordinary initial model calls are still
routed using the existing request-profile selection and LiteLLM native deployment limits.

The token count is an estimate, not a model-specific tokenizer guarantee. It uses
LiteLLM's already-loaded encoding when available, otherwise the repository's
conservative UTF-8-byte fallback. The conservative fallback can reject a request
that a model-specific tokenizer would count smaller. No tokenizer is downloaded
inside a live request. Incorrect provider inventory limits can still lead to an
upstream 400; they are not repaired by inventing a limit in this patch.

## Apply to an existing installation

Back up the repository and preserve the existing `.env`, runtime directory,
Compose project name and named volumes. Apply the supplied patch from the
repository root, or overlay the patched source files onto that same directory.
Do not start a second stack from a different project name.

```powershell
git apply --check C:/patches/litellm-gateway-compaction-fix.patch
git apply C:/patches/litellm-gateway-compaction-fix.patch
```

For the archive route, use the source directory inside the archive, preserving
local files and credentials rather than replacing `.env` with `.env.example`.
Do not run `down -v`, flush Redis, delete the saved revisions, or clear credential
quarantines as a troubleshooting shortcut.

The main Compose file includes the Headroom service, with LiteLLM waiting for
its health check. The command below builds and starts everything, including
Headroom, without a second Compose file or separate build command. Upgrades
may interrupt in-flight calls; do not use `down -v` or change the project name.

```powershell
docker compose -f compose.yaml up -d --build
```

To inspect service readiness afterwards, run `docker compose -f compose.yaml ps`.
If `GATEWAY_HEADROOM_ENABLED=false` remains in an existing `.env`, change it to
`true` (or unset it) to activate the default-on guardrail. Compose variable
interpolation reads the shell or project `.env`; `env_file` alone does not set
Compose substitution variables when a different environment file is used.

The upstream `:latest` image is not patched or pinned by this change. The build
and startup checks inspect interfaces in the actual image; they are not a claim
that an arbitrary future moving-tag image is compatible. After the new gateway
is ready, cancel/reissue the old client request. A request created in the old
process cannot acquire the new lifecycle wrapper retroactively.

## Deadline settings

No new `.env` values are required. Defaults are:

```dotenv
GATEWAY_REQUEST_DEADLINE_SECONDS=180
GATEWAY_STREAM_IDLE_SECONDS=60
GATEWAY_HEADROOM_ENABLED=true
HEADROOM_API_BASE=http://headroom:8787
```

The first value bounds one incoming generation request across routing and stream
consumption. The second bounds each wait for an upstream chunk in the streaming
hook. Native first-chunk timeouts are independently capped at 60 seconds by
`gateway_safety_config.py`; increasing only the idle or total environment value
does not increase that native first-chunk cap. Change policy deliberately for
models with legitimately long silent prefills/reasoning. Invalid, non-finite,
zero, negative or greater-than-3600 environment deadlines fail at startup.

Cleanup uses short shielded waits and can add a small grace period. Cooperative
async cancellation cannot forcibly terminate Python/C code that blocks the
process event loop, or erase work already accepted by a remote provider.

Before response headers, deadline expiry returns HTTP 504 with
`gateway_request_deadline_exceeded`. After SSE starts it emits an error frame
and ends the response body; it does not change HTTP status mid-stream or invent
a successful assistant completion. The iterator idle timer raises a native
LiteLLM timeout with `gateway_stream_idle_timeout`. Readiness/admin GET requests
are not subject to the generation-request deadline.

## Built-in Headroom sidecar (one Compose file)

The official LiteLLM `headroom` pre-call guardrail now runs **by default** in
`compose.yaml` alongside the LiteLLM gateway. `Dockerfile.headroom` follows the
official `headroom-ai[proxy]==0.27.0` recipe. All services start from one command:

```powershell
docker compose -f compose.yaml up -d --build
```

There is no `compose.headroom.yaml` overlay anymore. The main Compose file
provides the `headroom` service, an internal-only 8787 endpoint, a health check,
and a `service_healthy` LiteLLM dependency. It sets
`GATEWAY_HEADROOM_ENABLED=${GATEWAY_HEADROOM_ENABLED:-true}` in both `litellm`
and `gateway-refresh`, plus `HEADROOM_API_BASE=http://headroom:8787`, so
bootstrap and future online revisions stay aligned. An existing `.env` with
`GATEWAY_HEADROOM_ENABLED=false` explicitly disables the guardrail; set the
value to `true` to use Headroom. The sidecar itself still starts.

The native guardrail uses `mode: pre_call` and `default_on: true`, adding the
reserved `gateway-headroom-compaction` entry without removing any operator
security guardrails. It rewrites eligible messages before sending the request
to the model, so previous paths, tool results and task details should be
checked when they matter. Individual clients can set `x-headroom-bypass: true`
to skip compression on a request (subject to the installed LiteLLM version).

The sidecar has **no host-published port**, provider keys, or host bind mounts.
Telemetry is off; `HEADROOM_COMPRESS_ALLOW_REMOTE=1` permits requests from the
other Docker container, not public Internet access. Do not publish Headroom on
an external host interface. The egress guard only permits the specific internal
Headroom compression endpoint and a constrained content-hash retrieval path;
public model calls still require the existing egress lease.

User/system messages are protected by default, and cached messages are also
protected. Large single-user-message compaction transcripts may therefore
remain unchanged; even `HEADROOM_COMPRESS_USER_MESSAGES=1` may not override
LiteLLM's latest-user-turn protection. Headroom **does not** guarantee fitting
a 613.6k-token transcript into a 130k budget. Early input filtering is
deferred while the guardrail is enabled; physical capacity checks remain.

Use response header `x-litellm-applied-guardrails` or the guardrail request logs
to confirm execution, and compare actual token counts to confirm savings.
To turn off automatic compression, set `GATEWAY_HEADROOM_ENABLED=false` in
project `.env` and explicitly recreate `litellm` and `gateway-refresh`.
This changes the guarded proxy revision at startup; it cannot be hot-reloaded
by editing `litellm.yaml` in place. Disabling the guardrail does not stop or
remove the sidecar from the normal Compose stack.

## Validation record and regression coverage

Performed in the authoring environment:

- Parsed generated YAML/JSON and the single main Compose document.
- Compared the generated files against the original archive plus only the
  intended idempotent native-safety migration.
- Verified all 5,806 model rows, 5,790 physical quota lanes and 801 families retain
  deployment identities, credential mappings, pool identities and quota limits.
- Verified general/litellm settings remain unchanged in the default deployment.
- Compiled changed Python files and checked patch whitespace before packaging.

Added, **not executed**:

- `tests/test_compaction_request_safety.py`: capacity/output reservations, missing
  limits, native retry configuration, preserved identities, compression opt-in,
  token-envelope coverage, changed-payload cache invalidation and egress isolation.
- `tests/test_compaction_request_lifecycle.py`: pre-header timeout, mid-stream
  error termination, disconnect cancellation, normal stream identity/context,
  idle-stream closure, health passthrough and operator-value validation.

No full LiteLLM/Redis/container stack, provider request, or Pi/CLM session was run.
Docker, LiteLLM and Redis Python dependencies are not installed in the authoring
environment. Syntax/config checks are not equivalent to passing runtime tests.
A deployment should exercise the new regressions in its matching runtime before
production traffic. Native-specific cases skip when LiteLLM is unavailable.

## Sources reviewed

- Native router configuration, retries, pre-call checks:
  https://docs.litellm.ai/docs/proxy/config_settings
- Native timeouts and first-chunk semantics:
  https://docs.litellm.ai/docs/proxy/timeout
- Native context/provider fallbacks:
  https://docs.litellm.ai/docs/proxy/reliability
- Official callback extension points:
  https://docs.litellm.ai/docs/proxy/call_hooks
  https://github.com/BerriAI/litellm/blob/main/litellm/integrations/custom_logger.py
- Official Headroom integration and Docker recipe:
  https://docs.litellm.ai/docs/proxy/headroom
- Headroom remote compression deployment constraint:
  https://github.com/headroomlabs-ai/headroom/blob/main/wiki/typescript-sdk.md
- Native Headroom protected messages, bounded service calls and content retrieval:
  https://github.com/BerriAI/litellm/blob/main/litellm/proxy/guardrails/guardrail_hooks/headroom/headroom.py

The online source describes current upstream behavior; interface checks, not
assumed version numbers, govern compatibility with the deployed moving tag.
