# Headroom tokenizer cache and compaction fallback repair

Applies to `litellm-gateway-native-quotas.zip` (the native-quota, single-Compose
version). The complete ZIP also contains the preceding gateway changes. Pi and
pi-clm are not modified. The retired quota guard stays retired.

## Failure addressed

The supplied log contains two distinct failures:

1. Headroom `/v1/compress` returns 503 because tiktoken tries to download
   `o200k_base.tiktoken` from `openaipublic.blob.core.windows.net`, and DNS fails.
   LiteLLM's pre-call guardrail turns this into HTTP 502. That is a compression
   infrastructure failure, not an upstream model rate limit.
2. A subsequent request is reported as 803,577 tokens. The gateway walks many
   fallback models with 512,000- and 262,144-token ceilings. The earlier patch
   disabled input-size filtering whenever Headroom was enabled; its scalar
   `max_fallbacks=3` did not limit the breadth of the fallback candidate lists.

An earlier, separate 99-second Big Pickle upstream socket timeout is also present.
This patch does not claim to fix the provider/network responsible for that event.

## What changed

### Tokenizer assets belong in the image

Both Docker images set `TIKTOKEN_CACHE_DIR=/opt/gateway-tokenizers` and load every
encoding exposed by the installed tiktoken package during the build. This uses
`tiktoken.list_encoding_names()` / `tiktoken.get_encoding()` and the official
loader's hash validation. No tokenizer source code is modified.

A separate verification process then reloads the encodings with socket connects,
DNS lookups and datagram sends forbidden. Because it is a fresh process, this
checks the on-disk cache rather than an in-memory encoding. Download preparation
has a 180-second subprocess deadline; verification has a 60-second deadline.

The images recheck their cache at startup. A missing/corrupt/masked cache prevents
startup instead of delaying a live compaction request. The temporary verification
process alone has the no-network hook; the serving process and provider egress
are not monkey-patched. Keep this cache path unmounted and do not override it.

**Building requires working DNS/HTTPS access to the official tokenizer asset
hosts**, in addition to the package/image registries already needed by Docker.
If the build machine also cannot reach those hosts, correct its approved DNS,
proxy or firewall configuration. A cache cannot be populated without obtaining
the assets. Do not disable TLS verification or use an untrusted mirror.

### Readiness exercises compression

The Headroom Compose health check now submits a small synthetic tool exchange to
`/v1/compress` and requires a valid message sequence and positive `tokens_before`
and `tokens_after` values. It does not call a model or use a provider key. It does
not require a particular compression ratio: unchanged protected input is valid.

This is stronger than the old open-TCP-port probe, but does not prove that an
arbitrary 1.9M-token real request will compress or complete within its deadline.

### Compression precedes capacity admission

After the upstream proxy initializes, the gateway moves its existing request
profiler to the end of LiteLLM's public callback registry, after the existing
sequential Headroom guardrail. Other callbacks keep their relative order. A
startup/per-request order check fails visibly if dynamic configuration breaks
that requirement. The native guardrail and native callback executor are retained;
no LiteLLM package files or provider handlers are patched.

Input-size filtering is no longer disabled when Headroom is enabled. It uses the
post-guardrail request envelope, including tools and output schemas. Explicit
Headroom bypass still receives capacity checks against the uncompressed body.
The existing estimate includes a 10% allowance and is not a provider-exact count.
If the tokenizer is unavailable, the request receives an infrastructure error
instead of treating every UTF-8 byte as one token and reporting a false overflow.

### Bounded native fallback policy

The complete catalog candidate lists remain available for filtering. For each
request, the profile hook first removes incompatible/too-small candidates, then
keeps at most three eligible names per source. An explicitly empty list remains
empty, and caller/administrator fallback disabling remains effective.

Native `max_fallbacks` is capped at **1** to prevent nested fallback expansion;
this is a depth ceiling, combined with a separate three-target list-width cap.
The same source cannot hand the executor hundreds of fallback targets. Exact
attempt counts can be lower depending on LiteLLM's version and failure type.
Native retries may still make additional deployment attempts according to the
existing retry policy. The existing 180-second whole-request deadline remains.

This migration updates the scalar in the checked-in catalog and in saved runtime
revisions through the existing startup migration. It leaves deployment IDs,
provider models, credentials, quotas-as-metadata, RPM/TPM, concurrency, egress
assignments, provider session identities and Redis namespaces unchanged.

## Apply and deploy

Back up your working tree. From the **previous native-quota version**:

```powershell
git apply --check .\litellm-compaction-cache-fix.patch
if ($LASTEXITCODE -ne 0) { throw "Patch does not match this working tree; no changes applied." }
git apply .\litellm-compaction-cache-fix.patch
if ($LASTEXITCODE -ne 0) { throw "Patch application failed; do not deploy." }
```

Alternatively, overlay the contents of the complete ZIP's
`litellm-gateway-main` directory onto your existing repository. Preserve your
`.env`, `runtime` directory, Compose project name and named volumes. Do not apply
both delivery methods.

Deploy everything using the same single Compose file and one command:

```powershell
docker compose -f compose.yaml up -d --build --timeout 30
```

This rebuild is essential: a restart of the old images cannot add cached assets.
The command recreates changed services and can interrupt in-flight requests.
It does not upgrade a cached upstream base image unless Docker resolves a new
base; the supported integration remains the upstream LiteLLM `:latest` image.
No Redis flush, volume deletion, or quota reset is required.

## Verify on your machine

```powershell
docker compose -f compose.yaml ps
docker compose -f compose.yaml logs --tail 100 headroom litellm
docker compose -f compose.yaml exec -T headroom python /opt/gateway-tools/headroom_healthcheck.py
```

Expected startup markers include `gateway_tokenizers_ready` with `offline: true`
and `gateway_compaction_order=headroom_then_request_profile`. The manual health
check should return `headroom_compression_ready` with positive token counts.
These probes alone do not certify your provider's ability to accept a large call.

Cancel the old stuck Pi turn, then issue a fresh `/clm-compact` through your
existing pi-clm installation. An in-flight request cannot acquire new code.
If the reduced request fits an eligible configured deployment, normal native
routing can proceed. Otherwise an explicit context-limit error remains correct;
cycling through smaller models or increasing a catalog limit cannot fix it.

Headroom's default protection of user/system messages is unchanged. A large
transcript inside a protected user message may remain large. This patch does not
silently truncate user content, claim to edit Pi's local LIVE_CONTEXT.md, or
promise that 803,577/1.9M tokens will fit a 160k-input model. Pi-clm remains the
component that commits a smaller persistent live context after a successful edit.

## Validation scope

Delivered with Python syntax compilation, YAML/JSON parsing, static checks of the
Compose wiring and catalog invariants, clean Git diff/application checks and ZIP
integrity verification. Repository tests were not inspected or run. Docker,
Headroom, tiktoken, LiteLLM startup and live provider/compaction execution were not
available for runtime validation in the patch environment. The build and startup
checks above are included in the patch; they have not been executed here.

## Upstream references

- LiteLLM Headroom integration and protected message behavior:
  https://docs.litellm.ai/docs/proxy/headroom
- Official tiktoken cache environment variable and hash-validated loading:
  https://github.com/openai/tiktoken/blob/main/tiktoken/load.py
- Upstream report of blocked tokenizer downloads stalling compression:
  https://github.com/headroomlabs-ai/headroom/issues/810
- Native fallback executor (depth check plus sibling target iteration):
  https://github.com/BerriAI/litellm/blob/main/litellm/router_utils/fallback_event_handlers.py
- Native sequential pre-call callback registry:
  https://github.com/BerriAI/litellm/blob/main/litellm/proxy/utils.py

## Rollback

Use `git apply -R --check` then `git apply -R` with the incremental patch (or
restore your source backup), and run the same explicit deployment command.
Rebuilding is necessary to roll back the Dockerfile changes. Do not delete
persistent volumes or reset provider sessions. Reverting source also restores
the earlier behavior and its known failure modes.
