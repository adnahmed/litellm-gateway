# Native context-window recovery

This change is based on the supplied `litellm-gateway-main_2.zip`. Apply it to
that checkout, not to an older reconstructed tree. No earlier proposed
client-specific context-budget patch is required or included.

## Cause and scope

The request-profile callback previously forced `disable_fallbacks=true` and
emptied `context_window_fallbacks` for an explicitly requested physical family.
The generator also omitted native context-error mappings. Consequently, seven
credentials for one 160,000-input model could all be rejected by LiteLLM's
pre-call check without reaching a larger model. Repeated model text in that
exception is not evidence of seven provider requests: the pre-call check can
reject every deployment before selecting any credential.

The submitted trace identifies the failing family, not the original HTTP request
body's model. The change covers both direct family requests and public auto-router
requests. It does not assume that the client uses a particular alias.

The implementation uses the existing gateway generator to emit the official
`router_settings.context_window_fallbacks` configuration. LiteLLM continues to own
token counting, deployment admission, inference, retries, and fallback execution.
There is no new runtime router, tokenizer, compressor, provider service, client
extension, or upstream-source patch. Public auto-router context metadata is not
capped. The existing upstream image remains `:latest`.

## Files

- `generate_from_inventories.py`: derives native mappings from the current model
  catalog and existing fallback/tier pools. It compares known input/context
  ceilings, sorts larger targets first, and drops retired or unknown-capacity
  targets. Physical source families escalate only to a strictly greater declared
  ceiling, avoiding context-only cycles. No physical model name is hardcoded.
- `plugins/request_profile_router.py`: no longer forces the global fallback-off
  switch for direct families. Applies the same existing public-pool, region and
  reasoning-signature restrictions to native context fallbacks.
- `gateway_runtime.py`: applies the generated native policy to the saved live
  catalog during explicit deployment, preserving old immutable revisions and
  copying quota-file bytes unchanged. It does not reset the live model inventory
  to the ZIP's catalog. Routine online refresh remains the normal update path.
- `scripts/verify_native_context_recovery.py`: optional diagnostic, not a runtime
  callback. Uses the actual installed Router with synthetic text and official
  `mock_response`, not real provider calls.

A direct model name now means "prefer this family, but allow its declared
larger-context recovery pool on a context error." Ordinary direct-family errors
still have no default cross-model fallback. A caller's provided ordinary fallback
list is respected. Explicit request/key `disable_fallbacks=true` still blocks
fallbacks; an explicit empty `context_window_fallbacks` still opts out.

This intentionally permits a DIFFERENT allowed model to serve a context-overflow
request. It does not increase the original model's physical limit. It adds no
providers, broadens no existing fallback pools, changes no provider access class,
and modifies no proxy, credential, Redis identity or quota rule.

## Deployment (PowerShell)

Use the existing Compose project name, `.env`, volumes and provider credentials.
Back up local source edits and persistent state. Pause agent traffic for this
explicit source-code deployment. Do not delete any volume or replace `.env`.

```powershell
git apply --check .\litellm-native-context-recovery.patch
if ($LASTEXITCODE -ne 0) { throw "Patch does not match this checkout." }

docker compose -f compose.yaml stop gateway-refresh litellm
if ($LASTEXITCODE -ne 0) { throw "Could not stop the source-mounted services." }

git apply .\litellm-native-context-recovery.patch
if ($LASTEXITCODE -ne 0) { throw "Patch application failed." }

# Optional but recommended: actual installed LiteLLM; no provider inference.
# --full-size uses roughly 803k synthetic input tokens; omit for a scaled check.
docker compose -f compose.yaml run --rm --no-deps --pull never --entrypoint python litellm /app/gateway-source/scripts/verify_native_context_recovery.py --full-size
if ($LASTEXITCODE -ne 0) { throw "Native fallback smoke check failed; inspect its error." }

docker compose -f compose.yaml up -d --no-deps --no-build --pull never --wait litellm
if ($LASTEXITCODE -ne 0) { throw "Gateway startup failed; inspect litellm logs." }

# Verify the ACTIVE saved snapshot, not only the checked-in YAML.
docker compose -f compose.yaml exec -T litellm python /app/gateway-source/scripts/verify_native_context_recovery.py --config-only --config /gateway/current/litellm.yaml
if ($LASTEXITCODE -ne 0) { throw "Active saved policy does not match the fix." }

docker compose -f compose.yaml up -d --no-deps --no-build --pull never gateway-refresh
if ($LASTEXITCODE -ne 0) { throw "Refresh service startup failed." }

docker compose -f compose.yaml logs --tail 80 litellm
```

No Docker image rebuild is necessary with the uploaded Compose configuration:
these Python files are bind-mounted into both affected services. `--pull never`
is intentional: retain the currently installed image while fixing routing policy;
its tag remains `:latest`. This is not a downgrade or a new version pin.

Expected startup text includes:

```
Gateway startup configured native context-window fallbacks ... existing model deployments and quota state retained
```

Expected mock checks include recovery of both non-streaming and streaming calls,
while the same request with `disable_fallbacks=true` is rejected. A short request
must still return the primary mock model. Passing these checks does not prove
provider credentials or real long-context admission work.

The active saved snapshot is changed on startup. The checked-in generated YAML
will receive the same mappings at the next ordinary inventory refresh; you do
not need to refresh providers just to activate this repair.

## Retry the failed operation

Retry the client's existing compact/summarize operation with the same endpoint and
model name. No client settings or extensions are changed. The desired result is
that an oversized request fails native admission on the primary, reaches an
allowed larger deployment, and returns a summary. The client then replaces its
history with that summary using its existing compaction mechanism.

Native fallback routes the request; it does NOT compact it itself. It works for
a one-message transcript as well as multi-turn input because it sends the
original request unchanged to a different model. It does not rely on identifying
a particular client's compaction prompt.

A request still cannot succeed if every permitted backend is too small,
unavailable, lacks valid credentials/quota, rejects the request contract, or has
incorrect reported limits. The original configuration contains 60 targets in
this family's existing pool with declared input/context capacity >=803,355; this
is inventory evidence, not a live availability guarantee. Unknown capacity is
not invented. Provider-specific tokenization/output limits remain enforced by
LiteLLM and the provider.

The patch deliberately does not restore `enable_context_window_escalation`,
`context_window_escalation_buffer` or `context_compaction`: the supplied image
previously lacked those optional APIs. This repair uses the long-established
context-error fallback mechanism instead.

## Validation and limitations

See the delivered `litellm-native-context-recovery-validation.txt`. Configuration,
generation, callback policy and synthetic snapshot checks completed locally.
The repository's existing test suite was not inspected or run. A real LiteLLM
installation could not be obtained in the authoring environment because package
network access failed; Docker was unavailable. The included native smoke check
must therefore be executed against the actual gateway image before treating the
native runtime behavior as verified. No real provider call was made.

## References

- Native context fallbacks and per-request/per-key disable flag:
  https://docs.litellm.ai/docs/proxy/reliability
- Native routing configuration:
  https://docs.litellm.ai/docs/proxy/config_settings
- Native Router fallback implementation:
  https://github.com/BerriAI/litellm/blob/main/litellm/router.py
- Mock inference:
  https://docs.litellm.ai/docs/completion/mock_requests
- Docker one-off and startup commands:
  https://docs.docker.com/reference/cli/docker/compose/run/
  https://docs.docker.com/reference/cli/docker/compose/up/
