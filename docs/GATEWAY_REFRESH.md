# Refresh the gateway and add custom providers

Use this guide to maintain the LiteLLM gateway and add an OpenAI-compatible API
without writing a provider-specific updater.

## Refresh policy

Provider errors are telemetry, not a reason to stop the entire refresh. An API,
authentication, timeout, or provider-validation failure retains that provider's
previous inventory. Successful providers continue through generation and
application. A partial refresh exits successfully and keeps the daily schedule.
It does not disable the failed provider or erase its error.

The existing monitoring surfaces carry the errors:

- Prometheus and Grafana read the provider refresh status through the standalone
  gateway exporter. Per-provider success, retained inventories, and error
  counts remain visible even when the overall refresh continues.
- ApplyPilot's provider/credential dashboard reads redacted refresh errors from
  the same `runtime/provider-errors/provider-*.jsonl` evidence stream
  as gateway API errors. Refresh events use the model label `catalog refresh`.
- The non-secret refresh summary is stored in
  `APPLYPILOT_DIR/operations/provider_refresh_status.json`.

An invalid generated config or an inability to restore an inventory cannot be
published. These are workflow failures, rather than a provider being unavailable.
Generation and startup validation continue to protect the working gateway.

## Run a refresh

The `gateway-refresh` Compose service runs daily and saves its schedule in the
`gateway-runtime` volume. To refresh immediately, run from the repository root:

```powershell
docker compose -f compose.yaml run --rm --no-deps gateway-refresh --once
```

To inspect refresh and application logs, run:

```powershell
docker compose -f compose.yaml logs -f gateway-refresh litellm
```

The workflow stages immutable pairs of `litellm.yaml` and
`provider_quotas.generated.json`. It requests application only when parsed runtime
data changes. Source-observation timestamps, formatting, and selection-report
changes do not trigger a restart.

The live adapter builds a replacement using LiteLLM's native `Router` in a
background thread while the current router serves requests. It validates all
deployments, complexity routers, tier membership, and lane metadata before
publishing the replacement. The router and plugin snapshot switch together in
the serving event loop. Routine refreshes do not stop the process, recreate the
container, or rebuild the image.

Each ASGI request retains its own revision through completion, including streamed
responses. The existing request-processing hook selects that revision's native
router. Capability, fallback, resilience, and performance plugins read the
same snapshot. Native LiteLLM owns deployment RPM/TPM and cooldowns; its
existing concurrency semaphores are reused. Previously stored custom quota
keys are left untouched but are inert after removal of the legacy guard.
Other Redis holds and OpenCode sessions retain their namespaces.

A rejected replacement leaves the working router serving and records a redacted
error in `application-failure.json`. The same failed revision retries later;
publishing a corrected revision does not wait for that backoff.

Models remain file-owned. This adapter supplies the integration needed by our
custom routing plugins rather than enabling LiteLLM's database model-management
mode. Provider JSON and the refresh workflow are the model source of truth.
Installing the adapter required a one-time service recreation. Image upgrades,
environment-variable credential changes, and changes to `general_settings` or
`litellm_settings` still require an explicit deployment.

The generated files at the repository root also update so ApplyPilot's dashboard and
selection report use the refreshed catalog. In `/gateway`, `requested.json`,
`applied.json`, `application-failure.json`, and `refresh-schedule.json` distinguish
requested, verified, failed, and scheduled work.

`applied.json` and `serving.json` include `mode: live` and the serving process PID.
HTTP responses include `X-ApplyPilot-Gateway-Revision`. To distinguish an online
reload from a deployment, compare that revision with the container ID, start time,
and restart count:

```powershell
docker inspect guides-litellm-1 --format '{{.Id}} {{.State.StartedAt}} {{.RestartCount}}'
```

The one-worker Compose configuration is intentional: each request is pinned to
one in-process snapshot. Multiple independent workers/pods need their own adapter
and shared revision storage; this configuration does not claim a fleet-wide
atomic cutover.

The Compose variables `GATEWAY_REFRESH_SECONDS` and
`GATEWAY_REFRESH_RETRY_SECONDS` default to `86400` and `3600`. Provider errors do
not activate the hourly workflow retry; generation/publication failures do.

## Add a custom provider

Use native LiteLLM `model_list` entries in `providers/custom_providers.json`:

```json
{
  "model_list": [{
    "model_name": "my-free-model",
    "litellm_params": {
      "model": "MODEL_ID",
      "custom_llm_provider": "custom_openai",
      "api_base": "https://api.example.com/v1",
      "api_key": "os.environ/MY_FREE_API_KEY",
      "timeout": 120,
      "rpm": 10
    },
    "model_info": {
      "provider": "my-free-api",
      "access_class": "zero_cost",
      "supports_function_calling": true,
      "supports_response_schema": true,
      "max_tokens": 128000,
      "max_output_tokens": 8192,
      "account_rate_limits": {"rpm": 20, "rpd": 500}
    }
  }]
}
```

Replace the model and endpoint, then set `MY_FREE_API_KEY` in the gateway
container's environment. Public APIs may omit `api_key` or use `"none"`.
Run the immediate refresh command and inspect the provider outcome and
`selection-report.json`. Loading new environment variables into an existing
container requires an explicit deployment; refresh does not restart it.

- `litellm_params` passes through to LiteLLM, including provider-specific options.
  Choose a transport that supports your client protocol. For a chat-only
  compatible endpoint reached through `/v1/messages`, use a bare model ID and
  `custom_llm_provider: custom_openai`, not an implicit OpenAI Responses route.
- The native `model_name` remains callable. Gateway family aliases are generated
  separately. Names beginning with `agent-` or `family-`, plus `browser` and
  `smart-agent`, are reserved.
- `model_info.provider` supplies a stable provider/account namespace. Preserve
  its old provider ID when migrating to keep existing lane and session identities.
  Without it, the provider name derives from `model_name`.
- Native `model_info` capability and context fields drive family eligibility.
  Omitted capabilities stay unknown. Additional metadata is preserved; gateway
  deployment IDs, lane identities, and revision metadata remain gateway-owned.
- Native `litellm_params.rpm`/`tpm` are enforced on individual physical
  deployments. Inventory `model_info.rate_limits` and
  `model_info.account_rate_limits` remain descriptive inputs for the retained
  metadata JSON, **not** a working cross-model account quota. Hourly/daily
  allowances, multiple overlapping windows, and credits are not locally
  enforced after removing the legacy guard. See `NATIVE_QUOTA_MIGRATION.md`.
- Repeat a deployment with another `os.environ/KEY` reference to add an independent
  credential. For non-API-key authentication, declare `model_info.credential_slot`
  explicitly so accounting and egress have a stable credential identity.
- `access_class` defaults to `zero_cost` for operator-defined free APIs.
  `account_confirmed_free`, `temporary_preview`, `included_credit`, and `trial`
  retain their existing policy; trials only enter the opportunistic tier.
- Use `*` or a route ending in `/*`, such as `openai/*`, to discover models
  through `GET API_BASE/models`. An optional `model_info.models_url` changes the
  discovery URL. Discovery uses Bearer authentication; transports requiring a
  different discovery protocol need an updater. Failed or empty discovery
  retains the previous provider inventory while other providers can update.
  Concrete routes require no discovery call. Remove an entry to retire it.

The old `schema_version`/`providers` configuration format is replaced by
`model_list`; the checked-in catalog contained no active custom definitions.
Keep secrets in environment variables, not JSON. See
`providers/custom_providers.example.json`. The generated discovery cache,
`custom_provider_inventory.json`, remains gitignored.
