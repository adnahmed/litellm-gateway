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
  the same `docs/guides/runtime/provider-errors/provider-*.jsonl` evidence stream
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
docker compose -f docs/guides/docker-compose.litellm.yml run --rm --no-deps gateway-refresh --once
```

To inspect refresh and application logs, run:

```powershell
docker compose -f docs/guides/docker-compose.litellm.yml logs -f gateway-refresh litellm
```

The workflow stages immutable pairs of `litellm.yaml` and
`provider_quotas.generated.json`. It requests application only when parsed runtime
data changes. Source-observation timestamps, formatting, and selection-report
changes do not trigger a restart.

The live adapter builds a replacement using LiteLLM's native `Router` in a
background thread while the current router serves requests. It validates all
deployments, complexity routers, tier membership, and quota definitions before
publishing the replacement. The router and plugin snapshot switch together in
the serving event loop. Routine refreshes do not stop the process, recreate the
container, or rebuild the image.

Each ASGI request retains its own revision through completion, including streamed
responses. The existing request-processing hook selects that revision's native
router. Quota, capability, fallback, resilience, and performance plugins read the
same snapshot. Redis quota counters, reservations, holds, and sessions remain in
their existing namespaces; unchanged native concurrency semaphores are reused.
Durable accounting receipts record the revision whose quota rules they use.

A rejected replacement leaves the working router serving and records a redacted
error in `application-failure.json`. The same failed revision retries later;
publishing a corrected revision does not wait for that backoff.

Models remain file-owned. This adapter supplies the integration needed by our
custom routing plugins rather than enabling LiteLLM's database model-management
mode. Provider JSON and the refresh workflow are the model source of truth.
Installing the adapter required a one-time service recreation. Image upgrades,
environment-variable credential changes, and changes to `general_settings` or
`litellm_settings` still require an explicit deployment.

The generated files in `docs/guides/` also update so ApplyPilot's dashboard and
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

1. Add an entry to the `providers` array in
   `docs/providers/custom_providers.json`:

   ```json
   {
     "schema_version": 1,
     "providers": [
       {
         "id": "my-free-api",
         "api_base": "https://api.example.com/v1",
         "api_key_env": "MY_FREE_API_KEY",
         "models": ["MODEL_ID"],
         "rate_limits": {"rpm": 20, "rpd": 500},
         "capabilities": {"tools": true, "streaming": true}
       }
     ]
   }
   ```

   Replace the endpoint and `MODEL_ID` with the provider's API base and model ID.
   Use an `id` containing lowercase letters, digits, and hyphens. This example
   becomes provider `custom-my-free-api` in reports and the dashboard.

2. For an authenticated API, add `MY_FREE_API_KEY=API_KEY` to
   `docs/guides/.env`. Replace `API_KEY` with your credential. To load a newly
   saved environment variable into both containers, run:

   ```powershell
   docker compose -f docs/guides/docker-compose.litellm.yml up -d --force-recreate litellm gateway-refresh
   ```

   For a public API, omit `api_key_env`; no placeholder credential is required.

3. Run the immediate refresh command, then inspect the logs and
   `docs/guides/selection-report.json` for `custom-my-free-api`. The provider joins
   the existing capability-based routing, quotas, and error reporting.

### Optional fields

- Omit `models` to discover IDs from `GET API_BASE/models`. Set `models_url` if
  the provider exposes its OpenAI-compatible model list elsewhere. Discovery
  failures retain the previous custom-provider definition. Explicit model IDs
  require no discovery request.
- Omit `rate_limits` when the limits are unknown. No quota is invented. Supported
  fields are `rpm`, `rpd`, `tpm`, and `tpd`, using rolling minute/day windows.
  Provider-level limits are shared across that provider's models and aliases.
- Use model objects to supply per-model overrides:

  ```json
  "models": [
    {
      "id": "MODEL_ID",
      "context_tokens": 128000,
      "max_output_tokens": 8192,
      "rate_limits": {"rpm": 10},
      "capabilities": {"tools": true, "json_schema": true}
    }
  ]
  ```

- Capabilities support `tools`, `tool_choice`, `json_schema`, `reasoning`,
  `vision`, `file_input`, `video_input`, `streaming`, and `coding`. Omitted
  capabilities remain unknown; they are not inferred from model names.
- `context_tokens`, `max_output_tokens`, `timeout_seconds`, and
  `max_parallel_requests` supply provider-wide defaults.
- `access_class` defaults to `zero_cost` for these operator-defined free APIs.
  You can also declare `account_confirmed_free`, `temporary_preview`,
  `included_credit`, or `trial`; trial models stay in the opportunistic tier.
- Set `enabled` to `false`, or remove an entry, to remove its generated lanes.

The editable JSON contains environment-variable references, not API key values.
`custom_providers.example.json` provides examples. The discovery cache,
`custom_provider_inventory.json`, is generated and gitignored. APIs that need
provider-specific quota discovery or a different transport still use an updater.
