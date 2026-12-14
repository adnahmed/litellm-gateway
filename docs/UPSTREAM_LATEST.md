# Upstream LiteLLM :latest migration

## Scope

The upstream base is `ghcr.io/berriai/litellm:latest`. The locally built image is
`applypilot-litellm:latest`. No LiteLLM release number, image digest, package-version
range, source hash, or old lockfile controls which upstream distribution is used.
The Docker build keeps LiteLLM from that base image; it does **not** reinstall it
from pip. Only SOCKS and JSON-schema helper dependencies are installed.

The four retired source patches are the selected-tier fallback backport, the
internal-server-error retries change, the stream-routing retry change, and the
tool-stream contract change. Their patch files, manifests, source snapshots and
source-hash verifiers are deleted. We accept upstream retry/tool-stream semantics
instead of trying to reproduce every private behavior. This is not a claim of
exact behavioral equivalence.

This is **source-patch-free LiteLLM, not a customization-free gateway**. Existing
quota, request-profile, output-validation, live-revision and generic proxy-egress
integrations remain. `warp_egress/transport_patch.py` still adapts HTTPX clients at
runtime because this deployment needs request/credential-specific proxy selection.
Its exact-version gate is replaced with interface checks. `gateway_live.py` still
adapts request processing and model reconciliation. These are upgrade-sensitive
interfaces, so future :latest images can fail the compatibility check.

`warp_egress`, `WARP_EGRESS_*`, existing Redis prefixes, credential fingerprint
secrets, metrics and the Python distribution name are retained as compatibility
identifiers. They do **not** select Cloudflare WARP. The active Compose stack keeps
its existing non-WARP proxy controllers and allowed-backend settings unchanged.
The old `compose.warp-egress.yaml` is a retired, optional legacy overlay; do not add
it to this deployment. No Cloudflare service, client or account is added.

## Rust-backed router migration

New upstream releases expose a host-backed Router instead of allowing Router
subclasses. The gateway now selects the supported host interface at runtime,
with the legacy generic deployment adapter retained for older releases. The
host wraps async inference streams inside the upstream attempt boundary so
lazy provider failures remain eligible for the native fallback policy.

The reconciliation lock is resolved from the installed interface. Old host
router generations retire only after their pinned requests drain; rejected
candidates are retired without publishing them. The build still fails closed
on missing integration interfaces. Neither credential identity, catalog
eligibility, regional restrictions nor the existing quota configuration is
changed by this migration.

Verify an upgrade with the installed image's compatibility check, provider-free
stream/fallback tests, an authenticated completion and stream, and an isolated
online revision application before replacing the running gateway. The moving
base tag and the daily provider inventory schedule remain separate mechanisms.

## Context behavior: no migration-specific policy

The follow-up removes the three optional fields added by the original migration:
`enable_context_window_escalation`, `context_window_escalation_buffer`, and
`context_compaction`. Neither fresh generation nor the checked-in YAML sets them,
and the compatibility checker no longer requires or forces their values. A field
appearing in upstream main-branch source or online documentation is not evidence
that the image currently published as `:latest` implements it.

`router_settings.enable_pre_call_checks` and all physical-model limits remain
unchanged. The gateway no longer explicitly enables or disables these upstream
features; when supported, their installed defaults apply. Pi/CLM configuration is not
modified, and no replacement compaction or escalation implementation is added.

At deployment startup, a saved runtime revision containing any of those three
fields is copied to a new immutable revision with only those fields removed from
auto-router policies. Quota-file bytes, physical deployments, proxy identities,
and all other settings are retained; the old revision is not edited. No new
revision is created by this cleanup when the selected snapshot is already clean.
The regular online inventory-refresh mechanism is unchanged.

This migration does not inflate Big Pickle's 160,000-token input limit and does not
make an already oversized summarization request fit. Exact `family-*` requests
keep their existing no-cross-model-fallback behavior. The previously supplied
optional `pi-code` patch is independent and is not removed by this follow-up.

## Apply to the uploaded repository

The patch is based on `litellm-gateway-main.zip`, not on the earlier standalone YAML.
Keep your real `.env`, inventory edits and secrets. Do not replace them with an
example file. Do not reset Redis, change the fingerprint secret, change the Compose
project name, or delete volumes. Back up PostgreSQL, Redis and the gateway-runtime
volume plus your source/configuration before a moving-tag runtime upgrade. A
container rollback alone may not undo database migrations.

Run from your repository root in PowerShell. The commands below assume an existing
stack whose database, Redis and proxy-controller services remain running. Preserve
your usual `--env-file` option / `LITELLM_ENV_FILE` and Compose project settings.
Do not print `docker compose config` into a shared log: it can expand secrets.

First check applicability and the working tree. Commit or otherwise back up local
changes before proceeding; stop if `git apply --check` reports a conflict.

```powershell
git status --short
git apply --check .\litellm-upstream-latest.patch
if ($LASTEXITCODE -ne 0) { throw "Patch does not match this checkout; reconcile changes first." }

# Source files are bind-mounted. Stop the refresher and drain/stop the gateway
# before changing them. This is an intentional runtime upgrade, not routine refresh.
docker compose -f compose.yaml stop gateway-refresh litellm
if ($LASTEXITCODE -ne 0) { throw "Stop failed; do not edit live mounted source." }

git apply .\litellm-upstream-latest.patch
if ($LASTEXITCODE -ne 0) { throw "Patch application failed." }

# Session overrides also defeat an old pinned value in an existing .env file.
$env:LITELLM_IMAGE = "ghcr.io/berriai/litellm:latest"
$env:LITELLM_RUNTIME_IMAGE = "applypilot-litellm:latest"
docker compose -f compose.yaml build --pull litellm
if ($LASTEXITCODE -ne 0) { throw "Image/interface check failed; do not restart onto this image." }

# Validate native configuration against the ACTUAL pulled image. This bypasses
# gateway_entrypoint, writes no runtime state and sends no model/proxy requests.
docker compose -f compose.yaml run --rm --no-deps --entrypoint python litellm /app/gateway-source/gateway_compat.py --config /app/config.yaml --smoke
if ($LASTEXITCODE -ne 0) { throw "Configuration/proxy smoke check failed; do not start the gateway." }

docker compose -f compose.yaml up -d --no-deps --force-recreate litellm
if ($LASTEXITCODE -ne 0) { throw "Gateway start failed." }
docker compose -f compose.yaml logs --tail 100 litellm
docker compose -f compose.yaml ps litellm
```

Check readiness before restarting the refresher:

```powershell
docker compose -f compose.yaml exec -T litellm python /app/gateway-source/gateway_runtime.py health
if ($LASTEXITCODE -ne 0) { throw "Gateway not ready; inspect logs before restarting refresh." }
docker compose -f compose.yaml up -d --no-deps gateway-refresh
```

Health may still be starting after `up`; inspect logs and rerun the readiness check
rather than bypassing it. No script in this patch silently restarts production.

Persist `LITELLM_IMAGE=ghcr.io/berriai/litellm:latest` and
`LITELLM_RUNTIME_IMAGE=applypilot-litellm:latest` in the environment used for future
Compose invocations, or remove those overrides to accept the new Compose defaults.
`WARP_EGRESS_STRICT_LITELLM_VERSION` is no longer read; remove the old variable as
housekeeping. Keep all other provider/proxy/state settings unchanged.

`docker compose up` alone does not rebuild the derived image from a newer base.
For subsequent deliberate upgrades use `build --pull litellm` and the same checks.
The upstream tag stays :latest; no fixed version is required by this repository.

## Verification and limitations

The final Docker build stage runs `gateway_compat.py --smoke` against the pulled
image. It checks basic auto-router configuration, remaining gateway integration
interfaces, HTTP/SOCKS client construction, cached-client reuse, retry isolation
and no-direct-public-egress / matching-lease guards. It does not contact a provider,
open a proxy connection, or write Redis. The installed LiteLLM version is printed
for diagnosis only; it is not compared with an expected version.

The startup check validates the chosen runtime YAML against the installed router
schema before serving requests. It cannot prove every provider adapter or future
upstream release works. Do not delete these interface/behavior checks to force a
failing moving-tag upgrade through.

After deployment, verify one normal request, a streamed tool-call round trip,
concurrent requests on two credential lanes with proxy-send evidence, and one
online inventory publication while a stream is active. These are operator
acceptance checks against real keys
and routes; the patch author has not executed them against your infrastructure.
The existing `scripts/check_remediation_runtime.py` remains an optional real-Redis
check using temporary namespaced fixtures; it is not run by the build.

The old uv.lock is removed and ignored. Local `uv sync --extra proxy` can resolve
and create a local lock again; do not use the deleted old `--frozen`/`--locked`
workflow. Local pip/uv resolution is independent of the upstream Docker image.
Production obtains LiteLLM solely from the upstream :latest base image.

## Sources consulted

- LiteLLM deployment/image documentation: https://docs.litellm.ai/docs/proxy/deploy
- Auto-router feature history: https://docs.litellm.ai/docs/auto_router/feature_history
- Current native policy schema: https://github.com/BerriAI/litellm/blob/main/litellm/router_strategy/complexity_router/config.py
- HTTPX handler interfaces: https://github.com/BerriAI/litellm/blob/main/litellm/llms/custom_httpx/http_handler.py
- Proxy integration interfaces: https://github.com/BerriAI/litellm/blob/main/litellm/proxy/proxy_server.py
- Docker --pull build semantics: https://docs.docker.com/reference/cli/docker/compose/build/

Current main-branch source is reference material, not proof of what a registry's
moving :latest tag resolves to. The image build and preflight check are what verify
that actual resolved image. No Docker daemon or live provider access was available
in the patch-authoring environment.
