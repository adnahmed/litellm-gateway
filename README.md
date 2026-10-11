# LiteLLM gateway

Private, standalone model gateway with provider inventory refresh, JSON-defined
OpenAI-compatible providers, credential-affine egress, native deployment limits, and online routing
revision updates. ApplyPilot consumes its HTTP API and private health evidence;
the gateway does not require ApplyPilot's Python package or application database.

## Start the gateway

1. Create `.env` from `.env.example` and set the gateway,
   database, egress, and provider credentials.
2. Run from this repository root:

   ```powershell
   docker compose -f compose.yaml up -d --build
   ```

   This **single command** builds and starts LiteLLM plus the internal Headroom
   compression sidecar, along with the existing gateway services. No second
   Compose file is needed. LiteLLM tracks upstream `:latest`. The gateway
   listens on `http://127.0.0.1:4000`; Prometheus uses port `9090` and Grafana
   uses port `3000`.
3. Inspect status:

   ```powershell
   docker compose -f compose.yaml ps
   ```

## Upstream runtime and proxy routing

See [the latest-image migration guide](docs/UPSTREAM_LATEST.md). The four old
LiteLLM source patches have been retired. The request-scoped proxy adapter and
live revision adapter remain gateway integrations, not upstream source forks.
`warp_egress/`, legacy `WARP_EGRESS_*` secrets, and Redis prefixes are compatibility
names; the default stack uses generic sing-box/proxy egress, not Cloudflare WARP.
Do not rename state keys or fingerprint secrets as part of this upgrade.

## Compaction and stalled-request recovery

For Headroom tokenizer DNS failures and oversized-request fallback storms,
apply the [tokenizer-cache and fallback repair](docs/COMPACTION_CACHE_FIX.md).
The single Compose build now bundles tokenizer assets, validates compression
readiness, and filters fallback candidates after Headroom.

See [gateway-only compaction recovery](docs/COMPACTION_RECOVERY.md) for the native
retry/capacity changes, request deadlines, the default-on Headroom sidecar,
deployment steps and validation limitations. Headroom protects user/system
messages by default, and cannot guarantee a huge Pi/CLM transcript will fit.

## Native quotas and provider rate limits

The legacy custom provider quota guard has been removed. Native LiteLLM owns
per-deployment RPM/TPM, concurrency limits, retry handling and cooldowns.
**Provider-wide/IP, account-wide, daily/hourly and credit quotas are no longer
locally enforced.** In particular, Kilo free models have a shared per-public-IP
200-requests/hour limit, which cannot be represented by independent model RPM
entries. Upstream 429s are possible even when LiteLLM has no native cooldown.

Read [the native quota migration guide](docs/NATIVE_QUOTA_MIGRATION.md) before
deploying. Audit coverage with `python scripts/audit_native_quotas.py`. Do not
interpret the retained `provider_quotas.generated.json` as an active guard.

## Configure providers

Edit `providers/custom_providers.json` to declare an API base, optional
credential environment-variable name, optional models, and optional rate limits.
See [the refresh and provider guide](docs/GATEWAY_REFRESH.md) for the schema and
immediate refresh command. The daily refresh retains failed providers' previous
inventories and applies successful updates.

Routine catalog, model, routing, and inventory-metadata updates build a replacement native
LiteLLM router while the existing revision serves. Each request and stream keeps
its own revision. Image, environment credential, and startup-setting changes
require an explicit deployment.

## Repository layout

- Repository root: Compose, Dockerfiles, gateway entry points, and generated config.
- `providers/`: provider updaters, inventories, and custom-provider JSON.
- `plugins/`, `warp_egress/`, `vpngate_egress/`: runtime and egress packages.
- `monitoring/`, `scripts/`, `workers/`: deployment support.
- `gateway_compat.py`: version-independent checks for the upstream integration.
- `docs/`: operator documentation only.
- `runtime/`: ignored local evidence, controls, and accounting state.

The default Compose project is `litellm-gateway`. Existing installations can set
`GATEWAY_PROJECT_NAME=guides` in `.env` to retain their original named volumes.

ApplyPilot's Temporal workers and application research services are maintained
in the ApplyPilot repository. Existing `applypilot` request metadata names and
Redis prefixes remain compatibility contracts; extraction does not reset them.

## Use through meta

ApplyPilot's `.meta` registers this private repository at `gateway/`. From that
workspace on Windows:

```powershell
./scripts/meta.ps1 project list
./scripts/meta.ps1 git status --json
./scripts/meta.ps1 --include litellm-gateway git update
```

The wrapper installs checksum-verified `gitkb/meta` 0.2.22 locally. If meta is
already on your PATH, use the equivalent `meta` commands directly. Cloning a
private repository requires authentication to GitHub.

Credentials, browser sessions, endpoint secrets, runtime evidence, and controller
state are local data and are not part of the GitHub repository.
