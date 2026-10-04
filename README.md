# LiteLLM gateway

Private, standalone model gateway with provider inventory refresh, JSON-defined
OpenAI-compatible providers, credential-affine egress, quotas, and online routing
revision updates. ApplyPilot consumes its HTTP API and private health evidence;
the gateway does not require ApplyPilot's Python package or application database.

## Start the gateway

1. Create `docs/guides/.env` from `docs/guides/.env.example` and set the gateway,
   database, egress, and provider credentials.
2. Run from this repository root:

   ```powershell
   docker compose -f docs/guides/docker-compose.litellm.yml up -d
   ```

   Build the pinned images when setting up a host without the existing images.
   The gateway listens on `http://127.0.0.1:4000`; Prometheus uses port `9090`
   and Grafana uses port `3000`.
3. Inspect status:

   ```powershell
   docker compose -f docs/guides/docker-compose.litellm.yml ps
   ```

## Configure providers

Edit `docs/providers/custom_providers.json` to declare an API base, optional
credential environment-variable name, optional models, and optional rate limits.
See [the refresh and provider guide](docs/GATEWAY_REFRESH.md) for the schema and
immediate refresh command. The daily refresh retains failed providers' previous
inventories and applies successful updates.

Routine catalog, model, routing, and quota updates build a replacement native
LiteLLM router while the existing revision serves. Each request and stream keeps
its own revision. Image, environment credential, and startup-setting changes
require an explicit deployment.

## Repository layout

- `docs/guides/`: Compose stack, live router adapter, routing plugins, egress,
  pinned LiteLLM patches, and gateway monitoring.
- `docs/providers/`: provider updaters, inventory inputs, and custom-provider JSON.
- `docs/refresh_gateway.py`: refresh/generate/publish entry point.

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
