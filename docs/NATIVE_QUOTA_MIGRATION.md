# Native LiteLLM routing replaces the legacy custom quota guard

This patch removes `plugins.provider_quota_guard.provider_quota_guard` and
`plugins.provider_quota_guard.provider_quota_callback` from generated aliases,
persisted runtime revisions, and the live router. The old Redis/Lua quota
admission/accounting code and its retired operational metrics are removed.

The proxy still uses upstream LiteLLM `:latest`, and **Headroom remains in the
same `compose.yaml`**. All physical deployment IDs, key names, model groups,
credential-affine egress mappings, limits originally specified directly in
`litellm_params` (`rpm`, `tpm`, `max_parallel_requests`) and static capabilities
are preserved.

## Important loss of enforcement

This is **not** an equivalent quota system. The old guard tracked overlapping
provider/credential/model pools, hourly/daily rolling and calendar quotas,
input/output token accounting, currency/credit/neuron allowances, atomic
reservations and shared account/IP cooldowns. Upstream LiteLLM provides
per-deployment `rpm`, `tpm`, optional input/output TPM, concurrency caps, native
Redis rate tracking, and deployment-specific 429 cooldowns; these are not
interchangeable with multiple shared provider pools.

`provider_quotas.generated.json` remains on disk **as metadata** because
request-profile eligibility, physical identity resolution, egress, runtime
resilience and live revision pinning still consume its lane data. Its `pools`
section is not enforced and should not be treated as quota remaining.

**Kilo** documents 200 free requests per hour **per public IP across free
models**. The old quota file assigned 200/hour per credential, which is wrong
if multiple credentials share an egress IP. Native per-deployment 60-second
RPM counters do not enforce the provider's 200/hour/IP shared limit. Different
free models can also have different upstream-provider daily limits.

The same limitation affects other provider-wide budgets and included-credit
pools. If exceeding these limits would cause charges or compliance problems,
**do not deploy native-only mode** until you implement provider-side hard caps,
segregate traffic using an enforced external limiter, or disable the affected
routes. This patch does not claim free traffic will remain free forever.

## Features used upstream

- `router_settings.enable_pre_call_checks: true`
- `router_settings.optional_pre_call_checks: [enforce_model_rate_limits]`
- Per-deployment `litellm_params.rpm`, `tpm`, `max_parallel_requests` **where
  already in the model catalog**. No invented pool-to-RPM conversions.
- Native `allowed_fails_policy.RateLimitErrorAllowedFails: 0`,
  `cooldown_time: 30`, deployment-scoped cooldowns.
- Existing bounded native retries and fallbacks, Redis router state, native
  context window fallbacks, and proxy per-key/team budgets.

## Deploy (one Compose file)

Preserve your `.env`, Docker Compose project name, Redis and Postgres volumes,
provider inventories and runtime state. This requires an explicit service
recreation because the callback set changed.

```powershell
python scripts/audit_native_quotas.py --json
# Optional: exits 2 if unresolved native-enforcement gaps exist
python scripts/audit_native_quotas.py --strict
docker compose -f compose.yaml config --quiet
docker compose -f compose.yaml up -d --build
```

`--strict` is expected to report gaps on this inventory; it is an operator
acceptance check, not an instruction to disable real upstream rate limits.

During gateway bootstrap an old *saved* revision is loaded and staged into a new
immutable revision with only the old hook names removed and native settings
applied. Older immutable revision directories are not rewritten. A subsequent
live provider refresh uses the new native-only generator. No Redis `FLUSH`,
key deletion, forced quarantine clearance, model retirement or secret changes
are performed.

## Verify

```powershell
docker compose -f compose.yaml ps
docker compose -f compose.yaml logs --tail 150 litellm
python scripts/audit_native_quotas.py
```

After deploying, errors from the removed guard should disappear:
`provider quota guard blocked admission`, `provider quota cooldown`,
`provider_quota_guard.py:1356`. Upstream `429` errors and native LiteLLM
`No deployments available` are still possible and legitimate. Other custom
runtime holds for authentication/access policy remain in use.

Old `litellm:provider_quota:*` Redis keys are not deleted. They are no longer
read or written by this patch and may expire by their existing TTL. The old
Prometheus quota-used/cooldown gauges are also gone; the dashboard and alert
were updated to show observed upstream 429s rather than invented remaining
provider quota estimates.

Rollback: restore the previous patched repository revision and recreate the
service using the same Compose project/volumes. Do **not** flush Redis or clear
credential holds as part of a rollback. A previous active guard may observe
remaining old Redis quota keys; their treatment is a separate operations task.

## Primary references

- Native router RPM/TPM, retries, cooldowns: https://docs.litellm.ai/docs/routing
- Native input/output deployment TPM: https://docs.litellm.ai/docs/proxy/io_token_rate_limits
- LiteLLM proxy caller budgets and rate limits: https://docs.litellm.ai/docs/proxy/users
- Kilo free-model per-IP hour limit: https://kilo.ai/docs/gateway/usage-and-billing
