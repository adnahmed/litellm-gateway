# Gateway monitoring

The standalone Compose stack includes Prometheus, Grafana, the LiteLLM metrics
endpoint, and `gateway-exporter`. The exporter reads only the non-secret refresh
status file and has no application database or ApplyPilot package dependency.

Existing `applypilot_provider_refresh_*` metric names are preserved for dashboard
compatibility. Provider failures produce warning alerts while partial refreshes
continue; workflow publication failures are reported separately.

Private provider error evidence stays in the ignored `runtime/provider-errors`
directory. ApplyPilot's dashboard can read this directory when the gateway is
checked out through meta. Neither evidence nor metrics bearer tokens are tracked.
