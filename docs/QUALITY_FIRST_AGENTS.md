# Quality-first agent routing

Use the `agent-reasoning` model ID with the OpenAI Responses API and high reasoning in agent clients. This alias is a routing pool, not an ensemble or a guarantee of frontier model quality.

- Requests are filtered for loaded credentials, zero-cost/account-confirmed-free access, context/output capacity, required tools, streaming, and reasoning. A requested high reasoning effort cannot route to a lane explicitly marked non-reasoning or with a reasoning-off transformation applied. Some providers expose reasoning without accepting the OpenAI effort parameter; actual effort support remains provider-dependent.
- Initial selection prefers recent successful traffic and declared capabilities, rather than uniform random choice. Reachability and catalog metadata are not comparative intelligence benchmarks. Health-check successes alone are not proof of agent task completion.
- Fallback ordering preserves distinct eligible accounts and providers. Only exact physical route sets (same provider/model/credential/protocol/reasoning transformation) are deduplicated.
- Public model discovery advertises a practical 16,384-token output default where supported, separately from the catalog's declared maximum. Physical deployment limits and explicit request budgets remain unchanged; an advertised maximum is not a verified usable capacity.
- No synthetic gateway-wide free-credit/request pool is imposed. Account-scoped holds stay with the affected credential; model-scoped holds stay with the affected credential and model. Honor provider Retry-After and upstream IP, project, organization and account limits. Do not assume a new key or network exit creates an additional entitlement. Egress leases and existing Redis identity/accounting are unchanged.
- The native quota migration still leaves shared/overlapping quota windows unenforced locally. Included-credit, preview, and trial routes are excluded until independently established to have a hard no-charge policy; do not enable pay-as-you-go to make a free-only fallback succeed.

Run the focused synthetic regression checks from the repository root with the installed gateway Python environment:

```
python -m unittest discover -s tests -p test_quality_first_gateway.py -v
```

Operational acceptance requires live tool calls and continuation, a representative coding task, observed routing decisions, and provider availability checks. A successful smoke test does not prove unlimited usage or that every candidate is available.
