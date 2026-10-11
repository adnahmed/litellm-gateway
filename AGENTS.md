# Gateway repository instructions

- This repository owns the gateway, provider refresh/generation, routing plugins,
  credential-affine egress, and gateway monitoring. It must not import ApplyPilot.
- Provider errors retain previous inventories and remain observable; they do not
  stop successful provider updates or create global refresh lockouts.
- Preserve request/stream revision pinning and existing Redis accounting/session
  identities. Never replace an online update with an implicit process restart.
- Use the unmodified upstream LiteLLM :latest image; do not reintroduce source
  patches or version equality gates. Preserve interface and evaluation checks.
- Do not run or inspect tests unless the user explicitly asks.
- Never commit `.env`, secrets, browser profiles, runtime state, or credentials.
- Edit this child repository directly. ApplyPilot integrates it using `gitkb/meta`.
