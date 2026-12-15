# Pi agent reliability integration

Copy agent-reliability.ts to the user's Pi agent extensions directory
(typically ~/.pi/agent/extensions/), then open a new session or use Pi's
supported extension reload. Existing active sessions are not restarted.

The extension uses Pi's documented tool_call and tool_result hooks:
https://docs.pi.dev/latest/extensions

It applies only to BrowserOS Neo run calls, including supported MCP proxy
forms. It blocks standalone uninvoked arrow functions before execution,
reports explicit tool failure, and requests read-only verification of empty
success responses. It never auto-executes a rejected script, repeats an
uncertain side effect, changes browser permissions, or contacts a provider.
It preserves valid results and does not affect other tools.

Validation: syntax and isolated hook assertions passed on Node 26.14.0.
A live BrowserOS acceptance test remains necessary to establish complete
workflow reliability.

This integration does not change model routing, costs, credentials, egress,
or provider quota scopes. It is not a model benchmark or a native
Switchyard integration.
