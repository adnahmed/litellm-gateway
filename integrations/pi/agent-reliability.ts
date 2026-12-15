/**
 * BrowserOS Neo reliability guard for Pi's documented extension hooks.
 * No network calls, additional tools, permission changes, or automatic replay.
 * A rejected script must be corrected by the agent and pass normal preflight.
 */
const directRun = /^(?:mcp__)?browseros[-_]neo(?:__|_)run$/i;
const proxy = /^(?:mcp|mcp__browseros_neo)$/i;
const bareFunction = /^\s*(?:async\s*)?\(\s*\)\s*=>\s*\{[\s\S]*\}\s*;?\s*$/;
const parenthesizedFunction = /^\s*\(\s*(?:async\s*)?\(\s*\)\s*=>\s*\{[\s\S]*\}\s*\)\s*;?\s*$/;
const correction = 'BrowserOS Neo run requires an executable async JavaScript BODY, not an uninvoked function. Use top-level await and return. Example: console.log("BROWSER_RUN_OK"); return {test: 42};. For browser actions obtain a page handle first and return observed evidence. Do not automatically repeat an external action if its outcome is uncertain.';

function runInput(event) {
  const input = event.input;
  if (!input || typeof input !== "object") return null;
  if (directRun.test(event.toolName || "")) return input;
  if (proxy.test(event.toolName || "")) {
    const name = typeof input.tool === "string" ? input.tool : "";
    if (directRun.test(name) ||
        (name === "run" && (input.server === "browseros-neo" || event.toolName === "mcp__browseros_neo"))) {
      return input.args && typeof input.args === "object" ? input.args : null;
    }
  }
  return null;
}

function decodedResult(event) {
  const value = event.structuredContent;
  if (value && typeof value === "object" && typeof value.ok === "boolean") return value;
  // Some installed adapter versions embed the MCP structured result in text.
  for (const part of event.content || []) {
    if (part.type !== "text" || typeof part.text !== "string") continue;
    const marker = "structuredContent:";
    const start = part.text.lastIndexOf(marker);
    if (start < 0) continue;
    try {
      const data = JSON.parse(part.text.slice(start + marker.length).trim());
      if (data && typeof data === "object" && typeof data.ok === "boolean") return data;
    } catch { /* Leave unknown result formats unmodified. */ }
  }
  return null;
}

export default function agentReliability(pi) {
  pi.on("tool_call", (event) => {
    const input = runInput(event);
    if (!input) return;
    if (typeof input.code !== "string" || !input.code.trim()) {
      return { block: true, reason: "BrowserOS run requires a nonempty code body. " + correction };
    }
    const code = input.code.trim();
    if (bareFunction.test(code) || parenthesizedFunction.test(code)) {
      // Do not unwrap and execute a potentially effectful script silently.
      return { block: true, reason: "Uninvoked function blocked before execution. " + correction };
    }
  });

  pi.on("tool_result", (event) => {
    if (!runInput(event) || event.isError) return;
    const result = decodedResult(event);
    if (!result) return;
    if (result.ok === false) {
      return { isError: true };
    }
    const hasValue = Object.prototype.hasOwnProperty.call(result, "value") &&
      result.value !== undefined && result.value !== null;
    if (result.ok === true && !hasValue && !result.output && !result.writtenToFile &&
        Array.isArray(result.logs) && result.logs.length === 0) {
      // A valid action-only body can return undefined; do not label it a definite failure.
      // Keep the actual result and ask for read-only verification, not replay.
      const patch = {
        content: [...(event.content || []), {
          type: "text",
          text: "[Agent reliability] BrowserOS returned no value or logs. This does not prove the intended action happened or failed. Inspect current page state with a read-only snapshot and verify the requested outcome. Do not blindly retry a click, send, or other side effect. " + correction
        }]
      };
      if (event.structuredContent !== undefined) patch.structuredContent = event.structuredContent;
      return patch;
    }
  });
}
