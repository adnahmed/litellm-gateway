"""Exercise the local compression endpoint with synthetic data; no model call."""
from __future__ import annotations

import json
import sys
import urllib.request


def main() -> int:
    rows = [{"id": i, "status": "ok", "value": i % 4, "source": "gateway-readiness"}
            for i in range(64)]
    messages = [
        {"role": "system", "content": "You are processing synthetic readiness data."},
        {"role": "user", "content": "Read the readiness records."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "readiness_1", "type": "function", "function": {
                "name": "query_records", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "readiness_1", "content": json.dumps(rows)},
        {"role": "user", "content": "Report the synthetic records' status."},
    ]
    # The model name only chooses a local tokenizer here; /v1/compress does not
    # send a completion. gpt-4o exercises o200k_base from the reported failure.
    request = urllib.request.Request("http://127.0.0.1:8787/v1/compress",
        data=json.dumps({"model": "gpt-4o", "messages": messages}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=15) as response:
            if response.status != 200:
                raise ValueError("Compression endpoint returned HTTP " + str(response.status))
            raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("Unexpectedly large readiness response")
        body = json.loads(raw)
        if not isinstance(body, dict) or body.get("error"):
            raise ValueError("Compression endpoint returned an error object")
        if not isinstance(body.get("messages"), list) or len(body["messages"]) != len(messages):
            raise ValueError("Compression endpoint returned an invalid message sequence")
        for name in ("tokens_before", "tokens_after"):
            if type(body.get(name)) not in (int, float) or body[name] <= 0:
                raise ValueError("Compression endpoint did not report positive " + name)
        # Zero savings is not a failure: protected/already-small inputs may be
        # unchanged. This verifies the endpoint/tokenizer, not a savings target.
        print(json.dumps({"event": "headroom_compression_ready",
                          "tokens_before": body["tokens_before"],
                          "tokens_after": body["tokens_after"]}))
        return 0
    except Exception as exc:
        print("Headroom compression readiness failed: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
