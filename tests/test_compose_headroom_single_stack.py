"""Static regression checks for the unified Headroom Compose deployment."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_headroom_is_declared_in_default_compose():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    assert "include" not in compose
    assert "headroom" in compose["services"]
    service = compose["services"]["headroom"]
    assert service["build"]["dockerfile"] == "Dockerfile.headroom"
    assert service["environment"]["HEADROOM_COMPRESS_ALLOW_REMOTE"] == "1"
    assert service["environment"]["HEADROOM_TELEMETRY"] == "off"
    assert service["environment"]["HEADROOM_COMPRESS_USER_MESSAGES"] == "${HEADROOM_COMPRESS_USER_MESSAGES:-0}"
    assert service["expose"] == ["8787"]
    assert "ports" not in service
    assert "volumes" not in service
    assert service["healthcheck"]["test"][0] == "CMD"
    assert compose["services"]["litellm"]["depends_on"]["headroom"]["condition"] == "service_healthy"


def test_guardrail_is_enabled_and_refresh_consistent():
    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    for name in ("litellm", "gateway-refresh"):
        env = compose["services"][name]["environment"]
        assert env["GATEWAY_HEADROOM_ENABLED"] == "${GATEWAY_HEADROOM_ENABLED:-true}"
        assert env["HEADROOM_API_BASE"] == "http://headroom:8787"
    assert "GATEWAY_HEADROOM_ENABLED=true" in (ROOT / ".env.example").read_text(encoding="utf-8")
    assert not (ROOT / "compose.headroom.yaml").exists()
    assert (ROOT / "Dockerfile.headroom").exists()
