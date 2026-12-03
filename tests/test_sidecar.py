"""Tests for the optional FastAPI Needle 3 HTTP sidecar server."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from sidecar import server as sidecar_server


def test_sidecar_health_and_route_with_fingerprint_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_calls: list[Any] = []

    class _FakeAgent:
        def complete(self, text: str, max_new_tokens: int = 256) -> dict[str, Any]:
            return {
                "success": True,
                "type": "call",
                "function_calls": [
                    {"name": "control_lights", "arguments": {"target": "Kitchen", "action": "on"}}
                ],
                "confidence": 0.96,
                "validation": {"negation": False, "ungrounded": []},
            }

    def _fake_build(tools: list[dict[str, Any]], system: str | None) -> _FakeAgent:
        build_calls.append((tools, system))
        return _FakeAgent()

    # Reset manager state cleanly for test isolation
    sidecar_server.engine_manager._agent = None
    sidecar_server.engine_manager._fingerprint = None
    monkeypatch.setattr(sidecar_server.engine_manager, "_build_agent", _fake_build)

    client = TestClient(sidecar_server.app)

    # Health before first load
    h1 = client.get("/health")
    assert h1.status_code == 200
    assert h1.json()["status"] == "ok"
    assert h1.json()["weights_loaded"] is False

    payload = {
        "text": "turn on the kitchen lights",
        "tools": [
            {
                "name": "control_lights",
                "description": "Control lights",
                "parameters": {"type": "object", "properties": {}, "required": []},
            }
        ],
        "system": "temperature_unit: °F",
        "fingerprint": "fp_abc",
    }

    r1 = client.post("/v1/route", json=payload)
    assert r1.status_code == 200
    body = r1.json()
    assert body["success"] is True
    assert body["confidence"] == 0.96
    assert "latency_ms" in body

    # Second call with same fingerprint reuses cached agent
    r2 = client.post("/v1/route", json=payload)
    assert r2.status_code == 200
    assert len(build_calls) == 1

    # Health now reports loaded
    h2 = client.get("/health")
    assert h2.json()["weights_loaded"] is True

    # Invalid request rejected with 422
    bad = client.post("/v1/route", json={"text": "", "tools": []})
    assert bad.status_code == 422
