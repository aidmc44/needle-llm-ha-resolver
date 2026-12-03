"""Tests for Needle confidence gating, caching, local backend, and HTTP sidecar backend."""

from __future__ import annotations

import sys
import types
from typing import Any, Self
from unittest.mock import MagicMock

import aiohttp
import pytest

from custom_components.needle_llm_agent.needle_backend import (
    HttpNeedleBackend,
    LocalNeedleBackend,
    evaluate_needle_result,
)
from custom_components.needle_llm_agent.needle_tools import build_needle_toolset
from tests.conftest import FakeHass


def test_evaluate_needle_result_confidence_and_grounding_gates() -> None:
    # High confidence, grounded -> handled
    res = evaluate_needle_result(
        {
            "success": True,
            "type": "call",
            "function_calls": [{"name": "control_lights", "arguments": {"target": "Kitchen", "action": "on"}}],
            "confidence": 0.91,
            "validation": {"negation": False, "ungrounded": []},
        },
        confidence_threshold=0.70,
        strict_grounding=True,
        latency_ms=12.4,
    )
    assert res.handled is True
    assert res.escalation_reason is None
    assert res.confidence == 0.91

    # Low confidence -> escalate
    low = evaluate_needle_result(
        {
            "success": True,
            "type": "call",
            "function_calls": [{"name": "control_lights", "arguments": {"target": "Kitchen", "action": "on"}}],
            "confidence": 0.55,
            "validation": {},
        },
        confidence_threshold=0.70,
        strict_grounding=True,
        latency_ms=10.0,
    )
    assert low.handled is False
    assert low.escalation_reason is not None
    assert "needle_low_confidence" in low.escalation_reason

    # Negation -> escalate when strict_grounding=True
    neg = evaluate_needle_result(
        {
            "success": True,
            "type": "call",
            "function_calls": [{"name": "control_lights", "arguments": {"target": "Kitchen", "action": "on"}}],
            "confidence": 0.95,
            "validation": {"negation": True, "ungrounded": []},
        },
        confidence_threshold=0.70,
        strict_grounding=True,
        latency_ms=9.0,
    )
    assert neg.handled is False
    assert neg.escalation_reason == "needle_negation"

    # Ungrounded argument -> escalate when strict_grounding=True
    ung = evaluate_needle_result(
        {
            "success": True,
            "type": "call",
            "function_calls": [{"name": "set_thermostat", "arguments": {"temperature": 72}}],
            "confidence": 0.92,
            "validation": {"negation": False, "ungrounded": ["set_thermostat.temperature"]},
        },
        confidence_threshold=0.70,
        strict_grounding=True,
        latency_ms=8.0,
    )
    assert ung.handled is False
    assert ung.escalation_reason == "needle_ungrounded:set_thermostat.temperature"

    # Empty calls (off-topic refusal) -> escalate
    ref = evaluate_needle_result(
        {"success": True, "type": "call", "function_calls": [], "confidence": 0.88},
        confidence_threshold=0.70,
        strict_grounding=True,
        latency_ms=7.0,
    )
    assert ref.handled is False
    assert ref.escalation_reason == "needle_refusal"

    # Fine-tuned model with confidence=None -> allowed if grounded & non-empty
    ft = evaluate_needle_result(
        {
            "success": True,
            "type": "call",
            "function_calls": [{"name": "control_lights", "arguments": {"target": "Kitchen", "action": "off"}}],
            "confidence": None,
            "validation": {"negation": False, "ungrounded": []},
        },
        confidence_threshold=0.70,
        strict_grounding=True,
        latency_ms=11.0,
    )
    assert ft.handled is True


@pytest.mark.asyncio
async def test_local_backend_reuses_agent_until_toolset_changes(
    sample_hass: FakeHass, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    created: list[Any] = []

    class FakeCactus:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.closed = False
            created.append(self)

        def complete(self, text: str, max_new_tokens: int = 256) -> dict[str, Any]:
            return {
                "success": True,
                "type": "call",
                "function_calls": [
                    {"name": "control_lights", "arguments": {"target": "Kitchen", "action": "on"}}
                ],
                "confidence": 0.93,
                "validation": {},
            }

        def close(self) -> None:
            self.closed = True

    fake_mod = types.ModuleType("cactus")
    fake_mod.Cactus = FakeCactus  # type: ignore[attr-defined]
    fake_mod.set_threads = MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cactus", fake_mod)

    backend = LocalNeedleBackend(sample_hass, cache_dir=str(tmp_path), threads=2)
    ts1 = build_needle_toolset(sample_hass)

    r1 = await backend.async_route(
        "turn on kitchen lights", ts1, confidence_threshold=0.7, strict_grounding=True
    )
    r2 = await backend.async_route(
        "turn on kitchen ceiling", ts1, confidence_threshold=0.7, strict_grounding=True
    )
    assert r1.handled and r2.handled
    assert len(created) == 1  # Warm agent reused!

    # Expose a new entity -> fingerprint changes -> old agent closed & new one created
    sample_hass._exposed_entities.add("light.secret_closet")
    ts2 = build_needle_toolset(sample_hass)
    assert ts2.fingerprint != ts1.fingerprint

    r3 = await backend.async_route(
        "turn on secret closet", ts2, confidence_threshold=0.7, strict_grounding=True
    )
    assert r3.handled
    assert len(created) == 2
    assert created[0].closed is True

    await backend.async_close()
    assert created[1].closed is True


@pytest.mark.asyncio
async def test_http_backend_handles_success_and_fails_open(sample_hass: FakeHass) -> None:
    toolset = build_needle_toolset(sample_hass)

    class _FakeResp:
        def __init__(self, status: int, data: dict[str, Any]) -> None:
            self.status = status
            self._data = data

        async def json(self) -> dict[str, Any]:
            return self._data

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    session = MagicMock()
    session.post.return_value = _FakeResp(
        200,
        {
            "success": True,
            "type": "call",
            "function_calls": [{"name": "control_lights", "arguments": {"target": "Kitchen", "action": "off"}}],
            "confidence": 0.89,
            "validation": {},
        },
    )
    sample_hass._http_session = session

    backend = HttpNeedleBackend(sample_hass, base_url="http://192.168.1.50:8090", timeout_seconds=5)
    ok = await backend.async_route(
        "kitchen lights off", toolset, confidence_threshold=0.7, strict_grounding=True
    )
    assert ok.handled is True

    # Simulate sidecar outage -> fail-open (handled=False, no exception raised)
    session.post.side_effect = aiohttp.ClientError("connection refused")
    err_res = await backend.async_route(
        "kitchen lights off", toolset, confidence_threshold=0.7, strict_grounding=True
    )
    assert err_res.handled is False
    assert err_res.escalation_reason is not None
    assert "needle_http_error" in err_res.escalation_reason


@pytest.mark.asyncio
async def test_background_refresh_warms_once_and_rebuilds_only_on_change(
    sample_hass: FakeHass, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from homeassistant.config_entries import ConfigEntry

    from custom_components.needle_llm_agent import NeedleRuntimeData, async_refresh_toolset
    from custom_components.needle_llm_agent.const import CONF_NEEDLE_ENABLED

    created: list[Any] = []

    class FakeCactus:
        def __init__(self, **kwargs: Any) -> None:
            self.closed = False
            created.append(self)

        def complete(self, text: str, max_new_tokens: int = 256) -> dict[str, Any]:
            return {"success": True, "type": "call", "function_calls": [], "confidence": 0.9}

        def close(self) -> None:
            self.closed = True

    fake_mod = types.ModuleType("cactus")
    fake_mod.Cactus = FakeCactus  # type: ignore[attr-defined]
    fake_mod.set_threads = MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cactus", fake_mod)

    backend = LocalNeedleBackend(sample_hass, cache_dir=str(tmp_path), threads=0)
    entry = ConfigEntry(options={CONF_NEEDLE_ENABLED: True})
    entry.runtime_data = NeedleRuntimeData(needle_backend=backend)

    # First background refresh builds and caches the toolset + agent
    assert await async_refresh_toolset(sample_hass, entry) is True
    assert len(created) == 1
    assert entry.runtime_data.cached_toolset is not None

    # Second refresh with no entity changes is a fast no-op
    assert await async_refresh_toolset(sample_hass, entry) is False
    assert len(created) == 1

    # Exposing a new entity triggers a single background rebuild
    sample_hass._exposed_entities.add("light.secret_closet")
    assert await async_refresh_toolset(sample_hass, entry) is True
    assert len(created) == 2
    assert created[0].closed is True

    await backend.async_close()
