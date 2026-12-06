"""End-to-end tests for Stage 2 (Needle 3) -> Stage 3 (llama.cpp) conversation routing."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.helpers import llm

from custom_components.needle_llm_agent import NeedleRuntimeData
from custom_components.needle_llm_agent.const import (
    CONF_CONFIDENCE_THRESHOLD,
    CONF_FALLBACK_AGENT_ID,
    CONF_FALLBACK_MODE,
    CONF_LLM_HASS_API,
    CONF_NEEDLE_ENABLED,
    CONF_SKIP_NEEDLE_ON_FOLLOWUP,
    EVENT_ROUTED,
    FALLBACK_MODE_AGENT,
)
from custom_components.needle_llm_agent.conversation import NeedleLLMConversationEntity
from custom_components.needle_llm_agent.needle_backend import NeedleRouteResult
from tests.conftest import FakeHass


class _StubNeedleBackend:
    def __init__(self, result: NeedleRouteResult) -> None:
        self.result = result
        self.calls: list[str] = []

    async def async_route(self, text: str, toolset: Any, **kwargs: Any) -> NeedleRouteResult:
        self.calls.append(text)
        return self.result

    async def async_close(self) -> None:
        return None


class _StubLlamaClient:
    def __init__(self, turns: list[list[dict[str, Any]]]) -> None:
        self._turns = list(turns)
        self.call_count = 0

    async def async_chat_delta_stream(self, chat_log: Any, **kwargs: Any):
        self.call_count += 1
        deltas = self._turns.pop(0) if self._turns else [{"role": "assistant", "content": "OK"}]
        for d in deltas:
            yield d


def _make_entity(
    hass: FakeHass,
    needle_backend: Any,
    llama_client: Any,
    options: dict[str, Any] | None = None,
) -> NeedleLLMConversationEntity:
    entry = ConfigEntry(
        entry_id="test_entry",
        title="Needle LLM Agent",
        options={
            CONF_NEEDLE_ENABLED: True,
            CONF_CONFIDENCE_THRESHOLD: 0.70,
            CONF_SKIP_NEEDLE_ON_FOLLOWUP: True,
            CONF_LLM_HASS_API: llm.LLM_API_ASSIST,
            **(options or {}),
        },
    )
    entry.runtime_data = NeedleRuntimeData(
        needle_backend=needle_backend,
        llama_client=llama_client,
    )
    entity = NeedleLLMConversationEntity(entry)
    entity.hass = hass
    return entity


@pytest.mark.asyncio
async def test_needle_handles_high_confidence_and_skips_llama(sample_hass: FakeHass) -> None:
    needle = _StubNeedleBackend(
        NeedleRouteResult(
            handled=True,
            function_calls=[
                {"name": "control_lights", "arguments": {"target": "Kitchen", "action": "on"}}
            ],
            confidence=0.94,
            latency_ms=14.2,
        )
    )
    llama = _StubLlamaClient([[{"role": "assistant", "content": "Should never be called"}]])
    entity = _make_entity(sample_hass, needle, llama)

    user_input = conversation.ConversationInput(text="Could you light up the kitchen?")
    chat_log = conversation.ChatLog(
        sample_hass, content=[conversation.UserContent(content=user_input.text)]
    )

    result = await entity._async_handle_message(user_input, chat_log)

    assert llama.call_count == 0
    assert sample_hass.services.async_call.await_count == 1
    assert "Turned on Kitchen" in result.response.speech["plain"]["speech"]

    assert len(sample_hass.fired_events) == 1
    ev_type, ev_data = sample_hass.fired_events[0]
    assert ev_type == EVENT_ROUTED
    assert ev_data["route"] == "needle"
    assert ev_data["confidence"] == 0.94


@pytest.mark.asyncio
async def test_low_confidence_escalates_to_llama_with_ha_tools(sample_hass: FakeHass) -> None:
    needle = _StubNeedleBackend(
        NeedleRouteResult(
            handled=False,
            confidence=0.42,
            escalation_reason="needle_low_confidence:0.42<0.70",
            latency_ms=11.0,
        )
    )

    # Simulate llama.cpp calling an HA Assist tool on turn 1, then replying on turn 2
    tool_handler = AsyncMock(return_value={"success": True})
    assist_tool = llm.Tool(
        name="HassTurnOn",
        description="Turn on device",
        parameters=vol.Schema({vol.Required("name"): str}),
        handler=tool_handler,
    )
    llama = _StubLlamaClient(
        [
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        llm.ToolInput(
                            id="call_1",
                            tool_name="HassTurnOn",
                            tool_args={"name": "Coffee Maker"},
                        )
                    ],
                }
            ],
            [{"role": "assistant", "content": "I started the coffee maker for you."}],
        ]
    )
    entity = _make_entity(sample_hass, needle, llama)

    user_input = conversation.ConversationInput(text="I really need caffeine right now")
    chat_log = conversation.ChatLog(
        sample_hass,
        content=[conversation.UserContent(content=user_input.text)],
        llm_api=llm.APIInstance(id="assist", name="Assist", tools=[assist_tool]),
    )

    result = await entity._async_handle_message(user_input, chat_log)

    assert llama.call_count == 2
    tool_handler.assert_awaited_once_with({"name": "Coffee Maker"})
    assert result.response.speech["plain"]["speech"] == "I started the coffee maker for you."

    ev_type, ev_data = sample_hass.fired_events[-1]
    assert ev_type == EVENT_ROUTED
    assert ev_data["route"] == "llama_cpp"
    assert "needle_low_confidence" in ev_data["reason"]


@pytest.mark.asyncio
async def test_invalid_needle_target_escalates_without_executing(sample_hass: FakeHass) -> None:
    needle = _StubNeedleBackend(
        NeedleRouteResult(
            handled=True,
            function_calls=[
                {
                    "name": "control_lights",
                    "arguments": {"target": "Nonexistent Attic", "action": "on"},
                }
            ],
            confidence=0.90,
            latency_ms=9.5,
        )
    )
    llama = _StubLlamaClient(
        [[{"role": "assistant", "content": "I couldn't find an attic light."}]],
    )
    entity = _make_entity(sample_hass, needle, llama)

    user_input = conversation.ConversationInput(text="Turn on the attic light")
    chat_log = conversation.ChatLog(
        sample_hass, content=[conversation.UserContent(content=user_input.text)]
    )

    result = await entity._async_handle_message(user_input, chat_log)

    assert sample_hass.services.async_call.await_count == 0
    assert llama.call_count == 1
    assert "attic" in result.response.speech["plain"]["speech"]
    assert "needle_validation_failed" in sample_hass.fired_events[-1][1]["reason"]


@pytest.mark.asyncio
async def test_multi_turn_followup_skips_needle_when_configured(sample_hass: FakeHass) -> None:
    needle = _StubNeedleBackend(NeedleRouteResult(handled=True, confidence=0.99))
    llama = _StubLlamaClient([[{"role": "assistant", "content": "Here is a shorter joke."}]])
    entity = _make_entity(sample_hass, needle, llama)

    user_input = conversation.ConversationInput(text="Make it shorter")
    chat_log = conversation.ChatLog(
        sample_hass,
        content=[
            conversation.UserContent(content="Tell me a joke"),
            conversation.AssistantContent(
                agent_id=user_input.agent_id, content="A very long joke."
            ),
            conversation.UserContent(content="Make it shorter"),
        ],
    )

    result = await entity._async_handle_message(user_input, chat_log)

    assert needle.calls == []  # Skipped Needle on follow-up
    assert llama.call_count == 1
    assert result.response.speech["plain"]["speech"] == "Here is a shorter joke."
    assert sample_hass.fired_events[-1][1]["reason"] == "multi_turn_followup"


@pytest.mark.asyncio
async def test_stage3_delegates_to_existing_ha_conversation_agent_and_tracks_followups(
    sample_hass: FakeHass, monkeypatch: pytest.MonkeyPatch
) -> None:
    needle = _StubNeedleBackend(
        NeedleRouteResult(
            handled=False,
            confidence=0.12,
            escalation_reason="needle_refusal",
            latency_ms=15.0,
        )
    )
    llama = _StubLlamaClient([])
    entity = _make_entity(
        sample_hass,
        needle,
        llama,
        options={
            CONF_FALLBACK_MODE: FALLBACK_MODE_AGENT,
            CONF_FALLBACK_AGENT_ID: "conversation.models_qwen3_5_4b_q4_k_m_gguf",
        },
    )

    converse_calls: list[dict[str, Any]] = []

    async def _fake_converse(**kwargs: Any) -> conversation.ConversationResult:
        converse_calls.append(kwargs)
        resp = conversation.async_get_result_from_chat_log(
            conversation.ConversationInput(text=kwargs["text"]),
            conversation.ChatLog(
                sample_hass,
                content=[
                    conversation.AssistantContent(
                        agent_id=kwargs["agent_id"],
                        content="Alarm set for 7:00 AM on your bedroom satellite.",
                    )
                ],
            ),
        )
        resp.conversation_id = kwargs["conversation_id"]
        return resp

    monkeypatch.setattr(conversation, "async_converse", _fake_converse)

    # Turn 1: Needle refuses -> delegates with satellite_id + device_id intact
    u1 = conversation.ConversationInput(
        text="Set an alarm for 7am",
        conversation_id="conv_alarm_1",
        device_id="dev_bedroom",
        satellite_id="assist_satellite.aiden_bedroom",
    )
    c1 = conversation.ChatLog(
        sample_hass,
        conversation_id="conv_alarm_1",
        content=[conversation.UserContent(content=u1.text)],
    )
    res1 = await entity._async_handle_message(u1, c1)
    assert res1.response.speech["plain"]["speech"] == "Alarm set for 7:00 AM on your bedroom satellite."
    assert len(converse_calls) == 1
    assert converse_calls[0]["agent_id"] == "conversation.models_qwen3_5_4b_q4_k_m_gguf"
    assert converse_calls[0]["satellite_id"] == "assist_satellite.aiden_bedroom"
    assert converse_calls[0]["device_id"] == "dev_bedroom"
    assert "Current local date:" in (converse_calls[0]["extra_system_prompt"] or "")
    assert "1 to 2 short plain spoken sentences" in (converse_calls[0]["extra_system_prompt"] or "")
    assert llama.call_count == 0
    assert sample_hass.fired_events[-1][1]["route"] == "fallback_agent"

    # Turn 2: Follow-up in same conversation skips Needle directly to fallback agent
    u2 = conversation.ConversationInput(text="Make it 7:15 instead", conversation_id="conv_alarm_1")
    c2 = conversation.ChatLog(
        sample_hass,
        conversation_id="conv_alarm_1",
        content=[conversation.UserContent(content=u2.text)],
    )
    await entity._async_handle_message(u2, c2)
    assert len(needle.calls) == 1  # Needle was NOT called on Turn 2
    assert len(converse_calls) == 2
    assert sample_hass.fired_events[-1][1]["reason"] == "multi_turn_followup"


@pytest.mark.asyncio
async def test_stage3_fallback_agent_timeout_returns_graceful_speech(
    sample_hass: FakeHass, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    import custom_components.needle_llm_agent.conversation as conv_mod

    needle = _StubNeedleBackend(
        NeedleRouteResult(handled=False, escalation_reason="needle_refusal", latency_ms=10.0)
    )
    entity = _make_entity(
        sample_hass,
        needle,
        _StubLlamaClient([]),
        options={
            CONF_FALLBACK_MODE: FALLBACK_MODE_AGENT,
            CONF_FALLBACK_AGENT_ID: "conversation.models_qwen3_5_4b_q4_k_m_gguf",
        },
    )

    async def _slow_converse(**kwargs: Any) -> conversation.ConversationResult:
        await asyncio.sleep(5)
        raise AssertionError("should have timed out")

    monkeypatch.setattr(conversation, "async_converse", _slow_converse)
    monkeypatch.setattr(conv_mod, "STAGE3_AGENT_TIMEOUT_SECONDS", 0.05)

    u = conversation.ConversationInput(text="Cancel the 4.30 a.m. alarm")
    c = conversation.ChatLog(sample_hass, content=[conversation.UserContent(content=u.text)])
    res = await entity._async_handle_message(u, c)
    assert "took too long" in res.response.speech["plain"]["speech"]
    assert sample_hass.fired_events[-1][1]["route"] == "fallback_timeout"

