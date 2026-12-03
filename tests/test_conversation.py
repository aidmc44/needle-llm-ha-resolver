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
    CONF_LLM_HASS_API,
    CONF_NEEDLE_ENABLED,
    CONF_SKIP_NEEDLE_ON_FOLLOWUP,
    EVENT_ROUTED,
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
