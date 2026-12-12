"""ConversationEntity implementing Stage 2 (Needle 3) -> Stage 3 (Fallback Agent / llama.cpp)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Literal

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import intent, llm
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.util import dt as dt_util

from .const import (
    CONF_CONFIDENCE_THRESHOLD,
    CONF_FALLBACK_AGENT_ID,
    CONF_FALLBACK_MODE,
    CONF_LLAMA_MODEL,
    CONF_LLM_HASS_API,
    CONF_MAX_TOKENS,
    CONF_NEEDLE_ENABLED,
    CONF_PROMPT,
    CONF_SKIP_NEEDLE_ON_FOLLOWUP,
    CONF_STREAMING,
    CONF_STRICT_GROUNDING,
    CONF_STRIP_THINK_TAGS,
    CONF_TEMPERATURE,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FALLBACK_AGENT_ID,
    DEFAULT_LLAMA_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NAME,
    DEFAULT_NEEDLE_ENABLED,
    DEFAULT_PROMPT,
    DEFAULT_SKIP_NEEDLE_ON_FOLLOWUP,
    DEFAULT_STREAMING,
    DEFAULT_STRICT_GROUNDING,
    DEFAULT_STRIP_THINK_TAGS,
    DEFAULT_TEMPERATURE,
    DOMAIN,
    EVENT_ROUTED,
    FALLBACK_MODE_AGENT,
    FALLBACK_MODE_DIRECT,
    MAX_TOOL_ITERATIONS,
    STAGE3_AGENT_TIMEOUT_SECONDS,
    build_stage3_guidance,
)
from .needle_tools import (
    async_execute_actions,
    build_needle_toolset,
    is_obvious_non_home_query,
    normalize_spoken_times,
    toolset_matches_trigger,
    try_handle_alarm_query,
    validate_calls,
)

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Needle LLM Agent conversation entity."""
    async_add_entities([NeedleLLMConversationEntity(config_entry)])


class NeedleLLMConversationEntity(conversation.ConversationEntity):
    """Conversation agent: Needle 3 local router with HA Agent or llama.cpp fallback."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supports_streaming = True

    def __init__(self, entry: ConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_name = entry.title or DEFAULT_NAME

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        return conversation.MATCH_ALL

    @property
    def supported_features(self) -> conversation.ConversationEntityFeature:
        if (
            self._option(CONF_NEEDLE_ENABLED, DEFAULT_NEEDLE_ENABLED)
            or self._get_fallback_agent_id()
            or self._get_llm_hass_api()
        ):
            return conversation.ConversationEntityFeature.CONTROL
        return conversation.ConversationEntityFeature(0)

    def _option(self, key: str, default: Any) -> Any:
        if key in self._entry.options:
            return self._entry.options[key]
        if key in self._entry.data:
            return self._entry.data[key]
        return default

    def _get_fallback_mode(self) -> str:
        # Backwards compatible: existing entries without CONF_FALLBACK_MODE default to direct_llama
        # unless a fallback_agent_id is explicitly configured.
        explicit = self._option(CONF_FALLBACK_MODE, None)
        if explicit in (FALLBACK_MODE_AGENT, FALLBACK_MODE_DIRECT):
            return str(explicit)
        if self._option(CONF_FALLBACK_AGENT_ID, DEFAULT_FALLBACK_AGENT_ID):
            return FALLBACK_MODE_AGENT
        return FALLBACK_MODE_DIRECT

    def _get_fallback_agent_id(self) -> str | None:
        if self._get_fallback_mode() != FALLBACK_MODE_AGENT:
            return None
        agent_id = str(self._option(CONF_FALLBACK_AGENT_ID, DEFAULT_FALLBACK_AGENT_ID) or "").strip()
        return agent_id or None

    def _get_llm_hass_api(self) -> list[str] | str | None:
        val = self._option(CONF_LLM_HASS_API, llm.LLM_API_ASSIST)
        if not val or val == "none":
            return None
        return val

    def _is_multi_turn_followup(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> bool:
        """Return True if this conversation already has a prior assistant/delegated turn."""
        runtime = self._entry.runtime_data
        if (
            user_input.conversation_id
            and user_input.conversation_id in runtime.delegated_conversations
        ):
            return True
        return any(
            isinstance(item, conversation.AssistantContent) for item in chat_log.content
        )

    def _fire_route_event(self, payload: dict[str, Any]) -> None:
        """Emit a diagnostic event on the Home Assistant bus."""
        self.hass.bus.async_fire(EVENT_ROUTED, payload)

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process an utterance that fell through Home Assistant's built-in Assist engine."""
        runtime = self._entry.runtime_data
        needle_enabled = bool(self._option(CONF_NEEDLE_ENABLED, DEFAULT_NEEDLE_ENABLED))
        skip_followup = bool(
            self._option(CONF_SKIP_NEEDLE_ON_FOLLOWUP, DEFAULT_SKIP_NEEDLE_ON_FOLLOWUP)
        )
        threshold = float(
            self._option(CONF_CONFIDENCE_THRESHOLD, DEFAULT_CONFIDENCE_THRESHOLD)
        )
        strict_grounding = bool(
            self._option(CONF_STRICT_GROUNDING, DEFAULT_STRICT_GROUNDING)
        )

        escalation_reason = "needle_disabled"
        needle_confidence: float | None = None
        needle_latency_ms: float = 0.0
        needle_calls: list[dict[str, Any]] = []

        raw_clean_text = user_input.text.strip()
        clean_text = normalize_spoken_times(raw_clean_text) if raw_clean_text else ""

        # ------------------------------------------------------------------
        # Stage 1.5: Deterministic <1 ms alarm-query fast-path (sensor.next_alarm)
        # ------------------------------------------------------------------
        if clean_text:
            fp_start = time.perf_counter()
            alarm_reply = try_handle_alarm_query(self.hass, clean_text)
            if alarm_reply is not None:
                fp_ms = round((time.perf_counter() - fp_start) * 1000.0, 2)
                assistant_msg = conversation.AssistantContent(
                    agent_id=user_input.agent_id,
                    content=alarm_reply,
                )
                if hasattr(chat_log, "async_add_assistant_content_without_tools"):
                    chat_log.async_add_assistant_content_without_tools(assistant_msg)
                else:
                    chat_log.content.append(assistant_msg)
                self._fire_route_event(
                    {
                        "route": "fastpath_alarm_query",
                        "text": user_input.text,
                        "latency_ms": fp_ms,
                        "response": alarm_reply,
                    }
                )
                return conversation.async_get_result_from_chat_log(user_input, chat_log)

        # ------------------------------------------------------------------
        # Stage 2: Cactus Needle 3 (fast local tool-calling router)
        # ------------------------------------------------------------------
        if needle_enabled and clean_text:
            toolset = runtime.cached_toolset
            if toolset is None:
                toolset = build_needle_toolset(self.hass)
                runtime.cached_toolset = toolset
            if (
                skip_followup
                and self._is_multi_turn_followup(user_input, chat_log)
                and not toolset_matches_trigger(toolset, clean_text)
            ):
                escalation_reason = "multi_turn_followup"
            elif is_obvious_non_home_query(toolset, clean_text):
                escalation_reason = "off_topic_fastpath"
            else:
                needle_res = await runtime.needle_backend.async_route(
                    clean_text,
                    toolset,
                    confidence_threshold=threshold,
                    strict_grounding=strict_grounding,
                )
                needle_confidence = needle_res.confidence
                needle_latency_ms = round(needle_res.latency_ms, 2)
                needle_calls = needle_res.function_calls

                if needle_res.handled:
                    actions, validation_err = validate_calls(
                        needle_res.function_calls, toolset, user_text=clean_text
                    )
                    if validation_err is None:
                        try:
                            speech = await async_execute_actions(
                                self.hass, actions, context=user_input.context
                            )
                        except Exception as err:  # noqa: BLE001
                            _LOGGER.warning(
                                "Needle action execution failed (%s); escalating to Stage 3",
                                err,
                            )
                            escalation_reason = f"needle_exec_error:{type(err).__name__}"
                        else:
                            assistant_msg = conversation.AssistantContent(
                                agent_id=user_input.agent_id,
                                content=speech,
                            )
                            if hasattr(chat_log, "async_add_assistant_content_without_tools"):
                                chat_log.async_add_assistant_content_without_tools(assistant_msg)
                            else:
                                chat_log.content.append(assistant_msg)

                            self._fire_route_event(
                                {
                                    "route": "needle",
                                    "text": user_input.text,
                                    "confidence": needle_confidence,
                                    "latency_ms": needle_latency_ms,
                                    "calls": needle_res.function_calls,
                                    "response": speech,
                                }
                            )
                            return conversation.async_get_result_from_chat_log(
                                user_input, chat_log
                            )
                    else:
                        escalation_reason = f"needle_validation_failed:{validation_err}"
                else:
                    escalation_reason = needle_res.escalation_reason or "needle_escalated"

        # ------------------------------------------------------------------
        # Stage 3A: Delegate directly to an existing HA Conversation Agent
        # (preserves 100% of native llama_cpp / Ollama / OpenAI behavior,
        # satellite_id, device_id, LLM APIs, custom prompts, and alarms!)
        # ------------------------------------------------------------------
        fallback_agent_id = self._get_fallback_agent_id()
        if fallback_agent_id:
            if fallback_agent_id in (user_input.agent_id, self.entity_id):
                _LOGGER.error(
                    "Fallback conversation agent %s points to Needle itself; refusing recursion",
                    fallback_agent_id,
                )
                resp = intent.IntentResponse(language=user_input.language)
                resp.async_set_speech(
                    "Needle LLM Agent cannot fall back to itself. "
                    "Please choose a different fallback conversation agent in options."
                )
                return conversation.ConversationResult(
                    response=resp, conversation_id=user_input.conversation_id
                )

            _LOGGER.debug(
                "Delegating '%s' to HA conversation agent %s "
                "(reason=%s, needle_confidence=%s, needle_calls=%s)",
                user_input.text,
                fallback_agent_id,
                escalation_reason,
                needle_confidence,
                needle_calls,
            )
            now_local = dt_util.now()
            # Include local date (not minute) so llama.cpp's system-prompt KV cache stays warm all day
            stage3_guidance = build_stage3_guidance(now_local)
            combined_extra_prompt = (
                f"{user_input.extra_system_prompt}\n{stage3_guidance}"
                if user_input.extra_system_prompt
                else stage3_guidance
            )

            llm_start = time.perf_counter()
            try:
                result = await asyncio.wait_for(
                    conversation.async_converse(
                        hass=self.hass,
                        text=clean_text or user_input.text,
                        conversation_id=user_input.conversation_id,
                        context=user_input.context,
                        language=user_input.language,
                        agent_id=fallback_agent_id,
                        device_id=user_input.device_id,
                        satellite_id=user_input.satellite_id,
                        extra_system_prompt=combined_extra_prompt,
                    ),
                    timeout=STAGE3_AGENT_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                llm_latency_ms = round((time.perf_counter() - llm_start) * 1000.0, 2)
                _LOGGER.warning(
                    "Fallback conversation agent %s timed out after %ds for '%s'",
                    fallback_agent_id,
                    STAGE3_AGENT_TIMEOUT_SECONDS,
                    clean_text or user_input.text,
                )
                resp = intent.IntentResponse(language=user_input.language)
                resp.async_set_speech(
                    "Sorry, the assistant took too long to respond. Please try again."
                )
                self._fire_route_event(
                    {
                        "route": "fallback_timeout",
                        "fallback_agent_id": fallback_agent_id,
                        "reason": escalation_reason,
                        "text": user_input.text,
                        "needle_confidence": needle_confidence,
                        "needle_latency_ms": needle_latency_ms,
                        "llm_latency_ms": llm_latency_ms,
                    }
                )
                return conversation.ConversationResult(
                    response=resp, conversation_id=user_input.conversation_id
                )
            llm_latency_ms = round((time.perf_counter() - llm_start) * 1000.0, 2)

            conv_id = result.conversation_id or user_input.conversation_id
            if conv_id and conv_id not in runtime.delegated_conversations:
                runtime.delegated_conversations.append(conv_id)

            self._fire_route_event(
                {
                    "route": "fallback_agent",
                    "fallback_agent_id": fallback_agent_id,
                    "reason": escalation_reason,
                    "text": user_input.text,
                    "needle_confidence": needle_confidence,
                    "needle_latency_ms": needle_latency_ms,
                    "llm_latency_ms": llm_latency_ms,
                }
            )
            return result

        # ------------------------------------------------------------------
        # Stage 3B: Direct llama.cpp HTTP Fallback (when no HA agent chosen)
        # ------------------------------------------------------------------
        if runtime.llama_client is None:
            resp = intent.IntentResponse(language=user_input.language)
            resp.async_set_speech(
                "No fallback conversation agent or llama.cpp URL is configured."
            )
            return conversation.ConversationResult(
                response=resp, conversation_id=user_input.conversation_id
            )

        _LOGGER.debug(
            "Escalating '%s' to direct llama.cpp (reason=%s, needle_confidence=%s, needle_calls=%s)",
            user_input.text,
            escalation_reason,
            needle_confidence,
            needle_calls,
        )

        prompt = str(self._option(CONF_PROMPT, DEFAULT_PROMPT))
        llm_hass_api = self._get_llm_hass_api()

        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                llm_hass_api,
                prompt,
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        model = str(self._option(CONF_LLAMA_MODEL, DEFAULT_LLAMA_MODEL))
        temperature = float(self._option(CONF_TEMPERATURE, DEFAULT_TEMPERATURE))
        max_tokens = int(self._option(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS))
        streaming = bool(self._option(CONF_STREAMING, DEFAULT_STREAMING))
        strip_think = bool(self._option(CONF_STRIP_THINK_TAGS, DEFAULT_STRIP_THINK_TAGS))

        llm_start = time.perf_counter()
        try:
            for _iteration in range(MAX_TOOL_ITERATIONS):
                delta_stream = runtime.llama_client.async_chat_delta_stream(
                    chat_log,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=streaming,
                    strip_think_tags=strip_think,
                )
                async for _content in chat_log.async_add_delta_content_stream(
                    user_input.agent_id, delta_stream
                ):
                    pass

                if not chat_log.unresponded_tool_results:
                    break
        except HomeAssistantError as err:
            _LOGGER.error("llama.cpp request failed: %s", err)
            fallback_msg = conversation.AssistantContent(
                agent_id=user_input.agent_id,
                content=f"Sorry, I couldn't reach the local LLM server: {err}",
            )
            if hasattr(chat_log, "async_add_assistant_content_without_tools"):
                chat_log.async_add_assistant_content_without_tools(fallback_msg)
            else:
                chat_log.content.append(fallback_msg)

        llm_latency_ms = round((time.perf_counter() - llm_start) * 1000.0, 2)
        self._fire_route_event(
            {
                "route": "llama_cpp",
                "reason": escalation_reason,
                "text": user_input.text,
                "needle_confidence": needle_confidence,
                "needle_latency_ms": needle_latency_ms,
                "llm_latency_ms": llm_latency_ms,
            }
        )

        return conversation.async_get_result_from_chat_log(user_input, chat_log)
