"""Lightweight Home Assistant stubs and fixtures for running tests locally."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from enum import IntFlag
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest


# ---------------------------------------------------------------------------
# Install minimal `homeassistant` stub modules before importing integration
# ---------------------------------------------------------------------------
def _install_ha_stubs() -> None:
    if "homeassistant" in sys.modules:
        return

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = mod
        return mod

    def _mod(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        return mod

    ha = _pkg("homeassistant")
    ha_const = _mod("homeassistant.const")
    ha_core = _mod("homeassistant.core")
    ha_exc = _mod("homeassistant.exceptions")
    ha_cfg = _mod("homeassistant.config_entries")
    ha_comp = _pkg("homeassistant.components")
    ha_conv = _mod("homeassistant.components.conversation")
    ha_ha = _pkg("homeassistant.components.homeassistant")
    ha_exp = _mod("homeassistant.components.homeassistant.exposed_entities")
    ha_helpers = _pkg("homeassistant.helpers")
    ha_ar = _mod("homeassistant.helpers.area_registry")
    ha_dr = _mod("homeassistant.helpers.device_registry")
    ha_er = _mod("homeassistant.helpers.entity_registry")
    ha_ep = _mod("homeassistant.helpers.entity_platform")
    ha_ev = _mod("homeassistant.helpers.event")
    ha_aio = _mod("homeassistant.helpers.aiohttp_client")
    ha_llm = _mod("homeassistant.helpers.llm")
    ha_intent = _mod("homeassistant.helpers.intent")
    ha_sel = _mod("homeassistant.helpers.selector")
    ha_util = _pkg("homeassistant.util")
    ha_dt = _mod("homeassistant.util.dt")

    # Wire parent attributes
    ha.const = ha_const  # type: ignore[attr-defined]
    ha.core = ha_core  # type: ignore[attr-defined]
    ha.exceptions = ha_exc  # type: ignore[attr-defined]
    ha.config_entries = ha_cfg  # type: ignore[attr-defined]
    ha.components = ha_comp  # type: ignore[attr-defined]
    ha.helpers = ha_helpers  # type: ignore[attr-defined]
    ha.util = ha_util  # type: ignore[attr-defined]
    ha_util.dt = ha_dt  # type: ignore[attr-defined]

    from datetime import UTC, datetime

    ha_dt.now = lambda: datetime.now(UTC)  # type: ignore[attr-defined]
    ha_comp.conversation = ha_conv  # type: ignore[attr-defined]
    ha_comp.homeassistant = ha_ha  # type: ignore[attr-defined]
    ha_ha.exposed_entities = ha_exp  # type: ignore[attr-defined]
    ha_helpers.area_registry = ha_ar  # type: ignore[attr-defined]
    ha_helpers.device_registry = ha_dr  # type: ignore[attr-defined]
    ha_helpers.entity_registry = ha_er  # type: ignore[attr-defined]
    ha_helpers.entity_platform = ha_ep  # type: ignore[attr-defined]
    ha_helpers.event = ha_ev  # type: ignore[attr-defined]
    ha_helpers.aiohttp_client = ha_aio  # type: ignore[attr-defined]
    ha_helpers.llm = ha_llm  # type: ignore[attr-defined]
    ha_helpers.intent = ha_intent  # type: ignore[attr-defined]
    ha_helpers.selector = ha_sel  # type: ignore[attr-defined]

    # homeassistant.const
    class Platform:
        CONVERSATION = "conversation"

    ha_const.Platform = Platform  # type: ignore[attr-defined]
    ha_const.EVENT_HOMEASSISTANT_STARTED = "homeassistant_started"  # type: ignore[attr-defined]

    # homeassistant.exceptions
    class HomeAssistantError(Exception):
        pass

    ha_exc.HomeAssistantError = HomeAssistantError  # type: ignore[attr-defined]

    # homeassistant.core
    class Context:
        def __init__(self, id: str = "ctx_1") -> None:
            self.id = id

    @dataclass
    class State:
        entity_id: str
        state: str
        attributes: dict[str, Any] = field(default_factory=dict)

        @property
        def domain(self) -> str:
            return self.entity_id.split(".", 1)[0]

    class HomeAssistant:
        pass

    def callback(fn):
        return fn

    class Event:
        pass

    ha_core.Context = Context  # type: ignore[attr-defined]
    ha_core.Event = Event  # type: ignore[attr-defined]
    ha_core.State = State  # type: ignore[attr-defined]
    ha_core.HomeAssistant = HomeAssistant  # type: ignore[attr-defined]
    ha_core.callback = callback  # type: ignore[attr-defined]

    # homeassistant.config_entries
    class ConfigEntry:
        def __init__(
            self,
            entry_id: str = "entry_1",
            title: str = "Needle LLM Agent",
            data: dict[str, Any] | None = None,
            options: dict[str, Any] | None = None,
        ) -> None:
            self.entry_id = entry_id
            self.title = title
            self.data = data or {}
            self.options = options or {}
            self.runtime_data: Any = None
            self._unload_callbacks: list[Any] = []

        def add_update_listener(self, listener: Any) -> Any:
            return listener

        def async_on_unload(self, cb: Any) -> None:
            self._unload_callbacks.append(cb)

    class ConfigFlow:
        def __init_subclass__(cls, **kwargs: Any) -> None:
            super().__init_subclass__()

    class OptionsFlow:
        pass

    ha_cfg.ConfigEntry = ConfigEntry  # type: ignore[attr-defined]
    ha_cfg.ConfigFlow = ConfigFlow  # type: ignore[attr-defined]
    ha_cfg.ConfigFlowResult = dict  # type: ignore[attr-defined]
    ha_cfg.OptionsFlow = OptionsFlow  # type: ignore[attr-defined]

    # homeassistant.helpers.llm
    @dataclass
    class ToolInput:
        tool_name: str
        tool_args: dict[str, Any]
        id: str = "call_0"

    @dataclass
    class Tool:
        name: str
        description: str
        parameters: Any
        handler: Any = None

        async def async_call(self, hass: Any, tool_input: ToolInput, ctx: Any) -> Any:
            if self.handler:
                return await self.handler(tool_input.tool_args)
            return {"ok": True}

    @dataclass
    class APIInstance:
        id: str = "assist"
        name: str = "Assist"
        tools: list[Tool] = field(default_factory=list)
        custom_serializer: Any = None

    ha_llm.LLM_API_ASSIST = "assist"  # type: ignore[attr-defined]
    ha_llm.ToolInput = ToolInput  # type: ignore[attr-defined]
    ha_llm.Tool = Tool  # type: ignore[attr-defined]
    ha_llm.APIInstance = APIInstance  # type: ignore[attr-defined]
    ha_llm.async_get_apis = lambda hass: [APIInstance()]  # type: ignore[attr-defined]

    # homeassistant.helpers.intent
    class IntentResponse:
        def __init__(self, language: str = "en") -> None:
            self.language = language
            self.speech: dict[str, Any] = {}

        def async_set_speech(self, text: str) -> None:
            self.speech = {"plain": {"speech": text}}

    ha_intent.IntentResponse = IntentResponse  # type: ignore[attr-defined]

    # homeassistant.components.conversation
    class ConversationEntityFeature(IntFlag):
        CONTROL = 1

    @dataclass
    class SystemContent:
        content: str

    @dataclass
    class UserContent:
        content: str

    @dataclass
    class AssistantContent:
        agent_id: str
        content: str | None = None
        thinking_content: str | None = None
        tool_calls: list[ToolInput] | None = None

    @dataclass
    class ToolResultContent:
        agent_id: str
        tool_call_id: str
        tool_name: str
        tool_result: Any

    @dataclass
    class ConversationInput:
        text: str
        context: Context = field(default_factory=Context)
        conversation_id: str | None = "conv_1"
        device_id: str | None = None
        satellite_id: str | None = None
        language: str = "en"
        agent_id: str = "conversation.needle_llm_agent"
        extra_system_prompt: str | None = None

        def as_llm_context(self, domain: str) -> dict[str, Any]:
            return {"platform": domain, "context": self.context}

    @dataclass
    class ConversationResult:
        response: IntentResponse
        conversation_id: str | None = None
        continue_conversation: bool = False

    class ConverseError(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.message = message

        def as_conversation_result(self) -> ConversationResult:
            resp = IntentResponse()
            resp.async_set_speech(self.message)
            return ConversationResult(response=resp)

    class ChatLog:
        def __init__(
            self,
            hass: Any,
            conversation_id: str = "conv_1",
            content: list[Any] | None = None,
            llm_api: APIInstance | None = None,
        ) -> None:
            self.hass = hass
            self.conversation_id = conversation_id
            self.content: list[Any] = list(content or [])
            self.llm_api: APIInstance | None = llm_api
            self.unresponded_tool_results = False
            self._llm_context: Any = None

        async def async_provide_llm_data(
            self,
            llm_context: Any,
            user_llm_hass_api: Any,
            user_llm_prompt: str | None,
            user_extra_system_prompt: str | None,
        ) -> None:
            self._llm_context = llm_context
            if not any(isinstance(c, SystemContent) for c in self.content):
                prompt = user_llm_prompt or ""
                if user_extra_system_prompt:
                    prompt = f"{prompt}\n{user_extra_system_prompt}"
                self.content.insert(0, SystemContent(content=prompt))
            if user_llm_hass_api and self.llm_api is None:
                self.llm_api = APIInstance(id=str(user_llm_hass_api), name="Assist", tools=[])

        def async_add_assistant_content_without_tools(self, content: AssistantContent) -> None:
            self.content.append(content)

        async def async_add_delta_content_stream(self, agent_id: str, stream: Any):
            text_parts: list[str] = []
            think_parts: list[str] = []
            tool_calls: list[ToolInput] = []
            async for delta in stream:
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if delta.get("thinking_content"):
                    think_parts.append(delta["thinking_content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])

            msg = AssistantContent(
                agent_id=agent_id,
                content="".join(text_parts) if text_parts else None,
                thinking_content="".join(think_parts) if think_parts else None,
                tool_calls=tool_calls or None,
            )
            self.content.append(msg)
            yield msg

            if tool_calls and self.llm_api:
                tool_map = {t.name: t for t in self.llm_api.tools}
                for tc in tool_calls:
                    tool = tool_map.get(tc.tool_name)
                    if tool is not None:
                        res = await tool.async_call(self.hass, tc, self._llm_context)
                    else:
                        res = {"error": f"unknown tool {tc.tool_name}"}
                    tr = ToolResultContent(
                        agent_id=agent_id,
                        tool_call_id=tc.id,
                        tool_name=tc.tool_name,
                        tool_result=res,
                    )
                    self.content.append(tr)
                    yield tr
                self.unresponded_tool_results = True
            else:
                self.unresponded_tool_results = False

    def async_get_result_from_chat_log(
        user_input: ConversationInput, chat_log: ChatLog
    ) -> ConversationResult:
        last_text = ""
        for item in reversed(chat_log.content):
            if isinstance(item, AssistantContent) and item.content:
                last_text = item.content
                break
        resp = IntentResponse(language=user_input.language)
        resp.async_set_speech(last_text)
        return ConversationResult(
            response=resp,
            conversation_id=chat_log.conversation_id,
            continue_conversation=last_text.strip().endswith("?"),
        )

    class ConversationEntity:
        hass: Any
        entity_id: str = "conversation.needle_llm_agent"

    async def async_converse(
        hass: Any,
        text: str,
        conversation_id: str | None = None,
        context: Any = None,
        language: str = "en",
        agent_id: str | None = None,
        device_id: str | None = None,
        satellite_id: str | None = None,
        extra_system_prompt: str | None = None,
    ) -> ConversationResult:
        resp = IntentResponse(language=language)
        resp.async_set_speech(f"delegated:{agent_id}:{text}")
        return ConversationResult(response=resp, conversation_id=conversation_id)

    ha_conv.DOMAIN = "conversation"  # type: ignore[attr-defined]
    ha_conv.MATCH_ALL = "*"  # type: ignore[attr-defined]
    ha_conv.ConversationEntity = ConversationEntity  # type: ignore[attr-defined]
    ha_conv.async_converse = async_converse  # type: ignore[attr-defined]
    ha_conv.ConversationEntityFeature = ConversationEntityFeature  # type: ignore[attr-defined]
    ha_conv.ConversationInput = ConversationInput  # type: ignore[attr-defined]
    ha_conv.ConversationResult = ConversationResult  # type: ignore[attr-defined]
    ha_conv.ConverseError = ConverseError  # type: ignore[attr-defined]
    ha_conv.ChatLog = ChatLog  # type: ignore[attr-defined]
    ha_conv.SystemContent = SystemContent  # type: ignore[attr-defined]
    ha_conv.UserContent = UserContent  # type: ignore[attr-defined]
    ha_conv.AssistantContent = AssistantContent  # type: ignore[attr-defined]
    ha_conv.ToolResultContent = ToolResultContent  # type: ignore[attr-defined]
    ha_conv.AssistantContentDeltaDict = dict  # type: ignore[attr-defined]
    ha_conv.async_get_result_from_chat_log = async_get_result_from_chat_log  # type: ignore[attr-defined]

    # homeassistant.components.homeassistant.exposed_entities
    def async_should_expose(hass: Any, assistant: str, entity_id: str) -> bool:
        exposed = getattr(hass, "_exposed_entities", None)
        if exposed is None:
            return True
        return entity_id in exposed

    ha_exp.async_should_expose = async_should_expose  # type: ignore[attr-defined]

    # Registries
    class _StubRegistry:
        def __init__(self, items: dict[str, Any] | None = None) -> None:
            self._items = items or {}

        def async_get(self, key: str) -> Any:
            return self._items.get(key)

        def async_get_area(self, key: str) -> Any:
            return self._items.get(key)

    ha_er.EntityRegistry = _StubRegistry  # type: ignore[attr-defined]
    ha_dr.DeviceRegistry = _StubRegistry  # type: ignore[attr-defined]
    ha_ar.AreaRegistry = _StubRegistry  # type: ignore[attr-defined]
    ha_er.async_get = lambda hass: hass._entity_registry  # type: ignore[attr-defined]
    ha_dr.async_get = lambda hass: hass._device_registry  # type: ignore[attr-defined]
    ha_ar.async_get = lambda hass: hass._area_registry  # type: ignore[attr-defined]

    # aiohttp_client & entity_platform & event & selector stubs
    ha_aio.async_get_clientsession = lambda hass: hass._http_session  # type: ignore[attr-defined]
    ha_ep.AddEntitiesCallback = Any  # type: ignore[attr-defined]
    ha_ev.async_track_time_interval = lambda hass, action, interval: (lambda: None)  # type: ignore[attr-defined]

    for sel_name in (
        "BooleanSelector",
        "EntitySelector",
        "EntitySelectorConfig",
        "NumberSelector",
        "NumberSelectorConfig",
        "NumberSelectorMode",
        "SelectOptionDict",
        "SelectSelector",
        "SelectSelectorConfig",
        "SelectSelectorMode",
        "TemplateSelector",
        "TextSelector",
        "TextSelectorConfig",
        "TextSelectorType",
    ):
        cls = type(
            sel_name,
            (),
            {"__init__": lambda self, *a, **kw: None, "__call__": lambda self, v: v},
        )
        setattr(ha_sel, sel_name, cls)
    ha_sel.NumberSelectorMode.SLIDER = "slider"  # type: ignore[attr-defined]
    ha_sel.NumberSelectorMode.BOX = "box"  # type: ignore[attr-defined]
    ha_sel.SelectSelectorMode.DROPDOWN = "dropdown"  # type: ignore[attr-defined]
    ha_sel.TextSelectorType.URL = "url"  # type: ignore[attr-defined]
    ha_sel.TextSelectorType.PASSWORD = "password"  # type: ignore[attr-defined]


_install_ha_stubs()


@dataclass
class _EntryStub:
    area_id: str | None = None
    device_id: str | None = None


@dataclass
class _AreaStub:
    id: str
    name: str


class FakeStates:
    """In-memory Home Assistant state machine for unit tests."""

    def __init__(self, states: list[Any] | None = None) -> None:
        self._states = {s.entity_id: s for s in (states or [])}

    def async_all(self) -> list[Any]:
        return list(self._states.values())

    def get(self, entity_id: str) -> Any:
        return self._states.get(entity_id)


class FakeHass:
    """Minimal Home Assistant instance for fast, deterministic tests."""

    def __init__(
        self,
        *,
        states: list[Any] | None = None,
        exposed: set[str] | None = None,
        entity_areas: dict[str, str] | None = None,
        area_names: dict[str, str] | None = None,
        temp_unit: str = "°F",
        http_session: Any = None,
    ) -> None:
        from homeassistant.helpers.area_registry import AreaRegistry
        from homeassistant.helpers.device_registry import DeviceRegistry
        from homeassistant.helpers.entity_registry import EntityRegistry

        self.states = FakeStates(states)
        self._exposed_entities = exposed
        self._entity_registry = EntityRegistry(
            {eid: _EntryStub(area_id=aid) for eid, aid in (entity_areas or {}).items()}
        )
        self._device_registry = DeviceRegistry({})
        self._area_registry = AreaRegistry(
            {aid: _AreaStub(id=aid, name=name) for aid, name in (area_names or {}).items()}
        )
        self.config = types.SimpleNamespace(
            units=types.SimpleNamespace(temperature_unit=temp_unit),
            path=lambda *parts: "/".join(("/config", *parts)),
        )
        self.services = types.SimpleNamespace(async_call=AsyncMock())
        self.fired_events: list[tuple[str, dict[str, Any]]] = []
        self.bus = types.SimpleNamespace(
            async_fire=lambda event_type, data: self.fired_events.append((event_type, data))
        )
        self._http_session = http_session or MagicMock()

    async def async_add_executor_job(self, func: Any, *args: Any) -> Any:
        return func(*args)


@pytest.fixture
def sample_hass() -> FakeHass:
    """A realistic home with exposed & unexposed entities across multiple rooms."""
    from homeassistant.core import State

    states = [
        State(
            "light.kitchen_main",
            "off",
            {"friendly_name": "Kitchen Ceiling"},
        ),
        State(
            "light.living_room_lamp",
            "on",
            {"friendly_name": "Living Room Lamp", "brightness": 128},
        ),
        State(
            "light.secret_closet",
            "off",
            {"friendly_name": "Secret Closet Light"},
        ),
        State(
            "switch.coffee_maker",
            "off",
            {"friendly_name": "Coffee Maker"},
        ),
        State(
            "fan.bedroom_fan",
            "off",
            {"friendly_name": "Bedroom Fan"},
        ),
        State(
            "lock.front_door",
            "locked",
            {"friendly_name": "Front Door"},
        ),
        State(
            "climate.main_thermostat",
            "heat",
            {
                "friendly_name": "Main Thermostat",
                "current_temperature": 71,
                "temperature_unit": "°F",
            },
        ),
        State(
            "cover.living_room_blinds",
            "closed",
            {"friendly_name": "Living Room Blinds"},
        ),
        State(
            "scene.movie_night",
            "scening",
            {"friendly_name": "Movie Night"},
        ),
        State(
            "sensor.living_room_temp",
            "71",
            {
                "friendly_name": "Living Room Temperature",
                "device_class": "temperature",
                "unit_of_measurement": "°F",
            },
        ),
    ]
    exposed = {
        "light.kitchen_main",
        "light.living_room_lamp",
        "switch.coffee_maker",
        "fan.bedroom_fan",
        "lock.front_door",
        "climate.main_thermostat",
        "cover.living_room_blinds",
        "scene.movie_night",
        "sensor.living_room_temp",
    }
    entity_areas = {
        "light.kitchen_main": "kitchen",
        "light.living_room_lamp": "living_room",
        "cover.living_room_blinds": "living_room",
        "sensor.living_room_temp": "living_room",
        "fan.bedroom_fan": "bedroom",
    }
    area_names = {
        "kitchen": "Kitchen",
        "living_room": "Living Room",
        "bedroom": "Bedroom",
    }
    return FakeHass(
        states=states,
        exposed=exposed,
        entity_areas=entity_areas,
        area_names=area_names,
        temp_unit="°F",
    )
