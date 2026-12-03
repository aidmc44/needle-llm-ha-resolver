"""Config flow and Options flow for the Needle LLM Agent integration."""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigEntry, ConfigFlow, ConfigFlowResult, OptionsFlow
from homeassistant.core import callback
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    BooleanSelector,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from .const import (
    CONF_CONFIDENCE_THRESHOLD,
    CONF_FALLBACK_AGENT_ID,
    CONF_FALLBACK_MODE,
    CONF_LLAMA_API_KEY,
    CONF_LLAMA_BASE_URL,
    CONF_LLAMA_MODEL,
    CONF_LLAMA_TIMEOUT,
    CONF_LLM_HASS_API,
    CONF_MAX_TOKENS,
    CONF_NEEDLE_ENABLED,
    CONF_NEEDLE_HTTP_TIMEOUT,
    CONF_NEEDLE_MODE,
    CONF_NEEDLE_THREADS,
    CONF_NEEDLE_URL,
    CONF_NEEDLE_WEIGHTS_PATH,
    CONF_PROMPT,
    CONF_SKIP_NEEDLE_ON_FOLLOWUP,
    CONF_STREAMING,
    CONF_STRICT_GROUNDING,
    CONF_STRIP_THINK_TAGS,
    CONF_TEMPERATURE,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FALLBACK_AGENT_ID,
    DEFAULT_FALLBACK_MODE,
    DEFAULT_LLAMA_API_KEY,
    DEFAULT_LLAMA_BASE_URL,
    DEFAULT_LLAMA_MODEL,
    DEFAULT_LLAMA_TIMEOUT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_NAME,
    DEFAULT_NEEDLE_ENABLED,
    DEFAULT_NEEDLE_HTTP_TIMEOUT,
    DEFAULT_NEEDLE_MODE,
    DEFAULT_NEEDLE_THREADS,
    DEFAULT_NEEDLE_URL,
    DEFAULT_NEEDLE_WEIGHTS_PATH,
    DEFAULT_PROMPT,
    DEFAULT_SKIP_NEEDLE_ON_FOLLOWUP,
    DEFAULT_STREAMING,
    DEFAULT_STRICT_GROUNDING,
    DEFAULT_STRIP_THINK_TAGS,
    DEFAULT_TEMPERATURE,
    DOMAIN,
    FALLBACK_MODE_AGENT,
    FALLBACK_MODE_DIRECT,
    NEEDLE_MODE_HTTP,
    NEEDLE_MODE_LOCAL,
)
from .llama_client import (
    LlamaAuthError,
    LlamaConnectionError,
    LlamaCppClient,
    normalize_llama_base_url,
)
from .needle_backend import HttpNeedleBackend

_LOGGER = logging.getLogger(__name__)


class NeedleLLMAgentConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle initial setup of Needle LLM Agent in Home Assistant UI."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}

        if user_input is not None:
            fallback_mode = user_input.get(CONF_FALLBACK_MODE, DEFAULT_FALLBACK_MODE)
            fallback_agent_id = (user_input.get(CONF_FALLBACK_AGENT_ID) or "").strip()
            raw_llama_url = (user_input.get(CONF_LLAMA_BASE_URL) or "").strip()
            llama_url = normalize_llama_base_url(raw_llama_url) if raw_llama_url else ""
            api_key = (user_input.get(CONF_LLAMA_API_KEY) or "").strip()
            model = (user_input.get(CONF_LLAMA_MODEL) or "").strip()
            needle_mode = user_input.get(CONF_NEEDLE_MODE, DEFAULT_NEEDLE_MODE)
            needle_url = (user_input.get(CONF_NEEDLE_URL) or "").strip()

            discovered_models: list[str] = []
            if fallback_mode == FALLBACK_MODE_AGENT:
                if not fallback_agent_id:
                    errors[CONF_FALLBACK_AGENT_ID] = "fallback_agent_required"
            else:
                if not llama_url:
                    errors[CONF_LLAMA_BASE_URL] = "cannot_connect_llama"
                else:
                    client = LlamaCppClient(
                        self.hass,
                        base_url=llama_url,
                        api_key=api_key,
                        timeout_seconds=15,
                    )
                    try:
                        discovered_models = await client.async_list_models()
                    except LlamaAuthError:
                        errors["base"] = "invalid_auth_llama"
                    except LlamaConnectionError:
                        errors["base"] = "cannot_connect_llama"
                    except Exception:
                        _LOGGER.exception("Unexpected error checking llama.cpp")
                        errors["base"] = "unknown"

            # Validate external Needle HTTP sidecar if selected
            if not errors and needle_mode == NEEDLE_MODE_HTTP:
                if not needle_url:
                    errors[CONF_NEEDLE_URL] = "needle_url_required"
                else:
                    http_backend = HttpNeedleBackend(
                        self.hass,
                        base_url=needle_url,
                        timeout_seconds=DEFAULT_NEEDLE_HTTP_TIMEOUT,
                    )
                    if not await http_backend.async_check_health():
                        errors["base"] = "cannot_connect_needle"

            if not errors:
                if not model and discovered_models:
                    model = discovered_models[0]

                data = {
                    CONF_FALLBACK_MODE: fallback_mode,
                    CONF_FALLBACK_AGENT_ID: fallback_agent_id,
                    CONF_LLAMA_BASE_URL: llama_url or DEFAULT_LLAMA_BASE_URL,
                    CONF_LLAMA_API_KEY: api_key,
                    CONF_LLAMA_MODEL: model,
                    CONF_NEEDLE_MODE: needle_mode,
                    CONF_NEEDLE_URL: needle_url,
                }
                options = {
                    CONF_NEEDLE_ENABLED: DEFAULT_NEEDLE_ENABLED,
                    CONF_CONFIDENCE_THRESHOLD: DEFAULT_CONFIDENCE_THRESHOLD,
                    CONF_STRICT_GROUNDING: DEFAULT_STRICT_GROUNDING,
                    CONF_SKIP_NEEDLE_ON_FOLLOWUP: DEFAULT_SKIP_NEEDLE_ON_FOLLOWUP,
                    CONF_NEEDLE_WEIGHTS_PATH: DEFAULT_NEEDLE_WEIGHTS_PATH,
                    CONF_NEEDLE_THREADS: DEFAULT_NEEDLE_THREADS,
                    CONF_NEEDLE_HTTP_TIMEOUT: DEFAULT_NEEDLE_HTTP_TIMEOUT,
                    CONF_FALLBACK_MODE: fallback_mode,
                    CONF_FALLBACK_AGENT_ID: fallback_agent_id,
                    CONF_LLM_HASS_API: llm.LLM_API_ASSIST,
                    CONF_PROMPT: DEFAULT_PROMPT,
                    CONF_TEMPERATURE: DEFAULT_TEMPERATURE,
                    CONF_MAX_TOKENS: DEFAULT_MAX_TOKENS,
                    CONF_LLAMA_TIMEOUT: DEFAULT_LLAMA_TIMEOUT,
                    CONF_STREAMING: DEFAULT_STREAMING,
                    CONF_STRIP_THINK_TAGS: DEFAULT_STRIP_THINK_TAGS,
                }
                return self.async_create_entry(
                    title=DEFAULT_NAME,
                    data=data,
                    options=options,
                )

        schema = vol.Schema(
            {
                vol.Required(
                    CONF_FALLBACK_MODE,
                    default=(user_input or {}).get(CONF_FALLBACK_MODE, DEFAULT_FALLBACK_MODE),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[FALLBACK_MODE_AGENT, FALLBACK_MODE_DIRECT],
                        translation_key="fallback_mode",
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(
                    CONF_FALLBACK_AGENT_ID,
                    default=(user_input or {}).get(
                        CONF_FALLBACK_AGENT_ID, DEFAULT_FALLBACK_AGENT_ID
                    ),
                ): EntitySelector(EntitySelectorConfig(domain="conversation")),
                vol.Optional(
                    CONF_LLAMA_BASE_URL,
                    default=(user_input or {}).get(
                        CONF_LLAMA_BASE_URL, DEFAULT_LLAMA_BASE_URL
                    ),
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
                vol.Optional(
                    CONF_LLAMA_API_KEY,
                    default=(user_input or {}).get(
                        CONF_LLAMA_API_KEY, DEFAULT_LLAMA_API_KEY
                    ),
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.PASSWORD)),
                vol.Optional(
                    CONF_LLAMA_MODEL,
                    default=(user_input or {}).get(CONF_LLAMA_MODEL, DEFAULT_LLAMA_MODEL),
                ): TextSelector(),
                vol.Required(
                    CONF_NEEDLE_MODE,
                    default=(user_input or {}).get(CONF_NEEDLE_MODE, DEFAULT_NEEDLE_MODE),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[NEEDLE_MODE_LOCAL, NEEDLE_MODE_HTTP],
                        translation_key="needle_mode",
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(
                    CONF_NEEDLE_URL,
                    default=(user_input or {}).get(CONF_NEEDLE_URL, ""),
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
            }
        )

        return self.async_show_form(step_id="user", data_schema=schema, errors=errors)

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return NeedleLLMAgentOptionsFlow(config_entry)


class NeedleLLMAgentOptionsFlow(OptionsFlow):
    """Options flow for tuning Needle 3 routing and Stage 3 fallback."""

    def __init__(self, config_entry: ConfigEntry) -> None:
        self._config_entry = config_entry

    def _current(self, key: str, default: Any) -> Any:
        if key in self._config_entry.options:
            return self._config_entry.options[key]
        if key in self._config_entry.data:
            return self._config_entry.data[key]
        return default

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}

        if user_input is not None:
            fallback_mode = user_input.get(CONF_FALLBACK_MODE, FALLBACK_MODE_DIRECT)
            fallback_agent_id = (user_input.get(CONF_FALLBACK_AGENT_ID) or "").strip()
            needle_mode = user_input.get(CONF_NEEDLE_MODE, DEFAULT_NEEDLE_MODE)
            needle_url = (user_input.get(CONF_NEEDLE_URL) or "").strip()
            raw_llama_url = (user_input.get(CONF_LLAMA_BASE_URL) or "").strip()
            user_input[CONF_LLAMA_BASE_URL] = (
                normalize_llama_base_url(raw_llama_url) if raw_llama_url else ""
            )
            user_input[CONF_NEEDLE_URL] = needle_url
            user_input[CONF_FALLBACK_AGENT_ID] = fallback_agent_id

            if fallback_mode == FALLBACK_MODE_AGENT and not fallback_agent_id:
                errors[CONF_FALLBACK_AGENT_ID] = "fallback_agent_required"

            if not errors and needle_mode == NEEDLE_MODE_HTTP and not needle_url:
                errors[CONF_NEEDLE_URL] = "needle_url_required"
            elif (
                not errors
                and needle_mode == NEEDLE_MODE_HTTP
                and user_input.get(CONF_NEEDLE_ENABLED, True)
            ):
                backend = HttpNeedleBackend(
                    self.hass,
                    base_url=needle_url,
                    timeout_seconds=int(
                        user_input.get(CONF_NEEDLE_HTTP_TIMEOUT, DEFAULT_NEEDLE_HTTP_TIMEOUT)
                    ),
                )
                if not await backend.async_check_health():
                    errors["base"] = "cannot_connect_needle"

            if not errors:
                return self.async_create_entry(title="", data=user_input)

        # Build available Home Assistant LLM APIs (Assist, Tools for Assist, etc.)
        hass_apis: list[SelectOptionDict] = [
            SelectOptionDict(label="No control (chat/knowledge only)", value="none")
        ]
        for api in llm.async_get_apis(self.hass):
            hass_apis.append(SelectOptionDict(label=api.name, value=api.id))

        current_api = self._current(CONF_LLM_HASS_API, llm.LLM_API_ASSIST)
        if not current_api:
            current_api = "none"

        current_fallback_mode = self._current(
            CONF_FALLBACK_MODE,
            FALLBACK_MODE_AGENT
            if self._current(CONF_FALLBACK_AGENT_ID, "")
            else FALLBACK_MODE_DIRECT,
        )

        schema = vol.Schema(
            {
                vol.Required(
                    CONF_NEEDLE_ENABLED,
                    default=self._current(CONF_NEEDLE_ENABLED, DEFAULT_NEEDLE_ENABLED),
                ): BooleanSelector(),
                vol.Required(
                    CONF_NEEDLE_MODE,
                    default=self._current(CONF_NEEDLE_MODE, DEFAULT_NEEDLE_MODE),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[NEEDLE_MODE_LOCAL, NEEDLE_MODE_HTTP],
                        translation_key="needle_mode",
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(
                    CONF_NEEDLE_URL,
                    default=self._current(CONF_NEEDLE_URL, DEFAULT_NEEDLE_URL),
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
                vol.Required(
                    CONF_CONFIDENCE_THRESHOLD,
                    default=self._current(
                        CONF_CONFIDENCE_THRESHOLD, DEFAULT_CONFIDENCE_THRESHOLD
                    ),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=0.10, max=0.99, step=0.05, mode=NumberSelectorMode.SLIDER
                    )
                ),
                vol.Required(
                    CONF_STRICT_GROUNDING,
                    default=self._current(CONF_STRICT_GROUNDING, DEFAULT_STRICT_GROUNDING),
                ): BooleanSelector(),
                vol.Required(
                    CONF_SKIP_NEEDLE_ON_FOLLOWUP,
                    default=self._current(
                        CONF_SKIP_NEEDLE_ON_FOLLOWUP, DEFAULT_SKIP_NEEDLE_ON_FOLLOWUP
                    ),
                ): BooleanSelector(),
                vol.Optional(
                    CONF_NEEDLE_WEIGHTS_PATH,
                    default=self._current(
                        CONF_NEEDLE_WEIGHTS_PATH, DEFAULT_NEEDLE_WEIGHTS_PATH
                    ),
                ): TextSelector(),
                vol.Required(
                    CONF_NEEDLE_THREADS,
                    default=self._current(CONF_NEEDLE_THREADS, DEFAULT_NEEDLE_THREADS),
                ): NumberSelector(
                    NumberSelectorConfig(min=0, max=32, step=1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    CONF_NEEDLE_HTTP_TIMEOUT,
                    default=self._current(
                        CONF_NEEDLE_HTTP_TIMEOUT, DEFAULT_NEEDLE_HTTP_TIMEOUT
                    ),
                ): NumberSelector(
                    NumberSelectorConfig(min=2, max=60, step=1, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    CONF_FALLBACK_MODE,
                    default=current_fallback_mode,
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=[FALLBACK_MODE_AGENT, FALLBACK_MODE_DIRECT],
                        translation_key="fallback_mode",
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(
                    CONF_FALLBACK_AGENT_ID,
                    default=self._current(CONF_FALLBACK_AGENT_ID, DEFAULT_FALLBACK_AGENT_ID),
                ): EntitySelector(EntitySelectorConfig(domain="conversation")),
                vol.Optional(
                    CONF_LLAMA_BASE_URL,
                    default=self._current(CONF_LLAMA_BASE_URL, DEFAULT_LLAMA_BASE_URL),
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
                vol.Optional(
                    CONF_LLAMA_API_KEY,
                    default=self._current(CONF_LLAMA_API_KEY, DEFAULT_LLAMA_API_KEY),
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.PASSWORD)),
                vol.Optional(
                    CONF_LLAMA_MODEL,
                    default=self._current(CONF_LLAMA_MODEL, DEFAULT_LLAMA_MODEL),
                ): TextSelector(),
                vol.Required(
                    CONF_LLM_HASS_API,
                    default=current_api,
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=hass_apis, mode=SelectSelectorMode.DROPDOWN
                    )
                ),
                vol.Required(
                    CONF_PROMPT,
                    default=self._current(CONF_PROMPT, DEFAULT_PROMPT),
                ): TemplateSelector(),
                vol.Required(
                    CONF_TEMPERATURE,
                    default=self._current(CONF_TEMPERATURE, DEFAULT_TEMPERATURE),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=0.0, max=2.0, step=0.05, mode=NumberSelectorMode.SLIDER
                    )
                ),
                vol.Required(
                    CONF_MAX_TOKENS,
                    default=self._current(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=32, max=8192, step=32, mode=NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_LLAMA_TIMEOUT,
                    default=self._current(CONF_LLAMA_TIMEOUT, DEFAULT_LLAMA_TIMEOUT),
                ): NumberSelector(
                    NumberSelectorConfig(min=5, max=300, step=5, mode=NumberSelectorMode.BOX)
                ),
                vol.Required(
                    CONF_STREAMING,
                    default=self._current(CONF_STREAMING, DEFAULT_STREAMING),
                ): BooleanSelector(),
                vol.Required(
                    CONF_STRIP_THINK_TAGS,
                    default=self._current(CONF_STRIP_THINK_TAGS, DEFAULT_STRIP_THINK_TAGS),
                ): BooleanSelector(),
            }
        )

        return self.async_show_form(step_id="init", data_schema=schema, errors=errors)
