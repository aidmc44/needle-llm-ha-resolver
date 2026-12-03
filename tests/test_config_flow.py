"""Tests for config flow, options flow, and integration entry setup/unload."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.config_entries import ConfigEntry

from custom_components.needle_llm_agent import async_setup_entry, async_unload_entry
from custom_components.needle_llm_agent.config_flow import (
    NeedleLLMAgentConfigFlow,
    NeedleLLMAgentOptionsFlow,
)
from custom_components.needle_llm_agent.const import (
    CONF_LLAMA_BASE_URL,
    CONF_LLAMA_MODEL,
    CONF_NEEDLE_ENABLED,
    CONF_NEEDLE_MODE,
    CONF_NEEDLE_URL,
    NEEDLE_MODE_HTTP,
    NEEDLE_MODE_LOCAL,
)
from custom_components.needle_llm_agent.llama_client import (
    LlamaAuthError,
    LlamaConnectionError,
)
from custom_components.needle_llm_agent.needle_backend import (
    HttpNeedleBackend,
    LocalNeedleBackend,
)
from tests.conftest import FakeHass


class _FlowHarnessMixin:
    def async_create_entry(self, *, title: str, data: dict[str, Any], options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"type": "create_entry", "title": title, "data": data, "options": options or {}}

    def async_show_form(self, *, step_id: str, data_schema: Any, errors: dict[str, str]) -> dict[str, Any]:
        return {"type": "form", "step_id": step_id, "errors": errors}


class _TestableConfigFlow(_FlowHarnessMixin, NeedleLLMAgentConfigFlow):
    pass


class _TestableOptionsFlow(_FlowHarnessMixin, NeedleLLMAgentOptionsFlow):
    pass


@pytest.mark.asyncio
async def test_config_flow_local_mode_autodiscovers_model(sample_hass: FakeHass) -> None:
    flow = _TestableConfigFlow()
    flow.hass = sample_hass

    with patch(
        "custom_components.needle_llm_agent.config_flow.LlamaCppClient.async_list_models",
        new=AsyncMock(return_value=["qwen3-8b-q4"]),
    ):
        result = await flow.async_step_user(
            {
                CONF_LLAMA_BASE_URL: "http://192.168.1.50:8080",
                CONF_NEEDLE_MODE: NEEDLE_MODE_LOCAL,
            }
        )

    assert result["type"] == "create_entry"
    assert result["data"][CONF_LLAMA_BASE_URL] == "http://192.168.1.50:8080/v1"
    assert result["data"][CONF_LLAMA_MODEL] == "qwen3-8b-q4"
    assert result["data"][CONF_NEEDLE_MODE] == NEEDLE_MODE_LOCAL


@pytest.mark.asyncio
async def test_config_flow_reports_llama_and_sidecar_errors(sample_hass: FakeHass) -> None:
    flow = _TestableConfigFlow()
    flow.hass = sample_hass

    with patch(
        "custom_components.needle_llm_agent.config_flow.LlamaCppClient.async_list_models",
        new=AsyncMock(side_effect=LlamaConnectionError("down")),
    ):
        res = await flow.async_step_user(
            {CONF_LLAMA_BASE_URL: "http://192.168.1.50:8080", CONF_NEEDLE_MODE: NEEDLE_MODE_LOCAL}
        )
    assert res["type"] == "form"
    assert res["errors"]["base"] == "cannot_connect_llama"

    with patch(
        "custom_components.needle_llm_agent.config_flow.LlamaCppClient.async_list_models",
        new=AsyncMock(side_effect=LlamaAuthError("bad key")),
    ):
        res_auth = await flow.async_step_user(
            {CONF_LLAMA_BASE_URL: "http://192.168.1.50:8080", CONF_NEEDLE_MODE: NEEDLE_MODE_LOCAL}
        )
    assert res_auth["errors"]["base"] == "invalid_auth_llama"

    with (
        patch(
            "custom_components.needle_llm_agent.config_flow.LlamaCppClient.async_list_models",
            new=AsyncMock(return_value=["model-a"]),
        ),
        patch(
            "custom_components.needle_llm_agent.config_flow.HttpNeedleBackend.async_check_health",
            new=AsyncMock(return_value=False),
        ),
    ):
        res_http = await flow.async_step_user(
            {
                CONF_LLAMA_BASE_URL: "http://192.168.1.50:8080",
                CONF_NEEDLE_MODE: NEEDLE_MODE_HTTP,
                CONF_NEEDLE_URL: "http://192.168.1.50:8090",
            }
        )
    assert res_http["errors"]["base"] == "cannot_connect_needle"


@pytest.mark.asyncio
async def test_options_flow_and_entry_setup_unload(sample_hass: FakeHass) -> None:
    sample_hass.config_entries = type(
        "_CE",
        (),
        {
            "async_forward_entry_setups": AsyncMock(return_value=True),
            "async_unload_platforms": AsyncMock(return_value=True),
            "async_reload": AsyncMock(return_value=True),
        },
    )()

    # Local mode entry setup & unload
    local_entry = ConfigEntry(
        data={
            CONF_LLAMA_BASE_URL: "http://192.168.1.50:8080/v1",
            CONF_NEEDLE_MODE: NEEDLE_MODE_LOCAL,
        }
    )
    assert await async_setup_entry(sample_hass, local_entry) is True
    assert isinstance(local_entry.runtime_data.needle_backend, LocalNeedleBackend)
    assert await async_unload_entry(sample_hass, local_entry) is True

    # HTTP sidecar mode entry setup
    http_entry = ConfigEntry(
        data={
            CONF_LLAMA_BASE_URL: "http://192.168.1.50:8080/v1",
            CONF_NEEDLE_MODE: NEEDLE_MODE_HTTP,
            CONF_NEEDLE_URL: "http://192.168.1.50:8090",
        }
    )
    assert await async_setup_entry(sample_hass, http_entry) is True
    assert isinstance(http_entry.runtime_data.needle_backend, HttpNeedleBackend)

    # Options flow validation when HTTP sidecar URL is missing
    opt_flow = _TestableOptionsFlow(http_entry)
    opt_flow.hass = sample_hass
    res = await opt_flow.async_step_init(
        {
            CONF_LLAMA_BASE_URL: "http://192.168.1.50:8080",
            CONF_NEEDLE_ENABLED: True,
            CONF_NEEDLE_MODE: NEEDLE_MODE_HTTP,
            CONF_NEEDLE_URL: "",
        }
    )
    assert res["type"] == "form"
    assert res["errors"][CONF_NEEDLE_URL] == "needle_url_required"
