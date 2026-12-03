"""The Needle LLM Agent Home Assistant integration."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, Platform
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.helpers.event import async_track_time_interval

from .const import (
    CONF_LLAMA_API_KEY,
    CONF_LLAMA_BASE_URL,
    CONF_LLAMA_TIMEOUT,
    CONF_NEEDLE_ENABLED,
    CONF_NEEDLE_HTTP_TIMEOUT,
    CONF_NEEDLE_MODE,
    CONF_NEEDLE_THREADS,
    CONF_NEEDLE_URL,
    CONF_NEEDLE_WEIGHTS_PATH,
    DEFAULT_LLAMA_API_KEY,
    DEFAULT_LLAMA_BASE_URL,
    DEFAULT_LLAMA_TIMEOUT,
    DEFAULT_NEEDLE_ENABLED,
    DEFAULT_NEEDLE_HTTP_TIMEOUT,
    DEFAULT_NEEDLE_MODE,
    DEFAULT_NEEDLE_THREADS,
    DEFAULT_NEEDLE_URL,
    DEFAULT_NEEDLE_WEIGHTS_PATH,
    DOMAIN,
    NEEDLE_MODE_HTTP,
    NEEDLE_REFRESH_INTERVAL_SECONDS,
)
from .llama_client import LlamaCppClient
from .needle_backend import HttpNeedleBackend, LocalNeedleBackend, NeedleBackend
from .needle_tools import NeedleToolset, build_needle_toolset

_LOGGER = logging.getLogger(__name__)

PLATFORMS: list[Platform] = [Platform.CONVERSATION]


@dataclass
class NeedleRuntimeData:
    """Runtime dependencies stored on a ConfigEntry."""

    needle_backend: NeedleBackend
    llama_client: LlamaCppClient | None = None
    delegated_conversations: deque[str] = field(default_factory=lambda: deque(maxlen=64))
    cached_toolset: NeedleToolset | None = None


def _cfg(entry: ConfigEntry, key: str, default: Any) -> Any:
    if key in entry.options:
        return entry.options[key]
    if key in entry.data:
        return entry.data[key]
    return default


async def async_refresh_toolset(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Rebuild and warm the Needle toolset in the background if exposed entities changed."""
    runtime: NeedleRuntimeData | None = getattr(entry, "runtime_data", None)
    if runtime is None or not bool(_cfg(entry, CONF_NEEDLE_ENABLED, DEFAULT_NEEDLE_ENABLED)):
        return False

    new_toolset = build_needle_toolset(hass)
    current = runtime.cached_toolset
    if current is not None and current.fingerprint == new_toolset.fingerprint:
        return False

    _LOGGER.debug(
        "Needle toolset changed (tools=%d, fingerprint=%s); warming cache in background",
        len(new_toolset.tools),
        new_toolset.fingerprint[:10],
    )
    await runtime.needle_backend.async_warmup(new_toolset)
    runtime.cached_toolset = new_toolset
    return True


def _schedule_background_refresh(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Schedule async_refresh_toolset without blocking the caller or voice pipeline."""
    create_bg = getattr(entry, "async_create_background_task", None)
    if callable(create_bg):
        create_bg(hass, async_refresh_toolset(hass, entry), name=f"{DOMAIN}_refresh")
    elif hasattr(hass, "async_create_task"):
        hass.async_create_task(async_refresh_toolset(hass, entry))


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Needle LLM Agent from a config entry."""
    needle_mode = str(_cfg(entry, CONF_NEEDLE_MODE, DEFAULT_NEEDLE_MODE))
    if needle_mode == NEEDLE_MODE_HTTP:
        needle_url = str(_cfg(entry, CONF_NEEDLE_URL, DEFAULT_NEEDLE_URL))
        needle_timeout = int(
            _cfg(entry, CONF_NEEDLE_HTTP_TIMEOUT, DEFAULT_NEEDLE_HTTP_TIMEOUT)
        )
        needle_backend: NeedleBackend = HttpNeedleBackend(
            hass,
            base_url=needle_url,
            timeout_seconds=needle_timeout,
        )
        _LOGGER.info("Needle LLM Agent configured in external HTTP mode (%s)", needle_url)
    else:
        cache_dir = hass.config.path(".storage", DOMAIN, "cache")
        weights_path = str(_cfg(entry, CONF_NEEDLE_WEIGHTS_PATH, DEFAULT_NEEDLE_WEIGHTS_PATH))
        threads = int(_cfg(entry, CONF_NEEDLE_THREADS, DEFAULT_NEEDLE_THREADS))
        needle_backend = LocalNeedleBackend(
            hass,
            cache_dir=cache_dir,
            weights_path=weights_path,
            threads=threads,
        )
        _LOGGER.info(
            "Needle LLM Agent configured in local in-process mode (cache=%s, threads=%d)",
            cache_dir,
            threads,
        )

    llama_base_url = str(_cfg(entry, CONF_LLAMA_BASE_URL, DEFAULT_LLAMA_BASE_URL) or "").strip()
    llama_client: LlamaCppClient | None = None
    if llama_base_url:
        llama_client = LlamaCppClient(
            hass,
            base_url=llama_base_url,
            api_key=str(_cfg(entry, CONF_LLAMA_API_KEY, DEFAULT_LLAMA_API_KEY)),
            timeout_seconds=int(_cfg(entry, CONF_LLAMA_TIMEOUT, DEFAULT_LLAMA_TIMEOUT)),
        )

    entry.runtime_data = NeedleRuntimeData(
        needle_backend=needle_backend,
        llama_client=llama_client,
    )

    entry.async_on_unload(entry.add_update_listener(_async_update_listener))
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    # Pre-warm Needle in the background once HA has finished starting, and check
    # every 5 minutes so schema changes rebuild off the voice command path.
    async def _periodic_refresh(_now: datetime) -> None:
        await async_refresh_toolset(hass, entry)

    entry.async_on_unload(
        async_track_time_interval(
            hass,
            _periodic_refresh,
            timedelta(seconds=NEEDLE_REFRESH_INTERVAL_SECONDS),
        )
    )

    if getattr(hass, "is_running", True):
        _schedule_background_refresh(hass, entry)
    else:
        @callback
        def _on_ha_started(_event: Event) -> None:
            _schedule_background_refresh(hass, entry)

        entry.async_on_unload(
            hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _on_ha_started)
        )

    return True


async def _async_update_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Reload integration when options are updated in the UI."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry and release local Needle resources."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unload_ok and getattr(entry, "runtime_data", None) is not None:
        await entry.runtime_data.needle_backend.async_close()
    return unload_ok
