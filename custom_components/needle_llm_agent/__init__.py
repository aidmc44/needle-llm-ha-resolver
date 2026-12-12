"""The Needle LLM Agent Home Assistant integration."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from homeassistant.components import conversation as ha_conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, Platform
from homeassistant.core import Context, Event, HomeAssistant, callback
from homeassistant.helpers.event import async_track_time_interval
from homeassistant.util import dt as dt_util

from .const import (
    CONF_FALLBACK_AGENT_ID,
    CONF_FALLBACK_MODE,
    CONF_LLAMA_API_KEY,
    CONF_LLAMA_BASE_URL,
    CONF_LLAMA_TIMEOUT,
    CONF_NEEDLE_ENABLED,
    CONF_NEEDLE_HTTP_TIMEOUT,
    CONF_NEEDLE_MODE,
    CONF_NEEDLE_THREADS,
    CONF_NEEDLE_URL,
    CONF_NEEDLE_WEIGHTS_PATH,
    DEFAULT_FALLBACK_AGENT_ID,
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
    FALLBACK_MODE_AGENT,
    FALLBACK_MODE_DIRECT,
    NEEDLE_MODE_HTTP,
    NEEDLE_REFRESH_INTERVAL_SECONDS,
    STAGE3_WARMUP_TIMEOUT_SECONDS,
    build_stage3_guidance,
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
    stage3_warmed_key: str | None = None


def _cfg(entry: ConfigEntry, key: str, default: Any) -> Any:
    if key in entry.options:
        return entry.options[key]
    if key in entry.data:
        return entry.data[key]
    return default


def _get_fallback_agent_id(entry: ConfigEntry) -> str | None:
    """Resolve the configured Stage 3 HA conversation agent ID, if agent fallback is active."""
    explicit = _cfg(entry, CONF_FALLBACK_MODE, None)
    mode = (
        str(explicit)
        if explicit in (FALLBACK_MODE_AGENT, FALLBACK_MODE_DIRECT)
        else (
            FALLBACK_MODE_AGENT
            if _cfg(entry, CONF_FALLBACK_AGENT_ID, DEFAULT_FALLBACK_AGENT_ID)
            else FALLBACK_MODE_DIRECT
        )
    )
    if mode != FALLBACK_MODE_AGENT:
        return None
    agent_id = str(_cfg(entry, CONF_FALLBACK_AGENT_ID, DEFAULT_FALLBACK_AGENT_ID) or "").strip()
    return agent_id or None


async def async_warmup_stage3(
    hass: HomeAssistant,
    entry: ConfigEntry,
    fingerprint: str,
) -> bool:
    """Pre-warm the Stage 3 HA conversation agent's KV prompt cache once per day/schema."""
    runtime: NeedleRuntimeData | None = getattr(entry, "runtime_data", None)
    if runtime is None:
        return False

    fallback_agent_id = _get_fallback_agent_id(entry)
    if not fallback_agent_id or hass.states.get(fallback_agent_id) is None:
        return False

    now_local = dt_util.now()
    warm_key = f"{now_local.strftime('%Y-%m-%d')}:{fingerprint}"
    if runtime.stage3_warmed_key == warm_key:
        return False

    start = time.perf_counter()
    try:
        await asyncio.wait_for(
            ha_conversation.async_converse(
                hass=hass,
                text="Reply with OK only. Do not call any tools.",
                conversation_id=None,
                context=Context(),
                language=getattr(hass.config, "language", "en") or "en",
                agent_id=fallback_agent_id,
                extra_system_prompt=build_stage3_guidance(now_local),
            ),
            timeout=STAGE3_WARMUP_TIMEOUT_SECONDS,
        )
    except Exception as err:  # noqa: BLE001
        _LOGGER.debug(
            "Background Stage 3 KV warmup for %s skipped (%s); will retry next interval",
            fallback_agent_id,
            err,
        )
        return False

    runtime.stage3_warmed_key = warm_key
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    _LOGGER.info(
        "Stage 3 conversation agent %s KV cache warmed (%.0f ms)",
        fallback_agent_id,
        elapsed_ms,
    )
    return True


async def async_refresh_toolset(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Rebuild and warm Needle + Stage 3 KV cache in the background when needed."""
    runtime: NeedleRuntimeData | None = getattr(entry, "runtime_data", None)
    if runtime is None or not bool(_cfg(entry, CONF_NEEDLE_ENABLED, DEFAULT_NEEDLE_ENABLED)):
        return False

    new_toolset = build_needle_toolset(hass)
    current = runtime.cached_toolset
    needle_rebuilt = False
    if current is None or current.fingerprint != new_toolset.fingerprint:
        _LOGGER.debug(
            "Needle toolset changed (tools=%d, fingerprint=%s); warming cache in background",
            len(new_toolset.tools),
            new_toolset.fingerprint[:10],
        )
        await runtime.needle_backend.async_warmup(new_toolset)
        runtime.cached_toolset = new_toolset
        needle_rebuilt = True
    else:
        keepalive_fn = getattr(runtime.needle_backend, "async_keepalive", None)
        if callable(keepalive_fn):
            await keepalive_fn(new_toolset)

    stage3_warmed = await async_warmup_stage3(hass, entry, new_toolset.fingerprint)
    return needle_rebuilt or stage3_warmed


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
