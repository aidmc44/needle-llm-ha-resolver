"""Cactus Needle 3 inference backends (in-process local & external HTTP sidecar)."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import aiohttp
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .const import NEEDLE_KEEPALIVE_IDLE_SECONDS, NEEDLE_MAX_NEW_TOKENS
from .needle_tools import NeedleToolset

_LOGGER = logging.getLogger(__name__)


@dataclass
class NeedleRouteResult:
    """Normalized outcome of running Stage 2 (Needle 3)."""

    handled: bool
    function_calls: list[dict[str, Any]] = field(default_factory=list)
    suppressed_calls: list[dict[str, Any]] = field(default_factory=list)
    confidence: float | None = None
    reasoning: str = ""
    validation: dict[str, Any] = field(default_factory=dict)
    escalation_reason: str | None = None
    latency_ms: float = 0.0


class NeedleBackend(Protocol):
    """Protocol implemented by both LocalNeedleBackend and HttpNeedleBackend."""

    async def async_route(
        self,
        text: str,
        toolset: NeedleToolset,
        *,
        confidence_threshold: float,
        strict_grounding: bool,
    ) -> NeedleRouteResult:
        """Attempt to route a user utterance to compact HA tools."""

    async def async_warmup(self, toolset: NeedleToolset) -> bool:
        """Pre-warm or refresh the backend for the given toolset if its fingerprint changed."""

    async def async_keepalive(
        self,
        toolset: NeedleToolset,
        *,
        min_idle_seconds: float = NEEDLE_KEEPALIVE_IDLE_SECONDS,
    ) -> bool:
        """Run a lightweight idle probe so model pages stay resident in RAM."""

    async def async_close(self) -> None:
        """Release any cached resources."""


def evaluate_needle_result(
    raw: dict[str, Any],
    *,
    confidence_threshold: float,
    strict_grounding: bool,
    latency_ms: float,
) -> NeedleRouteResult:
    """Apply the confidence and grounding gate to a raw Cactus Needle 3 response."""
    success = bool(raw.get("success", False))
    result_type = raw.get("type")
    calls = list(raw.get("function_calls") or [])
    suppressed = list(raw.get("suppressed_calls") or [])
    raw_conf = raw.get("confidence")
    confidence: float | None = float(raw_conf) if isinstance(raw_conf, (int, float)) else None
    reasoning = str(raw.get("reasoning") or "")
    validation = dict(raw.get("validation") or {})

    if not success:
        err = raw.get("error_code") or raw.get("error") or "unsuccessful"
        return NeedleRouteResult(
            handled=False,
            function_calls=calls,
            suppressed_calls=suppressed,
            confidence=confidence,
            reasoning=reasoning,
            validation=validation,
            escalation_reason=f"needle_error:{err}",
            latency_ms=latency_ms,
        )

    if result_type != "call" or not calls:
        reason = "needle_suppressed" if suppressed else "needle_refusal"
        return NeedleRouteResult(
            handled=False,
            function_calls=[],
            suppressed_calls=suppressed,
            confidence=confidence,
            reasoning=reasoning,
            validation=validation,
            escalation_reason=reason,
            latency_ms=latency_ms,
        )

    if strict_grounding:
        if validation.get("negation"):
            return NeedleRouteResult(
                handled=False,
                function_calls=calls,
                suppressed_calls=suppressed,
                confidence=confidence,
                reasoning=reasoning,
                validation=validation,
                escalation_reason="needle_negation",
                latency_ms=latency_ms,
            )
        # For set_alarm and adjust_volume, validate_calls() performs numeric + word-form
        # grounding directly (Cactus's literal-digit grounder flags "6:30 pm" -> hour=18,
        # default minute=0, and spoken numbers like "by five" -> steps=5).
        raw_ungrounded = list(validation.get("ungrounded") or [])
        all_set_alarm = all(c.get("name") == "set_alarm" for c in calls)
        all_adjust_volume = all(c.get("name") == "adjust_volume" for c in calls)
        ungrounded = [
            field
            for field in raw_ungrounded
            if not (all_set_alarm and field in ("set_alarm.hour", "set_alarm.minute"))
            and not (all_adjust_volume and field == "adjust_volume.steps")
        ]
        if ungrounded:
            return NeedleRouteResult(
                handled=False,
                function_calls=calls,
                suppressed_calls=suppressed,
                confidence=confidence,
                reasoning=reasoning,
                validation=validation,
                escalation_reason=f"needle_ungrounded:{','.join(map(str, ungrounded))}",
                latency_ms=latency_ms,
            )

    # Regex-triggered tools (set_alarm, adjust_volume) are strictly target, direction & value validated
    effective_threshold = confidence_threshold
    if len(calls) == 1 and calls[0].get("name") == "set_alarm":
        effective_threshold = min(confidence_threshold, 0.20)
    elif len(calls) == 1 and calls[0].get("name") == "adjust_volume":
        effective_threshold = min(confidence_threshold, 0.15)

    if confidence is not None and confidence < effective_threshold:
        return NeedleRouteResult(
            handled=False,
            function_calls=calls,
            suppressed_calls=suppressed,
            confidence=confidence,
            reasoning=reasoning,
            validation=validation,
            escalation_reason=(
                f"needle_low_confidence:{confidence:.2f}<{effective_threshold:.2f}"
            ),
            latency_ms=latency_ms,
        )

    return NeedleRouteResult(
        handled=True,
        function_calls=calls,
        suppressed_calls=suppressed,
        confidence=confidence,
        reasoning=reasoning,
        validation=validation,
        escalation_reason=None,
        latency_ms=latency_ms,
    )


class LocalNeedleBackend:
    """In-process Cactus Needle 3 backend running inside Home Assistant."""

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        cache_dir: str | None = None,
        weights_path: str | None = None,
        threads: int = 0,
    ) -> None:
        self._hass = hass
        self._cache_dir = cache_dir
        self._weights_path = (weights_path or "").strip() or None
        self._threads = max(0, int(threads))
        self._lock = asyncio.Lock()
        self._agent: Any = None
        self._agent_fingerprint: str | None = None
        self._last_used_mono: float = 0.0

    def _ensure_agent_sync(self, toolset: NeedleToolset) -> Any:
        """Create or reuse the warm cactus.Cactus instance on a worker thread."""
        if self._agent is not None and self._agent_fingerprint == toolset.fingerprint:
            return self._agent

        os.environ.setdefault("CACTUS_TELEMETRY", "0")
        if self._cache_dir:
            os.makedirs(self._cache_dir, exist_ok=True)
            os.environ.setdefault("XDG_CACHE_HOME", self._cache_dir)

        import cactus  # Lazy import so HTTP sidecar mode never loads native engine

        if self._threads > 0 and hasattr(cactus, "set_threads"):
            cactus.set_threads(self._threads)

        # Clean up any previously cached agent before replacing
        if self._agent is not None:
            close_fn = getattr(self._agent, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    _LOGGER.debug("Error closing previous Needle agent", exc_info=True)

        _LOGGER.info(
            "Initializing local Cactus Needle 3 agent (%d tools, weights=%s)",
            len(toolset.tools),
            self._weights_path or "default needle3.cact",
        )
        self._agent = cactus.Cactus(
            tools=toolset.tools,
            system=toolset.system_facts,
            weights=self._weights_path,
            stateless=True,
        )
        self._agent_fingerprint = toolset.fingerprint
        return self._agent

    def _run_complete_sync(self, text: str, toolset: NeedleToolset) -> dict[str, Any]:
        agent = self._ensure_agent_sync(toolset)
        return agent.complete(text, max_new_tokens=NEEDLE_MAX_NEW_TOKENS)

    async def async_route(
        self,
        text: str,
        toolset: NeedleToolset,
        *,
        confidence_threshold: float,
        strict_grounding: bool,
    ) -> NeedleRouteResult:
        """Run Needle 3 locally in an executor thread and gate the result."""
        if not toolset.tools:
            return NeedleRouteResult(
                handled=False,
                escalation_reason="no_exposed_tools",
            )

        start = time.perf_counter()
        async with self._lock:
            try:
                raw = await self._hass.async_add_executor_job(
                    self._run_complete_sync, text, toolset
                )
            except Exception as err:  # noqa: BLE001
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                _LOGGER.warning("Local Needle 3 failed (%s); escalating to llama.cpp", err)
                return NeedleRouteResult(
                    handled=False,
                    escalation_reason=f"needle_local_exception:{type(err).__name__}",
                    latency_ms=elapsed_ms,
                )
            self._last_used_mono = time.monotonic()

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return evaluate_needle_result(
            raw,
            confidence_threshold=confidence_threshold,
            strict_grounding=strict_grounding,
            latency_ms=elapsed_ms,
        )

    def _warmup_sync(self, toolset: NeedleToolset) -> None:
        """Load weights and run throwaway 1-token completes to pre-compile Needle grammars."""
        agent = self._ensure_agent_sync(toolset)
        tool_names = {t.get("name") for t in toolset.tools}
        warmup_prompts = ["hello"]
        if "set_alarm" in tool_names:
            warmup_prompts.append("set an alarm for 7am")
        if "adjust_volume" in tool_names:
            warmup_prompts.append("turn volume up")
        for prompt in warmup_prompts:
            try:
                agent.complete(prompt, max_new_tokens=1)
            except Exception:
                _LOGGER.debug("Needle warmup probe '%s' skipped", prompt, exc_info=True)

    async def async_warmup(self, toolset: NeedleToolset) -> bool:
        """Ensure the local Needle 3 agent is built and pre-compiled off the voice path."""
        if not toolset.tools:
            return False

        async with self._lock:
            if self._agent is not None and self._agent_fingerprint == toolset.fingerprint:
                return False

            start = time.perf_counter()
            try:
                await self._hass.async_add_executor_job(self._warmup_sync, toolset)
            except Exception as err:  # noqa: BLE001
                _LOGGER.warning("Background Needle 3 warmup failed (%s)", err)
                return False

            self._last_used_mono = time.monotonic()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _LOGGER.info(
                "Local Cactus Needle 3 cache warmed & pre-compiled (%d tools, %.0f ms)",
                len(toolset.tools),
                elapsed_ms,
            )
            return True

    def _keepalive_sync(self) -> None:
        """Run a 1-token throwaway probe so mmap'd weights stay hot in OS page cache."""
        if self._agent is not None:
            self._agent.complete("hello", max_new_tokens=1)

    async def async_keepalive(
        self,
        toolset: NeedleToolset,
        *,
        min_idle_seconds: float = NEEDLE_KEEPALIVE_IDLE_SECONDS,
    ) -> bool:
        """Touch local Needle 3 weights when idle so page eviction never stalls voice commands."""
        if not toolset.tools or self._agent is None:
            return False
        if self._agent_fingerprint != toolset.fingerprint:
            return False
        if self._lock.locked():
            return False
        now_mono = time.monotonic()
        if self._last_used_mono > 0 and (now_mono - self._last_used_mono) < min_idle_seconds:
            return False

        async with self._lock:
            if self._agent is None or self._agent_fingerprint != toolset.fingerprint:
                return False
            start = time.perf_counter()
            try:
                await self._hass.async_add_executor_job(self._keepalive_sync)
            except Exception:
                _LOGGER.debug("Local Needle 3 keep-alive probe skipped", exc_info=True)
                return False
            self._last_used_mono = time.monotonic()
            _LOGGER.debug(
                "Local Needle 3 keep-alive probe complete (%.0f ms)",
                (time.perf_counter() - start) * 1000.0,
            )
            return True

    async def async_close(self) -> None:
        async with self._lock:
            if self._agent is not None:
                close_fn = getattr(self._agent, "close", None)
                if callable(close_fn):
                    try:
                        await self._hass.async_add_executor_job(close_fn)
                    except Exception:
                        _LOGGER.debug("Error closing local Needle agent", exc_info=True)
                self._agent = None
                self._agent_fingerprint = None


class HttpNeedleBackend:
    """External HTTP Needle 3 sidecar backend (e.g., separate TrueNAS Docker container)."""

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        base_url: str,
        timeout_seconds: int = 10,
    ) -> None:
        self._hass = hass
        self._base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=max(1, int(timeout_seconds)))

    async def async_check_health(self) -> bool:
        """Verify the external Needle HTTP sidecar is reachable and healthy."""
        session = async_get_clientsession(self._hass)
        url = f"{self._base_url}/health"
        try:
            async with session.get(url, timeout=self._timeout) as resp:
                return resp.status == 200
        except (aiohttp.ClientError, TimeoutError):
            return False

    async def async_route(
        self,
        text: str,
        toolset: NeedleToolset,
        *,
        confidence_threshold: float,
        strict_grounding: bool,
    ) -> NeedleRouteResult:
        """Call external Needle sidecar `/v1/route` and apply the confidence gate."""
        if not toolset.tools:
            return NeedleRouteResult(
                handled=False,
                escalation_reason="no_exposed_tools",
            )

        session = async_get_clientsession(self._hass)
        url = f"{self._base_url}/v1/route"
        payload = {
            "text": text,
            "tools": toolset.tools,
            "system": toolset.system_facts,
            "fingerprint": toolset.fingerprint,
            "max_new_tokens": NEEDLE_MAX_NEW_TOKENS,
        }

        start = time.perf_counter()
        try:
            async with session.post(url, json=payload, timeout=self._timeout) as resp:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                if resp.status != 200:
                    _LOGGER.warning(
                        "External Needle sidecar returned HTTP %s; escalating to llama.cpp",
                        resp.status,
                    )
                    return NeedleRouteResult(
                        handled=False,
                        escalation_reason=f"needle_http_status:{resp.status}",
                        latency_ms=elapsed_ms,
                    )
                raw = await resp.json()
        except (aiohttp.ClientError, TimeoutError, ValueError) as err:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _LOGGER.warning(
                "External Needle sidecar unreachable (%s); escalating to llama.cpp", err
            )
            return NeedleRouteResult(
                handled=False,
                escalation_reason=f"needle_http_error:{type(err).__name__}",
                latency_ms=elapsed_ms,
            )

        return evaluate_needle_result(
            raw,
            confidence_threshold=confidence_threshold,
            strict_grounding=strict_grounding,
            latency_ms=elapsed_ms,
        )

    async def async_warmup(self, toolset: NeedleToolset) -> bool:
        """External HTTP sidecar manages its own warm cache on demand."""
        return False

    async def async_keepalive(
        self,
        toolset: NeedleToolset,
        *,
        min_idle_seconds: float = NEEDLE_KEEPALIVE_IDLE_SECONDS,
    ) -> bool:
        """External HTTP sidecar manages its own warm cache."""
        return False

    async def async_close(self) -> None:
        """Nothing to tear down; HA owns the shared aiohttp session."""
        return
