"""Async OpenAI-compatible HTTP client for llama.cpp (llama-server)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any

import aiohttp
from homeassistant.components import conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from voluptuous_openapi import convert

_LOGGER = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class LlamaConnectionError(HomeAssistantError):
    """Raised when the llama.cpp server cannot be reached."""


class LlamaAuthError(HomeAssistantError):
    """Raised when the llama.cpp server rejects authentication."""


def normalize_llama_base_url(raw_url: str) -> str:
    """Normalize a llama.cpp URL so it cleanly targets the `/v1` API root."""
    url = raw_url.strip().rstrip("/")
    url = url.removesuffix("/chat/completions")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _sanitize_json_schema(obj: Any) -> Any:
    """Recursively strip non-JSON-serializable sentinels (e.g. voluptuous UNSUPPORTED)."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for key, val in obj.items():
            # Skip voluptuous_openapi.UNSUPPORTED or any non-serializable sentinel
            if type(val).__name__ == "_Unsupported":
                continue
            sanitized = _sanitize_json_schema(val)
            if sanitized is not _DROP_SENTINEL:
                cleaned[str(key)] = sanitized
        return cleaned
    if isinstance(obj, (list, tuple)):
        items = []
        for item in obj:
            if type(item).__name__ == "_Unsupported":
                continue
            sanitized = _sanitize_json_schema(item)
            if sanitized is not _DROP_SENTINEL:
                items.append(sanitized)
        return items
    if type(obj).__name__ == "_Unsupported":
        return _DROP_SENTINEL
    # Fallback for Enums or custom scalar types
    return str(obj)


_DROP_SENTINEL = object()


def _format_tool_schema(tool: llm.Tool, custom_serializer: Any | None) -> dict[str, Any]:
    """Convert a Home Assistant llm.Tool into a JSON-safe OpenAI function tool schema."""
    serializer = custom_serializer or getattr(llm, "selector_serializer", None)
    raw_parameters = convert(tool.parameters, custom_serializer=serializer)
    parameters = _sanitize_json_schema(raw_parameters)
    if not isinstance(parameters, dict):
        parameters = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": parameters,
        },
    }


def _convert_chat_log_to_messages(
    chat_log: conversation.ChatLog,
) -> list[dict[str, Any]]:
    """Convert Home Assistant ChatLog entries into OpenAI chat message dicts."""
    messages: list[dict[str, Any]] = []
    for item in chat_log.content:
        if isinstance(item, conversation.SystemContent):
            messages.append({"role": "system", "content": item.content})
        elif isinstance(item, conversation.UserContent):
            messages.append({"role": "user", "content": item.content})
        elif isinstance(item, conversation.AssistantContent):
            msg: dict[str, Any] = {"role": "assistant"}
            if item.content is not None:
                msg["content"] = item.content
            if item.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.tool_name,
                            "arguments": json.dumps(tc.tool_args),
                        },
                    }
                    for tc in item.tool_calls
                ]
            elif "content" not in msg:
                msg["content"] = ""
            messages.append(msg)
        elif isinstance(item, conversation.ToolResultContent):
            raw_result = getattr(item, "result", None)
            if raw_result is None and hasattr(item, "tool_result"):
                raw_result = item.tool_result
            if hasattr(raw_result, "data"):
                raw_result = raw_result.data
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "name": item.tool_name,
                    "content": json.dumps(raw_result, default=str),
                }
            )
    return messages


def _split_think_tags(text: str) -> tuple[str, str]:
    """Extract `<think>...</think>` blocks from a complete string.

    Returns (visible_content, thinking_content).
    """
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        thoughts.append(match.group(1).strip())
        return ""

    visible = _THINK_BLOCK_RE.sub(_collect, text).strip()
    thinking = "\n".join(t for t in thoughts if t)
    return visible, thinking


class _ThinkTagStreamSplitter:
    """Incremental parser splitting `<think>...</think>` blocks out of streamed tokens."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        """Feed a token chunk and return (visible_delta, thinking_delta)."""
        if not self._enabled or not chunk:
            return chunk, ""

        self._buf += chunk
        visible_parts: list[str] = []
        think_parts: list[str] = []

        while self._buf:
            if not self._in_think:
                idx = self._buf.find(self._OPEN)
                if idx != -1:
                    if idx > 0:
                        visible_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self._OPEN) :]
                    self._in_think = True
                    continue
                # Hold back possible partial `<think>` prefix at end of buffer
                hold = self._partial_suffix_len(self._buf, self._OPEN)
                if hold:
                    if len(self._buf) > hold:
                        visible_parts.append(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    break
                visible_parts.append(self._buf)
                self._buf = ""
            else:
                idx = self._buf.find(self._CLOSE)
                if idx != -1:
                    if idx > 0:
                        think_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self._CLOSE) :]
                    self._in_think = False
                    continue
                hold = self._partial_suffix_len(self._buf, self._CLOSE)
                if hold:
                    if len(self._buf) > hold:
                        think_parts.append(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    break
                think_parts.append(self._buf)
                self._buf = ""

        return "".join(visible_parts), "".join(think_parts)

    def flush(self) -> tuple[str, str]:
        """Flush any buffered tail at end of stream."""
        if not self._buf:
            return "", ""
        tail = self._buf
        self._buf = ""
        return ("", tail) if self._in_think else (tail, "")

    @staticmethod
    def _partial_suffix_len(text: str, marker: str) -> int:
        max_len = min(len(text), len(marker) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(marker[:length]):
                return length
        return 0


def _parse_tool_args(raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args or not str(raw_args).strip():
        return {}
    try:
        parsed = json.loads(str(raw_args))
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        _LOGGER.warning("Failed to parse llama.cpp tool arguments JSON: %s", raw_args)
        return {}


class LlamaCppClient:
    """Async client for llama.cpp OpenAI-compatible HTTP API."""

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        base_url: str,
        api_key: str = "",
        timeout_seconds: int = 60,
    ) -> None:
        self._hass = hass
        self._base_url = normalize_llama_base_url(base_url)
        self._api_key = api_key.strip()
        self._timeout = aiohttp.ClientTimeout(total=max(5, int(timeout_seconds)))

    @property
    def base_url(self) -> str:
        return self._base_url

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def async_list_models(self) -> list[str]:
        """Query `GET /v1/models` to verify connectivity and discover loaded model IDs."""
        session = async_get_clientsession(self._hass)
        url = f"{self._base_url}/models"
        try:
            async with session.get(url, headers=self._headers(), timeout=self._timeout) as resp:
                if resp.status in (401, 403):
                    raise LlamaAuthError("llama.cpp rejected the API key.")
                if resp.status != 200:
                    body = await resp.text()
                    raise LlamaConnectionError(
                        f"llama.cpp returned HTTP {resp.status}: {body[:200]}"
                    )
                data = await resp.json()
        except (LlamaAuthError, LlamaConnectionError):
            raise
        except (aiohttp.ClientError, TimeoutError, ValueError) as err:
            raise LlamaConnectionError(
                f"Cannot reach llama.cpp at {url}: {err}"
            ) from err

        models: list[str] = []
        for entry in data.get("data", []):
            if isinstance(entry, dict) and entry.get("id"):
                models.append(str(entry["id"]))
        return models

    def _build_payload(
        self,
        chat_log: conversation.ChatLog,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model.strip() or "default",
            "messages": _convert_chat_log_to_messages(chat_log),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": stream,
        }
        if chat_log.llm_api and chat_log.llm_api.tools:
            custom_serializer = getattr(chat_log.llm_api, "custom_serializer", None)
            payload["tools"] = [
                _format_tool_schema(t, custom_serializer) for t in chat_log.llm_api.tools
            ]
            payload["tool_choice"] = "auto"
        return payload

    async def async_chat_delta_stream(
        self,
        chat_log: conversation.ChatLog,
        *,
        model: str = "",
        temperature: float = 0.2,
        max_tokens: int = 512,
        stream: bool = True,
        strip_think_tags: bool = True,
    ) -> AsyncGenerator[conversation.AssistantContentDeltaDict, None]:
        """Call llama.cpp and yield HA AssistantContentDeltaDict items."""
        if stream:
            async for delta in self._async_stream_request(
                chat_log,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                strip_think_tags=strip_think_tags,
            ):
                yield delta
        else:
            async for delta in self._async_complete_request(
                chat_log,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                strip_think_tags=strip_think_tags,
            ):
                yield delta

    async def _async_complete_request(
        self,
        chat_log: conversation.ChatLog,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        strip_think_tags: bool,
    ) -> AsyncGenerator[conversation.AssistantContentDeltaDict, None]:
        session = async_get_clientsession(self._hass)
        url = f"{self._base_url}/chat/completions"
        payload = self._build_payload(
            chat_log,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )

        try:
            async with session.post(
                url, json=payload, headers=self._headers(), timeout=self._timeout
            ) as resp:
                if resp.status in (401, 403):
                    raise LlamaAuthError("Authentication failed with llama.cpp server.")
                if resp.status != 200:
                    body = await resp.text()
                    raise LlamaConnectionError(
                        f"llama.cpp error HTTP {resp.status}: {body[:300]}"
                    )
                data = await resp.json()
        except (LlamaAuthError, LlamaConnectionError):
            raise
        except (aiohttp.ClientError, TimeoutError, ValueError) as err:
            raise LlamaConnectionError(f"Error talking to llama.cpp: {err}") from err

        choices = data.get("choices") or []
        if not choices:
            yield {"role": "assistant", "content": ""}
            return

        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""

        if strip_think_tags and content:
            content, extracted = _split_think_tags(content)
            if extracted:
                reasoning = f"{reasoning}\n{extracted}".strip() if reasoning else extracted

        delta: conversation.AssistantContentDeltaDict = {"role": "assistant"}
        if reasoning:
            delta["thinking_content"] = reasoning
        if content:
            delta["content"] = content

        raw_tool_calls = message.get("tool_calls") or []
        if raw_tool_calls:
            tool_inputs: list[llm.ToolInput] = []
            for idx, tc in enumerate(raw_tool_calls):
                fn = tc.get("function") or {}
                name = fn.get("name")
                if not name:
                    continue
                tool_inputs.append(
                    llm.ToolInput(
                        id=str(tc.get("id") or f"call_{idx}"),
                        tool_name=str(name),
                        tool_args=_parse_tool_args(fn.get("arguments")),
                    )
                )
            if tool_inputs:
                delta["tool_calls"] = tool_inputs

        yield delta

    async def _async_stream_request(
        self,
        chat_log: conversation.ChatLog,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        strip_think_tags: bool,
    ) -> AsyncGenerator[conversation.AssistantContentDeltaDict, None]:
        session = async_get_clientsession(self._hass)
        url = f"{self._base_url}/chat/completions"
        payload = self._build_payload(
            chat_log,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        splitter = _ThinkTagStreamSplitter(enabled=strip_think_tags)
        pending_tools: dict[int, dict[str, str]] = {}
        sent_role = False

        try:
            async with session.post(
                url, json=payload, headers=self._headers(), timeout=self._timeout
            ) as resp:
                if resp.status in (401, 403):
                    raise LlamaAuthError("Authentication failed with llama.cpp server.")
                if resp.status != 200:
                    body = await resp.text()
                    raise LlamaConnectionError(
                        f"llama.cpp error HTTP {resp.status}: {body[:300]}"
                    )

                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta_obj = choices[0].get("delta") or {}

                    out: conversation.AssistantContentDeltaDict = {}
                    if not sent_role:
                        out["role"] = "assistant"
                        sent_role = True

                    reasoning_delta = delta_obj.get("reasoning_content")
                    if reasoning_delta:
                        out["thinking_content"] = str(reasoning_delta)

                    content_delta = delta_obj.get("content")
                    if content_delta:
                        vis, think = splitter.feed(str(content_delta))
                        if think:
                            out["thinking_content"] = out.get("thinking_content", "") + think
                        if vis:
                            out["content"] = vis

                    for tc_delta in delta_obj.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        slot = pending_tools.setdefault(
                            idx, {"id": f"call_{idx}", "name": "", "arguments": ""}
                        )
                        if tc_delta.get("id"):
                            slot["id"] = str(tc_delta["id"])
                        fn_delta = tc_delta.get("function") or {}
                        if fn_delta.get("name"):
                            slot["name"] += str(fn_delta["name"])
                        if fn_delta.get("arguments"):
                            slot["arguments"] += str(fn_delta["arguments"])

                    if out and (len(out) > 1 or "role" not in out):
                        yield out
                    elif out and "role" in out and not pending_tools:
                        # Emit initial role delta once stream starts
                        yield out

        except (LlamaAuthError, LlamaConnectionError):
            raise
        except (aiohttp.ClientError, TimeoutError) as err:
            raise LlamaConnectionError(f"Stream interrupted talking to llama.cpp: {err}") from err

        # Flush any remaining buffered text and emit assembled tool calls
        vis_tail, think_tail = splitter.flush()
        final_delta: conversation.AssistantContentDeltaDict = {}
        if not sent_role:
            final_delta["role"] = "assistant"
            final_delta["content"] = vis_tail
        elif vis_tail:
            final_delta["content"] = vis_tail
        if think_tail:
            final_delta["thinking_content"] = think_tail
        if pending_tools:
            tool_inputs = [
                llm.ToolInput(
                    id=slot["id"],
                    tool_name=slot["name"],
                    tool_args=_parse_tool_args(slot["arguments"]),
                )
                for _idx, slot in sorted(pending_tools.items())
                if slot["name"]
            ]
            if tool_inputs:
                final_delta["tool_calls"] = tool_inputs

        if final_delta:
            yield final_delta
