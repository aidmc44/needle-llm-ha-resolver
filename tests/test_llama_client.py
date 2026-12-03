"""Tests for the llama.cpp OpenAI-compatible HTTP client."""

from __future__ import annotations

import json
from typing import Any, Self
from unittest.mock import MagicMock

import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.helpers import llm

from custom_components.needle_llm_agent.llama_client import (
    LlamaAuthError,
    LlamaCppClient,
    _format_tool_schema,
    _ThinkTagStreamSplitter,
    normalize_llama_base_url,
)
from tests.conftest import FakeHass


def test_normalize_llama_base_url() -> None:
    assert normalize_llama_base_url("http://192.168.1.50:8080") == "http://192.168.1.50:8080/v1"
    assert normalize_llama_base_url("http://192.168.1.50:8080/v1/") == "http://192.168.1.50:8080/v1"
    assert (
        normalize_llama_base_url("http://192.168.1.50:8080/v1/chat/completions")
        == "http://192.168.1.50:8080/v1"
    )


def test_think_tag_stream_splitter_handles_split_markers() -> None:
    splitter = _ThinkTagStreamSplitter(enabled=True)
    chunks = ["<thi", "nk>internal", " thought</th", "ink>Hello ", "world!"]
    vis_all, think_all = [], []
    for c in chunks:
        v, t = splitter.feed(c)
        vis_all.append(v)
        think_all.append(t)
    v, t = splitter.flush()
    vis_all.append(v)
    think_all.append(t)

    assert "".join(think_all) == "internal thought"
    assert "".join(vis_all) == "Hello world!"


@pytest.mark.asyncio
async def test_streaming_sse_assembles_text_think_and_tool_calls() -> None:
    sse_lines = [
        b'data: {"choices":[{"delta":{"role":"assistant","content":"<think>check lights</think>Sure, "}}]}\n',
        b'data: {"choices":[{"delta":{"content":"turning it on."}}]}\n',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_1","function":{"name":"HassTurnOn","arguments":"{\\"name\\":"}}]}}]}\n',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \\"Kitchen\\"}"}}]}}]}\n',
        b"data: [DONE]\n",
    ]

    class _FakeStreamContent:
        def __aiter__(self):
            self._idx = 0
            return self

        async def __anext__(self) -> bytes:
            if self._idx >= len(sse_lines):
                raise StopAsyncIteration
            line = sse_lines[self._idx]
            self._idx += 1
            return line

    class _FakeResp:
        status = 200
        content = _FakeStreamContent()

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    session = MagicMock()
    session.post.return_value = _FakeResp()
    hass = FakeHass(http_session=session)

    tool = llm.Tool(
        name="HassTurnOn",
        description="Turn on an entity",
        parameters=vol.Schema({vol.Required("name"): str}),
    )
    chat_log = conversation.ChatLog(
        hass,
        content=[
            conversation.SystemContent(content="You are helpful."),
            conversation.UserContent(content="Turn on kitchen"),
        ],
        llm_api=llm.APIInstance(id="assist", name="Assist", tools=[tool]),
    )

    client = LlamaCppClient(hass, base_url="http://192.168.1.50:8080")
    deltas = [
        d
        async for d in client.async_chat_delta_stream(
            chat_log, model="qwen3", stream=True, strip_think_tags=True
        )
    ]

    # Verify request payload included OpenAI-formatted tools
    posted_json = session.post.call_args.kwargs["json"]
    assert posted_json["stream"] is True
    assert posted_json["tools"][0]["function"]["name"] == "HassTurnOn"

    content = "".join(d.get("content", "") for d in deltas)
    thinking = "".join(d.get("thinking_content", "") for d in deltas)
    tool_calls = [tc for d in deltas for tc in d.get("tool_calls", [])]

    assert content == "Sure, turning it on."
    assert thinking == "check lights"
    assert len(tool_calls) == 1
    assert tool_calls[0].id == "tc_1"
    assert tool_calls[0].tool_name == "HassTurnOn"
    assert tool_calls[0].tool_args == {"name": "Kitchen"}


@pytest.mark.asyncio
async def test_non_streaming_and_models_auth_error() -> None:
    class _FakeResp:
        def __init__(self, status: int, body: Any) -> None:
            self.status = status
            self._body = body

        async def json(self) -> Any:
            return self._body

        async def text(self) -> str:
            return json.dumps(self._body)

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    session = MagicMock()
    session.post.return_value = _FakeResp(
        200,
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "<think>reasoning</think>The sky is blue.",
                    }
                }
            ]
        },
    )
    session.get.return_value = _FakeResp(401, {"error": "unauthorized"})

    hass = FakeHass(http_session=session)
    chat_log = conversation.ChatLog(hass, content=[conversation.UserContent(content="Why?")])
    client = LlamaCppClient(hass, base_url="http://192.168.1.50:8080/v1", api_key="bad")

    deltas = [
        d async for d in client.async_chat_delta_stream(chat_log, stream=False, strip_think_tags=True)
    ]
    assert deltas[0]["content"] == "The sky is blue."
    assert deltas[0]["thinking_content"] == "reasoning"

    with pytest.raises(LlamaAuthError):
        await client.async_list_models()


def test_format_tool_schema_strips_voluptuous_unsupported() -> None:
    import voluptuous_openapi as vo

    tool = llm.Tool(
        name="WeirdTool",
        description="Has unsupported validator",
        parameters=vol.Schema({vol.Required("name"): str, vol.Optional("extra"): object}),
    )

    def _bad_serializer(val: Any) -> Any:
        if val is object:
            return {"type": vo.UNSUPPORTED, "custom": vo.UNSUPPORTED}
        return vo.UNSUPPORTED

    formatted = _format_tool_schema(tool, _bad_serializer)
    # Must serialize cleanly to JSON without TypeError
    dumped = json.dumps(formatted)
    assert "WeirdTool" in dumped
    assert "_Unsupported" not in dumped

