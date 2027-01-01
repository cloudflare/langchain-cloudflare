"""Streamed OpenAI-compatible tool call deltas must become tool calls."""

import json
from typing import Any, Dict, List

import httpx
import pytest
from langchain_core.messages import AIMessageChunk

from langchain_cloudflare import ChatCloudflareWorkersAI


def _tool(index: Any, **fields: Any) -> Dict[str, Any]:
    return {"choices": [{"delta": {"tool_calls": [{"index": index, **fields}]}}]}


def _args(index: Any, text: Any) -> Dict[str, Any]:
    return _tool(index, function={"arguments": text})


def _start(index: Any, id_: str, name: str, arguments: Any = "") -> Dict[str, Any]:
    function = {"name": name, "arguments": arguments}
    return _tool(index, id=id_, type="function", function=function)


CALL = _start(0, "call_1", "get_weather", '{"city": "Paris"}')
DELTA = CALL["choices"][0]["delta"]
CALL_IN_MESSAGE = {"choices": [{"delta": {}, "message": DELTA}]}
CALL_IN_RESPONSE = {
    "response": "",
    "tool_calls": [
        {"id": "call_1", "name": "get_weather", "arguments": {"city": "Paris"}}
    ],
}
CALL_IN_TEXT = {"response": '{"name": "get_weather", "parameters": {"city": "Paris"}}'}
NOT_CALLS = {"choices": [{"delta": {"tool_calls": [None, "", "text", 1, {}]}}]}
CLOSE = _tool(0, id=None, type=None, function={"name": None, "arguments": None})
PARIS = {"name": "get_weather", "args": {"city": "Paris"}, "id": "call_1"}
NOW = {"name": "now", "args": {}, "id": "call_1"}
ROME = {"name": "get_weather", "args": {"city": "Rome"}, "id": "call_2"}


async def _stream(chunks: List[Dict[str, Any]], asynchronous: bool) -> AIMessageChunk:
    sse = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text=sse + "data: [DONE]\n\n")
    )
    url = "https://example.test/client/v4/"
    with httpx.Client(transport=transport, base_url=url) as client:
        async with httpx.AsyncClient(transport=transport, base_url=url) as aclient:
            llm = ChatCloudflareWorkersAI(
                account_id="test_account",
                api_token="test_token",
                model="@cf/zai-org/glm-5.3",
                client=client,
                async_client=aclient,
            )
            if asynchronous:
                parts: List[Any] = [c async for c in llm.astream("Hi")]
            else:
                parts = list(llm.stream("Hi"))
    message = parts[0]
    for part in parts[1:]:
        message += part
    return message


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "chunks, expected",
    [
        pytest.param(
            [_start(0, "call_1", "get_weather"), _args(0, '{"ci'), _args(0, 'ty": "P')]
            + [_args(0, 'aris"}'), CLOSE],
            [PARIS],
            id="arguments-in-pieces",
        ),
        pytest.param(
            [_start(0, "call_1", "get_weather"), _args(0, '{"city": "Paris"}')]
            + [_start(1, "call_2", "get_weather"), _args(1, '{"city": "Rome"}')],
            [PARIS, ROME],
            id="two-calls",
        ),
        pytest.param(
            [_start(None, "call_1", "get_weather", {"city": "Paris"})],
            [PARIS],
            id="whole-call-without-index",
        ),
        pytest.param([_start(0, "call_1", "now")], [NOW], id="no-arguments"),
        pytest.param([CLOSE], [], id="only-null-fields"),
        pytest.param([{"choices": [{"delta": {"tool_calls": None}}]}], [], id="null"),
        pytest.param([{"choices": [{"delta": {"tool_calls": []}}]}], [], id="empty"),
        pytest.param([_tool(0, function=None)], [], id="null-function"),
        pytest.param([NOT_CALLS, CALL], [PARIS], id="entries-that-are-no-calls"),
        pytest.param([CALL_IN_MESSAGE], [PARIS], id="message"),
        pytest.param([CALL, CALL_IN_MESSAGE], [PARIS], id="copy-in-message"),
        pytest.param([CALL, CALL_IN_RESPONSE], [PARIS], id="copy-in-response"),
        pytest.param([CALL, CALL_IN_TEXT], [PARIS], id="copy-in-response-text"),
        pytest.param([CALL_IN_RESPONSE, CALL], [PARIS], id="response-then-copy"),
    ],
)
async def test_streamed_tool_calls(chunks, expected, asynchronous):
    text = {"choices": [{"delta": {"content": "Let me look."}}]}
    message = await _stream([text, *chunks], asynchronous)

    assert message.text == "Let me look."
    assert message.invalid_tool_calls == []
    assert message.tool_calls == [{**call, "type": "tool_call"} for call in expected]
