# ruff: noqa: T201, E501
# mypy: ignore-errors
"""
Integration tests for Cloudflare Workers AI models.

Tests cover:
- Basic invoke and batch
- Structured output (invoke and batch)
- Tool calling (invoke and batch)
- Agent pattern with create_agent (invoke and batch)

Models can be added/removed from the MODELS list to expand coverage.

Required environment variables:
    CF_ACCOUNT_ID: Cloudflare account ID
    CF_AI_API_TOKEN: Cloudflare AI API token

Optional environment variables:
    AI_GATEWAY: Cloudflare AI Gateway ID (if using a gateway)

Usage:
    # Set environment variables
    export CF_ACCOUNT_ID="your_account_id"
    export CF_AI_API_TOKEN="your_api_token"
    export AI_GATEWAY="your_gateway_id"  # optional

    # Run with pytest
    python -m pytest test_workersai_models.py -v -s

    # Or run directly
    python test_workersai_models.py
"""

import os
import time
import uuid
from typing import List, Optional

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from examples.workers.src.system_one import extract_announcements
from examples.workers.src.voice import (
    SPEECH_TO_TEXT_MODEL,
    VOICE_MODEL,
    VOICE_PROMPT,
    run_voice_turn,
)
from langchain_cloudflare import (
    ChatCloudflareWorkersAI,
    CloudflareWorkersAIDecisionModel,
    CloudflareWorkersAIExtractionModel,
)
from langchain_cloudflare._options import apply_reject_if_busy
from langchain_cloudflare.decision_models import DECISION_MODELS
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings
from langchain_cloudflare.rerankers import CloudflareWorkersAIReranker
from tests.decision_helpers import assert_decision_result
from tests.embedding_helpers import EMBEDDING_CASES, assert_embeddings
from tests.extraction_helpers import assert_extraction_result, assert_system_one_result
from tests.native_structured_helpers import (
    NATIVE_STRUCTURED_CASES,
    assert_native_structured_result,
)
from tests.press_release_examples import PRESS_RELEASE_EXAMPLES, PRESS_RELEASE_TEXTS
from tests.vision_helpers import (
    create_labeled_test_image_base64,
    create_test_image_base64,
)
from tests.voice_helpers import (
    WEATHER_QUESTION_BASE64,
    assert_spoken_weather,
    assert_voice_result,
)

# Agent imports
try:
    from langchain.agents import create_agent
    from langchain.agents.structured_output import ToolStrategy

    CREATE_AGENT_AVAILABLE = True
except ImportError:
    CREATE_AGENT_AVAILABLE = False


# MARK: - Model Flakiness Handling
#
# Two categories of test failure:
# - Model-specific: some Workers AI models are known to be intermittently
#   slow/unreliable (not a code bug -- confirmed by retrying and passing
#   seconds later, repeatedly, throughout development). These get a rerun
#   via pytest-rerunfailures instead of being allowed to fail the suite.
# - Platform-specific (Vectorize, D1, AI Search, reranker, etc.): should
#   always pass. A failure there means something needs investigating, not
#   tolerating -- do not add flaky-retry handling to those.
#
# gemma-4-26b-a4b-it is not deprecated per the Workers AI models API
# (GET /accounts/{id}/ai/models/search -> properties has no
# planned_deprecation_date for it), just intermittently slow -- observed
# taking 200s+ on some calls and passing in seconds on immediate retry,
# repeatedly, across every kind of request (invoke, structured output,
# vision, multi-turn tool calling).
#
# gpt-oss-120b intermittently produces runaway/degenerate output on
# structured-output requests -- a JSON field filled with thousands of
# repeated "-001" fragments (~20KB+), sometimes large/slow enough to trip a
# 500 instead of returning. Confirmed by hitting the raw endpoint directly,
# repeatedly, outside pytest: 2 of 3 calls reproduced it, 1 returned a normal
# response. Not a code bug -- a live model-quality/stability issue on
# Cloudflare's platform for this model.
FLAKY_MODELS = {
    "@cf/google/gemma-4-26b-a4b-it",
    "@cf/openai/gpt-oss-120b",
    "@cf/openai/gpt-oss-20b",
}


def _flaky_model_param(model: str) -> str:
    """Wrap one model parameter in the standard live-model retry marker."""
    return pytest.param(
        model,
        marks=pytest.mark.flaky(reruns=2, reruns_delay=5),
        id=model,
    )


def _model_param(model: str) -> str:
    """Wrap a known-flaky model in a rerun marker; pass others through.

    Returns a plain str for non-flaky models and a pytest.param (which
    duck-types as the parametrized value everywhere a str is expected
    inside the test body) for flaky ones.
    """
    if model in FLAKY_MODELS:
        return _flaky_model_param(model)
    return model


def _model_str(model: object) -> str:
    """Extract the underlying model string from a _model_param() result."""
    values = getattr(model, "values", None)
    return values[0] if values is not None else model  # type: ignore[return-value]


# Workers AI retired qwen3-30b-a3b-fp8, glm-5.2, glm-5.3-flash, kimi-k2.6,
# nemotron-3-120b-a12b, deepseek-v4-pro-0813 and deepseek-v4-flash-0731 on
# 2026-11-20 (requests now return AiError 5028), so they are not tested.
MODELS = [
    "@cf/mistralai/mistral-small-3.1-24b-instruct",
    "@cf/qwen/qwen3.8-27b",
    "@cf/zai-org/glm-5.3",
    _model_param("@cf/openai/gpt-oss-120b"),
    _model_param("@cf/openai/gpt-oss-20b"),
    "@cf/deepseek-ai/deepseek-v4.1-flash-1214",
    "@cf/thinkingmachines/inkling-2-small",
    "@cf/daily-co/phonellm-mini-alpha-2",
    _model_param("@cf/google/gemma-4-26b-a4b-it"),
]

# Models live-validated in this suite for method='json_schema'.
# Excluded families stay out of this list until their runtime behavior is
# verified end-to-end in integration tests.
JSON_SCHEMA_MODELS = [
    m
    for m in MODELS
    if "mistral" not in _model_str(m) and "gpt-oss" not in _model_str(m)
]

# Models confirmed to support vision (image input). Per CF docs and live testing.
# deepseek-v4.1-flash accepts images.
VISION_MODELS = [
    "@cf/qwen/qwen3.8-27b",
    "@cf/deepseek-ai/deepseek-v4.1-flash-1214",
    "@cf/thinkingmachines/inkling-2-small",
    _model_param("@cf/google/gemma-4-26b-a4b-it"),
]

# Focused models for endpoint-format parity tests. Keep this small so adding
# OpenAI-compatible coverage does not double the full integration matrix.
OPENAI_COMPAT_MODELS = [
    "@cf/qwen/qwen3.8-27b",
]


# Pydantic schema for structured output
class Entity(BaseModel):
    """An entity mentioned in the announcement."""

    name: str = Field(description="Name of the entity")
    ticker: Optional[str] = Field(
        default=None, description="Stock ticker if applicable"
    )
    role: str = Field(description="Role of the entity in the announcement")


class Announcement(BaseModel):
    """A single announcement extracted from text."""

    type: str = Field(
        description="Type of announcement: partnership, investment, regulatory, milestone, event, m&a, none"
    )
    context: str = Field(description="Brief context of the announcement")
    entities: List[Entity] = Field(
        default_factory=list, description="Entities involved"
    )


class Data(BaseModel):
    """Extracted announcements from a press release."""

    announcements: List[Announcement] = Field(default_factory=list)


class ImageExtraction(BaseModel):
    """Fields extracted from a labeled test image."""

    ticker: str = Field(description="Ticker symbol shown in the image")
    timeframe: str = Field(description="Timeframe shown in the image")
    date: str = Field(description="Date shown in the image")


# Tool for tool calling tests
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"The weather in {city} is sunny and 72°F"


@tool
def get_stock_price(ticker: str) -> str:
    """Get the current stock price for a ticker symbol."""
    return f"The stock price of {ticker} is $150.25"


# Test fixtures
@pytest.fixture
def ai_gateway():
    return os.environ.get("AI_GATEWAY", None)


@pytest.fixture
def gateway_domain_kwargs(api_token):
    """Send calls through an AI Gateway custom domain, without an account ID."""
    domain = os.environ.get("AI_GATEWAY_DOMAIN")
    gateway_token = os.environ.get("AI_GATEWAY_DOMAIN_TOKEN")
    if not domain or not gateway_token:
        pytest.skip("AI_GATEWAY_DOMAIN and AI_GATEWAY_DOMAIN_TOKEN not set")
    return {
        "gateway_domain": domain,
        "gateway_token": gateway_token,
        "api_token": api_token,
        "account_id": "",
    }


def create_llm(
    model: str,
    account_id: str,
    api_token: str,
    ai_gateway: Optional[str] = None,
    endpoint_format: str = "workers_ai",
    **kwargs,
):
    """Create a ChatCloudflareWorkersAI instance."""
    return ChatCloudflareWorkersAI(
        account_id=account_id,
        api_token=api_token,
        model=model,
        temperature=0.0,
        ai_gateway=ai_gateway,
        endpoint_format=endpoint_format,
        **kwargs,
    )


def get_text_content(content):
    """Extract text from content that may be a string or list of content blocks.

    When reasoning models return content blocks, this extracts only the text
    blocks and joins them. For plain string content, returns as-is.
    """
    if isinstance(content, list):
        text_parts = [
            b["text"]
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return " ".join(text_parts)
    return content or ""


def extract_reasoning(content) -> str:
    """Return the first thinking block's text, or '' when there is none."""
    if isinstance(content, list):
        blocks = [
            b for b in content if isinstance(b, dict) and b.get("type") == "thinking"
        ]
        if blocks:
            return blocks[0]["thinking"]
    return ""


class TestStructuredOutput:
    """Test structured output across Workers AI models."""

    SAMPLE_TEXT = PRESS_RELEASE_TEXTS[0]

    @pytest.mark.parametrize("model", MODELS)
    def test_structured_output_invoke(self, model, account_id, api_token, ai_gateway):
        """Test structured output with invoke()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        structured_llm = llm.with_structured_output(Data)

        result = structured_llm.invoke(
            f"Extract announcements from this text:\n\n{self.SAMPLE_TEXT}"
        )

        print(f"\n[{model}] Structured Output (invoke):")
        print(f"  Result type: {type(result)}")
        print(f"  Result: {result}")

        assert result is not None, f"Result is None for {model}"
        assert isinstance(result, (dict, Data)), (
            f"Unexpected type {type(result)} for {model}"
        )

        # Check structure
        if isinstance(result, dict):
            assert "announcements" in result, f"Missing 'announcements' key for {model}"
        else:
            assert hasattr(result, "announcements"), (
                f"Missing 'announcements' attr for {model}"
            )

    @pytest.mark.parametrize("model", MODELS)
    def test_structured_output_batch(self, model, account_id, api_token, ai_gateway):
        """Test structured output with batch()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        structured_llm = llm.with_structured_output(Data)

        texts = [
            f"Extract announcements from this text:\n\n{text}"
            for text in PRESS_RELEASE_TEXTS
        ]

        results = structured_llm.batch(texts, config={"max_concurrency": 2})

        print(f"\n[{model}] Structured Output (batch):")
        for i, result in enumerate(results):
            print(f"  Result {i} type: {type(result)}")
            print(f"  Result {i}: {result}")

        assert len(results) == 2, f"Expected 2 results, got {len(results)} for {model}"

        for i, result in enumerate(results):
            assert result is not None, f"Result {i} is None for {model}"

    @pytest.mark.parametrize("model", JSON_SCHEMA_MODELS)
    def test_structured_output_json_schema_method_invoke(
        self, model, account_id, api_token, ai_gateway
    ):
        """method='json_schema' should work for models that support json_object mode."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        structured_llm = llm.with_structured_output(Data, method="json_schema")

        result = structured_llm.invoke(
            f"Extract announcements from this text:\n\n{self.SAMPLE_TEXT}"
        )

        print(f"\n[{model}] Structured Output json_schema (invoke):")
        print(f"  Result type: {type(result)}")
        print(f"  Result: {result}")

        assert result is not None, f"Result is None for {model}"
        assert isinstance(result, (dict, Data)), (
            f"Unexpected type {type(result)} for {model}"
        )

        if isinstance(result, dict):
            assert "announcements" in result, f"Missing 'announcements' key for {model}"
        else:
            assert hasattr(result, "announcements"), (
                f"Missing 'announcements' attr for {model}"
            )


class TestToolCalling:
    """Test tool calling across Workers AI models."""

    @pytest.mark.parametrize("model", MODELS)
    def test_tool_calling_invoke(self, model, account_id, api_token, ai_gateway):
        """Test tool calling with invoke()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        llm_with_tools = llm.bind_tools([get_weather, get_stock_price])

        result = llm_with_tools.invoke("What's the weather in San Francisco?")

        print(f"\n[{model}] Tool Calling (invoke):")
        print(f"  Result type: {type(result)}")
        print(f"  Content: {result.content}")
        print(f"  Tool calls: {result.tool_calls}")

        # Model should either call the tool or respond with content
        assert result is not None, f"Result is None for {model}"

        # Check if tool was called
        if result.tool_calls:
            assert len(result.tool_calls) > 0, f"Empty tool_calls for {model}"
            tool_call = result.tool_calls[0]
            assert "name" in tool_call, f"Missing 'name' in tool_call for {model}"
            assert tool_call["name"] == "get_weather", f"Wrong tool called for {model}"
            assert "args" in tool_call, f"Missing 'args' in tool_call for {model}"
            print(f"  Tool call successful: {tool_call}")
        else:
            print(
                f"  No tool call made, content: {get_text_content(result.content)[:200] if result.content else 'empty'}"
            )

    @pytest.mark.parametrize("model", MODELS)
    def test_tool_calling_multi_turn(self, model, account_id, api_token, ai_gateway):
        """Test multi-turn tool calling conversation.

        This tests the full flow:
        1. User asks a question
        2. Model responds with a tool call
        3. We execute the tool and send the result back
        4. Model responds with final answer

        This exercises the is_llama_model logic in _create_message_dicts()
        which formats tool call history when sending back to the API.
        """
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        from langchain_core.messages import HumanMessage, ToolMessage

        llm = create_llm(model, account_id, api_token, ai_gateway)
        llm_with_tools = llm.bind_tools([get_weather, get_stock_price])

        # Step 1: Initial user message
        messages = [HumanMessage(content="What's the weather in San Francisco?")]

        # Step 2: Get model response (should be a tool call)
        response1 = llm_with_tools.invoke(messages)

        print(f"\n[{model}] Multi-turn Tool Calling:")
        print("  Step 1 - Initial response:")
        print(
            f"    Content: {get_text_content(response1.content)[:100] if response1.content else 'empty'}"
        )
        print(f"    Tool calls: {response1.tool_calls}")

        assert response1 is not None, f"Response 1 is None for {model}"

        if not response1.tool_calls:
            print("  WARN: No tool call made, skipping multi-turn test")
            return

        # Step 3: Execute the tool and add messages to history
        tool_call = response1.tool_calls[0]
        tool_result = get_weather.invoke(tool_call["args"])

        messages.append(response1)  # Add AI message with tool call
        messages.append(
            ToolMessage(
                content=tool_result,
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
            )
        )

        print("  Step 2 - Tool executed:")
        print(f"    Tool: {tool_call['name']}")
        print(f"    Args: {tool_call['args']}")
        print(f"    Result: {tool_result}")

        # Step 4: Get final response from model
        response2 = llm_with_tools.invoke(messages)

        print("  Step 3 - Final response:")
        print(
            f"    Content: {get_text_content(response2.content)[:200] if response2.content else 'empty'}"
        )
        print(f"    Tool calls: {response2.tool_calls}")

        assert response2 is not None, f"Response 2 is None for {model}"
        # Final response should have content (not another tool call)
        assert response2.content, f"Final response has no content for {model}"
        print("  Status: PASS")

    @pytest.mark.parametrize("model", MODELS)
    def test_tool_calling_batch(self, model, account_id, api_token, ai_gateway):
        """Test tool calling with batch()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        llm_with_tools = llm.bind_tools([get_weather, get_stock_price])

        queries = [
            "What's the weather in New York?",
            "What's the stock price of AAPL?",
        ]

        results = llm_with_tools.batch(queries, config={"max_concurrency": 2})

        print(f"\n[{model}] Tool Calling (batch):")
        for i, result in enumerate(results):
            print(f"  Result {i}:")
            print(
                f"    Content: {get_text_content(result.content)[:100] if result.content else 'empty'}..."
            )
            print(f"    Tool calls: {result.tool_calls}")

        assert len(results) == 2, f"Expected 2 results, got {len(results)} for {model}"

        for i, result in enumerate(results):
            assert result is not None, f"Result {i} is None for {model}"


class TestCreateAgent:
    """Test create_agent pattern across Workers AI models."""

    SYSTEM_PROMPT = """You are a press release analyst. Extract announcements from the given text.
    Classify each announcement as one of: partnership, investment, regulatory, milestone, event, m&a, none.
    Return the results in the structured format."""

    @pytest.mark.skipif(
        not CREATE_AGENT_AVAILABLE, reason="langchain.agents.create_agent not available"
    )
    @pytest.mark.parametrize("model", MODELS)
    def test_create_agent_structured_output_invoke(
        self, model, account_id, api_token, ai_gateway
    ):
        """Test create_agent with structured output using invoke()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)

        agent = create_agent(
            model=llm,
            response_format=Data,
            system_prompt=self.SYSTEM_PROMPT,
            tools=[],
        )

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Text: Acme Corp announced a partnership with TechGiant Inc.",
                    }
                ]
            }
        )

        print(f"\n[{model}] create_agent Structured Output (invoke):")
        print(f"  Result: {result}")

        assert result is not None, f"Result is None for {model}"

    @pytest.mark.skipif(
        not CREATE_AGENT_AVAILABLE, reason="langchain.agents.create_agent not available"
    )
    @pytest.mark.parametrize("model", MODELS)
    def test_create_agent_structured_output_batch(
        self, model, account_id, api_token, ai_gateway
    ):
        """Test create_agent with structured output using batch()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)

        agent = create_agent(
            model=llm,
            response_format=Data,
            system_prompt=self.SYSTEM_PROMPT,
            tools=[],
        )

        batch_inputs = [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Text: Acme Corp announced a partnership with TechGiant Inc.",
                    }
                ]
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Text: Apple reported record Q4 earnings.",
                    }
                ]
            },
        ]

        results = agent.batch(batch_inputs, config={"max_concurrency": 2})

        print(f"\n[{model}] create_agent Structured Output (batch):")
        for i, r in enumerate(results):
            print(f"  Result {i}: {r}")

        assert len(results) == 2, f"Expected 2 results, got {len(results)} for {model}"
        for i, result in enumerate(results):
            assert result is not None, f"Result {i} is None for {model}"

    @pytest.mark.skipif(
        not CREATE_AGENT_AVAILABLE, reason="langchain.agents.create_agent not available"
    )
    @pytest.mark.parametrize("model", MODELS)
    def test_create_agent_tools_invoke(self, model, account_id, api_token, ai_gateway):
        """Test create_agent with tools using invoke()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)

        agent = create_agent(
            model=llm,
            tools=[get_weather, get_stock_price],
        )

        result = agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": "What's the weather in San Francisco?"}
                ]
            }
        )

        print(f"\n[{model}] create_agent Tools (invoke):")
        print(f"  Result: {result}")

        assert result is not None, f"Result is None for {model}"

    @pytest.mark.skipif(
        not CREATE_AGENT_AVAILABLE, reason="langchain.agents.create_agent not available"
    )
    @pytest.mark.parametrize("model", MODELS)
    def test_create_agent_tools_batch(self, model, account_id, api_token, ai_gateway):
        """Test create_agent with tools using batch()."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)

        agent = create_agent(
            model=llm,
            tools=[get_weather, get_stock_price],
        )

        batch_inputs = [
            {"messages": [{"role": "user", "content": "What's the weather in NYC?"}]},
            {
                "messages": [
                    {"role": "user", "content": "What's the stock price of MSFT?"}
                ]
            },
        ]

        results = agent.batch(batch_inputs, config={"max_concurrency": 2})

        print(f"\n[{model}] create_agent Tools (batch):")
        for i, r in enumerate(results):
            print(f"  Result {i}: {r}")

        assert len(results) == 2, f"Expected 2 results, got {len(results)} for {model}"
        for i, result in enumerate(results):
            assert result is not None, f"Result {i} is None for {model}"


# MARK: - ToolStrategy JSON Schema Tests


class TestToolStrategyJsonSchema:
    """Test create_agent with ToolStrategy using a JSON schema dict via REST API."""

    SYSTEM_PROMPT = (
        "You are a press release analyst. Extract announcements from the "
        "given text. Classify each announcement as one of: partnership, "
        "investment, regulatory, milestone, event, m&a, none. "
        "Return the results in the structured format."
    )

    @pytest.mark.skipif(
        not CREATE_AGENT_AVAILABLE,
        reason="langchain.agents.create_agent not available",
    )
    @pytest.mark.parametrize("model", MODELS)
    def test_tool_strategy_json_schema_invoke(
        self, model, account_id, api_token, ai_gateway
    ):
        """Test create_agent with ToolStrategy(json_schema_dict) via REST API."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)

        # Use JSON schema dict instead of Pydantic model
        json_schema = Data.model_json_schema()

        agent = create_agent(
            model=llm,
            response_format=ToolStrategy(json_schema),
            system_prompt=self.SYSTEM_PROMPT,
            tools=[],
        )

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Text: Acme Corp announced a "
                            "partnership with TechGiant Inc."
                        ),
                    }
                ]
            }
        )

        print(f"\n[{model}] ToolStrategy JSON Schema (invoke):")
        print(f"  Result: {result}")

        assert result is not None, f"Result is None for {model}"
        # ToolStrategy with json_schema kind returns raw dict
        if isinstance(result, dict):
            structured = result.get("structured_response", result)
            assert structured is not None


# MARK: - Native Pydantic Structured Output


class TestNativePydanticStructuredOutput:
    """Supported Pydantic schemas through existing sync and async REST calls."""

    @pytest.mark.parametrize("case_name", NATIVE_STRUCTURED_CASES)
    @pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
    async def test_native_structured(
        self, case_name, asynchronous, account_id, api_token
    ):
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        case = NATIVE_STRUCTURED_CASES[case_name]
        extraction = CloudflareWorkersAIExtractionModel(
            account_id=account_id, api_token=api_token, ai_gateway=None
        )
        decision = CloudflareWorkersAIDecisionModel(
            account_id=account_id, api_token=api_token, ai_gateway=None
        )
        if case_name == "decision":
            structured = decision.with_structured_output(
                case["schema"], include_raw=True
            )
        else:
            structured = extraction.with_structured_output(
                case["schema"],
                decision_model=decision if case_name == "mixed" else None,
                include_raw=True,
            )
        result = (
            await structured.ainvoke(case["state"])
            if asynchronous
            else structured.invoke(case["state"])
        )
        assert isinstance(result["parsed"], case["schema"]), result
        assert_native_structured_result(
            {**result, "parsed": result["parsed"].model_dump(mode="json")}, case
        )


# MARK: - Combined System One Tests


class TestSystemOneStructuredOutput:
    """The same nested announcement result using Clairic and Clef together."""

    @pytest.mark.parametrize("case", PRESS_RELEASE_EXAMPLES)
    async def test_extract_announcements(self, case, account_id, api_token):
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        example = PRESS_RELEASE_EXAMPLES[case]
        result = await extract_announcements(
            text=example["text"],
            extraction_model=CloudflareWorkersAIExtractionModel(
                account_id=account_id, api_token=api_token, ai_gateway=None
            ),
            decision_model=CloudflareWorkersAIDecisionModel(
                account_id=account_id, api_token=api_token, ai_gateway=None
            ),
        )
        assert_system_one_result(result, example)


# MARK: - Extraction Model Tests


class TestExtractionModels:
    """Clairic extracts typed values and source spans through sync/async REST."""

    @pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
    async def test_extract(self, account_id, api_token, extraction_case, asynchronous):
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        payload, expected = extraction_case
        model = CloudflareWorkersAIExtractionModel(
            account_id=account_id, api_token=api_token, ai_gateway=None
        )
        if asynchronous:
            result = await model.aextract(**payload)
        else:
            result = model.extract(**payload)
        assert_extraction_result(result, payload, expected)


# MARK: - Decision Model Tests


class TestDecisionModels:
    """Clef decisions, including Omni audio/video, through sync and async REST.

    reject_if_busy is covered by the Worker binding tests: Clef's REST
    validator rejects options.rejectIfBusy, so the adapter refuses it there.
    """

    @pytest.mark.parametrize("model", DECISION_MODELS)
    def test_evaluate(
        self,
        model,
        account_id,
        api_token,
        decision_request,
        decision_expected,
    ):
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        decision_model = CloudflareWorkersAIDecisionModel(
            model_name=model,
            account_id=account_id,
            api_token=api_token,
            ai_gateway=None,
        )
        result = decision_model.evaluate(**decision_request)
        assert_decision_result(result, model, decision_request, decision_expected)

    @pytest.mark.parametrize("model", DECISION_MODELS)
    async def test_aevaluate(
        self,
        model,
        account_id,
        api_token,
        decision_request,
        decision_expected,
    ):
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        decision_model = CloudflareWorkersAIDecisionModel(
            model_name=model,
            account_id=account_id,
            api_token=api_token,
            ai_gateway=None,
        )
        result = await decision_model.aevaluate(**decision_request)
        assert_decision_result(result, model, decision_request, decision_expected)


# MARK: - Embedding Tests


@pytest.mark.parametrize(
    "model,dimensions,expected_dimensions,query,documents", EMBEDDING_CASES
)
class TestEmbeddings:
    """Test CloudflareWorkersAIEmbeddings via REST API."""

    def _embeddings(self, account_id, api_token, model, dimensions):
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        return CloudflareWorkersAIEmbeddings(
            account_id=account_id,
            api_token=api_token,
            model_name=model,
            dimensions=dimensions,
        )

    def test_embed_query_and_documents(
        self,
        account_id,
        api_token,
        model,
        dimensions,
        expected_dimensions,
        query,
        documents,
    ):
        embeddings = self._embeddings(account_id, api_token, model, dimensions)

        assert_embeddings(
            embeddings.embed_query(query),
            embeddings.embed_documents(documents),
            expected_dimensions,
            documents,
        )

    @pytest.mark.asyncio
    async def test_aembed_query_and_documents(
        self,
        account_id,
        api_token,
        model,
        dimensions,
        expected_dimensions,
        query,
        documents,
    ):
        embeddings = self._embeddings(account_id, api_token, model, dimensions)

        assert_embeddings(
            await embeddings.aembed_query(query),
            await embeddings.aembed_documents(documents),
            expected_dimensions,
            documents,
        )


# MARK: - Reranker Tests


class TestReranker:
    """Test CloudflareWorkersAIReranker via REST API."""

    def test_rerank_basic(self, account_id, api_token):
        """Test reranker returns ranked results with scores."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        reranker = CloudflareWorkersAIReranker(
            model_name="@cf/baai/bge-reranker-base",
            account_id=account_id,
            api_token=api_token,
        )

        results = reranker.rerank(
            query="What is the capital of France?",
            documents=[
                "Paris is the capital and largest city of France.",
                "Berlin is the capital of Germany.",
                "The Eiffel Tower is located in Paris, France.",
                "London is the capital of the United Kingdom.",
            ],
            top_k=3,
        )

        assert len(results) > 0, "Reranker returned no results"
        assert len(results) <= 3
        # Results should have index and score
        for r in results:
            assert hasattr(r, "index")
            assert hasattr(r, "score")
            assert r.score >= 0.0

    @pytest.mark.asyncio
    async def test_arerank_basic(self, account_id, api_token):
        """Test async reranker returns ranked results with scores."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        reranker = CloudflareWorkersAIReranker(
            model_name="@cf/baai/bge-reranker-base",
            account_id=account_id,
            api_token=api_token,
        )

        results = await reranker.arerank(
            query="What is the capital of France?",
            documents=[
                "Paris is the capital and largest city of France.",
                "Berlin is the capital of Germany.",
                "The Eiffel Tower is located in Paris, France.",
                "London is the capital of the United Kingdom.",
            ],
            top_k=3,
        )

        assert len(results) > 0, "Reranker returned no results"
        assert len(results) <= 3
        for r in results:
            assert hasattr(r, "index")
            assert hasattr(r, "score")
            assert r.score >= 0.0


# MARK: - Basic Invoke Tests


class TestBasicInvoke:
    """Test basic invoke/batch across Workers AI models."""

    @pytest.mark.parametrize("model", MODELS)
    def test_basic_invoke(self, model, account_id, api_token, ai_gateway):
        """Test basic invoke returns content."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)

        result = llm.invoke("Say 'Hello World' and nothing else.")

        print(f"\n[{model}] Basic Invoke:")
        print(f"  Content: {result.content}")

        assert result is not None, f"Result is None for {model}"
        assert result.content, f"Empty content for {model}"
        text = get_text_content(result.content)
        assert "hello" in text.lower(), f"Unexpected response for {model}"

    @pytest.mark.parametrize("model", MODELS)
    def test_basic_batch(self, model, account_id, api_token, ai_gateway):
        """Test basic batch returns content."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)

        queries = [
            "Say 'Hello' and nothing else.",
            "Say 'World' and nothing else.",
        ]

        results = llm.batch(queries, config={"max_concurrency": 2})

        print(f"\n[{model}] Basic Batch:")
        for i, result in enumerate(results):
            print(f"  Result {i}: {result.content}")

        assert len(results) == 2, f"Expected 2 results, got {len(results)} for {model}"

        for i, result in enumerate(results):
            assert result is not None, f"Result {i} is None for {model}"
            assert result.content, f"Empty content for result {i} for {model}"


# MARK: - GLM Sampling Param Passthrough Tests


# (model, param, value) combinations the GLM registry entries must now let
# through. Each one used to be silently popped before the request was sent.
GLM_PASSTHROUGH_PARAMS = [
    ("@cf/zai-org/glm-5.3", "top_k", 20),
    ("@cf/zai-org/glm-5.3", "repetition_penalty", 1.05),
]


class TestGlmSamplingParams:
    """Live coverage for the params GLM models actually accept.

    Each test both asserts the param survives request translation and
    confirms the live model accepts it, so a regression in either the
    registry or the model is caught.
    """

    @pytest.mark.parametrize(
        ("model", "param", "value"),
        GLM_PASSTHROUGH_PARAMS,
        ids=[f"{m}-{p}" for m, p, _ in GLM_PASSTHROUGH_PARAMS],
    )
    def test_sampling_param_reaches_model(
        self, model, param, value, account_id, api_token, ai_gateway
    ):
        """top_k / repetition_penalty should be sent and accepted."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway, **{param: value})

        translated = llm._translate_params_for_model(dict(llm._default_params))
        assert translated.get(param) == value, f"{param} stripped for {model}"

        result = llm.invoke("Say 'Hello World' and nothing else.")

        text = get_text_content(result.content)
        print(f"\n[{model}] {param}={value}: {text[:200]}")
        assert text.strip(), f"Empty content for {model} with {param}={value}"


# MARK: - Reasoning Content Tests


class TestReasoningContent:
    """Test reasoning_content extraction from models that support it."""

    REASONING_MODELS = [
        "@cf/qwen/qwen3.8-27b",
        "@cf/zai-org/glm-5.3",
        _model_param("@cf/openai/gpt-oss-120b"),
        _model_param("@cf/openai/gpt-oss-20b"),
        _model_param("@cf/google/gemma-4-26b-a4b-it"),
        "@cf/deepseek-ai/deepseek-v4.1-flash-1214",
        "@cf/thinkingmachines/inkling-2-small",
    ]

    @staticmethod
    def _extract_reasoning(result):
        """Extract reasoning from a result's content blocks."""
        return extract_reasoning(result.content)

    @pytest.mark.parametrize("model", REASONING_MODELS)
    def test_reasoning_content_sync(self, model, account_id, api_token, ai_gateway):
        """Test that reasoning_content appears as content blocks."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        result = llm.invoke("What is 25 * 37? Think step by step.")

        reasoning = self._extract_reasoning(result)

        print(f"\n[{model}] Reasoning Content (sync):")
        print(f"  Content: {str(result.content)[:200]}")
        print(f"  Reasoning: {reasoning[:200]}")
        print(f"  Content type: {type(result.content).__name__}")

        assert isinstance(result.content, list), (
            f"Expected list content blocks for {model}, got {type(result.content)}"
        )
        thinking_blocks = [
            b
            for b in result.content
            if isinstance(b, dict) and b.get("type") == "thinking"
        ]
        assert len(thinking_blocks) > 0, (
            f"Expected thinking block in content for {model}"
        )
        assert len(reasoning) > 0, f"Expected non-empty reasoning_content for {model}"

    @pytest.mark.parametrize("model", REASONING_MODELS)
    @pytest.mark.asyncio
    async def test_reasoning_content_async(
        self, model, account_id, api_token, ai_gateway
    ):
        """Test that reasoning_content appears as content blocks (async)."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        result = await llm.ainvoke("What is 25 * 37? Think step by step.")

        reasoning = self._extract_reasoning(result)

        print(f"\n[{model}] Reasoning Content (async):")
        print(f"  Content: {str(result.content)[:200]}")
        print(f"  Reasoning: {reasoning[:200]}")
        print(f"  Content type: {type(result.content).__name__}")

        assert isinstance(result.content, list), (
            f"Expected list content blocks for {model}, got {type(result.content)}"
        )
        thinking_blocks = [
            b
            for b in result.content
            if isinstance(b, dict) and b.get("type") == "thinking"
        ]
        assert len(thinking_blocks) > 0, (
            f"Expected thinking block in content for {model}"
        )
        assert len(reasoning) > 0, f"Expected non-empty reasoning_content for {model}"

    @pytest.mark.parametrize("model", REASONING_MODELS)
    def test_reasoning_content_with_tool_calls(
        self, model, account_id, api_token, ai_gateway
    ):
        """Test that reasoning_content is preserved when tool calls are also present."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        llm_with_tools = llm.bind_tools([get_weather])

        result = llm_with_tools.invoke("What's the weather in San Francisco?")

        print(f"\n[{model}] Reasoning + Tool Calls:")
        print(f"  Content type: {type(result.content).__name__}")
        print(f"  Content: {str(result.content)[:200]}")
        print(f"  Tool calls: {result.tool_calls}")

        assert result is not None, f"Result is None for {model}"

        # If the model made a tool call AND has reasoning, both should be present
        if result.tool_calls and isinstance(result.content, list):
            thinking_blocks = [
                b
                for b in result.content
                if isinstance(b, dict) and b.get("type") == "thinking"
            ]
            assert len(thinking_blocks) > 0, (
                f"Expected thinking block alongside tool_calls for {model}"
            )
            assert len(thinking_blocks[0]["thinking"]) > 0, (
                f"Expected non-empty reasoning for {model}"
            )
            print(f"  Reasoning: {thinking_blocks[0]['thinking'][:200]}")
            print("  Status: PASS - reasoning preserved with tool calls")
        elif result.tool_calls:
            # Tool call made but no reasoning - content should be empty string
            print("  Status: WARN - tool call without reasoning content")
        else:
            print("  Status: WARN - no tool call made")

    def test_no_reasoning_content_for_mistral(self, account_id, api_token, ai_gateway):
        """Test that Mistral content is a plain string, not content blocks."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(
            "@cf/mistralai/mistral-small-3.1-24b-instruct",
            account_id,
            api_token,
            ai_gateway,
        )
        result = llm.invoke("Say hello.")

        print("\n[mistral] Reasoning Content check:")
        print(f"  Content type: {type(result.content).__name__}")

        assert isinstance(result.content, str), (
            "Mistral should return plain string content, not content blocks"
        )


# MARK: - Voice Agent Tests


class TestVoiceAgent:
    """PhoneLLM as the text model of a voice agent, over REST."""

    def test_streaming(self, account_id, api_token, ai_gateway):
        """Voice agents speak while the reply streams, so it must not buffer."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        llm = create_llm(VOICE_MODEL, account_id, api_token, ai_gateway)
        start = time.perf_counter()
        first_text = None
        chunks = []
        for chunk in llm.stream(
            [("system", VOICE_PROMPT), ("human", "Why is the sky blue?")]
        ):
            if chunk.text:
                first_text = first_text or time.perf_counter() - start
                chunks.append(chunk.text)
        print(f"\n[{VOICE_MODEL}] first text {first_text:.2f}s: {''.join(chunks)}")
        assert len(chunks) > 1
        assert "think>" not in "".join(chunks)

    async def test_voice_turn(self, account_id, api_token, ai_gateway):
        """Recorded question in, spoken answer out, checked by transcribing it."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")
        async with httpx.AsyncClient(
            base_url=f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/",
            headers={"Authorization": f"Bearer {api_token}"},
            timeout=60,
        ) as client:

            async def run_audio(model, payload):
                response = await client.post(model, json=payload)
                response.raise_for_status()
                return response.content

            async def run_json(model, payload):
                response = await client.post(model, json=payload)
                response.raise_for_status()
                return response.json()["result"]

            result = await run_voice_turn(
                audio_base64=WEATHER_QUESTION_BASE64,
                llm=create_llm(VOICE_MODEL, account_id, api_token, ai_gateway),
                run_json=run_json,
                run_audio=run_audio,
            )
            assert_voice_result(result)
            heard = await run_json(
                SPEECH_TO_TEXT_MODEL, {"audio": result["audio_base64"]}
            )
        print(f"\n[{VOICE_MODEL}] {result['seconds']} spoken: {heard['text']}")
        assert_spoken_weather(heard["text"])


# MARK: - Multi-Modal Tests


class TestMultiModal:
    """Test multi-modal image input across Workers AI models via REST API.

    Discovery test: Which Workers AI models accept image content blocks
    when invoked via the native Workers AI REST API (/ai/run)?
    """

    @pytest.mark.parametrize("model", MODELS)
    def test_image_base64(self, model, account_id, api_token, ai_gateway):
        """Test image input via base64-encoded PNG."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        image_b64 = create_test_image_base64()

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Describe this image in one sentence. What color is it?",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_b64}",
                    },
                },
            ]
        )

        try:
            result = llm.invoke([message])
            text = get_text_content(result.content)

            print(f"\n[{model}] Multi-Modal Image (base64):")
            print("  Status: PASS")
            print(f"  Response: {text[:200]}")

            assert len(text) > 0, f"Expected non-empty response from {model}"
        except Exception as e:
            error_msg = str(e)
            print(f"\n[{model}] Multi-Modal Image (base64):")
            print("  Status: FAIL")
            print(f"  Error: {error_msg[:200]}")

            # Skip rather than fail — this is a discovery test
            pytest.skip(
                f"Model {model} does not support multi-modal: {error_msg[:100]}"
            )


# MARK: - Vision Model Regression Tests


class TestVisionModels:
    """Regression tests for confirmed vision-capable models.

    Unlike TestMultiModal (which skips failures), these tests assert that
    VISION_MODELS must successfully process image input. A failure here means
    vision support regressed for a model we know should work.
    """

    @pytest.mark.parametrize("model", VISION_MODELS)
    def test_vision_invoke(self, model, account_id, api_token, ai_gateway):
        """Vision models must return a non-empty response for image input."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(model, account_id, api_token, ai_gateway)
        image_b64 = create_test_image_base64()

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": "Describe this image in one sentence. What color is it?",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ]
        )

        result = llm.invoke([message])
        text = get_text_content(result.content)

        print(f"\n[{model}] Vision invoke:")
        print(f"  Response: {text[:200]}")

        assert len(text) > 0, f"Expected non-empty vision response from {model}"


# MARK: - OpenAI-Compatible Endpoint Tests


class TestOpenAICompatibleEndpoint:
    """Focused coverage for endpoint_format='openai_compatible'."""

    @pytest.mark.parametrize("model", OPENAI_COMPAT_MODELS)
    @pytest.mark.parametrize("endpoint_format", ["workers_ai", "openai_compatible"])
    def test_basic_invoke_endpoint_formats(
        self, model, endpoint_format, account_id, api_token, ai_gateway
    ):
        """Basic text invoke should work through both REST endpoint formats."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(
            model,
            account_id,
            api_token,
            ai_gateway,
            endpoint_format=endpoint_format,
        )
        result = llm.invoke("Say hello in exactly one word.")
        text = get_text_content(result.content)

        print(f"\n[{model}] endpoint_format={endpoint_format}:")
        print(f"  Response: {text[:200]}")

        assert len(text) > 0, (
            f"Expected non-empty response from {model} via {endpoint_format}"
        )

    def test_openai_compatible_structured_vision_extracts_labeled_fields(
        self, account_id, api_token, ai_gateway
    ):
        """OpenAI-compatible mode should extract structured fields from image text."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        model = "@cf/qwen/qwen3.8-27b"
        llm = create_llm(
            model,
            account_id,
            api_token,
            ai_gateway,
            endpoint_format="openai_compatible",
        )
        structured_llm = llm.with_structured_output(
            ImageExtraction,
            method="json_schema",
        )
        image_b64 = create_labeled_test_image_base64()
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Extract the ticker, timeframe, and date from this image."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ]
        )

        result = structured_llm.invoke([message])

        print("\n[openai_compatible] Structured vision extraction:")
        print(f"  Result: {result}")

        assert isinstance(result, ImageExtraction)
        assert result.ticker == "ACME"
        assert result.timeframe == "Q4"
        assert result.date == "2026-06-21"


if __name__ == "__main__":
    # Run with: python -m pytest test_workersai_models.py -v -s
    # Or directly: python test_workersai_models.py

    import sys

    # Check for env vars
    account_id = os.environ.get("CF_ACCOUNT_ID")
    api_token = os.environ.get("CF_AI_API_TOKEN")
    ai_gateway = os.environ.get("AI_GATEWAY")

    if not account_id or not api_token:
        print("Please set CF_ACCOUNT_ID and CF_AI_API_TOKEN environment variables")
        sys.exit(1)

    print("=" * 60)
    print("Testing Cloudflare Workers AI Models")
    print("=" * 60)

    for model in MODELS:
        print(f"\n{'=' * 60}")
        print(f"Model: {model}")
        print("=" * 60)

        llm = create_llm(model, account_id, api_token, ai_gateway)

        # Test 1: Basic invoke
        print("\n[Test 1] Basic Invoke:")
        try:
            result = llm.invoke("Say 'Hello World' and nothing else.")
            print(
                f"  Content: {get_text_content(result.content)[:200] if result.content else 'EMPTY'}"
            )
            print(
                "  Status: PASS" if result.content else "  Status: FAIL - empty content"
            )
        except Exception as e:
            print(f"  Status: FAIL - {e}")

        # Test 2: Structured output invoke
        print("\n[Test 2] Structured Output (invoke):")
        try:
            structured_llm = llm.with_structured_output(Data)
            result = structured_llm.invoke(
                "Extract announcements: Acme Corp announced a partnership with TechGiant Inc."
            )
            print(f"  Result: {result}")
            print(f"  Type: {type(result)}")
            print("  Status: PASS" if result else "  Status: FAIL - None result")
        except Exception as e:
            print(f"  Status: FAIL - {e}")

        # Test 3: Structured output batch
        print("\n[Test 3] Structured Output (batch):")
        try:
            structured_llm = llm.with_structured_output(Data)
            results = structured_llm.batch(
                [
                    "Extract announcements: Acme Corp announced a partnership.",
                    "Extract announcements: Apple reported record earnings.",
                ],
                config={"max_concurrency": 2},
            )
            print(f"  Results count: {len(results)}")
            for i, r in enumerate(results):
                print(f"  Result {i}: {r}")
            all_valid = all(r is not None for r in results)
            print(
                "  Status: PASS" if all_valid else "  Status: FAIL - some None results"
            )
        except Exception as e:
            print(f"  Status: FAIL - {e}")

        # Test 4: Tool calling invoke
        print("\n[Test 4] Tool Calling (invoke):")
        try:
            llm_with_tools = llm.bind_tools([get_weather, get_stock_price])
            result = llm_with_tools.invoke("What's the weather in San Francisco?")
            print(
                f"  Content: {get_text_content(result.content)[:100] if result.content else 'empty'}..."
            )
            print(f"  Tool calls: {result.tool_calls}")
            has_tool_call = len(result.tool_calls) > 0 if result.tool_calls else False
            print(
                "  Status: PASS (tool called)"
                if has_tool_call
                else "  Status: WARN - no tool call"
            )
        except Exception as e:
            print(f"  Status: FAIL - {e}")

        # Test 5: Tool calling batch
        print("\n[Test 5] Tool Calling (batch):")
        try:
            llm_with_tools = llm.bind_tools([get_weather, get_stock_price])
            results = llm_with_tools.batch(
                [
                    "What's the weather in NYC?",
                    "What's the stock price of MSFT?",
                ],
                config={"max_concurrency": 2},
            )
            print(f"  Results count: {len(results)}")
            for i, r in enumerate(results):
                print(f"  Result {i} tool_calls: {r.tool_calls}")
            print("  Status: PASS" if len(results) == 2 else "  Status: FAIL")
        except Exception as e:
            print(f"  Status: FAIL - {e}")

    # Test 6: create_agent with structured output (invoke)
    if CREATE_AGENT_AVAILABLE:
        print("\n[Test 6] create_agent with Structured Output (invoke):")
        try:
            system_prompt = """You are a press release analyst. Extract announcements from the given text.
            Classify each announcement as one of: partnership, investment, regulatory, milestone, event, m&a, none.
            Return the results in the structured format."""

            agent = create_agent(
                model=llm,
                response_format=Data,
                system_prompt=system_prompt,
                tools=[],
            )

            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Text: Acme Corp announced a partnership with TechGiant Inc.",
                        }
                    ]
                }
            )

            print(
                f"  Result keys: {result.keys() if isinstance(result, dict) else 'N/A'}"
            )
            if isinstance(result, dict) and "structured_response" in result:
                print(f"  Structured response: {result['structured_response']}")
                print("  Status: PASS")
            else:
                print(f"  Result: {result}")
                print("  Status: WARN - unexpected format")
        except Exception as e:
            print(f"  Status: FAIL - {e}")

        # Test 7: create_agent with structured output (batch)
        print("\n[Test 7] create_agent with Structured Output (batch):")
        try:
            system_prompt = """You are a press release analyst. Extract announcements from the given text.
            Classify each announcement as one of: partnership, investment, regulatory, milestone, event, m&a, none.
            Return the results in the structured format."""

            agent = create_agent(
                model=llm,
                response_format=Data,
                system_prompt=system_prompt,
                tools=[],
            )

            batch_inputs = [
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Text: Acme Corp announced a partnership with TechGiant Inc.",
                        }
                    ]
                },
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Text: Apple reported record Q4 earnings.",
                        }
                    ]
                },
            ]

            results = agent.batch(batch_inputs, config={"max_concurrency": 2})

            print(f"  Results count: {len(results)}")
            for i, r in enumerate(results):
                if isinstance(r, dict) and "structured_response" in r:
                    print(f"  Result {i}: {r['structured_response']}")
                else:
                    print(f"  Result {i}: {r}")
            all_valid = all(r is not None for r in results)
            print(
                "  Status: PASS" if all_valid else "  Status: FAIL - some None results"
            )
        except Exception as e:
            print(f"  Status: FAIL - {e}")

        # Test 8: create_agent with tools (invoke)
        print("\n[Test 8] create_agent with Tools (invoke):")
        try:
            agent = create_agent(
                model=llm,
                tools=[get_weather, get_stock_price],
            )

            result = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "What's the weather in San Francisco?",
                        }
                    ]
                }
            )

            print(
                f"  Result keys: {result.keys() if isinstance(result, dict) else 'N/A'}"
            )
            print(f"  Result: {result}")
            print("  Status: PASS")
        except Exception as e:
            print(f"  Status: FAIL - {e}")

        # Test 9: create_agent with tools (batch)
        print("\n[Test 9] create_agent with Tools (batch):")
        try:
            agent = create_agent(
                model=llm,
                tools=[get_weather, get_stock_price],
            )

            batch_inputs = [
                {
                    "messages": [
                        {"role": "user", "content": "What's the weather in NYC?"}
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "What's the stock price of MSFT?"}
                    ]
                },
            ]

            results = agent.batch(batch_inputs, config={"max_concurrency": 2})

            print(f"  Results count: {len(results)}")
            for i, r in enumerate(results):
                print(f"  Result {i}: {r}")
            print("  Status: PASS" if len(results) == 2 else "  Status: FAIL")
        except Exception as e:
            print(f"  Status: FAIL - {e}")
    else:
        print(
            "\n[Test 6-9] create_agent tests skipped - langchain.agents.create_agent not available"
        )

    print("\n" + "=" * 60)
    print("Tests Complete")
    print("=" * 60)


# MARK: - Session Affinity (Prompt Caching) Tests
class TestSessionAffinity:
    """Test prompt caching via x-session-affinity header.

    qwen3.8-27b supports prompt caching (it reports "per M cached input
    tokens" pricing).
    """

    @pytest.mark.parametrize("model", ["@cf/qwen/qwen3.8-27b"])
    def test_session_affinity_basic_invoke(self, model: str):
        """Verify that requests with session_id succeed and produce responses."""
        llm = ChatCloudflareWorkersAI(
            model=model,
            session_id="test-session-integration",
        )
        result = llm.invoke("Say hello in exactly 3 words.")
        text = get_text_content(result)
        assert text, f"Empty response from {model} with session_id"

    @pytest.mark.parametrize("model", ["@cf/qwen/qwen3.8-27b"])
    def test_session_affinity_cached_tokens(self, model: str):
        """Two calls with same session_id should succeed; cache hits are best-effort.

        Prompt caching depends on Cloudflare routing both requests to the same
        machine, which session affinity makes *likely* but not guaranteed.
        We verify the plumbing works and log cache metrics without asserting
        on cached_tokens, since it's infrastructure-dependent.
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        # Long system prompt to ensure enough tokens to cache
        system_prompt = "You are an expert assistant. " * 50
        msgs = [
            SystemMessage(content=system_prompt),
            HumanMessage(content="Say hi in 3 words."),
        ]

        session = f"test-cache-{uuid.uuid4().hex[:8]}"
        llm = ChatCloudflareWorkersAI(model=model, session_id=session)

        # First call primes the cache
        r1 = llm.invoke(msgs)
        assert get_text_content(r1), "First call produced empty response"
        usage1 = r1.response_metadata.get("token_usage", {})
        cached1 = usage1.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        print(f"  Call 1 cached_tokens: {cached1}")

        # Second call may hit the cache (best-effort)
        r2 = llm.invoke(msgs)
        assert get_text_content(r2), "Second call produced empty response"
        usage2 = r2.response_metadata.get("token_usage", {})
        cached2 = usage2.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        print(f"  Call 2 cached_tokens: {cached2}")
        # Cache hits are best-effort; log but don't assert
        if cached2 > 0:
            print(f"  Cache HIT: {cached2} tokens cached")
        else:
            print("  Cache MISS: caching is best-effort, not guaranteed")

    @pytest.mark.parametrize("model", ["@cf/qwen/qwen3.8-27b"])
    @pytest.mark.asyncio
    async def test_session_affinity_cached_tokens_async(self, model: str):
        """Async variant: two calls with same session_id should succeed."""
        from langchain_core.messages import HumanMessage, SystemMessage

        system_prompt = "You are an expert assistant. " * 50
        msgs = [
            SystemMessage(content=system_prompt),
            HumanMessage(content="Say hi in 3 words."),
        ]

        session = f"test-cache-async-{uuid.uuid4().hex[:8]}"
        llm = ChatCloudflareWorkersAI(model=model, session_id=session)

        r1 = await llm.ainvoke(msgs)
        assert get_text_content(r1), "First async call produced empty response"

        r2 = await llm.ainvoke(msgs)
        assert get_text_content(r2), "Second async call produced empty response"
        usage2 = r2.response_metadata.get("token_usage", {})
        cached2 = usage2.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        print(f"  Async call 2 cached_tokens: {cached2}")
        if cached2 > 0:
            print(f"  Async cache HIT: {cached2} tokens cached")
        else:
            print("  Async cache MISS: caching is best-effort, not guaranteed")


# MARK: - AI Gateway Request Handling Tests
@pytest.mark.skipif(
    not os.environ.get("AI_GATEWAY"),
    reason="AI_GATEWAY env var not set",
)
class TestAIGatewayHeaders:
    """Test AI Gateway timeout and retry headers.

    Requires AI_GATEWAY environment variable to be set.
    """

    def test_aig_timeout_invoke(self):
        """Request with AI Gateway timeout header should succeed."""
        llm = ChatCloudflareWorkersAI(
            model="@cf/qwen/qwen3.8-27b",
            ai_gateway=os.environ["AI_GATEWAY"],
            aig_request_timeout=30000,
        )
        result = llm.invoke("Say hello in one word.")
        text = get_text_content(result)
        assert text, "Empty response with aig_request_timeout"

    def test_aig_retries_invoke(self):
        """Request with AI Gateway retry headers should succeed."""
        llm = ChatCloudflareWorkersAI(
            model="@cf/qwen/qwen3.8-27b",
            ai_gateway=os.environ["AI_GATEWAY"],
            aig_max_attempts=2,
            aig_retry_delay=1000,
            aig_backoff="exponential",
        )
        result = llm.invoke("Say hello in one word.")
        text = get_text_content(result)
        assert text, "Empty response with aig retry headers"

    def test_aig_timeout_with_session_id(self):
        """AI Gateway headers and session_id should work together."""
        llm = ChatCloudflareWorkersAI(
            model="@cf/qwen/qwen3.8-27b",
            ai_gateway=os.environ["AI_GATEWAY"],
            session_id="test-aig-session",
            aig_request_timeout=30000,
        )
        result = llm.invoke("Say hello.")
        text = get_text_content(result)
        assert text, "Empty response with combined headers"


# MARK: - AI Gateway Auto Router Tests


AUTO_ROUTER_WORKERS_AI_MODELS = [
    "@cf/qwen/qwen3.8-27b",
    "@cf/deepseek-ai/deepseek-v4.1-flash-1214",
]


@pytest.fixture
def auto_router_llm(account_id, api_token, ai_gateway):
    if not account_id or not api_token or not ai_gateway:
        pytest.skip("Auto Router requires account, token, and AI_GATEWAY")
    return ChatCloudflareWorkersAI(
        model="cloudflare/auto",
        account_id=account_id,
        api_token=api_token,
        ai_gateway=ai_gateway,
        endpoint_format="openai_compatible",
        aig_allowed_models=AUTO_ROUTER_WORKERS_AI_MODELS,
    )


@pytest.mark.skipif(
    not os.environ.get("AI_GATEWAY"), reason="AI_GATEWAY env var not set"
)
def test_auto_router_workers_ai_metadata(auto_router_llm):
    """Auto Router selects an allowed Workers AI model on the production REST path."""
    message = auto_router_llm.invoke("Say hello briefly.")

    assert get_text_content(message.content).strip()
    assert message.response_metadata["model_name"] in AUTO_ROUTER_WORKERS_AI_MODELS
    gateway_metadata = message.response_metadata["ai_gateway"]
    assert message.response_metadata["requested_model"] == "cloudflare/auto"
    assert gateway_metadata["routing_reason"]
    assert gateway_metadata["routing_decision_id"]
    assert gateway_metadata["request_id"]


def test_auto_router_session_turn_headers(account_id, api_token, ai_gateway):
    """Auto Router accepts session and turn IDs on the production REST path."""
    if not account_id or not api_token or not ai_gateway:
        pytest.skip("Auto Router requires account, token, and AI_GATEWAY")
    session_id = f"test-auto-router-{uuid.uuid4().hex}"
    llm = ChatCloudflareWorkersAI(
        model="cloudflare/auto",
        account_id=account_id,
        api_token=api_token,
        ai_gateway=ai_gateway,
        endpoint_format="openai_compatible",
        aig_allowed_models=AUTO_ROUTER_WORKERS_AI_MODELS,
        aig_session_id=session_id,
        aig_turn_id=f"{session_id}-turn",
    )
    message = llm.invoke("Say hello briefly.")

    assert get_text_content(message.content).strip()
    assert message.response_metadata["model_name"] in AUTO_ROUTER_WORKERS_AI_MODELS
    assert message.response_metadata["ai_gateway"]["routing_reason"]


def test_auto_router_structured_output(auto_router_llm):
    """Structured output keeps using the production chat model and parser."""
    structured_llm = auto_router_llm.with_structured_output(Data)
    result = structured_llm.invoke(
        "Extract announcements from this text: Acme Corp announced a partnership with TechGiant Inc."
    )
    assert isinstance(result, Data)
    assert result.announcements


def test_auto_router_tool_calling(auto_router_llm):
    """Tool definitions and calls pass through the selected Workers AI model."""
    llm_with_tools = auto_router_llm.bind_tools([get_weather], tool_choice="required")
    message = llm_with_tools.invoke(
        "Use get_weather to check the weather in San Francisco."
    )
    assert message.tool_calls
    assert message.tool_calls[0]["name"] == "get_weather"
    assert message.response_metadata["model_name"] in AUTO_ROUTER_WORKERS_AI_MODELS


def test_auto_router_vision(account_id, api_token, ai_gateway):
    """An image request works when only a vision-capable candidate is allowed."""
    if not account_id or not api_token or not ai_gateway:
        pytest.skip("Auto Router requires account, token, and AI_GATEWAY")
    llm = ChatCloudflareWorkersAI(
        model="cloudflare/auto",
        account_id=account_id,
        api_token=api_token,
        ai_gateway=ai_gateway,
        endpoint_format="openai_compatible",
        aig_allowed_models=["@cf/qwen/qwen3.8-27b"],
    )
    image_b64 = create_test_image_base64()
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Describe this image briefly."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
            },
        ]
    )
    try:
        response = llm.invoke([message])
    except httpx.HTTPStatusError as exc:
        pytest.fail(f"Auto Router vision HTTP error: {exc.response.text}")
    assert get_text_content(response.content).strip()
    assert response.response_metadata["model_name"] == "@cf/qwen/qwen3.8-27b"


# MARK: - AI Gateway Dynamic Route Tests


def dynamic_route(env_var: str) -> Optional[str]:
    """Build a ``dynamic/<route>`` model string from a route-name env var."""
    route = os.environ.get(env_var)
    return f"dynamic/{route}" if route else None


# Routes provisioned on the AI_GATEWAY gateway. rt-fallback is the load-bearing
# one: its name contains no registry family substring, so before dynamic routes
# were excluded from family matching it silently got the default behavior and
# dropped reasoning. rt-qwen masks the bug because "qwen" matches a registry key.
DYNAMIC_ROUTE_QWEN = dynamic_route("AI_GATEWAY_DYNAMIC_ROUTE_QWEN")
DYNAMIC_ROUTE_GLM = dynamic_route("AI_GATEWAY_DYNAMIC_ROUTE_GLM")
DYNAMIC_ROUTE_FALLBACK = dynamic_route("AI_GATEWAY_DYNAMIC_ROUTE_FALLBACK")


class TestDynamicRoutes:
    """Live coverage for AI Gateway dynamic routes over REST.

    A dynamic route resolves server-side, so the model string carries no
    family information and ``get_model_behavior()`` must return defaults.
    Reasoning therefore has to be detected from the response.

    The gateway is required: without the ``cf-aig-gateway-id`` header, or a
    custom domain that identifies the gateway, the endpoint rejects the route
    with ``7003 Dynamic route not found``. Every test runs both ways; the two
    gateways define the same routes.

    Over REST, dynamic routes only resolve on the OpenAI-compatible endpoint
    (``/ai/v1/chat/completions``). The Workers AI endpoint builds the model
    into the path, and ``/ai/run/dynamic/<route>`` is rejected with
    ``7000 No route for that URI``.

    rt-fallback rate-limits its primary node to 1 request / 60 s, which is
    what exercises the fallback path. Its tests make a single call each and
    accept either node's answer, since both Qwen and GLM are reasoning models.
    """

    @pytest.fixture(params=["gateway_header", "custom_domain"])
    def gateway(self, request):
        """Return the arguments that select the gateway."""
        if request.param == "custom_domain":
            return request.getfixturevalue("gateway_domain_kwargs")
        if not os.environ.get("AI_GATEWAY"):
            pytest.skip("AI_GATEWAY env var not set")
        return {"ai_gateway": os.environ["AI_GATEWAY"]}

    def _llm(self, model, gateway, **kwargs):
        return ChatCloudflareWorkersAI(
            model=model,
            temperature=0.0,
            endpoint_format="openai_compatible",
            **gateway,
            **kwargs,
        )

    @pytest.mark.skipif(not DYNAMIC_ROUTE_QWEN, reason="Qwen route env var not set")
    def test_dynamic_route_invoke(self, gateway):
        """A dynamic route should answer a plain invoke."""
        llm = self._llm(DYNAMIC_ROUTE_QWEN, gateway)
        result = llm.invoke("Say 'Hello World' and nothing else.")

        assert result.response_metadata["model_name"]
        assert not result.response_metadata["model_name"].startswith("dynamic/")
        assert result.response_metadata["requested_model"] == llm.model
        text = get_text_content(result.content)
        print(f"\n[{DYNAMIC_ROUTE_QWEN}] invoke: {text[:200]}")
        assert "hello" in text.lower(), f"Unexpected response: {text[:200]}"

    @pytest.mark.skipif(not DYNAMIC_ROUTE_GLM, reason="GLM route env var not set")
    def test_dynamic_route_invoke_second_route(self, gateway):
        """A second route pointing at a different family should also work."""
        llm = self._llm(DYNAMIC_ROUTE_GLM, gateway)
        result = llm.invoke("Say 'Hello World' and nothing else.")

        assert result.response_metadata["model_name"]
        assert not result.response_metadata["model_name"].startswith("dynamic/")
        assert result.response_metadata["requested_model"] == llm.model
        text = get_text_content(result.content)
        print(f"\n[{DYNAMIC_ROUTE_GLM}] invoke: {text[:200]}")
        assert "hello" in text.lower(), f"Unexpected response: {text[:200]}"

    @pytest.mark.skipif(not DYNAMIC_ROUTE_QWEN, reason="Qwen route env var not set")
    def test_dynamic_route_stream(self, gateway):
        """Streaming is REST-only and should work through a dynamic route."""
        llm = self._llm(DYNAMIC_ROUTE_QWEN, gateway)

        chunks = list(llm.stream("Count from 1 to 5, separated by spaces."))
        combined = chunks[0]
        for chunk in chunks[1:]:
            combined += chunk
        assert combined.response_metadata["model_name"]
        assert not combined.response_metadata["model_name"].startswith("dynamic/")
        assert combined.response_metadata["requested_model"] == DYNAMIC_ROUTE_QWEN
        streamed = "".join(get_text_content(c.content) for c in chunks)

        print(
            f"\n[{DYNAMIC_ROUTE_QWEN}] stream ({len(chunks)} chunks): {streamed[:200]}"
        )
        assert len(chunks) > 1, "Expected more than one streamed chunk"
        assert streamed.strip(), "Streamed content was empty"

    @pytest.mark.skipif(not DYNAMIC_ROUTE_QWEN, reason="Qwen route env var not set")
    def test_dynamic_route_batch(self, gateway):
        """batch() should work through a dynamic route."""
        llm = self._llm(DYNAMIC_ROUTE_QWEN, gateway)

        results = llm.batch(
            ["Say 'Hello' and nothing else.", "Say 'World' and nothing else."],
            config={"max_concurrency": 2},
        )

        assert len(results) == 2
        for i, result in enumerate(results):
            assert result.response_metadata["model_name"]
            assert not result.response_metadata["model_name"].startswith("dynamic/")
            assert result.response_metadata["requested_model"] == llm.model
            text = get_text_content(result.content)
            print(f"\n[{DYNAMIC_ROUTE_QWEN}] batch {i}: {text[:100]}")
            assert text.strip(), f"Empty content for batch result {i}"

    @pytest.mark.skipif(not DYNAMIC_ROUTE_QWEN, reason="Qwen route env var not set")
    def test_dynamic_route_tool_calling(self, gateway):
        """Tool calling should work through a dynamic route."""
        llm = self._llm(DYNAMIC_ROUTE_QWEN, gateway)
        llm_with_tools = llm.bind_tools([get_weather, get_stock_price])

        result = llm_with_tools.invoke("What's the weather in San Francisco?")

        assert result.response_metadata["model_name"]
        assert not result.response_metadata["model_name"].startswith("dynamic/")
        assert result.response_metadata["requested_model"] == DYNAMIC_ROUTE_QWEN
        print(f"\n[{DYNAMIC_ROUTE_QWEN}] tool_calls: {result.tool_calls}")
        assert result.tool_calls, "No tool call made through dynamic route"
        assert result.tool_calls[0]["name"] == "get_weather"

    @pytest.mark.skipif(not DYNAMIC_ROUTE_QWEN, reason="Qwen route env var not set")
    def test_dynamic_route_multi_turn_tool_calling(self, gateway):
        """Tool result history should round-trip through a dynamic route."""
        from langchain_core.messages import ToolMessage

        llm = self._llm(DYNAMIC_ROUTE_QWEN, gateway)
        llm_with_tools = llm.bind_tools([get_weather, get_stock_price])

        messages = [HumanMessage(content="What's the weather in San Francisco?")]
        response1 = llm_with_tools.invoke(messages)
        assert response1.response_metadata["model_name"]
        assert not response1.response_metadata["model_name"].startswith("dynamic/")
        assert response1.response_metadata["requested_model"] == DYNAMIC_ROUTE_QWEN
        assert response1.tool_calls, "No tool call made on the first turn"

        tool_call = response1.tool_calls[0]
        tool_result = get_weather.invoke(tool_call["args"])
        messages.append(response1)
        messages.append(
            ToolMessage(
                content=tool_result,
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
            )
        )

        response2 = llm_with_tools.invoke(messages)
        assert response2.response_metadata["model_name"]
        assert not response2.response_metadata["model_name"].startswith("dynamic/")
        assert response2.response_metadata["requested_model"] == DYNAMIC_ROUTE_QWEN
        text = get_text_content(response2.content)
        print(f"\n[{DYNAMIC_ROUTE_QWEN}] multi-turn final: {text[:200]}")
        assert text.strip(), "Empty final answer after tool result"

    @pytest.mark.skipif(not DYNAMIC_ROUTE_QWEN, reason="Qwen route env var not set")
    @pytest.mark.parametrize("method", [None, "json_schema"])
    def test_dynamic_route_structured_output(self, gateway, method):
        """Structured output should work through a dynamic route.

        method=None exercises the default tool-calling path; 'json_schema'
        exercises the json_object path a default ModelBehavior selects.
        """
        llm = self._llm(DYNAMIC_ROUTE_QWEN, gateway)
        kwargs = {"method": method} if method else {}
        structured_llm = llm.with_structured_output(Data, include_raw=True, **kwargs)

        result = structured_llm.invoke(
            "Extract announcements from this text:\n\n"
            "Acme Corp announced a strategic partnership with TechGiant Inc."
        )

        raw = result["raw"]
        assert raw.response_metadata["model_name"]
        assert not raw.response_metadata["model_name"].startswith("dynamic/")
        assert raw.response_metadata["requested_model"] == DYNAMIC_ROUTE_QWEN
        assert result["parsing_error"] is None
        result = result["parsed"]
        print(f"\n[{DYNAMIC_ROUTE_QWEN}] structured ({method or 'default'}): {result}")
        assert result is not None
        assert isinstance(result, (dict, Data))
        if isinstance(result, dict):
            assert "announcements" in result
        else:
            assert hasattr(result, "announcements")

    @pytest.mark.skipif(
        not DYNAMIC_ROUTE_FALLBACK, reason="Fallback route env var not set"
    )
    def test_dynamic_route_surfaces_reasoning(self, gateway):
        """Reasoning must surface on a route whose name has no family substring.

        This is the regression the issue describes: rt-fallback matched no
        registry key, so the old registry gate suppressed reasoning entirely.
        Both the primary (Qwen) and the fallback (GLM) are reasoning models,
        so either node satisfies this -- a rate-limited fallback is a pass.
        """
        llm = self._llm(DYNAMIC_ROUTE_FALLBACK, gateway)
        result = llm.invoke("What is 25 * 37? Think step by step.")

        assert result.response_metadata["model_name"]
        assert not result.response_metadata["model_name"].startswith("dynamic/")
        assert result.response_metadata["requested_model"] == DYNAMIC_ROUTE_FALLBACK
        reasoning = extract_reasoning(result.content)
        print(f"\n[{DYNAMIC_ROUTE_FALLBACK}] reasoning: {reasoning[:200]}")

        assert isinstance(result.content, list), (
            "Expected content blocks carrying reasoning, got "
            f"{type(result.content).__name__}"
        )
        assert reasoning, "No reasoning surfaced through the fallback route"


# MARK: - AI Gateway Custom Domain Tests


class TestGatewayDomain:
    """Every REST model class through an AI Gateway custom domain."""

    @pytest.mark.parametrize("endpoint_format", ["workers_ai", "openai_compatible"])
    async def test_chat(self, gateway_domain_kwargs, endpoint_format):
        llm = ChatCloudflareWorkersAI(
            model="@cf/qwen/qwen3.8-27b",
            endpoint_format=endpoint_format,
            **gateway_domain_kwargs,
        )
        assert get_text_content(llm.invoke("Say hello.").content).strip()
        result = await llm.ainvoke("Say hello.")
        assert get_text_content(result.content).strip()
        chunks = [c.text for c in llm.stream("Count from 1 to 10.") if c.text]
        assert len(chunks) > 1

    def test_auto_router(self, gateway_domain_kwargs):
        llm = ChatCloudflareWorkersAI(
            model="cloudflare/auto",
            endpoint_format="openai_compatible",
            aig_allowed_models=AUTO_ROUTER_WORKERS_AI_MODELS,
            **gateway_domain_kwargs,
        )
        result = llm.invoke("Say hello.")
        assert result.response_metadata["model_name"] in AUTO_ROUTER_WORKERS_AI_MODELS

    def test_chat_tool_calling(self, gateway_domain_kwargs):
        llm = ChatCloudflareWorkersAI(
            model="@cf/qwen/qwen3.8-27b", **gateway_domain_kwargs
        )
        result = llm.bind_tools([get_weather]).invoke("What's the weather in Paris?")
        assert [call["name"] for call in result.tool_calls] == ["get_weather"]

    async def test_embeddings(self, gateway_domain_kwargs):
        embeddings = CloudflareWorkersAIEmbeddings(**gateway_domain_kwargs)
        assert len(embeddings.embed_query("hello")) == 768
        assert len(await embeddings.aembed_documents(["a", "b"])) == 2

    async def test_reranker(self, gateway_domain_kwargs):
        reranker = CloudflareWorkersAIReranker(**gateway_domain_kwargs)
        request = {
            "query": "What is the capital of France?",
            "documents": ["Berlin is in Germany.", "Paris is the capital of France."],
        }
        assert reranker.rerank(**request)[0].index == 1
        assert (await reranker.arerank(**request))[0].index == 1

    async def test_decision(self, gateway_domain_kwargs):
        model = CloudflareWorkersAIDecisionModel(**gateway_domain_kwargs)
        request = {
            "state": "Checkout is down for every customer.",
            "questions": {"urgent": {"type": "noul", "instructions": "Urgent?"}},
        }
        assert model.evaluate(**request)["answers"]["urgent"]["noul"] > 0.5
        result = await model.aevaluate(**request)
        assert result["answers"]["urgent"]["noul"] > 0.5

    def test_extraction(self, gateway_domain_kwargs):
        model = CloudflareWorkersAIExtractionModel(**gateway_domain_kwargs)
        result = model.extract(
            state="The invoice total is $5.", fields={"total": {"type": "number"}}
        )
        assert result["answers"]["total"]["value"] == 5


# MARK: - Reject If Busy Tests


class TestRejectIfBusy:
    """Live coverage for the rejectIfBusy capacity option over REST.

    A real rejection (HTTP 429 / code 3040) only happens when Workers AI is
    actually at capacity, so it cannot be provoked on demand. These tests
    assert the two things that are deterministic: the option is genuinely in
    the request body, and a normal request still succeeds with it set.
    """

    def test_chat_option_reaches_both_endpoint_formats(
        self, account_id, api_token, ai_gateway
    ):
        """Both REST body shapes carry a top-level options.rejectIfBusy."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        for endpoint_format in ("workers_ai", "openai_compatible"):
            llm = create_llm(
                "@cf/qwen/qwen3.8-27b",
                account_id,
                api_token,
                ai_gateway,
                endpoint_format=endpoint_format,
                reject_if_busy=True,
            )

            body = llm._rest_body(
                llm._create_request_payload(
                    [{"role": "user", "content": "hi"}],
                    llm._translate_params_for_model(dict(llm._default_params)),
                )
            )
            assert body["options"] == {"rejectIfBusy": True}, endpoint_format

            result = llm.invoke("Say 'Hello World' and nothing else.")
            text = get_text_content(result.content)
            print(f"\n[chat/{endpoint_format}] reject_if_busy: {text[:120]}")
            assert text.strip(), f"Empty content for {endpoint_format}"

    def test_chat_without_option_sends_no_options_key(
        self, account_id, api_token, ai_gateway
    ):
        """Unset means the body is byte-for-byte what it was before."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm("@cf/qwen/qwen3.8-27b", account_id, api_token, ai_gateway)
        body = llm._rest_body(
            llm._create_request_payload(
                [{"role": "user", "content": "hi"}],
                llm._translate_params_for_model(dict(llm._default_params)),
            )
        )
        assert "options" not in body

    def test_chat_option_alongside_model_kwargs(
        self, account_id, api_token, ai_gateway
    ):
        """The field and the model_kwargs passthrough must not conflict."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        llm = create_llm(
            "@cf/qwen/qwen3.8-27b",
            account_id,
            api_token,
            ai_gateway,
            reject_if_busy=True,
            model_kwargs={"options": {"rejectIfBusy": True}},
        )

        body = llm._rest_body(
            llm._create_request_payload(
                [{"role": "user", "content": "hi"}],
                llm._translate_params_for_model(dict(llm._default_params)),
            )
        )
        assert body["options"] == {"rejectIfBusy": True}

        result = llm.invoke("Say 'Hello World' and nothing else.")
        assert get_text_content(result.content).strip()

    def test_embeddings_option_accepted(self, account_id, api_token, ai_gateway):
        """The embeddings endpoint accepts the options key and still embeds."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        embeddings = CloudflareWorkersAIEmbeddings(
            account_id=account_id,
            api_token=api_token,
            ai_gateway=ai_gateway,
            reject_if_busy=True,
        )
        assert embeddings._embed_payload(["hello"])["options"] == {"rejectIfBusy": True}

        vector = embeddings.embed_query("Hello world")
        print(f"\n[embeddings] reject_if_busy dims: {len(vector)}")
        assert len(vector) > 0

    def test_reranker_option_accepted(self, account_id, api_token, ai_gateway):
        """The reranker endpoint accepts the options key and still ranks."""
        if not account_id or not api_token:
            pytest.skip("Missing CF_ACCOUNT_ID or CF_AI_API_TOKEN")

        reranker = CloudflareWorkersAIReranker(
            model_name="@cf/baai/bge-reranker-base",
            account_id=account_id,
            api_token=api_token,
            ai_gateway=ai_gateway,
            reject_if_busy=True,
        )

        body = apply_reject_if_busy(
            reranker._rerank_payload("q", [{"text": "d"}], None),
            reranker.reject_if_busy,
        )
        assert body["options"] == {"rejectIfBusy": True}

        results = reranker.rerank(
            query="What is the capital of France?",
            documents=[
                "Paris is the capital and largest city of France.",
                "Berlin is the capital of Germany.",
            ],
            top_k=2,
        )
        print(f"\n[reranker] reject_if_busy results: {len(results)}")
        assert len(results) > 0
