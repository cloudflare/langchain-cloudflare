"""LangChain + Cloudflare Python Worker Example.

This example demonstrates how to use langchain-cloudflare with Python Workers,
using the Workers AI and Vectorize bindings directly for optimal performance.

Features demonstrated:
- Basic chat invocation
- Structured output with Pydantic models
- Tool calling
- Multi-turn conversations
- create_agent pattern with structured output and tools
- Vectorize operations (insert, search, delete)
- AI Search retrieval
- D1 database operations
- Voice agent turn (speech in, speech out) around PhoneLLM

All endpoints accept an optional "model" parameter in the request body to specify
which Workers AI model to use. Defaults to Qwen if not specified.
"""

import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from models import (
    Data,
    NativeImageFacts,
    NativeInvoice,
    NativeInvoiceReview,
    NativeSupportDecision,
)
from system_one import extract_announcements
from tools import ALL_TOOLS, get_stock_price, get_weather
from voice import VOICE_MODEL, run_voice_turn
from workers import Response, WorkerEntrypoint

from langchain_cloudflare import (
    ChatCloudflareWorkersAI,
    CloudflareAISearchRetriever,
    CloudflareBrowserRunLoader,
    CloudflareBrowserRunTool,
    CloudflareVectorize,
    CloudflareWorkersAIDecisionModel,
    CloudflareWorkersAIExtractionModel,
)
from langchain_cloudflare.bindings import (
    convert_binding_response_to_rest_format,
    convert_payload_for_binding,
)
from langchain_cloudflare.decision_models import DECISION_MODELS
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings
from langchain_cloudflare.extraction_models import EXTRACTION_MODELS
from langchain_cloudflare.rerankers import CloudflareWorkersAIReranker

# MARK: - Models

# Supported Workers AI models for this example
SUPPORTED_MODELS = [
    "@cf/mistralai/mistral-small-3.1-24b-instruct",
    "@cf/qwen/qwen3.8-27b",
    "@cf/zai-org/glm-5.3",
    "@cf/openai/gpt-oss-120b",
    "@cf/openai/gpt-oss-20b",
    "@cf/deepseek-ai/deepseek-v4.1-flash-1214",
    "@cf/thinkingmachines/inkling-2-small",
    "@cf/daily-co/phonellm-mini-alpha-2",
    "@cf/google/gemma-4-26b-a4b-it",
]

DEFAULT_MODEL = "@cf/qwen/qwen3.8-27b"

# Embedding model for Vectorize
EMBEDDING_MODEL = "@cf/baai/bge-base-en-v1.5"

# Reranker model
RERANKER_MODEL = "@cf/baai/bge-reranker-base"


# MARK: - D1 Table Names

# D1 handlers put the table name into SQL text, since identifiers cannot be
# bound as parameters. Accept only plain SQL identifiers so a request can never
# change the statement.
_D1_TABLE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def _d1_table_name_error(table_name):
    """Return a 400 response if table_name is not a plain identifier."""
    if isinstance(table_name, str) and _D1_TABLE_NAME_RE.fullmatch(table_name):
        return None
    return Response.json(
        {
            "error": "table_name must start with a letter or underscore and "
            "contain only letters, digits and underscores (max 64)",
        },
        status=400,
    )


# MARK: - Agent Import

try:
    from langchain.agents import create_agent

    CREATE_AGENT_AVAILABLE = True
except ImportError:
    CREATE_AGENT_AVAILABLE = False

try:
    from langchain.agents.structured_output import ToolStrategy

    TOOL_STRATEGY_AVAILABLE = True
except ImportError:
    TOOL_STRATEGY_AVAILABLE = False


# MARK: - Worker Entrypoint


class Default(WorkerEntrypoint):
    """Main Worker entrypoint for LangChain examples."""

    # MARK: - Request Routing

    async def fetch(self, request, env):
        """Handle incoming HTTP requests."""
        try:
            url = request.url
            path = url.split("/")[-1].split("?")[0] if "/" in url else ""

            if path == "chat":
                return await self.handle_chat(request)
            elif path == "chat-batch":
                return await self.handle_chat_batch(request)
            elif path == "reasoning":
                return await self.handle_reasoning(request)
            elif path == "reasoning-tools":
                return await self.handle_reasoning_with_tools(request)
            elif path == "structured":
                return await self.handle_structured_output(request)
            elif path == "structured-batch":
                return await self.handle_structured_output_batch(request)
            elif path == "structured-json-schema":
                return await self.handle_structured_output_json_schema(request)
            elif path == "tools":
                return await self.handle_tool_calling(request)
            elif path == "tools-batch":
                return await self.handle_tool_calling_batch(request)
            elif path == "multi-turn":
                return await self.handle_multi_turn(request)
            elif path == "agent-structured":
                return await self.handle_agent_structured_output(request)
            elif path == "agent-structured-json":
                return await self.handle_agent_structured_json_schema(request)
            elif path == "agent-tools":
                return await self.handle_agent_tools(request)
            elif path == "voice":
                return await self.handle_voice(request)
            # Vectorize endpoints
            elif path == "vectorize-insert":
                return await self.handle_vectorize_insert(request)
            elif path == "vectorize-search":
                return await self.handle_vectorize_search(request)
            elif path == "vectorize-delete":
                return await self.handle_vectorize_delete(request)
            elif path == "vectorize-info":
                return await self.handle_vectorize_info(request)
            # AI Search endpoint
            elif path == "ai-search":
                return await self.handle_ai_search(request)
            # Reranker endpoint
            elif path == "rerank":
                return await self.handle_rerank(request)
            elif path == "embeddings":
                return await self.handle_embeddings(request)
            elif path == "structured-system-one":
                return await self.handle_structured_system_one(request)
            elif path == "native-structured":
                return await self.handle_native_structured(request)
            elif path == "extraction":
                return await self.handle_extraction(request)
            elif path == "decision":
                return await self.handle_decision(request)
            # Browser Run endpoint (quickAction() binding)
            elif path == "browser-run":
                return await self.handle_browser_run(request)
            elif path == "browser-run-loader":
                return await self.handle_browser_run_loader(request)
            # AI Gateway test endpoint
            elif path == "ai-gateway-test":
                return await self.handle_ai_gateway_test(request)
            # D1 endpoints
            elif path == "d1-health":
                return await self.handle_d1_health(request)
            elif path == "d1-create-table":
                return await self.handle_d1_create_table(request)
            elif path == "d1-insert":
                return await self.handle_d1_insert(request)
            elif path == "d1-query":
                return await self.handle_d1_query(request)
            elif path == "d1-drop-table":
                return await self.handle_d1_drop_table(request)
            # Multi-modal endpoint
            elif path == "multi-modal":
                return await self.handle_multi_modal(request)
            # Session affinity (prompt caching) endpoint
            elif path == "session-affinity":
                return await self.handle_session_affinity(request)
            # Sampling parameter passthrough endpoint
            elif path == "sampling-params":
                return await self.handle_sampling_params(request)
            # AI Gateway dynamic route endpoint
            elif path == "dynamic-route":
                return await self.handle_dynamic_route(request)
            # rejectIfBusy capacity option endpoint
            elif path == "reject-if-busy":
                return await self.handle_reject_if_busy(request)
            else:
                return await self.handle_index()

        except Exception as e:
            return Response.json(
                {"error": str(e), "type": type(e).__name__},
                status=500,
            )

    # MARK: - Index Handler

    async def handle_index(self):
        """Return API documentation."""
        # Check binding availability
        vectorize_available = hasattr(self.env, "VECTORIZE")
        ai_search_available = hasattr(self.env, "AI_SEARCH")
        d1_available = hasattr(self.env, "D1")
        browser_available = hasattr(self.env, "BROWSER")

        return Response.json(
            {
                "name": "LangChain + Cloudflare Python Workers Example",
                "create_agent_available": CREATE_AGENT_AVAILABLE,
                "vectorize_available": vectorize_available,
                "ai_search_available": ai_search_available,
                "d1_available": d1_available,
                "browser_available": browser_available,
                "supported_models": SUPPORTED_MODELS,
                "decision_models": DECISION_MODELS,
                "extraction_models": EXTRACTION_MODELS,
                "default_model": DEFAULT_MODEL,
                "embedding_model": EMBEDDING_MODEL,
                "endpoints": {
                    "/chat": "Basic chat completion",
                    "/chat-batch": "Batch chat completion",
                    "/reasoning": "Chat with reasoning_content extraction",
                    "/reasoning-tools": "Reasoning content preserved with tool calls",
                    "/structured": "Structured output with Pydantic models",
                    "/structured-batch": "Batch structured output",
                    "/tools": "Tool calling example",
                    "/tools-batch": "Batch tool calling",
                    "/multi-turn": "Multi-turn conversation with tools",
                    "/agent-structured": "create_agent with structured output",
                    "/agent-tools": "create_agent with tools",
                    "/voice": "Voice agent turn: base64 audio in, MP3 audio out",
                    "/vectorize-insert": "Insert documents into Vectorize",
                    "/vectorize-search": "Similarity search (rerank=true)",
                    "/vectorize-delete": "Delete documents from Vectorize",
                    "/vectorize-info": "Get Vectorize index info",
                    "/ai-search": "Search AI Search via binding",
                    "/rerank": "Rerank documents by query relevance",
                    "/embeddings": "Embed a query and documents with any model",
                    "/decision": "Clef decisions with per-option probabilities",
                    "/extraction": "Clairic typed values with source spans",
                    "/structured-system-one": (
                        "Clairic and Clef combined into nested announcement data"
                    ),
                    "/native-structured": "Native Pydantic structured-output examples",
                    "/browser-run": (
                        "Run a Browser Run Quick Action via the browser "
                        "binding (markdown/json/links/screenshot/pdf/"
                        "snapshot/accessibility_tree)"
                    ),
                    "/browser-run-loader": (
                        "Load Browser Run Loader modes via the browser "
                        "binding (markdown/content/scrape)"
                    ),
                    "/ai-gateway-test": "Test AI Gateway with bindings",
                    "/d1-health": "D1 database health check",
                    "/d1-create-table": "Create a D1 table",
                    "/d1-insert": "Insert records into D1",
                    "/d1-query": "Query D1 table",
                    "/d1-drop-table": "Drop a D1 table",
                    "/multi-modal": "Multi-modal image input test",
                    "/sampling-params": (
                        "Chat with sampling params (top_k, repetition_penalty, "
                        "max_tokens, tool_choice) to check registry passthrough"
                    ),
                    "/dynamic-route": (
                        "Exercise an AI Gateway dynamic route over the AI "
                        "binding (invoke/batch/tools/multi-turn/structured/"
                        "structured-json-schema/reasoning)"
                    ),
                    "/reject-if-busy": (
                        "Run chat/embeddings/rerank over the AI binding with "
                        "the rejectIfBusy capacity option"
                    ),
                },
            }
        )

    # MARK: - Chat Handler

    async def handle_chat(self, request):
        """Handle basic chat completion."""
        data = await request.json()
        message = data.get("message", "Hello!")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.7,
        )

        response = await llm.ainvoke(message)

        return Response.json(
            {
                "response": response.content,
                "model": llm.model,
            }
        )

    # MARK: - Chat Batch Handler

    async def handle_chat_batch(self, request):
        """Handle batch chat completion using abatch()."""
        data = await request.json()
        messages = data.get("messages", ["Say 'Hello'", "Say 'World'"])
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.7,
        )

        results = await llm.abatch(messages)

        return Response.json(
            {
                "results": [r.content for r in results],
                "count": len(results),
                "model": llm.model,
            }
        )

    # MARK: - Reasoning Content Handler

    async def handle_reasoning(self, request):
        """Handle chat with reasoning_content extraction from content blocks."""
        data = await request.json()
        message = data.get("message", "What is 25 * 37? Think step by step.")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        response = await llm.ainvoke(message)

        # Extract reasoning from content blocks
        reasoning_content = None
        has_reasoning = False
        content_text = response.content

        if isinstance(response.content, list):
            thinking_blocks = [
                b
                for b in response.content
                if isinstance(b, dict) and b.get("type") == "thinking"
            ]
            text_blocks = [
                b
                for b in response.content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            if thinking_blocks:
                reasoning_content = thinking_blocks[0]["thinking"]
                has_reasoning = True
            content_text = (
                " ".join(b["text"] for b in text_blocks) if text_blocks else ""
            )

        return Response.json(
            {
                "content": content_text,
                "model": llm.model,
                "reasoning_content": reasoning_content,
                "has_reasoning_content": has_reasoning,
            }
        )

    # MARK: - Reasoning Content with Tools Handler

    async def handle_reasoning_with_tools(self, request):
        """Handle tool calling and verify reasoning_content is preserved."""
        data = await request.json()
        message = data.get("message", "What's the weather in San Francisco?")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        llm_with_tools = llm.bind_tools([get_weather])
        response = await llm_with_tools.ainvoke(message)

        # Extract reasoning from content blocks
        reasoning_content = None
        has_reasoning = False
        has_tool_calls = len(response.tool_calls) > 0 if response.tool_calls else False

        if isinstance(response.content, list):
            thinking_blocks = [
                b
                for b in response.content
                if isinstance(b, dict) and b.get("type") == "thinking"
            ]
            if thinking_blocks:
                reasoning_content = thinking_blocks[0]["thinking"]
                has_reasoning = True

        return Response.json(
            {
                "model": llm.model,
                "has_reasoning_content": has_reasoning,
                "reasoning_content": reasoning_content,
                "has_tool_calls": has_tool_calls,
                "tool_calls": [
                    {"name": tc["name"], "args": tc["args"]}
                    for tc in (response.tool_calls or [])
                ],
                "content_type": type(response.content).__name__,
            }
        )

    # MARK: - Structured Output Handler

    async def handle_structured_output(self, request):
        """Handle structured output with Pydantic models."""
        from pydantic import ValidationError

        data = await request.json()
        text = data.get("text", "Acme Corp announced a partnership with TechGiant Inc.")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        structured_llm = llm.with_structured_output(Data)

        prompt = f"""Extract announcements from this text as structured data.

Text: {text}

Return JSON with an "announcements" array. Each announcement should have:
- type: partnership, investment, regulatory, milestone, event, m&a, or none
- context: brief description
- entities: array with name, ticker (optional), and role"""

        try:
            result = await structured_llm.ainvoke(prompt)

            if isinstance(result, Data):
                result_dict = result.model_dump()
            elif isinstance(result, dict):
                try:
                    validated = Data(**result)
                    result_dict = validated.model_dump()
                except ValidationError:
                    result_dict = result
            else:
                result_dict = {"raw": str(result)}

            return Response.json(
                {
                    "input": text,
                    "extracted": result_dict,
                }
            )

        except ValidationError as e:
            return Response.json(
                {
                    "input": text,
                    "extracted": {"announcements": []},
                    "validation_warning": str(e),
                }
            )

    # MARK: - Structured Output Batch Handler

    async def handle_structured_output_batch(self, request):
        """Handle batch structured output using abatch()."""
        from pydantic import ValidationError

        data = await request.json()
        texts = data.get(
            "texts",
            [
                "Acme Corp announced a partnership with TechGiant Inc.",
                "Apple Inc announced record Q4 earnings.",
            ],
        )
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        structured_llm = llm.with_structured_output(Data)

        prompts = [f"Extract announcements from this text:\n\n{t}" for t in texts]

        results = await structured_llm.abatch(prompts)

        extracted = []
        for result in results:
            if isinstance(result, Data):
                extracted.append(result.model_dump())
            elif isinstance(result, dict):
                try:
                    validated = Data(**result)
                    extracted.append(validated.model_dump())
                except (ValidationError, Exception):
                    extracted.append(result)
            elif result is None:
                extracted.append(None)
            else:
                extracted.append({"raw": str(result)})

        return Response.json(
            {
                "results": extracted,
                "count": len(results),
                "model": llm.model,
            }
        )

    # MARK: - Structured Output JSON Schema Handler

    async def handle_structured_output_json_schema(self, request):
        """Handle structured output using method='json_schema'."""
        from pydantic import ValidationError

        data = await request.json()
        text = data.get("text", "Acme Corp announced a partnership with TechGiant Inc.")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        structured_llm = llm.with_structured_output(Data, method="json_schema")

        prompt = f"""Extract announcements from this text as structured data.

Text: {text}

Return JSON with an "announcements" array. Each announcement should have:
- type: partnership, investment, regulatory, milestone, event, m&a, or none
- context: brief description
- entities: array with name, ticker (optional), and role"""

        try:
            result = await structured_llm.ainvoke(prompt)

            if isinstance(result, Data):
                result_dict = result.model_dump()
            elif isinstance(result, dict):
                try:
                    validated = Data(**result)
                    result_dict = validated.model_dump()
                except ValidationError:
                    result_dict = result
            else:
                result_dict = {"raw": str(result)}

            return Response.json(
                {
                    "input": text,
                    "extracted": result_dict,
                    "method": "json_schema",
                }
            )

        except ValidationError as e:
            return Response.json(
                {
                    "input": text,
                    "extracted": {"announcements": []},
                    "validation_warning": str(e),
                    "method": "json_schema",
                }
            )

    # MARK: - Tool Calling Handler

    async def handle_tool_calling(self, request):
        """Handle tool calling."""
        data = await request.json()
        message = data.get("message", "What's the weather in San Francisco?")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        llm_with_tools = llm.bind_tools(ALL_TOOLS)

        response = await llm_with_tools.ainvoke(message)

        tool_results = []
        if response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                if tool_name == "get_weather":
                    result = get_weather.invoke(tool_args)
                elif tool_name == "get_stock_price":
                    result = get_stock_price.invoke(tool_args)
                else:
                    result = f"Unknown tool: {tool_name}"

                tool_results.append(
                    {
                        "tool": tool_name,
                        "args": tool_args,
                        "result": result,
                    }
                )

        return Response.json(
            {
                "input": message,
                "response_content": response.content,
                "tool_calls": response.tool_calls,
                "tool_results": tool_results,
            }
        )

    # MARK: - Tool Calling Batch Handler

    async def handle_tool_calling_batch(self, request):
        """Handle batch tool calling using abatch()."""
        data = await request.json()
        messages = data.get(
            "messages",
            [
                "What's the weather in New York?",
                "What's the stock price of AAPL?",
            ],
        )
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        llm_with_tools = llm.bind_tools(ALL_TOOLS)

        results = await llm_with_tools.abatch(messages)

        batch_results = []
        for response in results:
            batch_results.append(
                {
                    "content": response.content,
                    "tool_calls": response.tool_calls or [],
                }
            )

        return Response.json(
            {
                "results": batch_results,
                "count": len(results),
                "model": llm.model,
            }
        )

    # MARK: - Multi-Turn Handler

    async def handle_multi_turn(self, request):
        """Handle multi-turn conversation with tools."""
        data = await request.json()
        initial_message = data.get("message", "What's the weather in NYC?")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        llm_with_tools = llm.bind_tools(ALL_TOOLS)

        messages = [HumanMessage(content=initial_message)]
        response1 = await llm_with_tools.ainvoke(messages)

        conversation = [
            {"role": "user", "content": initial_message},
            {
                "role": "assistant",
                "content": response1.content,
                "tool_calls": response1.tool_calls,
            },
        ]

        if response1.tool_calls:
            tool_call = response1.tool_calls[0]
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            if tool_name == "get_weather":
                tool_result = get_weather.invoke(tool_args)
            elif tool_name == "get_stock_price":
                tool_result = get_stock_price.invoke(tool_args)
            else:
                tool_result = f"Unknown tool: {tool_name}"

            conversation.append(
                {
                    "role": "tool",
                    "name": tool_name,
                    "content": tool_result,
                }
            )

            messages.append(response1)
            messages.append(
                ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call.get("id", "unknown"),
                    name=tool_name,
                )
            )

            response2 = await llm_with_tools.ainvoke(messages)

            conversation.append(
                {
                    "role": "assistant",
                    "content": response2.content,
                }
            )

            return Response.json(
                {
                    "conversation": conversation,
                    "final_response": response2.content,
                }
            )

        return Response.json(
            {
                "conversation": conversation,
                "final_response": response1.content,
            }
        )

    # MARK: - Agent Structured Output Handler

    async def handle_agent_structured_output(self, request):
        """Handle create_agent with structured output."""
        if not CREATE_AGENT_AVAILABLE:
            return Response.json(
                {"error": "create_agent is not available. Install langchain>=1.0.0"},
                status=501,
            )

        data = await request.json()
        text = data.get("text", "Acme Corp announced a partnership with TechGiant Inc.")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        system_prompt = (
            "You are a press release analyst. Extract announcements. "
            "Classify as: partnership, investment, regulatory, milestone, "
            "event, m&a, or none. Return in structured format."
        )

        agent = create_agent(
            model=llm,
            response_format=Data,
            system_prompt=system_prompt,
            tools=[],
        )

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": f"Text: {text}"}]}
        )

        if isinstance(result, dict):
            if "structured_response" in result:
                structured = result["structured_response"]
                if isinstance(structured, Data):
                    structured = structured.model_dump()
                return Response.json(
                    {
                        "input": text,
                        "result": structured,
                    }
                )
            return Response.json(
                {
                    "input": text,
                    "result": result,
                }
            )

        return Response.json(
            {
                "input": text,
                "result": str(result),
            }
        )

    # MARK: - Agent Structured JSON Schema Handler

    async def handle_agent_structured_json_schema(self, request):
        """Handle create_agent with ToolStrategy using a JSON schema dict.

        This tests the code path where response_format is a raw JSON schema
        dict wrapped in ToolStrategy, rather than a Pydantic model.
        """
        if not CREATE_AGENT_AVAILABLE:
            return Response.json(
                {"error": "create_agent is not available"},
                status=501,
            )
        if not TOOL_STRATEGY_AVAILABLE:
            return Response.json(
                {"error": "ToolStrategy is not available"},
                status=501,
            )

        data = await request.json()
        text = data.get(
            "text",
            "Acme Corp announced a partnership with TechGiant Inc.",
        )
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        # Use JSON schema dict instead of Pydantic model
        json_schema = Data.model_json_schema()

        system_prompt = (
            "You are a press release analyst. Extract announcements. "
            "Classify as: partnership, investment, regulatory, milestone, "
            "event, m&a, or none. Return in structured format."
        )

        agent = create_agent(
            model=llm,
            response_format=ToolStrategy(json_schema),
            system_prompt=system_prompt,
            tools=[],
        )

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": f"Text: {text}"}]}
        )

        if isinstance(result, dict):
            structured = result.get("structured_response", result)
            if hasattr(structured, "model_dump"):
                structured = structured.model_dump()
            return Response.json(
                {
                    "success": True,
                    "input": text,
                    "result": structured,
                    "strategy": "ToolStrategy",
                    "schema_type": "json_schema",
                }
            )

        return Response.json(
            {
                "success": True,
                "input": text,
                "result": str(result),
                "strategy": "ToolStrategy",
                "schema_type": "json_schema",
            }
        )

    # MARK: - Agent Tools Handler

    async def handle_agent_tools(self, request):
        """Handle create_agent with tools."""
        if not CREATE_AGENT_AVAILABLE:
            return Response.json(
                {"error": "create_agent is not available. Install langchain>=1.0.0"},
                status=501,
            )

        data = await request.json()
        message = data.get("message", "What's the weather in San Francisco?")
        model = data.get("model", DEFAULT_MODEL)

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        agent = create_agent(
            model=llm,
            tools=ALL_TOOLS,
        )

        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": message}]}
        )

        if isinstance(result, dict):
            if "messages" in result:
                messages = result["messages"]
                for msg in reversed(messages):
                    if hasattr(msg, "content"):
                        return Response.json(
                            {
                                "input": message,
                                "response": msg.content,
                                "full_result": str(result),
                            }
                        )
            return Response.json(
                {
                    "input": message,
                    "result": result,
                }
            )

        return Response.json(
            {
                "input": message,
                "result": str(result),
            }
        )

    # MARK: - Voice Handler

    async def handle_voice(self, request):
        """Run one spoken turn: transcribe, answer with tools, synthesize.

        Body: audio (base64 WAV/MP3), optional model. Speech models are called
        through env.AI directly; only the chat model is a LangChain model.
        """
        from js import Response as JsResponse

        data = await request.json()

        async def run_json(model, payload):
            result = await self.env.AI.run(model, convert_payload_for_binding(payload))
            return convert_binding_response_to_rest_format(result, model)["result"]

        async def run_audio(model, payload):
            # Aura returns a ReadableStream of audio bytes, not JSON.
            stream = await self.env.AI.run(model, convert_payload_for_binding(payload))
            return (await JsResponse.new(stream).arrayBuffer()).to_bytes()

        result = await run_voice_turn(
            audio_base64=data["audio"],
            llm=ChatCloudflareWorkersAI(
                model_name=data.get("model", VOICE_MODEL),
                binding=self.env.AI,
                temperature=0.0,
            ),
            run_json=run_json,
            run_audio=run_audio,
        )
        return Response.json(result)

    # MARK: - Vectorize Handlers

    def _get_vectorstore(self, include_d1: bool = False):
        """Get a CloudflareVectorize instance with bindings."""
        if not hasattr(self.env, "VECTORIZE"):
            raise ValueError(
                "VECTORIZE binding not configured. "
                "Add a [[vectorize]] section to wrangler.jsonc"
            )

        embeddings = CloudflareWorkersAIEmbeddings(
            model_name=EMBEDDING_MODEL,
            binding=self.env.AI,
        )

        d1_binding = None
        if include_d1:
            if not hasattr(self.env, "D1"):
                raise ValueError(
                    "D1 binding not configured. "
                    "Add a [[d1_databases]] section to wrangler.jsonc"
                )
            d1_binding = self.env.D1

        return CloudflareVectorize(
            embedding=embeddings,
            binding=self.env.VECTORIZE,
            d1_binding=d1_binding,
            index_name="langchain-test-persistent",
        )

    async def handle_vectorize_insert(self, request):
        """Handle inserting documents into Vectorize."""
        data = await request.json()
        texts = data.get("texts", [])
        ids = data.get("ids")
        metadatas = data.get("metadatas")
        upsert = data.get("upsert", False)
        include_d1 = data.get("include_d1", False)
        wait = data.get("wait", False)

        if not texts:
            return Response.json(
                {"error": "texts array is required"},
                status=400,
            )

        vectorstore = self._get_vectorstore(include_d1=include_d1)

        inserted_ids = await vectorstore.aadd_texts(
            texts=texts,
            ids=ids,
            metadatas=metadatas,
            upsert=upsert,
            include_d1=include_d1,
            wait=wait,
        )

        return Response.json(
            {
                "inserted_ids": inserted_ids,
                "count": len(inserted_ids),
                "include_d1": include_d1,
                "wait": wait,
            }
        )

    async def handle_vectorize_search(self, request):
        """Handle similarity search in Vectorize with optional reranking."""
        data = await request.json()
        query = data.get("query", "")
        k = data.get("k", 5)
        return_metadata = data.get("return_metadata", "all")
        include_d1 = data.get("include_d1", False)
        rerank = data.get("rerank", False)
        rerank_top_k = data.get("rerank_top_k", k)
        md_filter = data.get("md_filter")

        if not query:
            return Response.json(
                {"error": "query is required"},
                status=400,
            )

        vectorstore = self._get_vectorstore(include_d1=include_d1)

        results = await vectorstore.asimilarity_search_with_score(
            query=query,
            k=k,
            return_metadata=return_metadata,
            include_d1=include_d1,
            md_filter=md_filter,
        )

        formatted_results = []
        for doc, score in results:
            formatted_results.append(
                {
                    "id": doc.id,
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score,
                }
            )

        response_data = {
            "query": query,
            "results": formatted_results,
            "count": len(formatted_results),
            "include_d1": include_d1,
        }

        # Rerank results if requested
        if rerank and formatted_results:
            # Filter out results with empty page_content (reranker needs text)
            results_with_content = [
                r for r in formatted_results if r.get("page_content")
            ]

            if results_with_content:
                reranker = CloudflareWorkersAIReranker(
                    model_name=RERANKER_MODEL,
                    binding=self.env.AI,
                )

                # Extract texts for reranking
                texts_to_rerank = [r["page_content"] for r in results_with_content]

                # Rerank the documents
                rerank_results = await reranker.arerank(
                    query=query,
                    documents=texts_to_rerank,
                    top_k=rerank_top_k,
                )

                # Reorder results based on rerank scores
                reranked_results = []
                for rr in rerank_results:
                    original = results_with_content[rr.index]
                    reranked_results.append(
                        {
                            **original,
                            "original_score": original["score"],
                            "rerank_score": rr.score,
                        }
                    )

                response_data["results"] = reranked_results
                response_data["reranked"] = True
                response_data["reranker_model"] = RERANKER_MODEL
                response_data["filtered_empty_content"] = len(formatted_results) - len(
                    results_with_content
                )

        return Response.json(response_data)

    async def handle_vectorize_delete(self, request):
        """Handle deleting documents from Vectorize."""
        data = await request.json()
        ids = data.get("ids", [])
        include_d1 = data.get("include_d1", False)

        if not ids:
            return Response.json(
                {"error": "ids array is required"},
                status=400,
            )

        vectorstore = self._get_vectorstore(include_d1=include_d1)

        success = await vectorstore.adelete(ids=ids, include_d1=include_d1)

        return Response.json(
            {
                "deleted_ids": ids,
                "success": success,
                "include_d1": include_d1,
            }
        )

    async def handle_vectorize_info(self, request):
        """Handle getting Vectorize index info."""
        vectorstore = self._get_vectorstore()

        info = await vectorstore.aget_index_info()

        return Response.json(
            {
                "index_info": info,
            }
        )

    # MARK: - AI Search Handler

    async def handle_ai_search(self, request):
        """Handle AI Search retrieval through a Worker binding."""
        data = await request.json()
        query = data.get("query", "")
        k = data.get("k", 3)

        if not query:
            return Response.json({"error": "query is required"}, status=400)

        if not hasattr(self.env, "AI_SEARCH"):
            return Response.json(
                {"error": "AI_SEARCH binding not configured"},
                status=400,
            )

        retriever = CloudflareAISearchRetriever(
            binding=self.env.AI_SEARCH,
            k=k,
        )
        docs = await retriever.ainvoke(query, k=k)

        return Response.json(
            {
                "query": query,
                "count": len(docs),
                "results": [
                    {
                        "page_content": doc.page_content,
                        "metadata": doc.metadata,
                    }
                    for doc in docs
                ],
            }
        )

    # MARK: - Native Structured Output Handler

    async def handle_native_structured(self, request):
        """Run fixed public Pydantic examples through the existing AI binding."""
        data = await request.json()
        schemas = {
            "invoice": NativeInvoice,
            "decision": NativeSupportDecision,
            "mixed": NativeInvoiceReview,
            "image_data_url": NativeImageFacts,
            "image_base64": NativeImageFacts,
        }
        case = data["case"]
        decision = CloudflareWorkersAIDecisionModel(
            binding=self.env.AI, ai_gateway=None
        )
        extraction = CloudflareWorkersAIExtractionModel(
            binding=self.env.AI,
            ai_gateway=None,
            decision_model=decision if case == "mixed" else None,
        )
        if data.get("agent"):
            from langchain.agents.structured_output import (
                ProviderStrategy,
                ToolStrategy,
            )

            schema = schemas[case]
            strategy = data.get("strategy", "auto")
            response_format = (
                ProviderStrategy(schema)
                if strategy == "provider"
                else ToolStrategy(schema, handle_errors=False)
                if strategy == "tool"
                else schema
            )
            agent = create_agent(
                model=decision if case == "decision" else extraction,
                tools=[],
                response_format=response_format,
            )
            inputs = {"messages": data["messages"]}
            results = (
                await agent.abatch(
                    [inputs, inputs],
                    config={"max_concurrency": 1, "recursion_limit": 2},
                )
                if data.get("batch")
                else [await agent.ainvoke(inputs, config={"recursion_limit": 2})]
            )
            outputs = []
            for result in results:
                parsed = result["structured_response"]
                if not isinstance(parsed, schema):
                    raise TypeError("Agent did not return the requested Pydantic type")
                message = next(
                    message
                    for message in reversed(result["messages"])
                    if isinstance(message, AIMessage)
                )
                outputs.append(
                    {
                        "structured_response": parsed.model_dump(mode="json"),
                        "schema_type": type(parsed).__name__,
                        "raw": message.response_metadata["native"],
                    }
                )
            return Response.json(outputs if data.get("batch") else outputs[0])
        if case == "decision":
            structured = decision.with_structured_output(
                schemas[case], include_raw=True
            )
        else:
            structured = extraction.with_structured_output(
                schemas[case],
                decision_model=decision if case == "mixed" else None,
                include_raw=True,
            )
        result = await structured.ainvoke(data["state"])
        return Response.json(
            {
                "parsed": result["parsed"].model_dump(mode="json")
                if result["parsed"] is not None
                else None,
                "raw": result["raw"],
                "parsing_error": str(result["parsing_error"])
                if result["parsing_error"] is not None
                else None,
            }
        )

    # MARK: - Combined System One Handler

    async def handle_structured_system_one(self, request):
        """Run the shared example through native AI bindings and return evidence."""
        data = await request.json()
        result = await extract_announcements(
            text=data["text"],
            extraction_model=CloudflareWorkersAIExtractionModel(
                binding=self.env.AI, ai_gateway=data.get("ai_gateway")
            ),
            decision_model=CloudflareWorkersAIDecisionModel(
                binding=self.env.AI, ai_gateway=data.get("ai_gateway")
            ),
        )
        return Response.json(result)

    # MARK: - Extraction Handler

    async def handle_extraction(self, request):
        """Extract Clairic's native state/fields input through the AI binding."""
        data = await request.json()
        model = CloudflareWorkersAIExtractionModel(
            model_name=data.get("model", EXTRACTION_MODELS[0]),
            binding=self.env.AI,
            ai_gateway=data.get("ai_gateway"),
            reject_if_busy=data.get("reject_if_busy"),
        )
        result = await model.aextract(
            state=data.get("state", ""),
            fields=data["fields"],
            images=data.get("images"),
            reference_date=data.get("reference_date"),
            options=data.get("options"),
        )
        return Response.json(result)

    # MARK: - Decision Handler

    async def handle_decision(self, request):
        """Evaluate Clef's native state/questions input through the AI binding."""
        data = await request.json()
        model = CloudflareWorkersAIDecisionModel(
            model_name=data.get("model", DECISION_MODELS[0]),
            binding=self.env.AI,
            ai_gateway=data.get("ai_gateway"),
            reject_if_busy=data.get("reject_if_busy"),
        )
        result = await model.aevaluate(
            state=data["state"],
            questions=data["questions"],
            images=data.get("images"),
            audio=data.get("audio"),
            videos=data.get("videos"),
        )
        return Response.json(result)

    # MARK: - Embeddings Handler

    async def handle_embeddings(self, request):
        """Embed a query and documents over the AI binding.

        Body: model (default EMBEDDING_MODEL), optional dimensions (used by
        EmbeddingGemma 2), query and documents.
        """
        data = await request.json()
        model = data.get("model", EMBEDDING_MODEL)

        embeddings = CloudflareWorkersAIEmbeddings(
            model_name=model,
            dimensions=data.get("dimensions"),
            binding=self.env.AI,
        )
        query_vector = await embeddings.aembed_query(data.get("query", "Hello world"))
        document_vectors = await embeddings.aembed_documents(
            data.get("documents", ["Hello world"])
        )

        return Response.json(
            {
                "success": True,
                "model": model,
                "query_vector": query_vector,
                "document_vectors": document_vectors,
            }
        )

    # MARK: - Reranker Handler

    async def handle_rerank(self, request):
        """Handle reranking documents based on query relevance."""
        data = await request.json()

        query = data.get("query", "What is the capital of France?")
        documents = data.get(
            "documents",
            [
                "Paris is the capital and largest city of France.",
                "Berlin is the capital of Germany.",
                "The Eiffel Tower is located in Paris, France.",
                "London is the capital of the United Kingdom.",
            ],
        )
        top_k = data.get("top_k", len(documents))

        reranker = CloudflareWorkersAIReranker(
            model_name=RERANKER_MODEL,
            binding=self.env.AI,
        )

        results = await reranker.arerank(
            query=query,
            documents=documents,
            top_k=top_k,
            return_documents=True,
        )

        formatted_results = [
            {
                "index": r.index,
                "score": r.score,
                "text": r.text,
            }
            for r in results
        ]

        return Response.json(
            {
                "success": True,
                "query": query,
                "model": RERANKER_MODEL,
                "results": formatted_results,
                "count": len(formatted_results),
            }
        )

    # MARK: - Browser Run Handler

    async def handle_browser_run(self, request):
        """Handle a Browser Run Quick Action via the browser binding.

        Body: ``{"url": ..., "mode": "markdown" (default), "json_prompt": ...,
        "json_response_format": ..., "snapshot_formats": [...]}``.
        """
        data = await request.json()

        url = data.get("url", "https://example.com")
        mode = data.get("mode", "markdown")

        tool_kwargs = {"mode": mode, "binding": self.env.BROWSER}
        if data.get("json_prompt"):
            tool_kwargs["json_prompt"] = data["json_prompt"]
        if data.get("json_response_format"):
            tool_kwargs["json_response_format"] = data["json_response_format"]
        if data.get("snapshot_formats"):
            tool_kwargs["snapshot_formats"] = data["snapshot_formats"]

        tool = CloudflareBrowserRunTool(**tool_kwargs)
        result = await tool.ainvoke({"url": url})

        return Response.json(
            {
                "success": True,
                "mode": mode,
                "url": url,
                "result": result,
            }
        )

    async def handle_browser_run_loader(self, request):
        """Handle a Browser Run Loader mode via the browser binding.

        Body: ``{"url": ..., "mode": "markdown" (default), "elements": [...]}``.
        Note: ``mode="crawl"`` is REST-only, not supported via the binding.
        """
        data = await request.json()

        url = data.get("url", "https://example.com")
        mode = data.get("mode", "markdown")

        loader_kwargs = {"urls": [url], "mode": mode, "binding": self.env.BROWSER}
        if data.get("elements"):
            loader_kwargs["elements"] = data["elements"]

        loader = CloudflareBrowserRunLoader(**loader_kwargs)
        docs = await loader.aload()

        return Response.json(
            {
                "success": True,
                "mode": mode,
                "url": url,
                "documents": [
                    {"page_content": d.page_content, "metadata": d.metadata}
                    for d in docs
                ],
            }
        )

    # MARK: - AI Gateway Test Handler

    async def handle_ai_gateway_test(self, request):
        """Test AI Gateway with Workers AI bindings.

        Tests that ai_gateway parameter works correctly when using bindings.
        Tests chat, embeddings, and reranker with AI Gateway routing.
        """
        data = await request.json()
        gateway_id = data.get("gateway_id", "test-ai-gateway")
        test_type = data.get("test_type", "all")  # all, chat, embeddings, reranker

        results = {}

        # Test Chat with AI Gateway
        if test_type in ("all", "chat"):
            llm = ChatCloudflareWorkersAI(
                model_name=DEFAULT_MODEL,
                binding=self.env.AI,
                ai_gateway=gateway_id,
                temperature=0.7,
            )
            chat_response = await llm.ainvoke("Say 'AI Gateway test successful'")
            results["chat"] = {
                "success": True,
                "model": DEFAULT_MODEL,
                "gateway": gateway_id,
                "response": chat_response.content[:200],
            }

        # Test Embeddings with AI Gateway
        if test_type in ("all", "embeddings"):
            embeddings = CloudflareWorkersAIEmbeddings(
                model_name=EMBEDDING_MODEL,
                binding=self.env.AI,
                ai_gateway=gateway_id,
            )
            embed_result = await embeddings.aembed_query("AI Gateway test")
            results["embeddings"] = {
                "success": True,
                "model": EMBEDDING_MODEL,
                "gateway": gateway_id,
                "dimensions": len(embed_result),
            }

        # Test Reranker with AI Gateway
        if test_type in ("all", "reranker"):
            reranker = CloudflareWorkersAIReranker(
                model_name=RERANKER_MODEL,
                binding=self.env.AI,
                ai_gateway=gateway_id,
            )
            rerank_result = await reranker.arerank(
                query="test query",
                documents=["First doc", "Second doc"],
                top_k=2,
            )
            results["reranker"] = {
                "success": True,
                "model": RERANKER_MODEL,
                "gateway": gateway_id,
                "count": len(rerank_result),
            }

        return Response.json(
            {
                "success": True,
                "gateway_id": gateway_id,
                "test_type": test_type,
                "results": results,
            }
        )

    # MARK: - D1 Handlers

    async def handle_d1_health(self, request):
        """Health check for D1 binding."""
        if not hasattr(self.env, "D1"):
            return Response.json(
                {"error": "D1 binding not configured"},
                status=400,
            )

        from sqlalchemy_cloudflare_d1 import WorkerConnection

        try:
            conn = WorkerConnection(self.env.D1)
            cursor = conn.cursor()
            await cursor.execute_async("SELECT 1 as value")
            row = cursor.fetchone()
            conn.close()

            return Response.json(
                {
                    "status": "healthy",
                    "database": "connected",
                    "value": row[0] if row else None,
                }
            )
        except Exception as e:
            return Response.json(
                {
                    "status": "unhealthy",
                    "error": str(e),
                },
                status=500,
            )

    async def handle_d1_create_table(self, request):
        """Create a table in D1."""
        if not hasattr(self.env, "D1"):
            return Response.json({"error": "D1 binding not configured"}, status=400)

        data = await request.json()
        table_name = data.get("table_name", "test_table")
        if error := _d1_table_name_error(table_name):
            return error

        from sqlalchemy_cloudflare_d1 import WorkerConnection

        try:
            conn = WorkerConnection(self.env.D1)
            cursor = conn.cursor()
            await cursor.execute_async(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id TEXT PRIMARY KEY,
                    text TEXT,
                    namespace TEXT,
                    metadata TEXT
                )
            """)
            conn.close()

            return Response.json(
                {
                    "success": True,
                    "table_name": table_name,
                }
            )
        except Exception as e:
            return Response.json(
                {
                    "success": False,
                    "error": str(e),
                },
                status=500,
            )

    async def handle_d1_insert(self, request):
        """Insert records into D1."""
        if not hasattr(self.env, "D1"):
            return Response.json({"error": "D1 binding not configured"}, status=400)

        data = await request.json()
        table_name = data.get("table_name", "test_table")
        if error := _d1_table_name_error(table_name):
            return error
        records = data.get("records", [])

        if not records:
            return Response.json({"error": "records array is required"}, status=400)

        from sqlalchemy_cloudflare_d1 import WorkerConnection

        try:
            conn = WorkerConnection(self.env.D1)
            cursor = conn.cursor()

            for record in records:
                sql = (
                    f"INSERT OR REPLACE INTO {table_name} "
                    "(id, text, namespace, metadata) VALUES (?, ?, ?, ?)"
                )
                await cursor.execute_async(
                    sql,
                    (
                        record.get("id"),
                        record.get("text"),
                        record.get("namespace", ""),
                        record.get("metadata", "{}"),
                    ),
                )

            conn.close()

            return Response.json(
                {
                    "success": True,
                    "inserted": len(records),
                }
            )
        except Exception as e:
            return Response.json(
                {
                    "success": False,
                    "error": str(e),
                },
                status=500,
            )

    async def handle_d1_query(self, request):
        """Query D1 table."""
        if not hasattr(self.env, "D1"):
            return Response.json({"error": "D1 binding not configured"}, status=400)

        data = await request.json()
        table_name = data.get("table_name", "test_table")
        if error := _d1_table_name_error(table_name):
            return error
        ids = data.get("ids", [])

        from sqlalchemy_cloudflare_d1 import WorkerConnection

        try:
            conn = WorkerConnection(self.env.D1)
            cursor = conn.cursor()

            if ids:
                placeholders = ",".join(["?" for _ in ids])
                sql = (
                    f"SELECT id, text, namespace, metadata FROM {table_name} "
                    f"WHERE id IN ({placeholders})"
                )
                await cursor.execute_async(sql, tuple(ids))
            else:
                sql = f"SELECT id, text, namespace, metadata FROM {table_name}"
                await cursor.execute_async(sql)

            rows = cursor.fetchall()
            conn.close()

            results = []
            for row in rows:
                results.append(
                    {
                        "id": row[0],
                        "text": row[1],
                        "namespace": row[2],
                        "metadata": row[3],
                    }
                )

            return Response.json(
                {
                    "success": True,
                    "results": results,
                    "count": len(results),
                }
            )
        except Exception as e:
            return Response.json(
                {
                    "success": False,
                    "error": str(e),
                },
                status=500,
            )

    async def handle_d1_drop_table(self, request):
        """Drop a D1 table."""
        if not hasattr(self.env, "D1"):
            return Response.json({"error": "D1 binding not configured"}, status=400)

        data = await request.json()
        table_name = data.get("table_name", "test_table")
        if error := _d1_table_name_error(table_name):
            return error

        from sqlalchemy_cloudflare_d1 import WorkerConnection

        try:
            conn = WorkerConnection(self.env.D1)
            cursor = conn.cursor()
            await cursor.execute_async(f"DROP TABLE IF EXISTS {table_name}")
            conn.close()

            return Response.json(
                {
                    "success": True,
                    "table_name": table_name,
                }
            )
        except Exception as e:
            return Response.json(
                {
                    "success": False,
                    "error": str(e),
                },
                status=500,
            )

    # MARK: - Multi-Modal Handler

    async def handle_multi_modal(self, request):
        """Handle multi-modal image input via native AI binding.

        Accepts a base64-encoded image and a text prompt, constructs a
        HumanMessage with content blocks, and invokes the model.

        Request body:
            - model: Workers AI model name (optional, defaults to DEFAULT_MODEL)
            - image_base64: base64-encoded PNG/JPEG image data
            - prompt: text prompt to accompany the image (optional)
        """
        data = await request.json()
        model = data.get("model", DEFAULT_MODEL)
        image_base64 = data.get("image_base64", "")
        prompt = data.get("prompt", "Describe this image in one sentence.")

        if not image_base64:
            return Response.json(
                {"error": "image_base64 is required"},
                status=400,
            )

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
        )

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_base64}",
                    },
                },
            ]
        )

        response = await llm.ainvoke([message])

        # Extract text content
        content = response.content
        if isinstance(content, list):
            text_parts = [
                b.get("text", "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            content = " ".join(text_parts)

        return Response.json(
            {
                "model": model,
                "prompt": prompt,
                "response": content,
                "content_type": type(response.content).__name__,
            }
        )

    # MARK: - Session Affinity Handler

    async def handle_session_affinity(self, request):
        """Handle chat with session affinity (prompt caching) via binding.

        Passes session_id through to the binding options to enable
        x-session-affinity routing to the same model instance.

        Request body:
            - model: Workers AI model name (optional, defaults to DEFAULT_MODEL)
            - message: User message text
            - session_id: Session identifier for prompt caching
        """
        data = await request.json()
        model = data.get("model", DEFAULT_MODEL)
        message = data.get("message", "Hello!")
        session_id = data.get("session_id", "test-session")

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.7,
            session_id=session_id,
        )

        response = await llm.ainvoke(message)

        content = response.content
        if isinstance(content, list):
            text_parts = [
                b.get("text", "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            content = " ".join(text_parts)

        return Response.json(
            {
                "response": content,
                "model": model,
                "session_id": session_id,
            }
        )

    # MARK: - Sampling Params Handler

    async def handle_sampling_params(self, request):
        """Handle chat with explicit sampling params via the binding.

        Reports which params survived MODEL_BEHAVIORS translation alongside
        the model's answer, so tests can tell a param that was actually sent
        from one the registry silently dropped.

        Request body:
            - model: Workers AI model name (optional, defaults to DEFAULT_MODEL)
            - message: User message text
            - top_k / repetition_penalty / max_tokens: sampling params (optional)
            - tool_choice: tool name or "required" to force a tool call (optional)
        """
        data = await request.json()
        model = data.get("model", DEFAULT_MODEL)
        message = data.get("message", "Say 'Hello World' and nothing else.")
        tool_choice = data.get("tool_choice")

        sampling_params = {
            name: data[name]
            for name in ("top_k", "repetition_penalty", "max_tokens")
            if data.get(name) is not None
        }

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
            **sampling_params,
        )

        # Private, but it is the only way to observe what the registry left in
        # the request body -- the stripping it verifies is silent by design.
        sent_params = llm._translate_params_for_model(dict(llm._default_params))

        runnable = llm
        if tool_choice:
            runnable = llm.bind_tools([get_weather], tool_choice=tool_choice)

        response = await runnable.ainvoke(message)

        content = response.content
        if isinstance(content, list):
            text_parts = [
                b.get("text", "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            content = " ".join(text_parts)

        return Response.json(
            {
                "model": model,
                "response": content,
                "requested_params": sampling_params,
                "sent_params": {
                    name: sent_params[name]
                    for name in sampling_params
                    if name in sent_params
                },
                "tool_calls": [
                    {"name": tc["name"], "args": tc["args"]}
                    for tc in (response.tool_calls or [])
                ],
            }
        )

    # MARK: - Dynamic Route Handler

    @staticmethod
    def _split_content(content):
        """Split an AIMessage content into (text, reasoning).

        Reasoning models return content blocks; everything else returns a
        plain string.
        """
        if not isinstance(content, list):
            return content, None

        text_parts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        thinking_parts = [
            b.get("thinking", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "thinking"
        ]
        return (
            " ".join(text_parts),
            thinking_parts[0] if thinking_parts else None,
        )

    async def handle_dynamic_route(self, request):
        """Exercise an AI Gateway route over the AI binding.

        The route resolves server-side, so the model string is
        ``dynamic/<route name>`` and the gateway id is required -- without it
        the binding raises ``AiGatewayError: 7003``. Streaming is omitted
        because bindings do not support it.

        Request body:
            - model: ``dynamic/<route name>``
            - gateway_id: AI Gateway id the route lives on
            - mode: invoke (default), batch, tools, multi-turn, structured,
              structured-json-schema, vision, or reasoning
            - message / text / messages: input for the selected mode
            - allowed_models: optional Auto Router candidate model list
        """
        data = await request.json()
        model = data.get("model", DEFAULT_MODEL)
        gateway_id = data.get("gateway_id")
        mode = data.get("mode", "invoke")

        llm = ChatCloudflareWorkersAI(
            model_name=model,
            binding=self.env.AI,
            temperature=0.0,
            ai_gateway=gateway_id,
            aig_allowed_models=data.get("allowed_models"),
            aig_session_id=data.get("aig_session_id"),
            aig_turn_id=data.get("aig_turn_id"),
            aig_no_session_affinity=data.get("aig_no_session_affinity", False),
        )

        result = {"model": model, "gateway_id": gateway_id, "mode": mode}

        if mode == "batch":
            messages = data.get("messages", ["Say 'Hello'", "Say 'World'"])
            responses = await llm.abatch(messages)
            result["results"] = [self._split_content(r.content)[0] for r in responses]
            result["results_metadata"] = [r.response_metadata for r in responses]
            result["count"] = len(responses)
            return Response.json(result)

        if mode in ("structured", "structured-json-schema"):
            text = data.get(
                "text", "Acme Corp announced a partnership with TechGiant Inc."
            )
            kwargs = {"method": "json_schema"} if mode.endswith("json-schema") else {}
            structured_llm = llm.with_structured_output(
                Data, include_raw=True, **kwargs
            )
            extracted = await structured_llm.ainvoke(
                f"Extract announcements from this text:\n\n{text}"
            )
            result["response_metadata"] = extracted["raw"].response_metadata
            if extracted["parsing_error"] is not None:
                raise extracted["parsing_error"]
            extracted = extracted["parsed"]
            if isinstance(extracted, Data):
                extracted = extracted.model_dump()
            result["extracted"] = extracted
            return Response.json(result)

        if mode in ("tools", "multi-turn"):
            message = data.get("message", "What's the weather in San Francisco?")
            llm_with_tools = llm.bind_tools(
                ALL_TOOLS, tool_choice=data.get("tool_choice")
            )
            messages = [HumanMessage(content=message)]
            first = await llm_with_tools.ainvoke(messages)
            result["response_metadata"] = first.response_metadata
            result["tool_calls"] = [
                {"name": tc["name"], "args": tc["args"]}
                for tc in (first.tool_calls or [])
            ]

            if mode == "tools" or not first.tool_calls:
                return Response.json(result)

            tool_call = first.tool_calls[0]
            tool_result = (
                get_weather.invoke(tool_call["args"])
                if tool_call["name"] == "get_weather"
                else get_stock_price.invoke(tool_call["args"])
            )
            messages.append(first)
            messages.append(
                ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call.get("id", "unknown"),
                    name=tool_call["name"],
                )
            )
            final = await llm_with_tools.ainvoke(messages)
            result["response_metadata"] = final.response_metadata
            result["tool_result"] = tool_result
            result["final_response"] = self._split_content(final.content)[0]
            return Response.json(result)

        if mode == "vision":
            image_base64 = data["image_base64"]
            message = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": data.get("message", "Describe this image briefly."),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                    },
                ]
            )
            response = await llm.ainvoke([message])
            result["response"] = self._split_content(response.content)[0]
            result["response_metadata"] = response.response_metadata
            return Response.json(result)

        # invoke / reasoning: same call, the reasoning mode just asks for a
        # prompt that makes the model think and reports the thinking block.
        default_message = (
            "What is 25 * 37? Think step by step."
            if mode == "reasoning"
            else "Say 'Hello World' and nothing else."
        )
        response = await llm.ainvoke(data.get("message", default_message))
        text, reasoning = self._split_content(response.content)
        result["response_metadata"] = response.response_metadata
        result["response"] = text
        result["reasoning_content"] = reasoning
        result["has_reasoning_content"] = reasoning is not None
        result["content_type"] = type(response.content).__name__
        if model == "cloudflare/auto":
            result["response_metadata"] = response.response_metadata
        return Response.json(result)

    # MARK: - Reject If Busy Handler

    async def handle_reject_if_busy(self, request):
        """Run a binding call with the rejectIfBusy capacity option.

        The binding only reads rejectIfBusy from the options argument of
        ``env.AI.run()`` -- it is ignored inside the model input object -- so
        the response echoes the options object the client actually built,
        letting tests assert the flag reached the third argument rather than
        waiting for a 429/3040 that is not reproducible on demand.

        Request body:
            - target: chat (default), embeddings, or rerank
            - model: Workers AI model name (chat only)
            - reject_if_busy: bool, defaults to True
            - message / text / query / documents: input for the target
        """
        from langchain_cloudflare.bindings import create_binding_run_options

        data = await request.json()
        target = data.get("target", "chat")
        reject_if_busy = data.get("reject_if_busy", True)

        result = {"target": target, "reject_if_busy": reject_if_busy}

        if target == "embeddings":
            embeddings = CloudflareWorkersAIEmbeddings(
                model_name=EMBEDDING_MODEL,
                binding=self.env.AI,
                reject_if_busy=reject_if_busy,
            )
            vector = await embeddings.aembed_query(data.get("text", "Hello world"))
            result["model"] = EMBEDDING_MODEL
            result["dimensions"] = len(vector)
            run_options = create_binding_run_options(
                gateway_id=embeddings.ai_gateway,
                reject_if_busy=embeddings.reject_if_busy,
            )

        elif target == "rerank":
            reranker = CloudflareWorkersAIReranker(
                model_name=RERANKER_MODEL,
                binding=self.env.AI,
                reject_if_busy=reject_if_busy,
            )
            ranked = await reranker.arerank(
                query=data.get("query", "What is the capital of France?"),
                documents=data.get(
                    "documents",
                    [
                        "Paris is the capital of France.",
                        "Berlin is the capital of Germany.",
                    ],
                ),
            )
            result["model"] = RERANKER_MODEL
            result["count"] = len(ranked)
            run_options = create_binding_run_options(
                gateway_id=reranker.ai_gateway,
                reject_if_busy=reranker.reject_if_busy,
            )

        else:
            model = data.get("model", DEFAULT_MODEL)
            llm = ChatCloudflareWorkersAI(
                model_name=model,
                binding=self.env.AI,
                temperature=0.0,
                reject_if_busy=reject_if_busy,
            )
            response = await llm.ainvoke(
                data.get("message", "Say 'Hello World' and nothing else.")
            )
            content, _ = self._split_content(response.content)
            result["model"] = model
            result["response"] = content
            run_options = create_binding_run_options(
                gateway_id=llm.ai_gateway,
                session_id=llm.session_id,
                reject_if_busy=llm.reject_if_busy,
            )

        # Normalize the JS proxy back to a plain dict for the JSON response.
        if run_options is not None and hasattr(run_options, "to_py"):
            run_options = run_options.to_py()
        result["run_options"] = run_options

        return Response.json(result)
