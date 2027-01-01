"""Cloudflare Workers AI Chat wrapper."""

# MARK: - Imports
from __future__ import annotations

import json
import uuid
import warnings
from functools import cached_property
from operator import itemgetter
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
)

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import (
    BaseChatModel,
    LangSmithParams,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    InvalidToolCall,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.messages.tool import ToolCallChunk, tool_call_chunk
from langchain_core.output_parsers import (
    JsonOutputParser,
    PydanticOutputParser,
)
from langchain_core.output_parsers.openai_tools import (
    JsonOutputKeyToolsParser,
    PydanticToolsParser,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableMap,
    RunnablePassthrough,
)
from langchain_core.tools import BaseTool
from langchain_core.utils import (
    from_env,
    get_pydantic_field_names,
    secret_from_env,
)
from langchain_core.utils.function_calling import (
    convert_to_openai_tool,
)
from langchain_core.utils.pydantic import is_basemodel_subclass
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    model_validator,
)
from typing_extensions import Self

from ._errors import TokenErrors
from ._gateway_domain import GatewayDomain, gateway_domain_headers, workers_ai_url
from ._options import apply_reject_if_busy

# MARK: - Model Behavior Registry


class ModelBehavior(BaseModel):
    """Defines model-specific behaviors and capabilities for Workers AI models.

    This class captures the differences between how various models handle
    tool calling, structured output, and API parameters.
    """

    model_config = ConfigDict(frozen=True)

    embed_tool_calls_in_content: bool = Field(
        default=False,
        description=(
            "When True, embeds tool call JSON in the content field alongside "
            "the tool_calls array. Required for Llama models in multi-turn "
            "tool calling conversations."
        ),
    )

    unsupported_params: tuple = Field(
        default=(),
        description=(
            "API parameters that should be removed before sending requests. "
            "These params cause errors for this model family."
        ),
    )

    response_format_param: str = Field(
        default="response_format",
        description=(
            "The parameter name for structured output. Most models use "
            "'response_format' (OpenAI style), but Mistral uses 'guided_json'."
        ),
    )

    supports_reasoning_content: bool = Field(
        default=False,
        description=(
            "When True, the model may return a 'reasoning_content' field in "
            "its response message. This is surfaced as content blocks on the "
            "AIMessage, consistent with langchain-anthropic and "
            "langchain-google-genai. When reasoning is present, content "
            "becomes a list of typed blocks: "
            '[{"type": "thinking", "thinking": "..."}, '
            '{"type": "text", "text": "..."}]. '
            "Currently Qwen, GLM, GPT-OSS, and Kimi models expose this."
        ),
    )

    use_json_object_for_structured_output: bool = Field(
        default=False,
        description=(
            "When True, with_structured_output uses response_format json_object "
            "instead of tool calling. Use for models that produce unreliable "
            "structured output via tool calling. The model is prompted with the "
            "schema and constrained to valid JSON output."
        ),
    )

    json_schema_mode: Literal["json_object", "guided_json", "json_schema_rf"] = Field(
        default="json_object",
        description=(
            "How to implement method='json_schema' for this model family. "
            "'json_object': bind response_format=json_object and inject schema "
            "into a system message (default, works for most models). "
            "'guided_json': bind guided_json=<schema> directly, no injection "
            "(Mistral). "
            "'json_schema_rf': bind response_format={type: json_schema, "
            "json_schema: <schema>}, no injection (GPT-OSS / OpenAI-compatible)."
        ),
    )

    forced_tool_as_json_schema: bool = Field(
        default=False,
        description=(
            "When True, a request that forces one tool is sent with that tool's "
            "parameters as an enforced response_format json_schema, and the JSON "
            "reply is returned as the tool call. Use for models whose forced "
            "tool arguments do not follow nested schemas."
        ),
    )


def _transform_response_format_to_guided_json(
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Transform response_format to guided_json for Mistral models."""
    if "response_format" in params:
        response_format = params.pop("response_format")
        if isinstance(response_format, dict):
            if response_format.get("type") == "json_schema":
                # Extract the schema from json_schema format
                json_schema = response_format.get("json_schema", {})
                schema = json_schema.get("schema", json_schema)
                params["guided_json"] = schema
            elif response_format.get("type") == "json_object":
                # For simple json_object mode, use empty schema
                params["guided_json"] = {}
    return params


def _normalize_response_format_for_cloudflare(
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Normalize OpenAI-style response_format to Cloudflare Workers AI format.

    OpenAI uses a nested structure for json_schema:
        {"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}

    Cloudflare Workers AI expects the schema directly:
        {"type": "json_schema", "json_schema": {...schema...}}

    If the json_schema value contains a nested "schema" key (OpenAI format),
    extract it and place it directly under json_schema.
    """
    if "response_format" not in params:
        return params

    response_format = params["response_format"]
    if not isinstance(response_format, dict):
        return params

    if response_format.get("type") != "json_schema":
        return params

    json_schema = response_format.get("json_schema", {})
    if not isinstance(json_schema, dict):
        return params

    # Detect OpenAI nested format: {"name": "...", "schema": {...}}
    if "schema" in json_schema and "name" in json_schema:
        params["response_format"] = {
            "type": "json_schema",
            "json_schema": json_schema["schema"],
        }

    return params


# MARK: - Model Behavior Registry Entries
_REASONING_BEHAVIOR = ModelBehavior(
    embed_tool_calls_in_content=False,
    supports_reasoning_content=True,
)

MODEL_BEHAVIORS: Dict[str, ModelBehavior] = {
    # GLM 5.3 accepts every sampling param the legacy "glm" entry strips
    # (top_k, repetition_penalty, max_tokens and forced tool_choice all
    # verified live, 3/3), so it needs no unsupported_params of its own. It
    # must stay ahead of the "glm" key: get_model_behavior() returns the first
    # substring match in insertion order, and "glm" matches glm-5.3 too.
    "glm-5.3": _REASONING_BEHAVIOR,
    # glm-4.7-flash only. Verified live, 3/3 each: max_tokens returns null
    # content and repetition_penalty times out, while top_k and tool_choice
    # both work and so are passed through.
    "glm": ModelBehavior(
        embed_tool_calls_in_content=False,
        unsupported_params=("max_tokens", "repetition_penalty"),
        supports_reasoning_content=True,
    ),
    "gemma": ModelBehavior(
        embed_tool_calls_in_content=False,
        supports_reasoning_content=True,
        use_json_object_for_structured_output=True,
    ),
    "gpt-oss": ModelBehavior(
        embed_tool_calls_in_content=False,
        supports_reasoning_content=True,
        json_schema_mode="json_schema_rf",
        # Even with tool_choice forced, gpt-oss sometimes answers with
        # reasoning + text content blocks (raw JSON in a text block) instead
        # of an actual tool call -- same unreliable-tool-calling category as
        # gemma/mistral. Route through the already-configured json_schema_rf
        # path instead, which reproduced reliably (3/3) for a case observed
        # failing via tool calling.
        use_json_object_for_structured_output=True,
    ),
    "deepseek": _REASONING_BEHAVIOR,
    # Inkling returns 502 AiError 8005 for any forced tool_choice ("required"
    # or a named function), 5/5 live, while "auto" still calls the tool.
    # Dropping tool_choice lets create_agent's ToolStrategy work.
    "inkling": ModelBehavior(
        embed_tool_calls_in_content=False,
        unsupported_params=("tool_choice",),
        supports_reasoning_content=True,
    ),
    "kimi": _REASONING_BEHAVIOR,
    "llama": ModelBehavior(embed_tool_calls_in_content=True),
    "mistral": ModelBehavior(
        embed_tool_calls_in_content=False,
        unsupported_params=("tool_choice",),
        response_format_param="guided_json",
        json_schema_mode="json_object",
        # tool_choice is unsupported (above), so the model is always free
        # to skip calling the bound tool and answer in prose instead --
        # tool-calling-based structured output is unreliable for the same
        # reason it is for gemma. Route through the json_object path
        # (already configured via json_schema_mode) instead.
        use_json_object_for_structured_output=True,
    ),
    "nemotron": _REASONING_BEHAVIOR,
    # PhoneLLM calls flat tools reliably but gets nested tool arguments wrong,
    # repeatably at temperature 0 and even when the tool is forced, so
    # create_agent's structured output never validates. Enforcing the same
    # schema through response_format was correct 12/12 live.
    "phonellm": ModelBehavior(
        use_json_object_for_structured_output=True,
        forced_tool_as_json_schema=True,
    ),
    "qwen": _REASONING_BEHAVIOR,
}

DEFAULT_MODEL_BEHAVIOR = ModelBehavior()

# Default max_tokens floor applied to reasoning-capable models' json_schema_rf/
# json_object structured-output binding when the caller hasn't set max_tokens
# themselves. See with_structured_output()'s use for why this exists. 2048
# still let the reasoning phase alone exhaust the budget often enough to be
# noticeable in testing; 4096 leaves more headroom without being unbounded.
_REASONING_STRUCTURED_OUTPUT_MIN_MAX_TOKENS = 4096

# AI Gateway dynamic routes are addressed as "dynamic/<route name>". The route
# name is chosen by the user, so it carries no information about the model.
_DYNAMIC_ROUTE_PREFIX = "dynamic/"
_AUTO_ROUTER_MODEL = "cloudflare/auto"


def get_model_behavior(model_name: str) -> ModelBehavior:
    """Get the behavior configuration for a model.

    Matches model name against known model families and returns
    the appropriate behavior config. Falls back to default for unknown models.

    AI Gateway dynamic routes (``dynamic/<route name>``) and Auto Router
    (``cloudflare/auto``) never family-match: the serving model resolves
    server-side and may change between calls. ``dynamic/mistral-backup`` is
    not necessarily Mistral. Returning defaults also means these routes
    never receive the reasoning structured-output ``max_tokens`` floor in
    :meth:`ChatCloudflareWorkersAI.with_structured_output`.

    Args:
        model_name: The full model identifier
            (e.g., "@cf/meta/llama-3.3-70b-instruct-fp8-fast")

    Returns:
        ModelBehavior configuration for this model family
    """
    model_lower = model_name.lower()
    if (
        model_lower.startswith(_DYNAMIC_ROUTE_PREFIX)
        or model_lower == _AUTO_ROUTER_MODEL
    ):
        return DEFAULT_MODEL_BEHAVIOR
    for family, behavior in MODEL_BEHAVIORS.items():
        if family in model_lower:
            return behavior
    return DEFAULT_MODEL_BEHAVIOR


# MARK: - Helper Functions


def _normalize_message_content(content: Any) -> str:
    """Normalize model content into a string accepted by AIMessage."""
    if content is None:
        return ""
    if isinstance(content, dict):
        return json.dumps(content)
    if isinstance(content, str):
        return content
    return str(content)


# MARK: - ChatCloudflareWorkersAI
class ChatCloudflareWorkersAI(BaseChatModel):
    """`Cloudflare Workers AI` Chat large language models API.

    To use, you should have the
    environment variables ``CF_AI_API_TOKEN`` and ``CF_ACCOUNT_ID``
    set with your API token and account ID.

    Alternatively, when running in a Cloudflare Python Worker, you can pass
    the Workers AI binding directly via the ``binding`` parameter.

    Any parameters that are valid to be passed to the Cloudflare Workers AI API call
    can be passed in, even if not explicitly saved on this class.

    Setup:
        Install ``langchain-cloudflare`` and set environment variables:

        .. code-block:: bash

            pip install -U langchain-cloudflare
            export CF_AI_API_TOKEN="your-api-token"
            export CF_ACCOUNT_ID="your-account-id"

    Usage in Python Workers:
        When running in a Cloudflare Python Worker, you can use the
        Workers AI binding directly for better performance:

        .. code-block:: python

            from workers import WorkerEntrypoint, Response
            from langchain_cloudflare import ChatCloudflareWorkersAI

            class Default(WorkerEntrypoint):
                async def fetch(self, request):
                    llm = ChatCloudflareWorkersAI(
                        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                        binding=self.env.AI,  # Pass the AI binding
                    )
                    response = await llm.ainvoke("Hello!")
                    return Response.json({"response": response.content})

    Key init args — completion params:
        model: str
            Name of Cloudflare Workers AI model to use. E.g.
            "@cf/meta/llama-3.1-8b-instruct".
        temperature: float
            Sampling temperature. Ranges from 0.0 to 1.0.
        max_tokens: Optional[int]
            Max number of tokens to generate.
        top_p: Optional[float]
            Adjusts the creativity of the AI's responses
            by controlling how many possible words it considers.
            Lower values make outputs more predictable;
            higher values allow for more varied and creative responses.
            Ranges from 0.0 to 2.0.
        top_k: Optional[int]
            Limits the AI to choose from the top 'k' most probable words.
            Lower values make responses more focused;
            higher values introduce more variety and potential surprises.
            Ranges from 1 to 50
        frequency_penalty: Optional[float]
            Decreases the likelihood of the model repeating the same lines verbatim.
            Ranges from 0.0 to 2.0.
        presence_penalty: Optional[float]
            Increases the likelihood of the model introducing new topics.
            Ranges from 0.0 to 2.0.
        repetition_penalty: Optional[float]
            Penalty for repeated tokens.
            Ranges from 0.0 to 2.0.
        model_kwargs: Dict[str, Any]
            Holds any model parameters valid for API call not
            explicitly specified.

    Key init args — client params:
        timeout: Union[float, Tuple[float, float], Any, None]
            Timeout for requests.
        max_retries: int
            Max number of retries.
        api_token: Optional[str]
            Cloudflare API token. If not passed in will be read
            from env var CF_AI_API_TOKEN.
        account_id: Optional[str]
            Cloudflare account ID. If not passed in will be read
            from env var CF_ACCOUNT_ID.
        base_url: Optional[str]
            Base URL path for API requests, leave blank if not using a proxy
            or service emulator.
        endpoint_format: Literal["workers_ai", "openai_compatible"]
            REST endpoint format. Defaults to native Workers AI run endpoints.
            Set to ``"openai_compatible"`` to use chat completions endpoints.
        binding: Optional[Any]
            Workers AI binding (env.AI) for use in Python Workers.
            When provided, uses the binding instead of REST API calls.
    """

    client: Any = Field(default=None, exclude=True)  #: :meta private:
    async_client: Any = Field(default=None, exclude=True)  #: :meta private:
    binding: Any = Field(default=None, exclude=True)
    """Workers AI binding (env.AI) for use in Python Workers."""
    model: str = Field(alias="model_name")
    """Model name to use."""
    temperature: float = 0.7
    """What sampling temperature to use."""
    top_p: Optional[float] = None
    """Controls creativity."""
    top_k: Optional[int] = None
    """Controls diversity by limiting to top k tokens, higher values = more diverse."""
    frequency_penalty: Optional[float] = None
    """Penalizes repeated lines verbatim. Range from 0.0 to 2.0."""
    presence_penalty: Optional[float] = None
    """Penalizes repeated topics. Range from 0.0 to 2.0."""
    repetition_penalty: Optional[float] = None
    """Penalty for repeated tokens. Range from 0.0 to 2.0."""
    stop: Optional[Union[List[str], str]] = Field(default=None, alias="stop_sequences")
    """Default stop sequences."""
    model_kwargs: Dict[str, Any] = Field(default_factory=dict)
    """Holds any model parameters valid for API call not explicitly specified."""
    api_token: Optional[SecretStr] = Field(
        alias="cloudflare_api_token",
        default_factory=secret_from_env("CF_AI_API_TOKEN", default=None),
    )
    """Automatically inferred from env var `CF_AI_API_TOKEN` if not provided."""
    account_id: Optional[str] = Field(
        alias="cloudflare_account_id",
        default_factory=from_env("CF_ACCOUNT_ID", default=None),
    )
    """Automatically inferred from env var `CF_ACCOUNT_ID` if not provided."""
    base_url: Optional[str] = Field(
        alias="cloudflare_api_base", default_factory=from_env("BASE_URL", default=None)
    )
    """Base URL path for API requests"""
    ai_gateway: Optional[str] = Field(
        alias="cloudflare_ai_gateway",
        default_factory=from_env("AI_GATEWAY", default=None),
    )
    gateway_domain: GatewayDomain = None
    """AI Gateway custom domain (``ai.example.com``) to send REST calls to.

    Replaces ``account_id``, ``ai_gateway`` and ``base_url``, because the
    hostname identifies the account and gateway. Requires ``gateway_token``.
    """
    gateway_token: Optional[SecretStr] = None
    """AI Gateway Run token for ``gateway_domain``. Must differ from ``api_token``."""
    aig_allowed_models: Optional[List[str]] = None
    """Explicit Auto Router candidate models on AI Gateway.

    Sent as ``cf-aig-allowed-models`` for REST calls when ``ai_gateway`` is set.
    Required for ``model="cloudflare/auto"`` to keep candidates on Workers AI.
    Choose candidates that support the input types and features used by calls.
    For an AI binding, sent in the third argument to ``env.AI.run()`` as an
    ``extraHeaders`` entry.
    """
    aig_session_id: Optional[str] = None
    """Auto Router conversation ID (``cf-aig-session-id``)."""
    aig_turn_id: Optional[str] = None
    """Auto Router turn ID (``cf-aig-turn-id``), shared by follow-up calls."""
    aig_no_session_affinity: bool = False
    """Disable Auto Router model affinity (``cf-aig-no-session-affinity``)."""
    reject_if_busy: Optional[bool] = None
    """Fail fast instead of queueing when Workers AI is at capacity.

    When True, a request that would otherwise wait in the capacity queue is
    rejected immediately with HTTP 429 and Cloudflare error code 3040
    ("Capacity temporarily exceeded, please try again"). Works on both the
    REST paths (sent as ``options.rejectIfBusy`` in the request body) and the
    Workers AI binding (sent in the options argument to ``env.AI.run()``,
    which is the only place the binding reads it from).
    """
    endpoint_format: Literal["workers_ai", "openai_compatible"] = "workers_ai"
    """REST endpoint format to use.

    ``"workers_ai"`` uses the Workers AI native run endpoint:
    ``/ai/run/{model}``. ``"openai_compatible"`` uses the chat completions
    endpoint and includes ``model`` in the JSON payload:
    ``/ai/v1/chat/completions``.

    Both are unified endpoints as of the Workers AI / AI Gateway unification
    (see https://blog.cloudflare.com/workers-ai-gateway-unification/): when
    ``ai_gateway`` is set, requests still go to these same paths on
    ``api.cloudflare.com``, routed through the gateway via a
    ``cf-aig-gateway-id`` header rather than a separate
    ``gateway.ai.cloudflare.com`` host/path.

    AI Gateway dynamic routes (``model="dynamic/<route name>"``) resolve over
    REST only with ``"openai_compatible"``, because ``/ai/run/{model}``
    rejects ``dynamic/<route>`` with ``7000 No route for that URI``. Pairing a
    dynamic route with ``"workers_ai"`` over REST raises a ValueError at
    construction rather than failing on the first request.
    """
    request_timeout: Union[float, Tuple[float, float], Any, None] = Field(
        default=None, alias="timeout"
    )
    """Timeout for requests to Cloudflare API. Can be float, httpx.Timeout or None."""
    max_retries: int = 2
    """Maximum number of retries to make when generating."""
    n: int = 1
    """Number of chat completions to generate for each prompt."""
    max_tokens: Optional[int] = None
    """Maximum number of tokens to generate."""
    default_query: Union[Mapping[str, object], None] = None
    # Configure a custom httpx client. See the
    # [httpx documentation](https://www.python-httpx.org/api/#client) for more details.
    http_client: Union[Any, None] = None
    """Optional httpx.Client."""
    http_async_client: Union[Any, None] = None
    """Optional httpx.AsyncClient. Only used for async invocations. Must specify
        http_client as well if you'd like a custom client for sync invocations."""

    # MARK: - Session Affinity (Prompt Caching)
    session_id: Optional[str] = None
    """Session ID for prompt caching via x-session-affinity header.
    Routes requests to the same model instance to enable cache hits.
    See: https://developers.cloudflare.com/workers-ai/features/prompt-caching/"""

    # MARK: - AI Gateway Request Handling
    aig_request_timeout: Optional[int] = None
    """AI Gateway request timeout in milliseconds. Triggers fallbacks or retries
    if a provider takes too long to respond. Only used with ai_gateway.
    Sets the cf-aig-request-timeout header."""
    aig_max_attempts: Optional[int] = None
    """Maximum number of retry attempts for AI Gateway. Only used with ai_gateway.
    Sets the cf-aig-max-attempts header."""
    aig_retry_delay: Optional[int] = None
    """Delay between retries in milliseconds for AI Gateway. Only used with ai_gateway.
    Sets the cf-aig-retry-delay header."""
    aig_backoff: Optional[str] = None
    """Backoff strategy for AI Gateway retries: "constant", "linear", or "exponential".
    Only used with ai_gateway. Sets the cf-aig-backoff header."""

    model_config = ConfigDict(
        populate_by_name=True,
    )

    @model_validator(mode="before")
    @classmethod
    def build_extra(cls, values: Dict[str, Any]) -> Any:
        """Build extra kwargs from additional params that were passed in."""
        all_required_field_names = get_pydantic_field_names(cls)
        extra = values.get("model_kwargs", {})
        for field_name in list(values):
            if field_name in extra:
                raise ValueError(f"Found {field_name} supplied twice.")
            if field_name not in all_required_field_names:
                warnings.warn(
                    f"""WARNING! {field_name} is not default parameter.
                    {field_name} was transferred to model_kwargs.
                    Please confirm that {field_name} is what you intended."""
                )
                extra[field_name] = values.pop(field_name)

        invalid_model_kwargs = all_required_field_names.intersection(extra.keys())
        if invalid_model_kwargs:
            raise ValueError(
                f"Parameters {invalid_model_kwargs} should be specified explicitly. "
                f"Instead they were passed in as part of `model_kwargs` parameter."
            )

        values["model_kwargs"] = extra
        return values

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Validate that api token and account ID exist in environment."""
        if self.n < 1:
            raise ValueError("n must be at least 1.")
        if self.temperature == 0:
            self.temperature = 1e-8

        if self.model.lower() != _AUTO_ROUTER_MODEL and (
            self.aig_session_id or self.aig_turn_id or self.aig_no_session_affinity
        ):
            raise ValueError(
                "Auto Router session and turn controls require model='cloudflare/auto'."
            )

        if self.model.lower() == _AUTO_ROUTER_MODEL:
            if not self.ai_gateway and not self.gateway_domain:
                raise ValueError("Auto Router requires ai_gateway.")
            if not self.aig_allowed_models or any(
                not model.startswith("@cf/") for model in self.aig_allowed_models
            ):
                raise ValueError(
                    "Auto Router requires aig_allowed_models containing only "
                    "Workers AI model IDs (@cf/...)."
                )

        # If binding is provided, skip REST API setup
        if self.binding is not None:
            if self.gateway_domain:
                raise ValueError(TokenErrors.GATEWAY_DOMAIN_WITH_BINDING)
            if self.endpoint_format != "workers_ai":
                raise ValueError(
                    "endpoint_format='openai_compatible' is only supported for "
                    "REST API calls. Workers AI bindings use env.AI.run() and "
                    "do not expose a chat completions endpoint."
                )
            # When using binding, we don't need api_token or account_id
            return self

        if (
            self.model.lower().startswith(_DYNAMIC_ROUTE_PREFIX)
            and self.endpoint_format == "workers_ai"
        ):
            raise ValueError(
                f"model={self.model!r} is an AI Gateway dynamic route, which "
                "over REST resolves only with "
                "endpoint_format='openai_compatible'. The default "
                "'workers_ai' format builds the model into the request URL, "
                "and /ai/run/{model} rejects a route name with "
                "400 code 7000 'No route for that URI'. Pass "
                "endpoint_format='openai_compatible', which sends the model "
                "in the request body instead."
            )

        if (
            self.model.lower() == _AUTO_ROUTER_MODEL
            and self.endpoint_format == "workers_ai"
        ):
            raise ValueError(
                "Auto Router requires endpoint_format='openai_compatible' "
                "for REST calls."
            )

        if not self.api_token:
            raise ValueError(
                "A Cloudflare API token must be provided either through "
                "the api_token parameter or "
                "CF_AI_API_TOKEN environment variable. "
                "Alternatively, when running in a Python Worker, you can "
                "pass the 'binding' parameter (env.AI) instead."
            )

        if not self.account_id and not self.gateway_domain:
            raise ValueError(
                "A Cloudflare account ID must be provided either through "
                "the account_id parameter or "
                "CF_ACCOUNT_ID environment variable. "
                "Alternatively, when running in a Python Worker, you can "
                "pass the 'binding' parameter (env.AI) instead."
            )

        try:
            import httpx

            # Unified endpoint (see
            # https://blog.cloudflare.com/workers-ai-gateway-unification/):
            # AI Gateway routing no longer uses a separate
            # gateway.ai.cloudflare.com host -- requests always go to the
            # standard Workers AI endpoint, gated through cf-aig-gateway-id
            # below instead.
            base_url = self.base_url or "https://api.cloudflare.com/client/v4"

            # Build request headers
            headers: Dict[str, str] = {
                "Authorization": f"Bearer {self.api_token.get_secret_value()}",
            }

            if self.gateway_domain:
                headers.update(
                    gateway_domain_headers(self.api_token, self.gateway_token)
                )

            # Session affinity for prompt caching
            if self.session_id:
                headers["x-session-affinity"] = self.session_id

            # AI Gateway routing and request handling headers
            if self.ai_gateway and not self.gateway_domain:
                headers["cf-aig-gateway-id"] = self.ai_gateway
            if self.ai_gateway or self.gateway_domain:
                if self.aig_allowed_models:
                    headers["cf-aig-allowed-models"] = ",".join(self.aig_allowed_models)
                if self.model.lower() == _AUTO_ROUTER_MODEL:
                    if self.aig_session_id:
                        headers["cf-aig-session-id"] = self.aig_session_id
                    if self.aig_turn_id:
                        headers["cf-aig-turn-id"] = self.aig_turn_id
                    if self.aig_no_session_affinity:
                        headers["cf-aig-no-session-affinity"] = "true"
                if self.aig_request_timeout is not None:
                    headers["cf-aig-request-timeout"] = str(self.aig_request_timeout)
                if self.aig_max_attempts is not None:
                    headers["cf-aig-max-attempts"] = str(self.aig_max_attempts)
                if self.aig_retry_delay is not None:
                    headers["cf-aig-retry-delay"] = str(self.aig_retry_delay)
                if self.aig_backoff is not None:
                    headers["cf-aig-backoff"] = self.aig_backoff

            # Configure the httpx client
            if not self.client:
                self.client = httpx.Client(
                    base_url=base_url,
                    timeout=self.request_timeout,  # type: ignore
                    headers=headers,
                )

            if not self.async_client:
                self.async_client = httpx.AsyncClient(
                    base_url=base_url,
                    timeout=self.request_timeout,  # type: ignore
                    headers=headers,
                )

        except ImportError:
            raise ImportError(
                "Could not import httpx python package. "
                "Please install it with `pip install httpx`."
            )

        return self

    # MARK: - Serializable Overrides
    @property
    def lc_secrets(self) -> Dict[str, str]:
        return {"api_token": "CF_AI_API_TOKEN"}

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """Return whether this model can be serialized by Langchain."""
        return False

    @cached_property
    def _model_behavior(self) -> ModelBehavior:
        """Get the behavior configuration for this model.

        Returns model-specific settings for tool calling format,
        supported parameters, etc. Cached for performance.
        """
        return get_model_behavior(self.model)

    # MARK: - BaseChatModel Overrides
    @property
    def _llm_type(self) -> str:
        """Return type of model."""
        return "cloudflare-workers-ai-chat"

    def _get_ls_params(
        self, stop: Optional[List[str]] = None, **kwargs: Any
    ) -> LangSmithParams:
        """Get standard params for tracing."""
        params = self._get_invocation_params(stop=stop, **kwargs)
        ls_params = LangSmithParams(
            ls_provider="cloudflare-workers-ai",
            ls_model_name=params.get("model", self.model),
            ls_model_type="chat",
            ls_temperature=params.get("temperature", self.temperature),
        )
        if ls_max_tokens := params.get("max_tokens", self.max_tokens):
            ls_params["ls_max_tokens"] = ls_max_tokens
        if ls_stop := stop or params.get("stop", None) or self.stop:
            ls_params["ls_stop"] = ls_stop if isinstance(ls_stop, list) else [ls_stop]
        return ls_params

    # MARK: - Forced Tool Choice Emulation
    def _forced_text_tool(self, params: Dict[str, Any]) -> Optional[str]:
        """Return the forced tool when the reply will carry its arguments as text.

        This covers models with ``forced_tool_as_json_schema``, and models whose
        ``tool_choice`` is stripped. The latter cannot be forced to call a tool,
        so they sometimes answer a forced request (for example create_agent's
        structured-output tool) with the arguments as JSON text.
        Only a choice that names one tool, or ``"required"`` with exactly one
        tool bound, identifies which tool that text belongs to.
        """
        if (
            "tool_choice" not in self._model_behavior.unsupported_params
            and not self._model_behavior.forced_tool_as_json_schema
        ):
            return None
        tool_choice = params.get("tool_choice")
        names = [
            tool.get("function", {}).get("name")
            for tool in params.get("tools") or []
            if isinstance(tool, dict)
        ]
        if isinstance(tool_choice, dict):
            name = tool_choice.get("function", {}).get("name")
            return name if name in names else None
        if tool_choice == "required" and len(names) == 1:
            return names[0]
        return None

    def _constrain_forced_tool(
        self, params: Dict[str, Any], tool_name: Optional[str]
    ) -> Dict[str, Any]:
        """Enforce the forced tool's parameters as the reply's JSON schema.

        The tool stays in the request, with ``tool_choice="none"``, because its
        descriptions tell the model what to put in each field. A
        ``response_format`` set by the caller is left alone.
        """
        if (
            not tool_name
            or not self._model_behavior.forced_tool_as_json_schema
            or "response_format" in params
        ):
            return params
        schema = next(
            tool["function"].get("parameters", {})
            for tool in params["tools"]
            if tool.get("function", {}).get("name") == tool_name
        )
        return {
            **params,
            "tool_choice": "none",
            "response_format": {"type": "json_schema", "json_schema": schema},
        }

    @staticmethod
    def _apply_forced_tool_call(result: ChatResult, tool_name: Optional[str]) -> None:
        """Turn a JSON text answer into a call to the forced tool, in place.

        Accepts a JSON object, optionally fenced as a ```json block or wrapped
        in a one-element list. Anything else is left unchanged.
        """
        if not tool_name or not result.generations:
            return
        message = result.generations[0].message
        if not isinstance(message, AIMessage) or message.tool_calls:
            return
        if not isinstance(message.content, str):
            return
        text = message.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1] if "\n" in text else ""
            text = text.rsplit("```", 1)[0].strip()
        try:
            args = json.loads(text)
        except ValueError:
            return
        if isinstance(args, list) and len(args) == 1:
            args = args[0]
        if not isinstance(args, dict):
            return
        message.tool_calls = [
            {
                "name": tool_name,
                "args": args,
                "id": f"call_{uuid.uuid4()}",
                "type": "tool_call",
            }
        ]
        message.content = ""

    # MARK: - Tool Call Extraction
    def _extract_tool_calls_from_content(self, content: str) -> List[Dict[str, Any]]:
        """Extract tool calls from content if it appears to be a JSON tool call."""
        tool_calls: List[Dict[str, Any]] = []

        # Only attempt to parse if content looks like JSON
        if (
            not content
            or not isinstance(content, str)
            or not (
                (content.startswith("{") and content.endswith("}"))
                or (content.startswith("[") and content.endswith("]"))
            )
        ):
            return tool_calls

        try:
            content_json = json.loads(content)

            # Handle direct top-level tool_calls array format
            if isinstance(content_json, dict) and "tool_calls" in content_json:
                for tool_call in content_json["tool_calls"]:
                    if (
                        isinstance(tool_call, dict)
                        and "name" in tool_call
                        and "arguments" in tool_call
                    ):
                        tool_id = tool_call.get("id", f"call_{uuid.uuid4()}")
                        tool_calls.append(
                            {
                                "id": tool_id,
                                "name": tool_call["name"],
                                "args": tool_call["arguments"],
                                "type": "function",
                            }
                        )
                return tool_calls

            # Check for result.tool_calls format
            if isinstance(content_json, dict) and "result" in content_json:
                result = content_json["result"]
                if isinstance(result, dict) and "tool_calls" in result:
                    for tool_call in result["tool_calls"]:
                        if (
                            isinstance(tool_call, dict)
                            and "name" in tool_call
                            and "arguments" in tool_call
                        ):
                            tool_id = tool_call.get("id", f"call_{uuid.uuid4()}")
                            tool_calls.append(
                                {
                                    "id": tool_id,
                                    "name": tool_call["name"],
                                    "args": tool_call["arguments"],
                                    "type": "function",
                                }
                            )
                    return tool_calls

            # Handle single tool call format
            if isinstance(content_json, dict):
                # Direct tool call format
                if "name" in content_json and (
                    "arguments" in content_json or "parameters" in content_json
                ):
                    args = content_json.get(
                        "arguments", content_json.get("parameters", {})
                    )
                    tool_id = content_json.get("id", f"call_{uuid.uuid4()}")
                    tool_calls.append(
                        {
                            "id": tool_id,
                            "name": content_json["name"],
                            "args": args,
                            "type": "function",
                        }
                    )
                    return tool_calls

                # OpenAI format with function property
                if "function" in content_json and isinstance(
                    content_json["function"], dict
                ):
                    name = content_json["function"].get("name")
                    args_str = content_json["function"].get("arguments", "{}")

                    if name:
                        try:
                            args = (
                                json.loads(args_str)
                                if isinstance(args_str, str)
                                else args_str
                            )
                            tool_calls.append(
                                {
                                    "id": content_json.get(
                                        "id", f"call_{uuid.uuid4()}"
                                    ),
                                    "name": name,
                                    "args": args,
                                    "type": "function",
                                }
                            )
                        except json.JSONDecodeError:
                            tool_calls.append(
                                {
                                    "id": content_json.get(
                                        "id", f"call_{uuid.uuid4()}"
                                    ),
                                    "name": name,
                                    "args": {"raw_args": args_str},
                                    "type": "function",
                                }
                            )
                        return tool_calls

            # Handle multiple tool calls in an array
            if isinstance(content_json, list):
                for item in content_json:
                    if isinstance(item, dict):
                        # Direct format
                        if "name" in item and (
                            "arguments" in item or "parameters" in item
                        ):
                            args = item.get("arguments", item.get("parameters", {}))
                            tool_id = item.get("id", f"call_{uuid.uuid4()}")
                            tool_calls.append(
                                {
                                    "id": tool_id,
                                    "name": item["name"],
                                    "args": args,
                                    "type": "function",
                                }
                            )
                        # OpenAI format
                        elif "function" in item and isinstance(item["function"], dict):
                            name = item["function"].get("name")
                            args_str = item["function"].get("arguments", "{}")

                            if name:
                                try:
                                    args = (
                                        json.loads(args_str)
                                        if isinstance(args_str, str)
                                        else args_str
                                    )
                                    tool_calls.append(
                                        {
                                            "id": item.get(
                                                "id", f"call_{uuid.uuid4()}"
                                            ),
                                            "name": name,
                                            "args": args,
                                            "type": "function",
                                        }
                                    )
                                except json.JSONDecodeError:
                                    tool_calls.append(
                                        {
                                            "id": item.get(
                                                "id", f"call_{uuid.uuid4()}"
                                            ),
                                            "name": name,
                                            "args": {"raw_args": args_str},
                                            "type": "function",
                                        }
                                    )
        except json.JSONDecodeError:
            # Not valid or complete JSON yet
            pass

        return tool_calls

    def _translate_params_for_model(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Translate parameters for model-specific API differences.

        Uses the model behavior registry to apply appropriate transformations.
        See MODEL_BEHAVIORS for model-specific configurations.
        """
        behavior = self._model_behavior

        # Remove unsupported parameters
        for param in behavior.unsupported_params:
            params.pop(param, None)

        # Handle response_format translation if model uses different param name
        if (
            behavior.response_format_param != "response_format"
            and "response_format" in params
        ):
            params = _transform_response_format_to_guided_json(params)

        # Normalize OpenAI-style response_format to Cloudflare format
        # (e.g. from langchain create_agent ProviderStrategy)
        params = _normalize_response_format_for_cloudflare(params)

        return params

    def _get_api_url(self) -> str:
        """Return the REST API path for the configured endpoint format.

        Same path whether or not ai_gateway is set -- AI Gateway routing is
        done via the cf-aig-gateway-id header (see validate_environment), not
        a separate URL, since the Workers AI / AI Gateway unification.
        """
        if self.gateway_domain:
            if self.endpoint_format == "workers_ai":
                return workers_ai_url(self.gateway_domain, self.model)
            if self.model.startswith("@cf/"):
                return workers_ai_url(self.gateway_domain, "v1/chat/completions")
            # Dynamic routes and Auto Router resolve in the gateway itself.
            return f"https://{self.gateway_domain}/v1/chat/completions"
        if self.endpoint_format == "openai_compatible":
            return f"accounts/{self.account_id}/ai/v1/chat/completions"
        return f"accounts/{self.account_id}/ai/run/{self.model}"

    def _create_request_payload(
        self,
        message_dicts: List[Dict[str, Any]],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build the model input object for the configured endpoint format.

        Deliberately carries no ``options`` key: this same object is handed to
        the binding as the model input, where Cloudflare's docs are explicit
        that rejectIfBusy is ignored and must travel in the run options
        argument instead. REST senders add it with :meth:`_rest_body`.
        """
        if self.endpoint_format == "openai_compatible":
            return {
                **params,
                "model": self.model,
                "messages": message_dicts,
            }

        return {"messages": message_dicts, **params}

    def _rest_body(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Wrap a model input object as a REST request body.

        Both endpoint formats take a top-level ``options`` object, so this is
        the single place the REST paths (sync, async, and both streaming
        variants) add it.
        """
        return apply_reject_if_busy(payload, self.reject_if_busy)

    def _auto_router_response_metadata(
        self,
        response_headers: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        """Add Auto Router's HTTP routing details to standard model metadata."""
        if self.model.lower() != _AUTO_ROUTER_MODEL:
            return {}

        headers = response_headers or {}
        metadata: Dict[str, Any] = {"requested_model": self.model}
        routed_model = headers.get("cf-aig-routed-model")
        if routed_model and routed_model != self.model:
            metadata["model_name"] = routed_model

        gateway_metadata = {}
        for header, key in (
            ("cf-aig-routing-reason", "routing_reason"),
            ("cf-aig-routing-decision-id", "routing_decision_id"),
            ("cf-aig-request-id", "request_id"),
        ):
            if value := headers.get(header):
                gateway_metadata[key] = value

        if gateway_metadata:
            metadata["ai_gateway"] = gateway_metadata
        return metadata

    @staticmethod
    def _streaming_safe_usage(usage: Dict[str, Any]) -> Dict[str, Any]:
        """Drop usage fields that can't survive per-chunk merging.

        Workers AI reports `usage` on every streamed chunk, not just the
        last one. `prompt_tokens`/`completion_tokens`/`total_tokens` are
        per-chunk deltas that langchain_core's merge_dicts sums correctly
        (it auto-adds matching int keys) -- but `neurons` is a float, and
        merge_dicts has no rule for combining two floats under the same
        key, so ChatGenerationChunk.__add__ raises TypeError the moment a
        stream produces more than one chunk with usage data.
        """
        return {k: v for k, v in usage.items() if k != "neurons"}

    def _response_model_metadata(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Keep resolved model identity separate from the requested route.

        A route with no reported model has unknown identity; its name must not
        be presented as the model that served the request.
        """
        is_route = self.model.startswith(_DYNAMIC_ROUTE_PREFIX) or (
            self.model.lower() == _AUTO_ROUTER_MODEL
        )
        model = response.get("model")
        if (
            not isinstance(model, str)
            or not model
            or model.startswith(_DYNAMIC_ROUTE_PREFIX)
            or model.lower() == _AUTO_ROUTER_MODEL
        ):
            model = None if is_route else self.model
        metadata = {"model_name": model}
        if is_route:
            metadata["requested_model"] = self.model
        return metadata

    def _create_openai_stream_chunk(
        self,
        chunk: Dict[str, Any],
        *,
        include_model_metadata: bool = True,
        tool_call_sources: Optional[Set[str]] = None,
    ) -> Optional[ChatGenerationChunk]:
        """Convert an OpenAI-compatible SSE chunk to a LangChain chunk."""
        metadata = {}
        model = chunk.get("model")
        if (
            include_model_metadata
            and isinstance(model, str)
            and model
            and not model.startswith("dynamic/")
        ):
            metadata = self._response_model_metadata(chunk)
        choices = chunk.get("choices") or []
        if not choices:
            return (
                ChatGenerationChunk(
                    message=AIMessageChunk(content="", response_metadata=metadata)
                )
                if metadata
                else None
            )

        choice = choices[0]
        delta = choice.get("delta") or choice.get("message") or {}
        response_text = _normalize_message_content(delta.get("content", ""))

        tool_call_chunks = _convert_delta_to_tool_call_chunks(delta)
        if tool_call_sources is not None:
            source = "delta" if choice.get("delta") else "message"
            tool_call_chunks = _keep_first_source(
                tool_call_chunks, source, tool_call_sources
            )

        generation_info = {}
        if "usage" in chunk:
            generation_info["usage"] = self._streaming_safe_usage(chunk["usage"])

        return ChatGenerationChunk(
            message=AIMessageChunk(
                content=response_text,
                response_metadata=metadata,
                tool_call_chunks=tool_call_chunks,
            ),
            generation_info=generation_info or None,
        )

    # MARK: - Generate
    def _generate(  # type: ignore
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> ChatResult:
        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {
            **params,
            **kwargs,
        }
        forced_tool = self._forced_text_tool(params)

        # Translate parameters for model-specific differences
        params = self._translate_params_for_model(params)
        params = self._constrain_forced_tool(params, forced_tool)

        # Create the request payload
        payload = self._create_request_payload(message_dicts, params)

        # Use binding if available (for Python Workers)
        if self.binding is not None:
            # Bindings are async-only, so we need to run in an event loop
            import asyncio

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            response_data, binding_headers = loop.run_until_complete(
                self._call_binding(payload)
            )
        else:
            # Use REST API (httpx client)
            api_url = self._get_api_url()

            # Make the API request
            response = self.client.post(api_url, json=self._rest_body(payload))
            response.raise_for_status()
            response_data = response.json()

        result = self._create_chat_result(
            response_data,
            response_headers=(
                response.headers if self.binding is None else binding_headers
            ),
        )
        self._apply_forced_tool_call(result, forced_tool)
        return result

    async def _agenerate(  # type: ignore
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> ChatResult:
        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {
            **params,
            **kwargs,
        }
        forced_tool = self._forced_text_tool(params)
        params = self._translate_params_for_model(params)
        params = self._constrain_forced_tool(params, forced_tool)

        # Create the request payload
        payload = self._create_request_payload(message_dicts, params)

        # Use binding if available (for Python Workers)
        if self.binding is not None:
            response_data, binding_headers = await self._call_binding(payload)
        else:
            # Use REST API (httpx async client)
            api_url = self._get_api_url()

            # Make the API request
            response = await self.async_client.post(
                api_url, json=self._rest_body(payload)
            )
            response.raise_for_status()
            response_data = response.json()

        result = self._create_chat_result(
            response_data,
            response_headers=(
                response.headers if self.binding is None else binding_headers
            ),
        )
        self._apply_forced_tool_call(result, forced_tool)
        return result

    # MARK: - Streaming
    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream completion for Cloudflare Workers AI."""
        # Streaming is not supported via bindings
        if self.binding is not None:
            raise NotImplementedError(
                "Streaming is not yet supported when using Workers bindings. "
                "Use non-streaming methods (invoke/ainvoke) or switch to REST API "
                "by providing api_token and account_id instead of binding."
            )

        message_dicts, params = self._create_message_dicts(messages, stop)
        params = {**params, **kwargs, "stream": True}
        params = self._translate_params_for_model(params)

        # Create the request payload
        api_url = self._get_api_url()
        payload = self._create_request_payload(message_dicts, params)

        # Make the streaming API request
        with self.client.stream(
            "POST", api_url, json=self._rest_body(payload)
        ) as response:
            response.raise_for_status()
            router_metadata = self._auto_router_response_metadata(
                response_headers=response.headers
            )
            router_metadata_sent = False
            accumulated_content = ""
            model_metadata_sent = False
            tool_call_sources: Set[str] = set()
            tool_calls_detected = False

            for line in response.iter_lines():
                # Handle both string and bytes cases
                if isinstance(line, bytes):
                    # Convert bytes to string if needed
                    line_str = line.decode("utf-8")
                else:
                    line_str = line

                if not line_str or line_str.startswith("data: [DONE]"):
                    continue

                if line_str.startswith("data: "):
                    line_str = line_str[6:]  # Remove "data: " prefix

                try:
                    chunk = json.loads(line_str)
                except json.JSONDecodeError:
                    continue

                if "choices" in chunk:
                    generation_chunk = self._create_openai_stream_chunk(
                        chunk,
                        include_model_metadata=not model_metadata_sent,
                        tool_call_sources=tool_call_sources,
                    )
                    if generation_chunk is None:
                        continue
                    if not router_metadata_sent and router_metadata:
                        generation_chunk.message.response_metadata.update(
                            router_metadata
                        )
                        router_metadata_sent = True
                    if generation_chunk.message.response_metadata.get("model_name"):
                        model_metadata_sent = True

                    if run_manager:
                        run_manager.on_llm_new_token(
                            generation_chunk.text,
                            chunk=generation_chunk,
                        )

                    yield generation_chunk

                # Process streaming response
                elif "streamed_data" in chunk:
                    # Handle streamed_data format from Cloudflare
                    for stream_chunk in chunk["streamed_data"]:
                        response_text = stream_chunk.get("response", "")
                        accumulated_content += response_text

                        # Initialize generation_info
                        generation_info = {}
                        if "usage" in stream_chunk:
                            generation_info["usage"] = self._streaming_safe_usage(
                                stream_chunk["usage"]
                            )

                        # Check for tool calls in accumulated content
                        tool_calls = []

                        # Only try to extract tool calls if
                        # we haven't already detected them
                        if not tool_calls_detected:
                            tool_calls = self._extract_tool_calls_from_content(
                                accumulated_content
                            )
                            if tool_calls:
                                tool_calls_detected = True

                        tool_calls = _keep_first_source(
                            tool_calls, "streamed_data", tool_call_sources
                        )
                        # Create the message chunk -
                        # if tool calls exist, don't include content
                        if tool_calls:
                            message_chunk = AIMessageChunk(
                                content="",
                                tool_calls=tool_calls,  # type: ignore
                            )
                        else:
                            message_chunk = AIMessageChunk(
                                content=response_text
                                if not tool_calls_detected
                                else "",
                            )

                        generation_chunk = ChatGenerationChunk(
                            message=message_chunk,
                            generation_info=generation_info or None,
                        )

                        if run_manager:
                            run_manager.on_llm_new_token(
                                "" if tool_calls else generation_chunk.text,
                                chunk=generation_chunk,
                            )

                        yield generation_chunk

                elif "response" in chunk:
                    # Handle direct response format
                    response_text = chunk.get("response", "")
                    accumulated_content += response_text

                    # Check for tool calls
                    tool_calls = []

                    # Only try to extract tool calls if we haven't already detected them
                    if not tool_calls_detected:
                        # First check if there are explicit tool_calls in the response
                        if "tool_calls" in chunk:
                            for tc in chunk["tool_calls"]:
                                if "name" in tc and "arguments" in tc:
                                    tool_id = tc.get("id", str(uuid.uuid4()))
                                    tool_calls.append(
                                        {
                                            "id": tool_id,
                                            "name": tc["name"],
                                            "args": tc["arguments"],
                                            "type": "function",
                                        }
                                    )
                            tool_calls_detected = True
                        else:
                            # Try to extract from content
                            tool_calls = self._extract_tool_calls_from_content(
                                accumulated_content
                            )
                            if tool_calls:
                                tool_calls_detected = True

                    tool_calls = _keep_first_source(
                        tool_calls, "response", tool_call_sources
                    )
                    # Create message chunk based on whether we have tool calls
                    if tool_calls:
                        message_chunk = AIMessageChunk(
                            content="",  # Use None, not empty string
                            tool_calls=tool_calls,  # type: ignore
                        )
                    else:
                        message_chunk = AIMessageChunk(
                            content=response_text if not tool_calls_detected else "",
                        )

                    generation_info = {}
                    if "usage" in chunk:
                        generation_info["usage"] = self._streaming_safe_usage(
                            chunk["usage"]
                        )

                    generation_chunk = ChatGenerationChunk(
                        message=message_chunk, generation_info=generation_info or None
                    )

                    if run_manager:
                        run_manager.on_llm_new_token(
                            "" if tool_calls else generation_chunk.text,
                            chunk=generation_chunk,
                        )

                    yield generation_chunk

        if not model_metadata_sent:
            metadata = self._response_model_metadata({})
            if not router_metadata_sent:
                metadata.update(router_metadata)
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", response_metadata=metadata)
            )

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        # Streaming is not supported via bindings
        if self.binding is not None:
            raise NotImplementedError(
                "Streaming is not yet supported when using Workers bindings. "
                "Use non-streaming methods (invoke/ainvoke) or switch to REST API "
                "by providing api_token and account_id instead of binding."
            )

        message_dicts, params = self._create_message_dicts(messages, stop)

        params = {**params, **kwargs, "stream": True}
        params = self._translate_params_for_model(params)

        # Create the request payload
        api_url = self._get_api_url()
        payload = self._create_request_payload(message_dicts, params)

        # Make the streaming API request
        async with self.async_client.stream(
            "POST", api_url, json=self._rest_body(payload)
        ) as response:
            response.raise_for_status()
            router_metadata = self._auto_router_response_metadata(
                response_headers=response.headers
            )
            router_metadata_sent = False

            accumulated_content = ""
            model_metadata_sent = False
            tool_call_sources: Set[str] = set()

            async for line in response.aiter_lines():
                # Handle both string and bytes cases
                if isinstance(line, bytes):
                    # Convert bytes to string if needed
                    line_str = line.decode("utf-8")
                else:
                    line_str = line

                if not line_str or line_str.startswith("data: [DONE]"):
                    continue

                if line_str.startswith("data: "):
                    line_str = line_str[6:]  # Remove "data: " prefix

                try:
                    chunk = json.loads(line_str)
                except json.JSONDecodeError:
                    continue

                if "choices" in chunk:
                    generation_chunk = self._create_openai_stream_chunk(
                        chunk,
                        include_model_metadata=not model_metadata_sent,
                        tool_call_sources=tool_call_sources,
                    )
                    if generation_chunk is None:
                        continue
                    if not router_metadata_sent and router_metadata:
                        generation_chunk.message.response_metadata.update(
                            router_metadata
                        )
                        router_metadata_sent = True
                    if generation_chunk.message.response_metadata.get("model_name"):
                        model_metadata_sent = True

                    if run_manager:
                        await run_manager.on_llm_new_token(
                            token=generation_chunk.text,
                            chunk=generation_chunk,
                        )

                    yield generation_chunk

                # Handle the streamed_data format
                elif "streamed_data" in chunk:
                    for stream_chunk in chunk["streamed_data"]:
                        response_text = stream_chunk.get("response", "")
                        accumulated_content += response_text

                        # Check if this is the final chunk with usage data
                        generation_info = {}
                        if "usage" in stream_chunk:
                            generation_info["usage"] = self._streaming_safe_usage(
                                stream_chunk["usage"]
                            )

                        # Check for tool calls in accumulated content
                        tool_calls = []
                        try:
                            if (
                                accumulated_content.startswith("{")
                                and accumulated_content.endswith("}")
                            ) or (
                                accumulated_content.startswith("[")
                                and accumulated_content.endswith("]")
                            ):
                                content_json = json.loads(accumulated_content)
                                if (
                                    isinstance(content_json, dict)
                                    and "name" in content_json
                                    and "parameters" in content_json
                                ):
                                    # Found a tool call in JSON format
                                    tool_call_id = content_json.get(
                                        "id", f"call_{hash(str(content_json))}"
                                    )
                                    tool_calls = [
                                        {
                                            "id": tool_call_id,
                                            "name": content_json["name"],
                                            "args": content_json["parameters"],
                                        }
                                    ]
                        except json.JSONDecodeError:
                            # Not a complete JSON yet, continue streaming
                            pass

                        tool_calls = _keep_first_source(
                            tool_calls, "streamed_data", tool_call_sources
                        )
                        message_chunk = AIMessageChunk(
                            content=response_text if response_text is not None else "",
                            tool_calls=tool_calls,  # type: ignore
                        )

                        generation_chunk = ChatGenerationChunk(
                            message=message_chunk,
                            generation_info=generation_info or None,
                        )

                        if run_manager:
                            await run_manager.on_llm_new_token(
                                token=generation_chunk.text,
                                chunk=generation_chunk,
                            )

                        yield generation_chunk

                # Handle direct response format (as in previous implementation)
                elif "response" in chunk:
                    # Accumulate content to check for potential tool calls
                    response_text = chunk.get("response", "")
                    accumulated_content += response_text

                    # Check if the response is a complete
                    # JSON that might contain a tool call
                    tool_calls = []
                    try:
                        if (
                            accumulated_content.startswith("{")
                            and accumulated_content.endswith("}")
                        ) or (
                            accumulated_content.startswith("[")
                            and accumulated_content.endswith("]")
                        ):
                            content_json = json.loads(accumulated_content)
                            if (
                                isinstance(content_json, dict)
                                and "name" in content_json
                                and "parameters" in content_json
                            ):
                                # Found a tool call in JSON format
                                tool_call_id = content_json.get(
                                    "id", f"call_{hash(str(content_json))}"
                                )
                                tool_calls = [
                                    {
                                        "id": tool_call_id,
                                        "name": content_json["name"],
                                        "args": content_json["parameters"],
                                    }
                                ]
                                response_text = (
                                    ""  # Empty the response text since it's a tool call
                                )
                    except json.JSONDecodeError:
                        # Not a complete JSON yet, continue streaming
                        pass

                    tool_calls = _keep_first_source(
                        tool_calls, "response", tool_call_sources
                    )
                    message_chunk = AIMessageChunk(
                        content=response_text if response_text is not None else "",
                        tool_calls=tool_calls,  # type: ignore
                    )

                    generation_info = {}

                    # Include usage stats when available
                    if "usage" in chunk:
                        generation_info["usage"] = self._streaming_safe_usage(
                            chunk["usage"]
                        )

                    generation_chunk = ChatGenerationChunk(
                        message=message_chunk, generation_info=generation_info or None
                    )

                    if run_manager:
                        await run_manager.on_llm_new_token(
                            token=generation_chunk.text,
                            chunk=generation_chunk,
                        )

                    yield generation_chunk

        if not model_metadata_sent:
            metadata = self._response_model_metadata({})
            if not router_metadata_sent:
                metadata.update(router_metadata)
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", response_metadata=metadata)
            )

    # MARK: - Internal Methods
    async def _call_binding(
        self, payload: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, str]]]:
        """Call the Workers AI binding with the given payload.

        Args:
            payload: The request payload (messages, parameters, etc.)

        Returns:
            Response data in REST API format and Auto Router response headers.
        """
        from .bindings import (
            convert_binding_response_to_rest_format,
            convert_payload_for_binding,
            create_binding_run_options,
        )

        # Convert payload to JS-compatible format for Pyodide
        js_payload = convert_payload_for_binding(payload)

        # Create options for the binding (gateway + session affinity +
        # rejectIfBusy, which the binding only reads from this argument)
        is_auto_router = self.model.lower() == _AUTO_ROUTER_MODEL
        run_options = create_binding_run_options(
            gateway_id=self.ai_gateway,
            session_id=self.session_id,
            reject_if_busy=self.reject_if_busy,
            aig_allowed_models=self.aig_allowed_models,
            aig_session_id=self.aig_session_id if is_auto_router else None,
            aig_turn_id=self.aig_turn_id if is_auto_router else None,
            aig_no_session_affinity=self.aig_no_session_affinity and is_auto_router,
            return_raw_response=is_auto_router,
        )

        # Call the binding with optional options
        if run_options is not None:
            response = await self.binding.run(self.model, js_payload, run_options)
        else:
            response = await self.binding.run(self.model, js_payload)

        response_headers = None
        if is_auto_router:
            if not response.ok:
                raise RuntimeError(
                    f"Workers AI binding request failed with HTTP {response.status}"
                )
            response_headers = {
                header: value
                for header in (
                    "cf-aig-routed-model",
                    "cf-aig-routing-reason",
                    "cf-aig-routing-decision-id",
                    "cf-aig-request-id",
                )
                if (value := response.headers.get(header))
            }
            response = await response.json()

        # Convert to REST API format that _create_chat_result expects
        return (
            convert_binding_response_to_rest_format(response, self.model),
            response_headers,
        )

    @property
    def _default_params(self) -> Dict[str, Any]:
        """Get the default parameters for calling Cloudflare Workers AI API."""
        params = {
            "temperature": self.temperature,
            "stop": self.stop,
            **self.model_kwargs,
        }
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.top_k is not None:
            params["top_k"] = self.top_k
        if self.repetition_penalty is not None:
            params["repetition_penalty"] = self.repetition_penalty
        if self.frequency_penalty is not None:
            params["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            params["presence_penalty"] = self.presence_penalty
        return params

    def _create_chat_result(
        self,
        response: Dict[str, Any],
        response_headers: Optional[Mapping[str, str]] = None,
    ) -> ChatResult:
        generations = []
        router_metadata = self._auto_router_response_metadata(
            response_headers=response_headers,
        )

        # Extract the response data
        if "result" in response:  # type: ignore
            response_result = response["result"]
        else:
            response_result = response

        # Handle both old Workers AI format and OpenAI-compatible format
        # Old format: {"result": {"response": "..."}}
        # OpenAI format: {"result": {"choices": [{"message": {"content": "..."}}]}}
        if "choices" in response_result and response_result["choices"]:
            # OpenAI-compatible format (used by Qwen and other models)
            choice = response_result["choices"][0]
            message_data = choice.get("message", {})
            content = _normalize_message_content(message_data.get("content", ""))
            # Token usage in OpenAI format is at the top level of result
            token_usage = response_result.get("usage", {})
        else:
            # Old Workers AI format
            content = _normalize_message_content(response_result.get("response", ""))
            token_usage = response_result.get("usage", {})
            message_data = {}  # No message data in old format
        tool_calls = []

        # Handle tool_calls directly from the response
        # First check for tool_calls in OpenAI message format
        if message_data.get("tool_calls"):
            raw_tool_calls = message_data["tool_calls"]
            for raw_tool_call in raw_tool_calls:
                if isinstance(raw_tool_call, dict):
                    # OpenAI format: {"id": "...", "type": "function",
                    #   "function": {"name": "...", "arguments": "..."}}
                    if "function" in raw_tool_call:
                        func_data = raw_tool_call["function"]
                        tool_id = raw_tool_call.get("id", str(uuid.uuid4()))
                        tool_name = func_data.get("name", "")
                        tool_args = func_data.get("arguments", {})
                        if isinstance(tool_args, str):
                            try:
                                tool_args = json.loads(tool_args)
                            except json.JSONDecodeError:
                                tool_args = {"raw": tool_args}
                        tool_calls.append(
                            {
                                "id": tool_id,
                                "name": tool_name,
                                "args": tool_args,
                                "type": "function",
                            }
                        )
                    # Also handle direct format
                    elif "name" in raw_tool_call and "arguments" in raw_tool_call:
                        tool_id = raw_tool_call.get("id", str(uuid.uuid4()))
                        tool_calls.append(
                            {
                                "id": tool_id,
                                "name": raw_tool_call["name"],
                                "args": raw_tool_call["arguments"],
                                "type": "function",
                            }
                        )
        # Then check for top-level tool_calls field (old format)
        elif "tool_calls" in response_result:
            raw_tool_calls = response_result["tool_calls"]
            for raw_tool_call in raw_tool_calls:
                if isinstance(raw_tool_call, dict):
                    # Handle format {"name": "...", "arguments": {...}}
                    if "name" in raw_tool_call and "arguments" in raw_tool_call:
                        tool_id = raw_tool_call.get("id", str(uuid.uuid4()))
                        tool_name = raw_tool_call["name"]
                        tool_args = raw_tool_call["arguments"]

                        tool_calls.append(
                            {
                                "id": tool_id,
                                "name": tool_name,
                                "args": tool_args,
                                "type": "function",
                            }
                        )
        # Try to parse tool calls from content if not explicitly provided
        # and content looks like JSON
        elif (
            content
            and isinstance(content, str)
            and (content.startswith("{") or content.startswith("["))
        ):
            try:
                content_json = json.loads(content)
                # Check for tool call pattern in content
                if isinstance(content_json, dict):
                    if "name" in content_json and "arguments" in content_json:
                        tool_id = content_json.get("id", str(uuid.uuid4()))
                        tool_calls.append(
                            {
                                "id": tool_id,
                                "name": content_json["name"],
                                "args": content_json["arguments"],
                                "type": "function",
                            }
                        )
                    # Check for nested result.tool_calls format
                    elif (
                        "result" in content_json
                        and isinstance(content_json["result"], dict)
                        and "tool_calls" in content_json["result"]
                    ):
                        for tc in content_json["result"]["tool_calls"]:
                            if (
                                isinstance(tc, dict)
                                and "name" in tc
                                and "arguments" in tc
                            ):
                                tool_id = tc.get("id", str(uuid.uuid4()))
                                tool_calls.append(
                                    {
                                        "id": tool_id,
                                        "name": tc["name"],
                                        "args": tc["arguments"],
                                        "type": "function",
                                    }
                                )
                # Handle array format
                elif isinstance(content_json, list):
                    for item in content_json:
                        if (
                            isinstance(item, dict)
                            and "name" in item
                            and "arguments" in item
                        ):
                            tool_id = item.get("id", str(uuid.uuid4()))
                            tool_calls.append(
                                {
                                    "id": tool_id,
                                    "name": item["name"],
                                    "args": item["arguments"],
                                    "type": "function",
                                }
                            )
            except json.JSONDecodeError:
                # Not JSON, treat as regular content
                pass

        # Extract reasoning from the response rather than the registry.
        # Models use different field names: "reasoning_content" (Qwen, GLM,
        # GPT-OSS, Kimi) or "reasoning" (Nemotron). Detection beats a registry
        # gate here: a dynamic/* route resolves server-side, so there is no
        # model family to look up, and newly released models have no entry
        # yet. Non-reasoning models either omit the key or send it as null
        # (Mistral), so an absent/empty value falls through unchanged.
        reasoning_content = message_data.get("reasoning_content") or message_data.get(
            "reasoning"
        )

        # MARK: - Create the AI message
        if tool_calls and reasoning_content:
            # Both tool calls and reasoning: surface reasoning as content blocks
            content_blocks: list = [{"type": "thinking", "thinking": reasoning_content}]
            if content:
                content_blocks.append(
                    {"type": "text", "text": _normalize_message_content(content)}
                )
            message = AIMessage(
                content=content_blocks,
                tool_calls=tool_calls,
            )
        elif tool_calls:
            message = AIMessage(
                content="",  # Empty string instead of None to pass validation
                tool_calls=tool_calls,
            )
        elif reasoning_content:
            # Content blocks: thinking + text (matches Anthropic/Gemini convention)
            content_blocks = [{"type": "thinking", "thinking": reasoning_content}]
            if content:
                content_blocks.append(
                    {"type": "text", "text": _normalize_message_content(content)}
                )
            message = AIMessage(content=content_blocks)
        else:
            message = AIMessage(
                content=_normalize_message_content(content),
            )

        # Add usage metadata
        if token_usage and isinstance(message, AIMessage):
            input_tokens = token_usage.get("prompt_tokens", 0)
            output_tokens = token_usage.get("completion_tokens", 0)
            message.usage_metadata = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": token_usage.get(
                    "total_tokens", input_tokens + output_tokens
                ),
            }

        # Preserve identity on each message, including batches with fallback.
        model_metadata = self._response_model_metadata(response_result)
        message.response_metadata.update(model_metadata)
        message.response_metadata.update(router_metadata)

        # Create generation and return result
        generation_info = {}  # type: ignore
        gen = ChatGeneration(
            message=message,
            generation_info=generation_info,
        )
        generations.append(gen)

        llm_output = {
            "token_usage": token_usage,
            **model_metadata,
        }
        if "model_name" in router_metadata:
            llm_output["model_name"] = router_metadata["model_name"]

        return ChatResult(generations=generations, llm_output=llm_output)

    def _create_message_dicts(
        self, messages: List[BaseMessage], stop: Optional[List[str]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Convert LangChain messages to Cloudflare Workers AI format.

        Uses model behavior registry to determine correct formatting.
        See MODEL_BEHAVIORS for model-specific configurations.
        """
        params = self._default_params
        if stop is not None:
            params["stop"] = stop

        behavior = self._model_behavior

        # Convert messages to Cloudflare format
        cloudflare_messages = []

        for message in messages:
            # Base structure for each message
            msg: Dict[str, Any] = {}

            # Handle different message types
            if isinstance(message, ChatMessage):
                msg = {"role": message.role, "content": message.content}

            elif isinstance(message, HumanMessage):
                msg = {"role": "user", "content": message.content}

            elif isinstance(message, AIMessage):
                if message.tool_calls:
                    msg = self._format_ai_message_with_tool_calls(message, behavior)
                else:
                    # Handle list content (content blocks from reasoning models)
                    if isinstance(message.content, list):
                        text_parts = [
                            b["text"]
                            for b in message.content
                            if isinstance(b, dict) and b.get("type") == "text"
                        ]
                        msg = {
                            "role": "assistant",
                            "content": " ".join(text_parts) or "",
                        }
                    else:
                        # Regular assistant messages without tool calls
                        msg = {"role": "assistant", "content": message.content or ""}

                    # Handle legacy function_call format for backward compatibility
                    if "function_call" in message.additional_kwargs:
                        function_call = message.additional_kwargs["function_call"]
                        msg["function_call"] = function_call
                        if not behavior.embed_tool_calls_in_content:
                            # For non-Llama models,
                            # set content to empty when function_call exists
                            msg["content"] = ""

            elif isinstance(message, SystemMessage):
                msg = {"role": "system", "content": message.content}

            elif isinstance(message, FunctionMessage):
                msg = {
                    "role": "function",
                    "name": message.name,
                    "content": message.content,
                }

            elif isinstance(message, ToolMessage):
                msg = {"role": "tool", "name": message.name, "content": message.content}

                # Only include tool_call_id if it's available and needed
                if message.tool_call_id:
                    msg["tool_call_id"] = message.tool_call_id

            # Add any additional kwargs that might be needed
            for key, value in message.additional_kwargs.items():
                if key not in msg and key not in ["function_call", "tool_calls"]:
                    msg[key] = value

            cloudflare_messages.append(msg)

        return cloudflare_messages, params

    def _format_ai_message_with_tool_calls(
        self, message: AIMessage, behavior: ModelBehavior
    ) -> Dict[str, Any]:
        """Format an AI message that contains tool calls.

        Args:
            message: The AI message with tool calls
            behavior: Model behavior configuration

        Returns:
            Formatted message dict for the API
        """
        if behavior.embed_tool_calls_in_content:
            # Llama-style: embed tool call JSON in content field
            tool_call = message.tool_calls[0]
            content_json = {
                "name": tool_call["name"],
                "parameters": tool_call["args"],
            }
            content_str = json.dumps(content_json)
            msg: Dict[str, Any] = {"role": "assistant", "content": content_str}
        else:
            # Standard format: empty content with tool_calls array
            msg = {"role": "assistant", "content": ""}

        # Format tool calls array (used by all models)
        tool_calls = []
        for tc in message.tool_calls:
            args_str = (
                json.dumps(tc["args"]) if isinstance(tc["args"], dict) else tc["args"]
            )
            tool_calls.append(
                {
                    "id": tc.get("id", str(uuid.uuid4())),
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": args_str,
                    },
                }
            )

        if tool_calls:
            msg["tool_calls"] = tool_calls

        return msg

    def _combine_llm_outputs(self, llm_outputs: List[Optional[dict]]) -> dict:
        overall_token_usage: dict = {}
        model_names = []
        for output in llm_outputs:
            if output is None:
                continue
            model_names.append(output.get("model_name"))
            token_usage = output.get("token_usage")
            if token_usage is not None:
                for k, v in token_usage.items():
                    if k in overall_token_usage and v is not None:
                        overall_token_usage[k] += v
                    else:
                        overall_token_usage[k] = v
        # A batch can take different fallback legs. Do not label it with one
        # model unless every response reports the same identity.
        combined = {
            "token_usage": overall_token_usage,
            "model_name": model_names[0]
            if model_names and all(name == model_names[0] for name in model_names)
            else None,
        }
        if self.model.startswith(_DYNAMIC_ROUTE_PREFIX) or (
            self.model.lower() == _AUTO_ROUTER_MODEL
        ):
            combined["requested_model"] = self.model
        return combined

    # MARK: - Tool Binding & Structured Output
    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], Type[BaseModel], Callable, BaseTool]],
        *,
        tool_choice: Optional[
            Union[dict, str, Literal["auto", "any", "none"], bool]
        ] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tool-like objects to this chat model.

        Args:
            tools: A list of tool definitions to bind to this chat model.
                Supports any tool definition handled by
                :meth:`langchain_core.utils.function_calling.convert_to_openai_tool`.
            tool_choice: Which tool to require the model to call.
                Must be the name of the single provided function,
                "auto" to automatically determine which function to call
                with the option to not call any function, "any" to enforce that some
                function is called, or a dict of the form:
                {"type": "function", "function": {"name": <<tool_name>>}}.
            **kwargs: Any additional parameters to pass to the
                :class:`~langchain.runnable.Runnable` constructor.
        """

        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]

        for tool in formatted_tools:
            # Ensure that all tools have the required schema fields
            if "$schema" not in tool["function"]["parameters"]:
                tool["function"]["parameters"]["$schema"] = (
                    "http://json-schema.org/draft-07/schema#"
                )

            # Set additionalProperties to false if not already set
            if "additionalProperties" not in tool["function"]["parameters"]:
                tool["function"]["parameters"]["additionalProperties"] = False

        if tool_choice is not None and tool_choice:
            if tool_choice == "any":
                tool_choice = "required"
            if isinstance(tool_choice, str) and (
                tool_choice not in ("auto", "none", "required")
            ):
                tool_choice = {"type": "function", "function": {"name": tool_choice}}
            if isinstance(tool_choice, bool):
                if len(tools) > 1:
                    raise ValueError(
                        "tool_choice can only be True when there is one tool. Received "
                        f"{len(tools)} tools."
                    )
                tool_name = formatted_tools[0]["function"]["name"]
                tool_choice = {
                    "type": "function",
                    "function": {"name": tool_name},
                }

            kwargs["tool_choice"] = tool_choice
        return super().bind(tools=formatted_tools, **kwargs)  # type: ignore[return-value]

    def with_structured_output(
        self,
        schema: Optional[Union[Dict, Type[BaseModel]]] = None,
        *,
        method: Literal[
            "function_calling", "json_mode", "json_schema"
        ] = "function_calling",
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Union[Dict, BaseModel]]:
        """Model wrapper that returns outputs formatted to match the given schema.

        Args:
            schema: The output schema (OpenAI function/tool schema, JSON Schema,
                   TypedDict class, or Pydantic class)
            method: Method for steering model generation.

                - ``"function_calling"`` (default): Use tool calling. For models
                  that produce unreliable structured output via tool calling (e.g.
                  Gemma), this automatically falls back to ``"json_schema"``
                  behavior.
                - ``"json_schema"``: Constrain output to valid JSON and inject the
                  schema into a system message. Reliable across models but adds
                  ~3x more input tokens than tool calling. Intended for use when
                  tool calling is unreliable or unsupported.
                - ``"json_mode"``: Use ``response_format: json_object`` without
                  schema injection. The model infers the structure from your
                  prompt. Fewest tokens, but least constrained.

            include_raw: If True, return both raw and parsed responses

        Returns:
            A Runnable that takes same inputs as a BaseChatModel
        """
        _ = kwargs.pop("strict", None)
        if kwargs:
            raise ValueError(f"Received unsupported arguments {kwargs}")

        is_pydantic_schema = _is_pydantic_class(schema)

        # json_schema: constrain output to valid JSON using the model's native
        # mechanism. Triggered explicitly via method="json_schema", or
        # automatically for models that produce unreliable tool-call structured
        # output (use_json_object_for_structured_output=True).
        use_json_schema_path = method == "json_schema" or (
            method == "function_calling"
            and self._model_behavior.use_json_object_for_structured_output
        )
        if use_json_schema_path and schema is not None:
            if is_pydantic_schema:
                raw_schema = schema.model_json_schema()  # type: ignore[union-attr]
            else:
                raw_schema = schema

            json_schema_mode = self._model_behavior.json_schema_mode
            output_parser = (
                CloudflarePydanticOutputParser(pydantic_object=schema)  # type: ignore
                if is_pydantic_schema
                else CloudflareJsonOutputParser()
            )

            # Reasoning models "think" before answering, and an injected
            # schema (json_schema_rf's response_format or json_object's
            # system message) gives them more to reason about -- with no
            # explicit max_tokens, Cloudflare's platform default can be
            # exhausted by the reasoning phase alone, leaving no budget for
            # the actual answer (message.content ends up as only a
            # {"type": "thinking", ...} block, no "text" block, so
            # AIMessage.text is "" and the JSON parser gets nothing to
            # parse). Confirmed empirically: gpt-oss-20b failed intermittently
            # with the platform default and passed reliably (3/3) at 2048.
            # Only applied when the caller hasn't already set max_tokens.
            #
            # This consumer stays registry-gated on purpose: it shapes the
            # request, so unlike reasoning extraction there is no response to
            # detect from at this point. The consequence is that dynamic/*
            # never gets the floor -- get_model_behavior() returns defaults for
            # routes -- so callers routing to a reasoning model should set
            # max_tokens explicitly.
            extra_bind_kwargs: Dict[str, Any] = {}
            if (
                self.max_tokens is None
                and self._model_behavior.supports_reasoning_content
            ):
                extra_bind_kwargs["max_tokens"] = (
                    _REASONING_STRUCTURED_OUTPUT_MIN_MAX_TOKENS
                )

            if json_schema_mode == "guided_json":
                # Mistral: bind guided_json=<schema> directly; constrained
                # decoding handles schema adherence without system message injection.
                llm = self.bind(  # type: ignore[assignment]
                    guided_json=raw_schema,
                    ls_structured_output_format={
                        "kwargs": {"method": "json_schema"},
                        "schema": schema,
                    },
                )
                pipeline: Any = llm

            elif json_schema_mode == "json_schema_rf":
                # GPT-OSS / OpenAI-compatible: use response_format json_schema,
                # which Cloudflare normalizes correctly. No injection needed.
                llm = self.bind(  # type: ignore[assignment]
                    response_format={"type": "json_schema", "json_schema": raw_schema},
                    ls_structured_output_format={
                        "kwargs": {"method": "json_schema"},
                        "schema": schema,
                    },
                    **extra_bind_kwargs,
                )
                pipeline = llm

            else:
                # Default (json_object): constrain to valid JSON and inject the
                # schema into a system message so the model knows the structure.
                schema_str = json.dumps(raw_schema, indent=2)
                schema_system_msg = SystemMessage(
                    content=(
                        "You must respond with valid JSON that matches this schema. "
                        "Return only the JSON object. Do not include prose, markdown, "
                        "or tool/function calls.\n"
                        f"{schema_str}"
                    )
                )

                def _inject_schema_message(
                    messages: LanguageModelInput,
                ) -> LanguageModelInput:
                    """Prepend schema system message, merging with existing system if present."""  # noqa: E501
                    if isinstance(messages, PromptValue):
                        messages = messages.to_messages()
                    if isinstance(messages, str):
                        return [schema_system_msg, HumanMessage(content=messages)]
                    if isinstance(messages, list):
                        if messages and isinstance(messages[0], SystemMessage):
                            existing = messages[0].content
                            prefix = existing if isinstance(existing, str) else ""
                            merged = SystemMessage(
                                content=prefix + "\n\n" + str(schema_system_msg.content)
                            )
                            return [merged] + messages[1:]
                        return [schema_system_msg] + list(messages)
                    return messages

                schema_bound_llm = self.bind(
                    response_format={"type": "json_object"},
                    ls_structured_output_format={
                        "kwargs": {"method": "json_mode"},
                        "schema": schema,
                    },
                    **extra_bind_kwargs,
                )
                pipeline = RunnableLambda(_inject_schema_message) | schema_bound_llm  # type: ignore[arg-type]

            if include_raw:
                parser_assign = RunnablePassthrough.assign(
                    parsed=itemgetter("raw") | output_parser,  # type: ignore
                    parsing_error=lambda _: None,
                )
                parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
                parser_with_fallback = parser_assign.with_fallbacks(
                    [parser_none], exception_key="parsing_error"
                )
                return RunnableMap(raw=pipeline) | parser_with_fallback
            else:
                return pipeline | output_parser

        # Configure LLM and create appropriate parser based on method
        if method == "function_calling":
            if schema is None:
                raise ValueError(
                    "schema must be specified when method "
                    "is 'function_calling'. Received None."
                )

            formatted_tool = convert_to_openai_tool(schema)
            tool_name = formatted_tool["function"]["name"]
            pipeline = self.bind_tools(
                [schema],
                ls_structured_output_format={
                    "kwargs": {"method": "function_calling"},
                    "schema": formatted_tool,
                },
            )

            # Create parser based on schema type
            output_parser = (
                CloudflarePydanticToolsParser(tools=[schema], first_tool_only=True)  # type: ignore
                if is_pydantic_schema
                else CloudflareJsonOutputKeyToolsParser(
                    key_name=tool_name, first_tool_only=True
                )
            )

        elif method == "json_mode":
            pipeline = self.bind(
                response_format={"type": "json_object"},
                ls_structured_output_format={
                    "kwargs": {"method": "json_mode"},
                    "schema": schema,
                },
            )

            # Create parser based on schema type
            output_parser = (
                CloudflarePydanticOutputParser(pydantic_object=schema)  # type: ignore
                if is_pydantic_schema
                else CloudflareJsonOutputParser()
            )

        else:
            raise ValueError(
                f"Unrecognized method argument. Expected one of 'function_calling', "
                f"'json_mode', or 'json_schema'. Received: '{method}'"
            )

        # Configure final output structure based on include_raw flag
        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser,  # type: ignore
                parsing_error=lambda _: None,
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return RunnableMap(raw=pipeline) | parser_with_fallback
        else:
            return pipeline | output_parser


def _is_pydantic_class(obj: Any) -> bool:
    return isinstance(obj, type) and is_basemodel_subclass(obj)


# MARK: - Type Conversion Helpers
def _convert_tool_call(tc: ToolCall) -> Dict[str, Any]:
    """Convert a LangChain tool call to the Cloudflare API format."""
    args = json.dumps(tc["args"]) if isinstance(tc["args"], dict) else tc["args"]
    return {
        "id": tc.get("id", str(uuid.uuid4())),
        "type": "function",
        "function": {"name": tc["name"], "arguments": args},
    }


def _convert_ai_message(message: AIMessage) -> Dict[str, Any]:
    """Convert an AIMessage to a dict, handling tool calls and legacy function_call."""
    if message.tool_calls:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [_convert_tool_call(tc) for tc in message.tool_calls],
        }

    content = message.content
    if content == "":
        content = None  # type: ignore

    message_dict: Dict[str, Any] = {"role": "assistant", "content": content}

    # Handle legacy function_call format (backward compatibility)
    if "function_call" in message.additional_kwargs:
        message_dict["function_call"] = message.additional_kwargs["function_call"]
        message_dict["content"] = None

    return message_dict


def _convert_message_to_dict(message: BaseMessage) -> dict:
    """Convert a LangChain message to a dictionary,
    meeting Cloudflare AI Workers requirements."""
    message_dict: Dict[str, Any]
    match message:
        case ChatMessage():
            message_dict = {"role": message.role, "content": message.content}
        case HumanMessage():
            message_dict = {"role": "user", "content": message.content}
        case AIMessage():
            message_dict = _convert_ai_message(message)
        case SystemMessage():
            message_dict = {"role": "system", "content": message.content}
        case FunctionMessage():
            message_dict = {
                "role": "function",
                "name": message.name,
                "content": message.content,
            }
        case ToolMessage():
            message_dict = {
                "role": "tool",
                "name": message.name,
                "content": message.content,
            }
            if message.tool_call_id:
                message_dict["tool_call_id"] = message.tool_call_id
        case _:
            raise TypeError(f"Got unknown type {message}")

    # Add any additional kwargs not already handled
    for key, value in message.additional_kwargs.items():
        if key not in message_dict and key not in {"function_call", "tool_calls"}:
            message_dict[key] = value

    return message_dict


def _convert_delta_to_tool_call_chunks(delta: Dict[str, Any]) -> List[ToolCallChunk]:
    """Convert streamed OpenAI-compatible tool call deltas to LangChain chunks.

    The name and id arrive first and the arguments follow in pieces that share
    an `index`, which langchain_core uses to merge them into one tool call.
    """
    chunks: List[ToolCallChunk] = []
    for raw_tool_call in delta.get("tool_calls") or []:
        if not isinstance(raw_tool_call, dict):
            continue
        function = raw_tool_call.get("function") or {}
        name = function.get("name")
        args = function.get("arguments")
        tool_id = raw_tool_call.get("id")
        # Workers AI can close a call with an entry whose fields are all null.
        if not (name or args or tool_id):
            continue
        if isinstance(args, dict):
            args = json.dumps(args)
        chunks.append(
            tool_call_chunk(
                name=name, args=args, id=tool_id, index=raw_tool_call.get("index")
            )
        )
    return chunks


def _keep_first_source(calls: List[Any], source: str, seen: Set[str]) -> List[Any]:
    """Drop tool calls that an answer repeats in another place or format."""
    if calls and not seen:
        seen.add(source)
    return calls if source in seen else []


def _lc_tool_call_to_cf_tool_call(tool_call: ToolCall) -> dict:
    return {
        "type": "function",
        "id": tool_call["id"],
        "function": {
            "name": tool_call["name"],
            "arguments": json.dumps(tool_call["args"]),
        },
    }


def _lc_invalid_tool_call_to_cf_tool_call(
    invalid_tool_call: InvalidToolCall,
) -> dict:
    return {
        "type": "function",
        "id": invalid_tool_call["id"],
        "function": {
            "name": invalid_tool_call["name"],
            "arguments": invalid_tool_call["args"],
        },
    }


# MARK: - Output Parsers
class CloudflarePydanticToolsParser(PydanticToolsParser):
    """Parser for Cloudflare Workers AI tool outputs with Pydantic validation."""

    def parse(self, message: BaseMessage) -> Any:  # type: ignore
        """Parse the message with multiple strategies."""
        # Try each parsing strategy in sequence
        result = self._try_parse_tool_calls(message)
        if result is not None:
            return result

        result = self._try_parse_json_content(message)
        if result is not None:
            return result

        # Try parent class parsing
        try:
            return super().parse(message)  # type: ignore
        except Exception as e:
            # Last resort: try regex extraction
            result = self._try_regex_extraction(message)
            if result is not None:
                return result
            raise e

    def _try_parse_tool_calls(self, message: BaseMessage) -> Optional[Any]:
        """Parse from tool_calls in the message."""
        if not message.tool_calls or not self.tools or not self.first_tool_only:  # type: ignore
            return None

        tool_class = self.tools[0]
        for tool_call in message.tool_calls:  # type: ignore
            args = tool_call.get("args", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw_args": args}

            # Try to instantiate the model
            try:
                if hasattr(tool_class, "model_validate"):
                    return tool_class.model_validate(args)
                else:
                    return tool_class.parse_obj(args)
            except Exception:
                continue  # Try next tool call
        return None

    def _try_parse_json_content(self, message: BaseMessage) -> Optional[Any]:
        """Parse from JSON content in the message."""
        if not self.tools or not self.first_tool_only:
            return None

        content = message.content
        if not content or not isinstance(content, str):
            return None

        # Only try parsing if it looks like JSON
        if not (
            (content.startswith("{") and content.endswith("}"))
            or (content.startswith("[") and content.endswith("]"))
        ):
            return None

        tool_class = self.tools[0]
        try:
            content_json = json.loads(content)

            # Try different JSON formats
            # 1. Direct parsing
            try:
                if hasattr(tool_class, "model_validate"):
                    return tool_class.model_validate(content_json)
                else:
                    return tool_class.parse_obj(content_json)
            except Exception:
                pass

            # 2. Parameters format
            if isinstance(content_json, dict) and "parameters" in content_json:
                try:
                    params = content_json["parameters"]
                    if hasattr(tool_class, "model_validate"):
                        return tool_class.model_validate(params)
                    else:
                        return tool_class.parse_obj(params)
                except Exception:
                    pass

            # 3. OpenAI function format
            if isinstance(content_json, dict) and "function" in content_json:
                try:
                    func_data = content_json["function"]
                    if "arguments" in func_data:
                        args = func_data["arguments"]
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {"raw": args}

                        if hasattr(tool_class, "model_validate"):
                            return tool_class.model_validate(args)
                        else:
                            return tool_class.parse_obj(args)
                except Exception:
                    pass
        except json.JSONDecodeError:
            pass

        return None

    def _try_regex_extraction(self, message: BaseMessage) -> Optional[Any]:
        """Extract JSON with regex as last resort."""
        if not self.tools or not self.first_tool_only:
            return None

        content = message.content
        if not content or not isinstance(content, str):
            return None

        tool_class = self.tools[0]
        try:
            import re

            json_match = re.search(r"{.*}", content, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                try:
                    data = json.loads(json_str)
                    if hasattr(tool_class, "model_validate"):
                        return tool_class.model_validate(data)
                    else:
                        return tool_class.parse_obj(data)
                except Exception:
                    pass
        except Exception:
            pass

        return None


class CloudflareJsonOutputKeyToolsParser(JsonOutputKeyToolsParser):
    """Parser for Cloudflare Workers AI JSON tool outputs."""

    def parse(self, message: BaseMessage) -> Any:  # type: ignore
        """Parse the message with multiple strategies."""
        # Try each parsing strategy in sequence
        result = self._try_parse_tool_calls(message)
        if result is not None:
            return result

        result = self._try_parse_json_content(message)
        if result is not None:
            return result

        # Try parent class parsing
        try:
            return super().parse(message)  # type: ignore
        except Exception as e:
            # Last resort: try regex extraction
            result = self._try_regex_extraction(message.content)
            if result is not None:
                return result
            raise e

    def _try_parse_tool_calls(self, message: BaseMessage) -> Optional[Any]:
        """Parse from tool_calls in the message."""
        if not message.tool_calls:  # type: ignore
            return None

        for tool_call in message.tool_calls:  # type: ignore
            if tool_call.get("name") == self.key_name:
                args = tool_call.get("args", {})
                if isinstance(args, str):
                    try:
                        return json.loads(args)
                    except json.JSONDecodeError:
                        return {"raw": args}
                return args
        return None

    def _try_parse_json_content(self, message: BaseMessage) -> Optional[Any]:
        """Parse from JSON content in the message."""
        content = message.content
        if not content or not isinstance(content, str):
            return None

        # Only try parsing if it looks like JSON
        if not (
            (content.startswith("{") and content.endswith("}"))
            or (content.startswith("[") and content.endswith("]"))
        ):
            return None

        try:
            content_json = json.loads(content)

            # Try different formats
            if isinstance(content_json, dict):
                # 1. Direct key access
                if self.key_name in content_json:
                    return content_json[self.key_name]

                # 2. Tool call format
                if "name" in content_json and content_json.get("name") == self.key_name:
                    return content_json.get("parameters", {})

                # 3. OpenAI function format
                if "function" in content_json:
                    func_data = content_json["function"]
                    if func_data.get("name") == self.key_name:
                        args = func_data.get("arguments")
                        if isinstance(args, str):
                            try:
                                return json.loads(args)
                            except Exception:
                                return {"raw": args}
                        return args

                # 4. Generic dict fallback
                return content_json
        except json.JSONDecodeError:
            pass

        return None

    def _try_regex_extraction(self, content) -> Optional[Any]:  # type: ignore
        """Extract JSON with regex as last resort."""
        if not content or not isinstance(content, str):
            return None

        try:
            import re

            json_match = re.search(r"{.*}", content, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group(0))
                except Exception:
                    pass
        except Exception:
            pass

        return None


class CloudflarePydanticOutputParser(PydanticOutputParser):  # type: ignore
    """Parser for Cloudflare JSON mode with Pydantic validation."""

    def parse(self, text: str) -> Any:  # type: ignore
        """Parse text with multiple strategies."""
        if not text or not isinstance(text, str):
            return super().parse(text)

        # Only try parsing if it looks like JSON
        if not (
            (text.startswith("{") and text.endswith("}"))
            or (text.startswith("[") and text.endswith("]"))
        ):
            return super().parse(text)

        try:
            data = json.loads(text)

            # Try direct parsing
            try:
                if hasattr(self.pydantic_object, "model_validate"):
                    return self.pydantic_object.model_validate(data)
                else:
                    return self.pydantic_object.parse_obj(data)
            except Exception:
                # Try parameters format
                if isinstance(data, dict) and "parameters" in data:
                    try:
                        if hasattr(self.pydantic_object, "model_validate"):
                            return self.pydantic_object.model_validate(
                                data["parameters"]
                            )
                        else:
                            return self.pydantic_object.parse_obj(data["parameters"])
                    except Exception:
                        pass
        except json.JSONDecodeError:
            pass

        # Fallback to standard parsing
        return super().parse(text)


class CloudflareJsonOutputParser(JsonOutputParser):
    """Parser for Cloudflare JSON mode outputs."""

    def parse(self, text: str) -> Any:  # type: ignore
        """Parse text to extract JSON."""
        if not text or not isinstance(text, str):
            return super().parse(text)

        # Extract JSON if present
        if (text.startswith("{") and text.endswith("}")) or (
            text.startswith("[") and text.endswith("]")
        ):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass

        # Fallback to standard parsing
        return super().parse(text)
