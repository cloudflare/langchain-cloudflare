# Changelog

All notable changes to the Langchain Cloudflare packages will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## langchain-cloudflare

### [0.4.5] - 2026-12-15

#### Added

- **`@cf/cloudflare/clef-2`**: `CloudflareWorkersAIDecisionModel` supports Clef 2
  through synchronous REST, asynchronous REST, and Python Worker bindings. It
  accepts text, JSON and up to 32 images; audio and video still need Clef Omni.
- **`@cf/deepseek-ai/deepseek-v4.1-flash-1214`**: DeepSeek V4.1 Flash with
  reasoning content, tool calling, structured output and vision. Uses the
  existing DeepSeek model behavior.
- **`@cf/daily-co/phonellm-mini-alpha-2`**: PhoneLLM, a text chat model tuned for
  voice agents, with tool calling and structured output. Its nested tool
  arguments do not follow their schema, so `with_structured_output` uses JSON
  mode, and a request that forces one tool (such as `create_agent` structured
  output) is sent as an enforced JSON schema and returned as that tool call.
- **Voice agent example**: the Worker example's `/voice` endpoint takes a
  recorded question and returns a spoken answer, using Whisper, PhoneLLM with
  tools, and Aura 2.
- **AI Gateway custom domains**: `gateway_domain="ai.example.com"`, with a
  `gateway_token`, sends REST calls from the chat, embeddings, reranker, Clef
  and Clairic classes through your gateway's own hostname, without an account ID
  or `ai_gateway`. Dynamic routes and Auto Router work on it too.

#### Changed

- **`@cf/deepseek-ai/deepseek-v4.1-flash-1017`**: replaced by
  `deepseek-v4.1-flash-1214` in the test matrix, Worker example and Auto Router
  notebook. Workers AI plans to retire it on 2026-12-28.

### [0.4.4] - 2026-11-15

#### Added

- **`@cf/zai-org/glm-5.3`**: GLM 5.3 with reasoning content, tool calling and
  structured output, through REST and Python Worker bindings. It accepts the
  sampling params the legacy GLM entry strips (`top_k`, `repetition_penalty`,
  `max_tokens`) and forced `tool_choice`.
- **`@cf/deepseek-ai/deepseek-v4.1-flash-1017`**: DeepSeek V4.1 Flash with
  reasoning content, tool calling, structured output and vision, through REST
  and Python Worker bindings. Uses the existing DeepSeek model behavior.
- **`@cf/thinkingmachines/inkling-2-small`**: Inkling 2 Small with reasoning
  content, tool calling, structured output and vision, through REST and Python
  Worker bindings.
- **`@cf/google/embeddinggemma-2`**: `CloudflareWorkersAIEmbeddings` sends this
  model's `input` request and reads its embedding-object response, through REST
  and Python Worker bindings. New optional `dimensions` sets its output size
  (default 768). Task prefixes are left to the caller. Contributed by
  [@yukiharada1228](https://github.com/yukiharada1228).

#### Fixed

- **Inkling forced tool choice**: Inkling returns a server error for any forced
  `tool_choice` (`"required"` or a named function), so `tool_choice` is omitted
  for this model. `create_agent` with `ToolStrategy` structured output works;
  the model still calls the bound tool.
- **Forced tool choice on models that drop `tool_choice`**: Mistral cannot be
  forced to call a tool, so it sometimes answered `create_agent`'s
  structured-output tool with the arguments as JSON text. LangChain then
  re-called the model with that assistant message last, which Mistral's chat
  template rejects (HTTP 400). When a stripped `tool_choice` names exactly one
  tool and the reply is a JSON object (plain, fenced or in a one-element list),
  it is now returned as a call to that tool, over REST and Worker bindings.

#### Changed

- **Clef and Clairic `reject_if_busy` over REST**: both REST validators reject
  the documented `options.rejectIfBusy` (HTTP 422), so constructing a REST
  decision or extraction model with `reject_if_busy=True` now raises
  `ValueError` instead of failing every request. It still works through a
  Worker binding.

#### Removed

- **Retired models**: Workers AI retired `@cf/qwen/qwen3-30b-a3b-fp8`,
  `@cf/zai-org/glm-5.2`, `@cf/zai-org/glm-5.3-flash`,
  `@cf/moonshotai/kimi-k2.5`, `@cf/moonshotai/kimi-k2.6`,
  `@cf/nvidia/nemotron-3-120b-a12b`,
  `@cf/deepseek-ai/deepseek-v4-pro-0813` and
  `@cf/deepseek-ai/deepseek-v4-flash-0731` on 2026-11-20. They are removed from
  the test matrices and the Worker example, whose default chat model is now
  `@cf/qwen/qwen3.8-27b`. The `glm-5.2` and `glm-5.3-flash` model behavior
  entries are replaced by one for `glm-5.3`.
- **`@cf/zai-org/glm-4.7-flash` test coverage**: superseded by GLM 5.3, so it is
  dropped from the test matrices and the Worker example. The model is still
  available on Workers AI and keeps its model behavior entry.

### [0.4.3] - 2026-10-20

#### Added

- **Native structured agents**: Pass Clef or Clairic directly to
  `create_agent(model=..., response_format=MySchema)` and receive a validated
  Pydantic instance in `structured_response`. Automatic, provider-format, and
  single-schema tool-format strategies reuse the existing native pipeline,
  including mixed models, embedded images, sync/async and batch execution.
  Native evidence and token usage remain on the returned chat message. Tests
  cover REST and the existing Python Worker runtime.
- **Native Pydantic structured output**: Clef and Clairic expose
  `with_structured_output()` with LangChain Runnable sync/async/batch methods.
  Supported ordinary Pydantic schemas map extraction fields to Clairic and
  booleans/Enum/Literal choices to Clef; mixed schemas use an explicit companion
  model. Both receive the original input with predefined fields/questions;
  Clef does not automatically validate Clairic's extracted values.
  Fixed nested models, aliases, validators, and raw native evidence are
  supported. Unsupported shapes are rejected before inference. Shared REST and
  Python Worker examples cover invoice facts, decisions, and mixed schemas.
- **Clairic extraction**: `CloudflareWorkersAIExtractionModel` supports
  `@cf/cloudflare/clairic` through synchronous REST, asynchronous REST, and
  Python Workers AI bindings. It accepts native field definitions, reference
  dates, and extraction options, preserving answers, source spans, confidence,
  truncation, and token usage.
- **Clairic notebook**: `docs/extraction_models.ipynb` demonstrates invoice
  extraction, image-only extraction, native result metadata, and the shared
  Clairic/Clef example using the existing notebook environment.
- **Image extraction**: Embedded PNG/JPEG/WebP inputs accept data URLs or
  `content_type`/`base64` objects, including image-only requests. Shared REST and
  Worker tests reuse the chat structured-vision fixture and preserve native
  image-source metadata.
- **Combined Clairic/Clef example**: A shared press-release example extracts
  candidate names with Clairic, classifies and filters them with Clef, then
  extracts printed tickers and validates the existing nested Pydantic schema.
  REST tests and `/structured-system-one` use the same function. The example
  handles one primary announcement with source-line context candidates.
  Repeated occurrence spans are grouped by exact source substring, with no
  one-span-per-value assumption; unsupported spans and unanchored values fail.
  Candidate qualification explicitly builds Clef questions after extraction.
- **Worker extraction endpoint**: `/extraction` forwards native text/image
  extraction requests through the existing AI binding.

#### Changed

- Decision and extraction models share the existing native authentication,
  REST, and AI binding transport without changing the decision-model API.
- Updated the main package's locked `urllib3` dependency from 2.7.0 to 2.8.0
  (#88). Sibling-package lockfile updates (#87 and #89) are also merged; they
  do not change this package's declared dependencies.

#### Known limitations

- Clairic still returns extra names in the standalone company-list fixture
  and a partial answer in the full-sentence fixture. Tests retain the exact
  expected answers as strict quality expected-failures; transport, malformed
  response, and invalid source-span errors remain failures.
- The combined example passes the partnership and earnings fixtures through
  REST and Python Workers, but cannot recover names omitted by Clairic. It is
  not an arbitrary Pydantic-schema converter or a multi-announcement parser.

---

### [0.4.2] - 2026-10-11

#### Added

- **Clef Omni**: `CloudflareWorkersAIDecisionModel` supports
  `@cf/cloudflare/clef-omni` through synchronous REST, asynchronous REST, and
  Python Workers AI bindings, preserving native answers, probabilities, and
  token usage.
- **Audio and video inputs**: Clef Omni accepts optional `audio` (WAV/MP3) and
  `videos` (MP4/WebM) lists as embedded data URLs or `content_type`/`base64`
  objects alongside text, JSON, and images. The `/decision` Worker example
  forwards these inputs. Older Clef models reject audio and video arguments
  before calling the provider.
- **Multimodal integration coverage**: Shared synthetic fixtures test
  square/circle videos, open/closed speech recordings, video soundtracks, and
  mixed image/audio/video requests in both encodings through REST and Python
  Worker bindings.

---

### [0.4.1] - 2026-10-03

#### Added

- **AI Gateway Auto Router**: `ChatCloudflareWorkersAI` supports
  `model="cloudflare/auto"` with an explicit `aig_allowed_models` list of
  Workers AI candidates. REST calls send the list through
  `cf-aig-allowed-models`; Python Worker binding calls use `extraHeaders`.
  REST calls require `endpoint_format="openai_compatible"`. Optional
  `aig_session_id`, `aig_turn_id`, and `aig_no_session_affinity` fields send
  Auto Router's documented session and turn controls.
- **Selected-model metadata**: Auto Router responses report the serving model
  in `response_metadata.model_name` and the requested route in
  `response_metadata.requested_model`. REST and Python Worker responses also
  include routing reason and request identifiers when AI Gateway returns those
  headers. The Worker binding uses `returnRawResponse` to read them.
  Focused REST and Python Worker tests cover chat, structured output, tool
  calling, and vision. For image requests, choose candidates that support
  vision; the tested vision candidate is `@cf/qwen/qwen3.8-27b`.

#### Fixed

- **Python Worker AI binding request headers**: Session affinity and Auto
  Router candidate headers now use the binding's documented `extraHeaders`
  option. The existing `x-session-affinity` header was verified through the
  Worker binding.

---

### [0.4.0] - 2026-10-01

#### Added

- **Clef and Clef Flash**: `CloudflareWorkersAIDecisionModel` supports
  `@cf/cloudflare/clef` and `@cf/cloudflare/clef-flash` through synchronous REST,
  asynchronous REST, and Python Workers AI bindings. These decision models
  evaluate text or JSON state with native `noul`, `choice`, and `score` questions
  and preserve answers, probabilities, and token usage.
- **Vision inputs**: Both decision models accept embedded PNG/JPEG/WebP images
  as data URLs or base64 objects. Added a `/decision` Worker example endpoint
  and shared REST/Worker integration coverage for text, JSON, and both image
  formats.
- **Shared structured-output examples**: Clef decision tests reuse the chat
  matrix's public press-release inputs and check announcement classification,
  source context, entity roles, and explicitly stated tickers through REST and
  Python Workers.
- **Worker busy option**: Live decision-model tests cover `reject_if_busy=True`
  through the Workers AI binding's run options.

#### Fixed

- **Actual model identity in chat response metadata**: Dynamic chat routes
  report the provider's resolved model in `model_name` and preserve the route
  in `requested_model`. Missing model identity is reported as `None`. Streaming
  and batch results preserve each response's identity, including fallback models.

#### Known limitations

- Clef's native REST validator rejects the documented `options.rejectIfBusy`
  field with HTTP 422. REST busy-option integration cases expose this failure;
  normal direct REST calls and Worker busy-option calls pass.
- Clef decision models are not supported through dynamic routing in this release.

---

### [0.3.10]

#### Added

- **`reject_if_busy`**: New field on `ChatCloudflareWorkersAI`,
  `CloudflareWorkersAIEmbeddings`, and `CloudflareWorkersAIReranker` for
  [Workers AI's reject-if-busy option](https://developers.cloudflare.com/workers-ai/features/reject-if-busy/),
  which fails a request with HTTP 429 and error code 3040 instead of queueing
  it when capacity is unavailable. Emitted as `options.rejectIfBusy` in the
  REST body on both the native and OpenAI-compatible endpoints, and in the
  options argument to `env.AI.run()` on the Workers AI binding — the only
  place the binding reads it from. Setting it alongside an existing
  `model_kwargs={"options": {...}}` merges rather than replaces.
- **Dynamic route test coverage**: AI Gateway dynamic routes
  (`model="dynamic/<route name>"`) are now covered live on both REST and the
  Worker binding across invoke, streaming, batch, tool calling, multi-turn
  tool calling, structured output, and reasoning content.

#### Fixed

- **Model behavior is no longer inferred from dynamic route names**: a
  dynamic route's model string is a user-chosen route name, so substring
  matching it against the model-family registry applied whichever family the
  name happened to contain — a route named `mistral-backup` picked up
  Mistral's `guided_json` regardless of what it resolved to, and a route
  matching nothing lost its reasoning content. Dynamic routes now always use
  the default behavior.
- **Reasoning content is detected from the response** rather than gated on a
  registry entry, so it is surfaced for dynamic routes and for newly released
  models that have no entry yet. No change for models that do not return it.
- **Stale GLM `unsupported_params`**: `top_k` and `repetition_penalty` are no
  longer stripped from GLM 5.x requests, and `top_k` and `tool_choice` are no
  longer stripped from `glm-4.7-flash`. All four are accepted by the models
  today, and the stripping was silent. `max_tokens` and `repetition_penalty`
  are still stripped for `glm-4.7-flash`, which does not handle them.

#### Changed

- **`create_gateway_options` is now a thin wrapper** around
  `create_binding_run_options`, which is what new code should use. Behavior is
  unchanged. The embeddings and reranker binding paths were migrated to the
  general helper so all three classes share one options builder.

- **Dynamic routes no longer fail opaquely on the default endpoint format**:
  they resolve over REST only with `endpoint_format="openai_compatible"`,
  because the native `/ai/run/{model}` endpoint builds the model into the path
  and rejects a route name with `400 7000 No route for that URI`. That pairing
  now raises a `ValueError` at construction naming the fix, instead of failing
  on the first request with an error that mentions neither dynamic routes nor
  `endpoint_format`. The Worker binding is unaffected — no URL is involved.

---

### [0.3.9]

#### Added

- **`@cf/zai-org/glm-5.3-flash`**: Added to the tested and example-supported
  model lists with reasoning content, function calling, structured output,
  streaming, and vision support. The model has a 1,048,576-token context window
  and requires the Workers Paid plan or prepaid AI Gateway credits.

#### Changed

- **Llama 3.3 live coverage removed**: Removed
  `@cf/meta/llama-3.3-70b-instruct-fp8-fast` from the advertised example list
  and recurring REST and Worker model matrices. Generic integration checks now
  use current Qwen or Mistral models instead.

---

### [0.3.8]

#### Added

- **`CloudflareBrowserRunLoader`**: New `BaseLoader` for document ingestion via [Cloudflare Browser Run](https://developers.cloudflare.com/browser-run/). Supports `markdown` (`/markdown`), `crawl` (`/crawl`, REST-only, async polling), `scrape` (`/scrape`), and `content` (`/content`) modes, both sync and async.
- **`CloudflareBrowserRunTool`**: New `BaseTool` for LangGraph agent workflows. Supports `markdown`, `json` (AI-powered structured extraction via `/json`), `links`, `screenshot`, `pdf`, `snapshot` (combined-format capture via `/snapshot`), and `accessibility_tree` (`/accessibilityTree`) modes. Tool name is auto-set per mode (e.g. `cloudflare_browser_run_json`) for agent disambiguation.
- **Worker binding support**: Both classes accept a `binding` parameter (`env.BROWSER`) for use inside Python Workers, calling Browser Run's `quickAction()` RPC method (GA 2026-05-28) instead of the REST API. The binding path is async-only and does not support `mode="crawl"` (no `quickAction()` equivalent — crawl is an async, job-polling endpoint). `convert_quickaction_response` binding utility added to `bindings.py`.
- **`TokenErrors.INSUFFICIENT_BROWSER_RUN_TOKEN`**: New centralized error message for missing Browser Run REST credentials.
- **`browser="kitesurf"`**: Both classes accept a `browser` field to opt into Cloudflare's stateless, agent-optimized browser runtime ([GA 2026-08-06](https://developers.cloudflare.com/changelog/post/2026-08-06-kitesurf/)) via the REST API's `?browser=kitesurf` query parameter. REST-only — verified live that it's rejected as an unrecognized body key if sent through `quickAction()`, so setting `browser` together with `binding` raises `ValueError`.

#### Fixed

- **`response_format` JSON-schema key**: the nested key for `mode="json"` structured extraction is `json_schema` (matching the API's OpenAI-style `response_format` shape), not `schema` — the latter, used in the original PR #41 proposal's docs/tests, returns a live 400 (`response_format.json_schema is required ...`). Corrected in code, tests, and the example notebook.
- **Binary Quick Actions (`screenshot`/`pdf`) via the Worker binding**: `quickAction()` resolves to `workers._workers.Response`, the Python-native Workers runtime wrapper — not a raw JS `Response` proxy. It has no `.arrayBuffer()`; binary data is read via `.bytes()`, which already returns plain Python `bytes` with no JS/pyodide conversion needed. Caught by running the binding live inside an actual Python Worker rather than trusting the by-analogy assumption.
- **`TestWorkerBrowserRun` used the wrong `dev_server` fixture shape**: copied the `port, _ = dev_server_with_vectorize` unpacking pattern from a neighboring test class, but the plain `dev_server` fixture (used here, since the browser binding needs no per-test index setup) yields a bare `int`, not a tuple — would have raised `TypeError` on first real run. Fixed to `port = dev_server`.

#### Tests

- Unit tests for both classes: token/binding validation, mode configuration, request body construction, crawl polling (timeout/error/pagination), binary endpoint error detection, `browser="kitesurf"` query-param construction (including that it doesn't corrupt the `/crawl` job-status poll URL, which reuses the base URL), and mocked `quickAction()` binding calls.
- REST integration tests covering all loader and tool modes (sync + async) plus `browser="kitesurf"`, verified live against the Cloudflare API (21/21).
- Worker binding integration test coverage (`TestWorkerBrowserRun` in `test_worker_integration.py`), plus `/browser-run` (Tool) and `/browser-run-loader` (Loader) example routes in `examples/workers`. All 9 binding-supported modes verified live end-to-end through a real running Python Worker and the `quickAction()` binding: Tool's `markdown`, `links`, `json`, `accessibility_tree`, `screenshot`, `pdf`, `snapshot`, and Loader's `markdown`, `content`, `scrape`.

#### Credit

Originally proposed as a REST-only integration in [PR #41](https://github.com/cloudflare/langchain-cloudflare/pull/41) by Vamshi Mugala ([@vamshi694](https://github.com/vamshi694)). This release adds Worker binding support (unavailable at the time the PR was opened) plus the `snapshot` and `accessibility_tree` modes and expanded `crawl` options added to the API since.

---

### [0.3.7]

#### Added

- **`@cf/deepseek-ai/deepseek-v4-pro-0813`** and **`@cf/deepseek-ai/deepseek-v4-flash-0731`**: Added to the tested and example-supported model lists. First Workers AI models with a full 1,048,576-token context window; support thinking mode (`reasoning_content`), function calling, and structured output. `deepseek-v4-pro` additionally supports vision (image input); `deepseek-v4-flash` is text/audio only. Both require the Workers Paid plan or prepaid AI Gateway credits.

#### Fixed

- **Vectorize `add_documents`/`aadd_documents` dropping explicit `ids`**: Explicit `ids` were silently discarded in some code paths, regenerating random UUIDs instead.
- **Vectorize mutation polling could hang indefinitely**: `_poll_mutation_status`/`_apoll_mutation_status` had no timeout, and the underlying request had none either. Added a configurable request timeout and a poll deadline.
- **`create_index(wait=True)` never detected readiness**: `_index_is_ready()` checked fields (`name`/`config`) that the `/info` endpoint doesn't return; fixed to check `dimensions`, which it does.
- **Streamed usage crashing on `neurons`**: Workers AI includes a per-chunk `neurons` float in streamed usage data, which broke `langchain_core`'s chunk-merging logic on any multi-chunk stream with usage. Stripped `neurons` before merging.
- **Unreliable structured output for `mistral` and `gpt-oss`**: Both models don't reliably honor `tool_choice` for tool-calling-based structured output. Routed both through the `json_schema` path via `use_json_object_for_structured_output`, matching the existing `gemma` handling, and added a `max_tokens` floor for reasoning-capable models on that path so schema injection doesn't exhaust the reasoning budget before an answer is produced.
- **Reranker requests had no timeout**: `CloudflareWorkersAIReranker`'s REST calls could hang (no timeout on `requests.post`, a tight 5s default on `httpx.AsyncClient`). Added a configurable `timeout` field (default 60s).

#### Changed

- **AI Gateway routing unified with the standard Workers AI endpoint**: Per [Cloudflare's Workers AI / AI Gateway unification](https://blog.cloudflare.com/workers-ai-gateway-unification/), AI Gateway no longer uses a separate `gateway.ai.cloudflare.com` host; routing is now via a `cf-aig-gateway-id` header on the standard `api.cloudflare.com` endpoint. Applies to `ChatCloudflareWorkersAI`, `CloudflareWorkersAIEmbeddings`, and `CloudflareWorkersAIReranker`.

---

### [0.3.6]

#### Added

- **`CloudflareAISearchRetriever`**: A LangChain `BaseRetriever` for Cloudflare AI Search (the managed retrieval / RAG service, fka AutoRAG). Supports hybrid/vector/keyword retrieval, metadata filtering, boosting, reranking, query rewriting, and caching, plus an `ai_search_options` parameter for any other AI Search option. Works over the REST API and, inside Python Workers, the dedicated `ai_search` binding (async). Chunks are returned as `Document`s with citation metadata.

---

### [0.3.5]

#### Added

- **`@cf/zai-org/glm-5.2`**: Adds GLM-5.2 to the tested and example-supported model lists with reasoning content, tool calling, structured output, and model-specific parameter handling for Workers AI's OpenAI-compatible schema.
- **OpenAI-compatible endpoint mode**: Adds `endpoint_format="openai_compatible"` to `ChatCloudflareWorkersAI` for REST chat completions routing through `/ai/v1/chat/completions` or AI Gateway `/workers-ai/v1/chat/completions`, with focused text and structured vision regression coverage.

---

### [0.3.4]

#### Changed

- **Structured output routing**: Adds `method="json_schema"` as a first-class `with_structured_output()` option, fixes prompt-value schema injection, and normalizes dict-shaped model responses before constructing `AIMessage` content blocks.
- **Workers test startup**: Makes Wrangler startup non-interactive and prefers a modern `~/.nvm` Node runtime in Worker test fixtures so the full Worker suite can start reliably on machines with an older system Node in `PATH`.
- **Vectorize readiness polling**: Hardens `create_index(wait=True)` / `acreate_index(wait=True)` readiness checks and makes the namespace integration test poll for query visibility instead of assuming immediate consistency.

#### Added

- **`@cf/moonshotai/kimi-k2.6`**: Adds Kimi K2.6 to the tested and example-supported model lists with verified reasoning content, multi-turn tool calling, structured output, and vision support on Workers AI.

---

### [0.3.3]

#### Fixed

- **Gemma structured output**: Gemma (`@cf/google/gemma-4-26b-a4b-it`) intermittently omitted required fields when using tool calling for `with_structured_output`. Switched to `json_object` response format with schema injected via system message for reliable output. Adds `use_json_object_for_structured_output` flag to `ModelBehavior` for future use with other models exhibiting the same behavior.

---

### [0.3.2]

#### Added

- **`@cf/google/gemma-4-26b-a4b-it`**: Adds Gemma 4 26B with reasoning content extraction, tool calling, structured output, and vision (image base64) support.

---

### [0.3.1]

#### Added

- **Prompt caching via session affinity**: New `session_id` parameter on `ChatCloudflareWorkersAI` sets the `x-session-affinity` header, enabling prompt prefix caching on supported models (e.g., `@cf/moonshotai/kimi-k2.5`). Works with both REST API (httpx client header) and Worker bindings (options parameter to `env.AI.run()`).
- **AI Gateway request handling**: New `aig_request_timeout`, `aig_max_attempts`, `aig_retry_delay`, and `aig_backoff` parameters for controlling timeout and retry behavior when routing through AI Gateway. Headers are only sent when `ai_gateway` is configured.
- **Centralized error messages**: New `_errors.py` module with `TokenErrors` StrEnum for consistent, reusable error messages across embeddings, rerankers, and vectorstores.
- **Shared type definitions**: New `_types.py` module with `BindingQueryOptions`, `VectorizedDict`, `Headers`, and `VectorizeHeaders` TypedDicts to reduce duplication.
- **`create_binding_run_options()`**: New binding utility that combines AI Gateway config and session affinity into a single options object for `env.AI.run()`.
- **Worker `/session-affinity` endpoint**: Example endpoint demonstrating prompt caching with session affinity via binding.

#### Fixed

- **StrEnum `__str__` returning class name**: Custom `StrEnum(str, Enum)` returned `TokenErrors.MEMBER_NAME` instead of the actual error message when passed to `ValueError`. Added `__str__` override to return `self.value`.
- **Token validation with `None` api_token**: Corrected boolean logic in embeddings and rerankers to safely handle `None` api_token without `AttributeError`.

#### Changed

- **DRY model behaviors**: Extracted `_REASONING_BEHAVIOR` shared `ModelBehavior` instance to eliminate duplication across reasoning model entries in `MODEL_BEHAVIORS`.
- **Message conversion refactor**: Extracted `_convert_tool_call()` and `_convert_ai_message()` helpers, refactored `_convert_message_to_dict` to use structural pattern matching.
- **Vectorstore helpers**: Added `_get_token()` method and `fully_qualified_base_url` cached property for cleaner token resolution and URL construction.
- **Reranker response extraction**: Added `_extract_response_data` static method to DRY up sync/async response parsing.
- **Version bump**: 0.3.0 → 0.3.1 (session affinity, AI Gateway headers, refactors).

#### Tests

- Added unit tests for token validation in embeddings and rerankers (catches `None` api_token bugs).
- Added unit tests for `create_binding_run_options()` (gateway, session, combined).
- Added unit tests for session affinity header plumbing and AI Gateway headers.
- Added REST API integration tests for prompt caching with session affinity (sync + async).
- Added Worker integration tests for session affinity via `/session-affinity` endpoint.

### [0.3.0]

#### Added

- **Reasoning content support**: Models that return `reasoning_content` (Qwen, GLM, GPT-OSS) now surface it as content blocks on `AIMessage`, consistent with langchain-anthropic and langchain-google-genai. When reasoning is present, `content` becomes a list of typed blocks: `[{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]`.
- **`supports_reasoning_content` flag** on `ModelBehavior` to gate reasoning extraction per model family.
- **GLM model support**: Added `@cf/zai-org/glm-4.7-flash` with `unsupported_params` for `max_tokens`, `top_k`, `repetition_penalty`, and `tool_choice`.
- **GPT-OSS model support**: Added `@cf/openai/gpt-oss-120b` and `@cf/openai/gpt-oss-20b` with `supports_reasoning_content=True`.
- **Nemotron model support**: Added `@cf/nvidia/nemotron-3-120b-a12b` (120B NVIDIA model with 32K context, tool calling, structured output).
- **Kimi K2.5 model support**: Added `@cf/moonshotai/kimi-k2.5` (256K context, tool calling, structured output, reasoning content, vision/multi-modal).
- **MARK sections**: Added `# MARK: -` comments across all modules for IDE minimap navigation.

#### Fixed

- **Reasoning content preserved with tool calls**: Fixed a bug where `reasoning_content` was silently discarded when the model also returned `tool_calls`. The `if tool_calls` branch in `_create_chat_result` took priority over `elif reasoning_content`.
- **OpenAI response_format normalization**: Added `_normalize_response_format_for_cloudflare()` to transform OpenAI-style nested `response_format` to Cloudflare Workers AI format, fixing `create_agent` with `ProviderStrategy` for GPT-OSS models.

#### Breaking Changes

- **`AIMessage.content` type changes for reasoning models**: For models with `supports_reasoning_content=True` (Qwen, GLM, GPT-OSS, Kimi), when the model returns `reasoning_content`, `AIMessage.content` changes from a `str` to a `list[dict]` of typed content blocks: `[{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]`. Downstream code that assumes `content` is always a string (e.g., `len(result.content)`, string concatenation, `print(result.content)`) will need to handle both types.

#### Changed

- **Version bump**: 0.2.1 → 0.3.0 (new model families and reasoning content feature).

#### Tests

- Added unit tests for reasoning content extraction across Qwen, GLM, and GPT-OSS models (with and without tool calls).
- Added `TestReasoningContent` integration tests with sync/async parametrized tests across all reasoning models.
- Added reasoning content with tool calls tests to both REST API and Worker integration suites.
- Added Nemotron to all model test lists (REST API and Worker integration).

### [0.2.1]

#### Added

- **Reproducible Pyodide dependency setup**: Added `setup_pyodide_deps.sh` script and `package.json` to automate the Python Worker dependency setup for packages without Pyodide wheels (langchain>=1.0.0, langgraph, langgraph-checkpoint).
- **Pure Python stubs for Pyodide**: Added `xxhash` and `ormsgpack` stub packages in `stubs/` with proper `pyproject.toml` files, enabling `create_agent` and langgraph imports in Cloudflare Python Workers.
- **ToolStrategy with JSON schema dict**: Added `/agent-structured-json` Worker endpoint supporting `ToolStrategy` for structured output using raw JSON schema dicts (not just Pydantic models).

#### Fixed

- **Reranker binding response handling**: Fixed `CloudflareWorkersAIReranker.arerank()` returning empty results when using native AI binding (`binding=env.AI`). `convert_reranker_response()` now handles the `response` key returned by `env.AI.run()` for reranker models.
- **Pyodide namespace packages**: Fixed langgraph imports failing in Pyodide due to PEP 420 implicit namespace packages. The setup script now creates missing `__init__.py` files.
- **ToolStrategy import isolation**: Separated `ToolStrategy` import from `create_agent` import so a missing `ToolStrategy` doesn't disable all agent endpoints.

#### Changed

- **Worker dev server flow**: `conftest.py` now uses a 3-step flow (`pywrangler sync` → `setup_pyodide_deps.sh` → `npx wrangler dev`) matching `package.json` scripts.

#### Tests

- Added unit tests for `convert_reranker_response()` covering all known response formats.
- Added `TestReranker` integration tests for the REST API reranker path.
- Added `TestWorkerAgentStructuredJsonSchema` worker integration tests for ToolStrategy with JSON schema.
- Added `TestToolStrategyJsonSchema` REST API integration tests.
- Strengthened reranker assertions in worker integration tests to assert result count > 0.

### [0.2.0]

#### Added

- **Python Workers binding support** for running langchain-cloudflare in Cloudflare Python Workers (Pyodide environment)
  - `binding=` parameter for `ChatCloudflareWorkersAI`, `CloudflareWorkersAIEmbeddings`, and `CloudflareVectorize`
  - `bindings.py` module with Pyodide/JS interop utilities
  - Full example Worker implementation in `examples/workers/`
- `CloudflareWorkersAIReranker` class for document reranking using Cloudflare Workers AI
  - Supports REST API, Worker bindings, and AI Gateway
  - `rerank()` and `arerank()` methods for sync/async reranking
  - `compress_documents()` and `acompress_documents()` methods
  - `RerankResult` dataclass for structured rerank results
- AI Gateway support for binding mode across all Workers AI components
- Integration tests for Workers binding functionality

#### Changed

- D1 async methods now use `create_engine_from_binding()` for Worker compatibility (no greenlet dependency)

#### Security

- Strengthened table name validation to prevent SQL injection (alphanumeric, underscore, hyphen only)
- **CVE-2025-68664**: Updated `langchain-core` dependency to `>=0.3.81` to address critical serialization vulnerability ("LangGrinch") that could allow secret extraction, object instantiation, and RCE via Jinja2

### [0.1.11]

#### Added

- SQLAlchemy integration via `sqlalchemy-cloudflare-d1` for D1 database operations
- New helper methods `_get_d1_engine()` and `_get_d1_table()` for SQLAlchemy engine/table management
- Unit tests for D1 SQLAlchemy integration and input validation

#### Changed

- Refactored all D1 methods to use SQLAlchemy with parameterized queries:
  - `d1_create_table` / `ad1_create_table`
  - `d1_drop_table` / `ad1_drop_table`
  - `d1_upsert_texts` / `ad1_upsert_texts` (now uses batch upsert for better performance)
  - `d1_get_by_ids` / `ad1_get_by_ids`
  - `d1_delete` / `ad1_delete`
  - `d1_metadata_query` / `ad1_metadata_query`

#### Removed

- Removed `_d1_create_upserts()` method (replaced by SQLAlchemy batch operations)

#### Security

- **CVE-TBD**: Fixed SQL injection vulnerability in D1 upsert operations. Previously, nested metadata containing single quotes could escape SQL string literals and inject arbitrary SQL. Now uses SQLAlchemy's parameterized queries which properly separate SQL from data.

### [0.1.10]

#### Added

- ModelBehavior Pydantic class for centralized model-specific configurations
- MODEL_BEHAVIORS registry with entries for Llama, Mistral, Qwen
- _translate_params_for_model() method for model-specific parameter handling
- _format_ai_message_with_tool_calls() helper method
- Integration test suite (33 tests) covering Llama, Mistral, and Qwen models

#### Changed

- Refactored scattered is_llama_model checks to use ModelBehavior registry
- Response parsing now handles both Workers AI format and OpenAI-compatible format

#### Fixed

- Mistral structured output now uses guided_json instead of response_format
- Mistral no longer receives unsupported tool_choice parameter (caused 400 errors)
- Qwen tool calls now correctly parsed from OpenAI-compatible choices[].message.tool_calls format

### [0.1.9]

#### Changed
- Updated Python version requirement from `>=3.9,<4.0` to `>=3.10,<4.0`
- Updated `langchain-core` dependency from `^0.3.15` to `>=0.3.15,<2.0.0` for better compatibility
- Updated `langchain-tests` dependency from `^0.3.17` to `>=0.3.17` for better compatibility

## langgraph-checkpoint-cloudflare-d1

### [0.1.8] - 2026-12-28

#### Fixed
- **Finished nodes ran again on resume**: all three savers dropped pending writes whose serialized value is empty (`None` and `b""`) when reading them back, including the marker LangGraph saves for a finished node that wrote nothing. Resuming a run after another node in the same step failed then ran that node, and its side effects, a second time. Rows already stored are read correctly too. Contributed by [@manaspros](https://github.com/manaspros).

### [0.1.7]

#### Security
- **SQL injection in `list()`/`alist()` filters**: metadata filter keys were written into the `json_extract()` path and `limit` into the `LIMIT` clause of the SQL text, so a crafted filter key could escape the `thread_id`/`checkpoint_ns` scope and return checkpoints from other threads in the same D1 database. All three savers now bind both as parameters, reject filter keys other than letters, digits, `_`, `-` and `.`, and require `limit` to be a non-negative `int`. Contributed by [@deepakm-afk](https://github.com/deepakm-afk).

#### Fixed
- **Checkpoints came back as `None`**: `get_tuple()`, `aget_tuple()` and `alist()` decoded each checkpoint with the type of its last pending write instead of its own stored type, so a checkpoint whose last write was a `None` branch trigger (such as a run's input checkpoint) was returned as `None`.

### [0.1.6]

#### Added
- **`WorkerCloudflareD1Saver`**: A checkpoint saver for use inside Cloudflare Python Workers, talking to D1 through the native Worker binding (`env.DB`) via `sqlalchemy-cloudflare-d1`'s `WorkerConnection` instead of the REST API -- no network round-trip to the Cloudflare API, no API token. Installable via the new optional `worker` extra: `pip install 'langgraph-checkpoint-cloudflare-d1[worker]'`. Both the native async methods (for `graph.ainvoke`/`astream`) and, mirroring `sqlalchemy-cloudflare-d1`'s `SyncWorkerConnection`, synchronous methods bridged via `pyodide.ffi.run_sync()` are implemented, for calling the saver directly outside of a compiled graph. `graph.invoke()` (sync) itself still can't run inside a Worker with any checkpointer attached -- LangGraph's sync `Pregel` loop always submits checkpoint writes to a real `ThreadPoolExecutor`, which Workers/Pyodide can't create.
- `examples/workers/`: a Python Worker example exercising `WorkerCloudflareD1Saver` end to end, including a full `StateGraph` compiled with the saver as its checkpointer.
- Integration test coverage: `tests/integration_tests/` (REST API savers, previously untested) and `tests/worker_tests/` (Worker binding saver, via a `pywrangler dev` server), mirroring the REST/Worker split already used in `sqlalchemy-cloudflare-d1` and `langchain-cloudflare`.

#### Fixed
- **Metadata decoding**: `get_tuple`/`aget_tuple`/`list`/`alist` read the `metadata` column without base64-decoding it first, so on both the REST and Worker savers every returned `CheckpointMetadata` silently fell back to `{"step": -2}` (or an empty dict in `list`/`alist`) instead of the real stored metadata. Fixed via a shared `decode_metadata_blob` helper, since this had no integration test coverage before this change.
- **Sync `list()` ignored `before` and metadata filters**: `CloudflareD1Saver.list()` built its own ad-hoc WHERE clause supporting only exact-match filtering on `thread_id`/`checkpoint_id`, silently dropping every other filter key and the `before` argument entirely, unlike `alist()` (which correctly delegates to `search_where()`). Also fixed a related bug in `search_where()`'s metadata predicate builder, where the `bool` branch was checked after the `int` branch and was therefore unreachable (`bool` is a subclass of `int` in Python), so boolean filter values were passed through as raw `True`/`False` instead of the `1`/`0` SQLite's `json_extract()` actually returns. Contributed by [@mittalpk](https://github.com/mittalpk).

### [0.1.5]

#### Security
- **CVE-2025-68664**: Updated `langchain-core` dependency to `>=0.3.81` to address critical serialization vulnerability ("LangGrinch") that could allow secret extraction, object instantiation, and RCE via Jinja2

### [0.1.4]

#### Added
- Optional logging configuration via `enable_logging` parameter in both `CloudflareD1Saver` and `AsyncCloudflareD1Saver` classes. Defaults to `False` (opt-in).

#### Security
- CVE-2025-64439 security fixes

### [0.1.0] - Initial
- Initial release


## langmem-cloudflare-vectorize

**Removed from this repository on 2026-12-28.** The package is no longer
maintained here. 0.1.0 was the last version published to PyPI; the 0.1.1 and
0.1.2 changes below were never published.

### [0.1.2]

#### Added

- **Python Worker binding support**: `CloudflareVectorizeBaseStore` now accepts `binding=`/`d1_binding=` parameters, talking to Vectorize and Workers AI through native Worker bindings instead of the REST API, mirroring the pattern already established in `langchain-cloudflare` and `langgraph-checkpoint-cloudflare-d1`. Async methods (`aget`/`aput`/`adelete`/`asearch`) are now real binding-backed implementations rather than sync wrappers; sync methods bridge via `pyodide.ffi.run_sync()` for use inside a Worker.
- `examples/workers/`: a Python Worker example exercising the store end to end, including a `StateGraph` compiled with the store attached.
- Integration test coverage: `tests/integration_tests/` (REST API, previously untested) and `tests/worker_tests/` (Worker binding, via a `pywrangler dev` server).

#### Fixed

- **`search()` crashed on an empty namespace prefix with no query**: `store.search(())` -- a documented valid LangGraph `BaseStore` usage for listing everything -- raised `UnboundLocalError` because the dummy-query fetch only ran when either `query` or `namespace_prefix_str` was truthy. Contributed by [@mittalpk](https://github.com/mittalpk).
- **`search()`/`asearch()` matched namespace prefixes as strings**: a search under `("memories", "1")` also returned items stored under `("memories", "12")` or `("memories-archive", ...)`. Prefixes now match whole namespace labels, as LangGraph's `BaseStore` defines them. Contributed by [@arka6fx](https://github.com/arka6fx).
- **`with_cloudflare_embeddings()` created every new index with 768 dimensions**: models such as `bge-small-en-v1.5` (384) or `bge-m3` (1024) got a mismatched index that rejected every insert. New indexes now use the model's (or the caller's) dimensions. Contributed by [@arka6fx](https://github.com/arka6fx).
- **`with_cloudflare_embeddings()` not propagating `index_name`**: The constructed `CloudflareVectorize` instance never had `index_name` set, so any method relying on the instance default (e.g. `aget_by_ids`, `similarity_search`) failed with "index_name must be provided" outside of explicit per-call arguments.

### [0.1.1]

#### Changed
- Dependency/build tooling updates as part of a broader monorepo migration to `uv`.

### [0.1.0] - Initial
- Initial release


## [Unreleased]

### Added
### Changed
### Deprecated
### Removed
### Fixed
### Security

---

## Release Template

When creating a new release, copy this template and fill in the details:

## [Package Name] - [Version] - [Date]

### Added
- New features

### Changed
- Changes in existing functionality

### Deprecated
- Soon-to-be removed features

### Removed
- Now removed features

### Fixed
- Bug fixes

### Security
- Security vulnerability fixes
