# LangChain Cloudflare Worker Example

This example demonstrates how to use `langchain-cloudflare` with Cloudflare Python Workers, using the Workers AI, Vectorize, AI Search, and D1 bindings directly for optimal performance.

## Features

- Basic chat completion with Workers AI
- Structured output with Pydantic models
- Tool calling
- Multi-turn conversations
- `create_agent` pattern (requires langchain>=1.0.0)
- Vectorize operations (insert, search, delete)
- AI Search retrieval
- D1 database operations
- Voice agent turn around PhoneLLM: speech in, speech out

## Prerequisites

1. Cloudflare account with Workers, AI, Vectorize, AI Search, and D1 access
2. Python 3.12+
3. [uv](https://docs.astral.sh/uv/) package manager, **0.12.3 or newer** --
   pywrangler enforces this itself and `pywrangler sync` fails with
   `uv version at least 0.12.3 required` on older versions. Run
   `uv self update` if you hit it.
4. [pywrangler](https://pypi.org/project/workers-py/) for local development

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```

2. Create a Vectorize index (if needed):
   ```bash
   npx wrangler vectorize create langchain-test-persistent --dimensions 768 --metric cosine
   ```

3. Create a D1 database (if needed):
   ```bash
   npx wrangler d1 create test-db
   ```

4. Update `wrangler.jsonc` with your database ID

5. Create an AI Search instance named `langchain-cloudflare-test` or update the
   `ai_search` binding in `wrangler.jsonc` to point at your instance

## Running Locally

```bash
uv run pywrangler dev
```

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API documentation |
| `/chat` | POST | Basic chat completion |
| `/structured` | POST | Structured output extraction |
| `/tools` | POST | Tool calling |
| `/multi-turn` | POST | Multi-turn conversation |
| `/agent-structured` | POST | Agent with structured output |
| `/agent-tools` | POST | Agent with tools |
| `/voice` | POST | Spoken question in (base64 audio), spoken answer out (base64 MP3) |
| `/vectorize-insert` | POST | Insert into Vectorize |
| `/vectorize-search` | POST | Search Vectorize |
| `/vectorize-delete` | POST | Delete from Vectorize |
| `/vectorize-info` | GET | Vectorize index info |
| `/ai-search` | POST | Search AI Search |
| `/d1-health` | GET | D1 health check |
| `/d1-create-table` | POST | Create D1 table |
| `/d1-insert` | POST | Insert into D1 |
| `/d1-query` | POST | Query D1 |
| `/d1-drop-table` | POST | Drop D1 table |

## Example Usage

```bash
# Chat
curl -X POST http://localhost:8787/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello!"}'

# Structured output
curl -X POST http://localhost:8787/structured \
  -H "Content-Type: application/json" \
  -d '{"text": "Acme Corp announced a partnership with TechGiant."}'

# Tool calling
curl -X POST http://localhost:8787/tools \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the weather in San Francisco?"}'

# Voice agent turn (macOS: record a question, play the answer)
say -o question.wav --data-format=LEI16@16000 "What's the weather in San Francisco?"
printf '{"audio":"%s"}' "$(base64 -i question.wav)" |
  curl -s -X POST http://localhost:8787/voice \
    -H "Content-Type: application/json" -d @- > reply.json
jq 'del(.audio_base64)' reply.json
jq -r .audio_base64 reply.json | base64 -d > reply.mp3 && afplay reply.mp3

# AI Search
curl -X POST http://localhost:8787/ai-search \
  -H "Content-Type: application/json" \
  -d '{"query": "cloudflare", "k": 3}'
```
