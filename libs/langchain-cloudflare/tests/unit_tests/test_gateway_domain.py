"""Requests sent to an AI Gateway custom domain."""

# MARK: - Imports
from unittest.mock import MagicMock

import pytest

from langchain_cloudflare import (
    ChatCloudflareWorkersAI,
    CloudflareWorkersAIDecisionModel,
    CloudflareWorkersAIExtractionModel,
)
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings
from langchain_cloudflare.rerankers import CloudflareWorkersAIReranker

DOMAIN = "ai.example.com"
CHAT_MODEL = "@cf/qwen/qwen3.8-27b"
NATIVE_CLASSES = [
    CloudflareWorkersAIEmbeddings,
    CloudflareWorkersAIReranker,
    CloudflareWorkersAIDecisionModel,
    CloudflareWorkersAIExtractionModel,
]


@pytest.fixture(autouse=True)
def account_env(monkeypatch):
    """The domain must win over an account and gateway set for other calls."""
    monkeypatch.delenv("CF_ACCOUNT_ID", raising=False)
    monkeypatch.setenv("AI_GATEWAY", "other-gateway")


TOKENS = {"api_token": "workers-ai", "gateway_token": "gateway"}


# MARK: - Chat
class TestChat:
    @pytest.mark.parametrize(
        ("model", "endpoint_format", "path"),
        [
            (CHAT_MODEL, "workers_ai", f"workers-ai/{CHAT_MODEL}"),
            (CHAT_MODEL, "openai_compatible", "workers-ai/v1/chat/completions"),
            ("dynamic/route", "openai_compatible", "v1/chat/completions"),
        ],
    )
    def test_request_url_and_headers(self, model, endpoint_format, path):
        llm = ChatCloudflareWorkersAI(
            model=model,
            endpoint_format=endpoint_format,
            gateway_domain=DOMAIN,
            aig_max_attempts=3,
            **TOKENS,
        )
        for client in (llm.client, llm.async_client):
            request = client.build_request("POST", llm._get_api_url())
            assert str(request.url) == f"https://{DOMAIN}/{path}"
            assert request.headers["authorization"] == "Bearer workers-ai"
            assert request.headers["cf-aig-authorization"] == "Bearer gateway"
            assert request.headers["cf-aig-max-attempts"] == "3"
            assert "cf-aig-gateway-id" not in request.headers


# MARK: - Native Models
@pytest.mark.parametrize("cls", NATIVE_CLASSES)
def test_native_url_and_headers(cls):
    model = cls(gateway_domain=DOMAIN, **TOKENS)
    assert model._inference_url == f"https://{DOMAIN}/workers-ai/{model.model_name}"
    assert model.headers == {
        "Authorization": "Bearer workers-ai",
        "cf-aig-authorization": "Bearer gateway",
    }


# MARK: - Validation
@pytest.mark.parametrize("cls", [ChatCloudflareWorkersAI, *NATIVE_CLASSES])
class TestValidation:
    @staticmethod
    def _build(cls, **kwargs):
        model = {"model": CHAT_MODEL} if cls is ChatCloudflareWorkersAI else {}
        return cls(gateway_domain=DOMAIN, **model, **kwargs)

    def test_binding_is_rejected(self, cls):
        with pytest.raises(ValueError, match="only applies to REST"):
            self._build(cls, binding=MagicMock())

    @pytest.mark.parametrize("gateway_token", [None, "workers-ai"])
    def test_two_different_tokens_are_required(self, cls, gateway_token):
        with pytest.raises(ValueError, match="two different tokens"):
            self._build(cls, api_token="workers-ai", gateway_token=gateway_token)


@pytest.mark.parametrize(
    "value",
    ["https://ai.example.com", "ai.example.com/v1", "ai.example.com:8080", "ai", ""],
)
def test_only_a_bare_hostname_is_accepted(value):
    with pytest.raises(ValueError, match="must be a hostname"):
        CloudflareWorkersAIEmbeddings(gateway_domain=value, **TOKENS)
