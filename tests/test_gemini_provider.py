"""Tests for the Gemini inference transport."""

import asyncio
import json

import httpx
import pytest

from cardionexus.gemini_provider import (
    GEMINI_MODEL,
    GeminiInferenceError,
    generate_gemini_text,
)


def test_gemini_success():

    def handler(request):
        assert request.headers["x-goog-api-key"] == "test-key"

        payload = json.loads(request.content)

        assert payload["generationConfig"]["maxOutputTokens"] == 256

        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [{"text": "Test answer."}]
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 30,
                    "candidatesTokenCount": 5,
                },
            },
        )

    result = asyncio.run(
        generate_gemini_text(
            "Synthetic test question.",
            api_key="test-key",
            transport=httpx.MockTransport(handler),
        )
    )

    assert result.text == "Test answer."
    assert result.model == GEMINI_MODEL
    assert result.prompt_tokens == 30
    assert result.output_tokens == 5


@pytest.mark.parametrize("status", [403, 429, 500])
def test_gemini_http_failure(status):

    def handler(request):
        return httpx.Response(
            status,
            json={"error": "Private provider response"},
        )

    with pytest.raises(
        GeminiInferenceError,
        match=f"HTTP {status}",
    ):
        asyncio.run(
            generate_gemini_text(
                "Synthetic test question.",
                api_key="test-key",
                transport=httpx.MockTransport(handler),
            )
        )


def test_gemini_missing_key(monkeypatch):

    monkeypatch.delenv(
        "CARDIONEXUS_GEMINI_API_KEY",
        raising=False,
    )

    with pytest.raises(
        GeminiInferenceError,
        match="API key is not configured",
    ):
        asyncio.run(
            generate_gemini_text("Synthetic test question.")
        )


def test_gemini_incomplete_response():

    def handler(request):
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"finishReason": "MAX_TOKENS"}
                ]
            },
        )

    with pytest.raises(
        GeminiInferenceError,
        match="did not complete",
    ):
        asyncio.run(
            generate_gemini_text(
                "Synthetic test question.",
                api_key="test-key",
                transport=httpx.MockTransport(handler),
            )
        )
