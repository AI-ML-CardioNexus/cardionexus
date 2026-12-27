"""Tests for opt-in Gemini routing and approved evidence."""

import asyncio
import hashlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from cardionexus import agent
from cardionexus.agent_knowledge import FAQ_TOOL
from cardionexus.gemini_provider import (
    GEMINI_MODEL,
    GeminiInferenceError,
    GeminiResult,
)
from cardionexus.gemini_public import (
    PUBLIC_EVIDENCE,
    resolve_public_topic,
    select_public_passages,
)


@pytest.fixture
def public_passages(monkeypatch):

    passage = {
        "id": "test-public-source",
        "document": "cardionexus_article.pdf",
        "section": "4.4 Limitations of the Study",
        "version": "test-version",
        "page_start": 16,
        "page_end": 16,
        "text": "Synthetic verified source content.",
    }

    digest = hashlib.sha256(
        passage["text"].encode("utf-8")
    ).hexdigest()

    monkeypatch.setitem(
        PUBLIC_EVIDENCE["limitations"],
        "hashes",
        {passage["id"]: digest},
    )

    return [passage]


@pytest.mark.parametrize("fallback", [False, True])
def test_public_gemini_route(
    monkeypatch,
    public_passages,
    fallback,
):

    monkeypatch.setenv(
        "CARDIONEXUS_GEMINI_PUBLIC_ARTICLE", "1"
    )

    monkeypatch.setenv(
        "CARDIONEXUS_GEMINI_PUBLIC_MODE", "1"
    )

    local_client = Mock()
    classifier = AsyncMock()

    monkeypatch.setattr(agent, "AsyncClient", local_client)
    monkeypatch.setattr(agent, "classify_intent", classifier)

    provider = AsyncMock(
        return_value=GeminiResult(
            text="Generated research summary.",
            model=GEMINI_MODEL,
            prompt_tokens=100,
            output_tokens=50,
        )
    )

    if fallback:
        provider.side_effect = GeminiInferenceError(
            "Gemini returned HTTP 429."
        )

    monkeypatch.setattr(
        agent, "generate_gemini_text", provider
    )

    data = {
        "source": "research_article",
        "collection": "knowledge",
        "topic": "limitations",
        "retrieval_method": "verified_source_lookup",
        "passages": public_passages,
    }

    session = SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(
            return_value=SimpleNamespace(
                tools=[SimpleNamespace(name=FAQ_TOOL)]
            )
        ),
        call_tool=AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                structuredContent=data,
            )
        ),
    )

    @asynccontextmanager
    async def mock_stdio(*args, **kwargs):
        yield None, None

    @asynccontextmanager
    async def mock_session(*args, **kwargs):
        yield session

    monkeypatch.setattr(agent, "stdio_client", mock_stdio)
    monkeypatch.setattr(agent, "ClientSession", mock_session)

    result = asyncio.run(
        agent.run_agent(
            "What are the limitations of our research?",
            public_demo=True,
        )
    )

    if fallback:
        assert result["model"] == "verified-source"
        assert PUBLIC_EVIDENCE["limitations"]["summary"] in result["answer"]
    else:
        assert result["model"] == GEMINI_MODEL
        assert "Generated research summary." in result["answer"]

    assert "Retrieved article sources" in result["answer"]
    assert len(result["tool_calls"]) == 1

    provider.assert_awaited_once()

    sent_prompt = provider.await_args.args[0]

    assert PUBLIC_EVIDENCE["limitations"]["summary"] in sent_prompt
    assert public_passages[0]["text"] not in sent_prompt

    local_client.assert_not_called()
    classifier.assert_not_awaited()


def test_changed_source_rejected(public_passages):

    public_passages[0]["text"] = "Changed source content."

    with pytest.raises(ValueError, match="source changed"):
        select_public_passages(
            "limitations",
            public_passages,
        )


def test_missing_source_rejected(public_passages):

    with pytest.raises(ValueError, match="Missing or duplicate"):
        select_public_passages(
            "limitations",
            [],
        )


def test_duplicate_source_rejected(public_passages):

    with pytest.raises(ValueError, match="Missing or duplicate"):
        select_public_passages(
            "limitations",
            public_passages * 2,
        )


def test_unrestricted_question_rejected():

    assert resolve_public_topic(
        "What are the limitations of our research? "
        "Here are my private notes."
    ) is None


def test_conversation_history_rejected():

    assert resolve_public_topic(
        "What are the limitations of our research?",
        history=[
            {"role": "user", "content": "Private history."}
        ],
    ) is None


@pytest.mark.parametrize("enabled", [False, True])
def test_gemini_disabled_by_default(monkeypatch, enabled):

    if enabled:
        monkeypatch.setenv(
            "CARDIONEXUS_GEMINI_PUBLIC_ARTICLE", "1"
        )
        monkeypatch.setenv(
            "CARDIONEXUS_GEMINI_PUBLIC_MODE", "1"
        )
    else:
        monkeypatch.delenv(
            "CARDIONEXUS_GEMINI_PUBLIC_ARTICLE",
            raising=False,
        )
        monkeypatch.delenv(
            "CARDIONEXUS_GEMINI_PUBLIC_MODE",
            raising=False,
        )

    provider = AsyncMock()

    monkeypatch.setattr(
        agent, "generate_gemini_text", provider
    )

    monkeypatch.setattr(agent, "AsyncClient", Mock())

    classifier = AsyncMock(
        return_value={
            "intent": "out_of_scope",
            "overall_benchmark_metric": None,
        }
    )

    monkeypatch.setattr(
        agent, "classify_intent", classifier
    )

    asyncio.run(
        agent.run_agent(
            "What are the limitations of our research?"
        )
    )

    classifier.assert_awaited_once()
    provider.assert_not_awaited()
