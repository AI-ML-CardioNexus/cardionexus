from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cardionexus import agent_api


@pytest.fixture
def client():

    app = FastAPI()
    app.include_router(agent_api.router)

    with TestClient(app) as client:
        yield client


@pytest.fixture
def mock_agent(monkeypatch):

    mock = AsyncMock(
        return_value={
            "answer": "Verified research answer.",
            "model": "gemini-3.1-flash-lite",
            "tool_calls": [],
        }
    )

    monkeypatch.setattr(agent_api, "run_agent", mock)

    return mock


def test_public_chat(client, mock_agent, monkeypatch):

    monkeypatch.setenv(
        "CARDIONEXUS_GEMINI_PUBLIC_MODE", "1"
    )

    history = [
        {"role": "user", "content": "Compare the models."},
        {"role": "assistant", "content": "CNN and XGBoost."},
    ]

    response = client.post(
        "/api/agent/public-chat",
        json={
            "question": "What about accuracy?",
            "history": history,
            "public_data_consent": True,
        },
    )

    assert response.status_code == 200

    assert response.json()["model"] == (
        "gemini-3.1-flash-lite"
    )

    assert response.headers["Cache-Control"] == "no-store"

    mock_agent.assert_awaited_once_with(
        question="What about accuracy?",
        history=history,
        public_demo=True,
    )


def test_public_mode_disabled(
    client, mock_agent, monkeypatch,
):

    monkeypatch.delenv(
        "CARDIONEXUS_GEMINI_PUBLIC_MODE",
        raising=False,
    )

    response = client.post(
        "/api/agent/public-chat",
        json={
            "question": "Compare the models.",
            "public_data_consent": True,
        },
    )

    assert response.status_code == 503
    mock_agent.assert_not_awaited()


@pytest.mark.parametrize(
    "consent", [False, None, "true"],
)
def test_consent_required(
    client, mock_agent, monkeypatch, consent,
):

    monkeypatch.setenv(
        "CARDIONEXUS_GEMINI_PUBLIC_MODE", "1"
    )

    response = client.post(
        "/api/agent/public-chat",
        json={
            "question": "Compare the models.",
            "public_data_consent": consent,
        },
    )

    assert response.status_code == 422
    mock_agent.assert_not_awaited()


def test_personal_information_blocked(
    client, mock_agent, monkeypatch,
):

    monkeypatch.setenv(
        "CARDIONEXUS_GEMINI_PUBLIC_MODE", "1"
    )

    response = client.post(
        "/api/agent/public-chat",
        json={
            "question": "Contact patient@example.com",
            "public_data_consent": True,
        },
    )

    assert response.status_code == 422
    mock_agent.assert_not_awaited()


def test_private_chat_unchanged(client, mock_agent):

    response = client.post(
        "/api/agent/chat",
        json={
            "question": "Compare the models.",
        },
    )

    assert response.status_code == 200

    mock_agent.assert_awaited_once_with(
        question="Compare the models.",
    )
