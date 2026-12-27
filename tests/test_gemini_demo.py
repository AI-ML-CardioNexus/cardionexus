"""Tests for public inference data boundaries."""

import asyncio

import pytest

from cardionexus.agent import run_agent
from cardionexus.gemini_demo import (
    project_public_tool_result,
)


def test_public_mode_disabled(monkeypatch):

    monkeypatch.delenv(
        "CARDIONEXUS_GEMINI_PUBLIC_MODE",
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match="public mode is disabled",
    ):
        asyncio.run(
            run_agent(
                "What is macro F1?",
                public_demo=True,
            )
        )


def test_aggregate_projection():

    result = project_public_tool_result(
        "get_dataset_summary",
        {
            "heartbeats": 1000,
            "records": 20,
            "patient_id": "PRIVATE",
            "private_notes": "PRIVATE",
            "waveform": [0.1, 0.2],
        },
    )

    assert result["heartbeats"] == 1000
    assert result["records"] == 20

    assert "patient_id" not in result
    assert "private_notes" not in result
    assert "waveform" not in result


@pytest.mark.parametrize(
    "tool",
    [
        "get_heartbeat_prediction",
        "explain_heartbeat_prediction",
        "get_recording_information",
    ],
)
def test_private_tools_blocked(tool):

    with pytest.raises(
        ValueError,
        match="not approved",
    ):
        project_public_tool_result(tool, {})


def test_metric_projection():

    result = project_public_tool_result(
        "get_model_performance",
        {
            "model": "cnn",
            "stage": "S3",
            "macro_f1": 0.6155,
            "private_notes": "PRIVATE",
            "predictions": [0, 1, 2],
        },
    )

    assert result == {
        "model": "cnn",
        "stage": "S3",
        "macro_f1": 0.6155,
    }
