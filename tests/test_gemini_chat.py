"""Tests for Gemini chat and function calling."""

import asyncio
import json

import httpx

from cardionexus.gemini_chat import GeminiChatClient
from cardionexus.gemini_provider import GEMINI_MODEL


def test_gemini_tool_round_trip():

    requests = []

    def handler(request):

        payload = json.loads(request.content)
        requests.append(payload)

        if len(requests) == 1:

            parts = [
                {
                    "functionCall": {
                        "name": "get_dataset_summary",
                        "args": {},
                        "id": "test-call",
                    },
                    "thoughtSignature": "test-signature",
                }
            ]

        else:

            parts = [
                {"text": "The dataset contains 100 heartbeats."}
            ]

        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": parts},
                    }
                ],
            },
        )

    async def run():

        client = GeminiChatClient(
            api_key="test-key",
            transport=httpx.MockTransport(handler),
        )

        messages = [
            {
                "role": "system",
                "content": "Answer using approved research tools.",
            },
            {
                "role": "user",
                "content": "How many heartbeats are available?",
            },
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_dataset_summary",
                    "description": "Retrieve aggregate statistics.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                    },
                },
            }
        ]

        result = await client.chat(
            model=GEMINI_MODEL,
            messages=messages,
            tools=tools,
        )

        assert result.message.tool_calls[0].function.name == (
            "get_dataset_summary"
        )

        messages.append(result.message)

        messages.append({
            "role": "tool",
            "tool_name": "get_dataset_summary",
            "content": '{"heartbeats":100}',
        })

        result = await client.chat(
            model=GEMINI_MODEL,
            messages=messages,
            tools=tools,
        )

        assert "100 heartbeats" in result.message.content

        turns = requests[1]["contents"]

        assert (
            turns[-2]["parts"][0]["thoughtSignature"]
            == "test-signature"
        )

        function_response = turns[-1]["parts"][0][
            "functionResponse"
        ]

        assert function_response["id"] == "test-call"

    asyncio.run(run())
