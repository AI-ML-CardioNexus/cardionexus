"""Gemini chat adapter for the CardioNexus agent."""

import json
import os
from dataclasses import dataclass
from types import SimpleNamespace

import httpx

from cardionexus.gemini_demo import (
    PUBLIC_AGGREGATE_TOOLS,
    project_public_tool_result,
)
from cardionexus.gemini_provider import (
    GEMINI_MODEL,
    GEMINI_URL,
    GeminiInferenceError,
)

PUBLIC_TOOLS = PUBLIC_AGGREGATE_TOOLS


@dataclass
class GeminiMessage:
    """Model response with preserved native Gemini parts."""

    content: str
    parts: list[dict]
    tool_calls: list


def convert_messages(messages):
    """Translate agent messages into Gemini conversation turns."""

    system = []
    contents = []
    pending = []
    responses = []

    for message in messages:

        if isinstance(message, GeminiMessage):

            if pending:
                raise GeminiInferenceError(
                    "Missing function responses."
                )

            contents.append({
                "role": "model",
                "parts": message.parts,
            })

            pending = [
                part["functionCall"]
                for part in message.parts
                if "functionCall" in part
            ]

            continue

        role = message["role"]

        if role == "tool":

            if not pending:
                raise GeminiInferenceError(
                    "Unexpected function response."
                )

            call = pending.pop(0)

            if call["name"] != message["tool_name"]:
                raise GeminiInferenceError(
                    "Function response name mismatch."
                )

            if call["name"] not in PUBLIC_TOOLS:
                raise GeminiInferenceError(
                    "Function not approved for public mode."
                )

            function_response = {
                "name": call["name"],
                "response": {
                    "result": project_public_tool_result(
                        call["name"],
                        json.loads(message["content"]),
                    ),
                },
            }

            if call.get("id"):
                function_response["id"] = call["id"]

            responses.append({
                "functionResponse": function_response,
            })

            if not pending:

                contents.append({
                    "role": "user",
                    "parts": responses,
                })

                responses = []

            continue

        if pending:
            raise GeminiInferenceError(
                "Incomplete function responses."
            )

        if role == "system":
            system.append(message["content"])

        elif role in {"user", "assistant"}:

            contents.append({
                "role": "user" if role == "user" else "model",
                "parts": [
                    {"text": message["content"]}
                ],
            })

        else:
            raise GeminiInferenceError(
                "Unsupported conversation role."
            )

    if pending:
        raise GeminiInferenceError(
            "Function responses are incomplete."
        )

    return system, contents


class GeminiChatClient:
    """Provide an agent-compatible asynchronous chat interface."""

    def __init__(
        self,
        *,
        api_key=None,
        transport=None,
    ):

        self.api_key = api_key or os.getenv(
            "CARDIONEXUS_GEMINI_API_KEY"
        )

        self.transport = transport

    async def chat(
        self,
        *,
        model,
        messages,
        tools=None,
        format=None,
        stream=False,
        keep_alive=None,
        options=None,
    ):

        if not self.api_key:
            raise GeminiInferenceError(
                "Gemini API key is not configured."
            )

        if model != GEMINI_MODEL or stream:
            raise GeminiInferenceError(
                "Unsupported Gemini chat configuration."
            )

        system, contents = convert_messages(messages)

        options = options or {}

        config = {
            "temperature": options.get("temperature", 0),
            "maxOutputTokens": min(
                options.get("num_predict", 256),
                768,
            ),
            "thinkingConfig": {
                "thinkingLevel": "MINIMAL"
            },
        }

        payload = {
            "contents": contents,
            "generationConfig": config,
        }

        if system:
            payload["systemInstruction"] = {
                "parts": [
                    {"text": "\n\n".join(system)}
                ],
            }

        if format is not None:
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = format

        declarations = [
            {
                "name": tool["function"]["name"],
                "description": tool["function"]["description"],
                "parametersJsonSchema": tool["function"]["parameters"],
            }
            for tool in (tools or [])
            if tool["function"]["name"] in PUBLIC_TOOLS
        ]

        allowed = {
            item["name"] for item in declarations
        }

        if declarations:
            payload["tools"] = [
                {"functionDeclarations": declarations}
            ]

        if len(json.dumps(payload)) > 40000:
            raise GeminiInferenceError(
                "Gemini request exceeds the input budget."
            )

        try:

            async with httpx.AsyncClient(
                timeout=15.0,
                transport=self.transport,
                follow_redirects=False,
            ) as client:

                response = await client.post(
                    GEMINI_URL,
                    headers={
                        "x-goog-api-key": self.api_key
                    },
                    json=payload,
                )

        except httpx.RequestError:
            raise GeminiInferenceError(
                "Gemini connection failed."
            ) from None

        if response.is_error:
            raise GeminiInferenceError(
                f"Gemini returned HTTP {response.status_code}."
            )

        try:
            data = response.json()

            candidate = data["candidates"][0]

            if candidate["finishReason"] != "STOP":
                raise GeminiInferenceError(
                    "Gemini did not complete its response."
                )

            parts = candidate["content"]["parts"]

            answer = "".join(
                part.get("text", "")
                for part in parts
                if not part.get("thought", False)
            )

            calls = []

            for part in parts:

                if "functionCall" not in part:
                    continue

                function = part["functionCall"]

                if function["name"] not in allowed:
                    raise GeminiInferenceError(
                        "Gemini requested an unapproved tool."
                    )

                arguments = function.get("args", {})

                if not isinstance(arguments, dict):
                    raise GeminiInferenceError(
                        "Invalid function arguments."
                    )

                calls.append(
                    SimpleNamespace(
                        function=SimpleNamespace(
                            name=function["name"],
                            arguments=arguments,
                        )
                    )
                )

            if not answer.strip() and not calls:
                raise GeminiInferenceError(
                    "Empty Gemini response."
                )

            usage = data.get("usageMetadata", {})

            return SimpleNamespace(
                message=GeminiMessage(
                    content=answer,
                    parts=parts,
                    tool_calls=calls,
                ),
                done_reason="stop",
                prompt_eval_count=usage.get("promptTokenCount"),
                eval_count=usage.get("candidatesTokenCount"),
            )

        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            AttributeError,
        ):
            raise GeminiInferenceError(
                "Gemini returned an invalid chat response."
            ) from None
