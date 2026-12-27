"""Gemini inference transport for approved research inputs."""

import os
from dataclasses import dataclass

import httpx

GEMINI_MODEL = "gemini-3.1-flash-lite"

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_MODEL}:generateContent"
)


class GeminiInferenceError(RuntimeError):
    """A Gemini inference request could not be completed."""


@dataclass(frozen=True, slots=True)
class GeminiResult:
    """Generated response and measured token usage."""

    text: str
    model: str
    prompt_tokens: int | None
    output_tokens: int | None


async def generate_gemini_text(
    prompt: str,
    *,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> GeminiResult:
    """Generate text from an input approved by the caller."""

    if not prompt.strip():
        raise ValueError("Gemini prompt cannot be empty.")

    if len(prompt) > 8000:
        raise ValueError("Gemini prompt exceeds the input limit.")

    key = api_key or os.getenv("CARDIONEXUS_GEMINI_API_KEY")

    if not key or not key.strip():
        raise GeminiInferenceError(
            "Gemini API key is not configured."
        )

    try:
        async with httpx.AsyncClient(
            timeout=15.0,
            transport=transport,
            follow_redirects=False,
        ) as client:

            response = await client.post(
                GEMINI_URL,
                headers={"x-goog-api-key": key},
                json={
                    "contents": [
                        {"parts": [{"text": prompt}]}
                    ],
                    "generationConfig": {
                        "temperature": 0,
                        "maxOutputTokens": 256,
                        "thinkingConfig": {
                            "thinkingLevel": "MINIMAL"
                        },
                    },
                },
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
        payload = response.json()

        candidate = payload["candidates"][0]

        if candidate["finishReason"] != "STOP":
            raise GeminiInferenceError(
                "Gemini did not complete the response."
            )

        text = "".join(
            part.get("text", "")
            for part in candidate["content"]["parts"]
            if not part.get("thought", False)
        ).strip()

        if not text:
            raise GeminiInferenceError(
                "Gemini returned an empty response."
            )

        usage = payload.get("usageMetadata", {})

        return GeminiResult(
            text=text,
            model=GEMINI_MODEL,
            prompt_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )

    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise GeminiInferenceError(
            "Gemini returned an invalid response."
        ) from None
