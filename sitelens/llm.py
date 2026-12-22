"""A complete() for sitelens.report: one OpenAI-compatible chat-completions call,
made with requests, to Google's Gemini endpoint.

The request follows Google's page on OpenAI compatibility
(https://ai.google.dev/gemini-api/docs/openai, read on 22 Dec 2026): base URL
and Bearer key as below, and reasoning_effort "none", which turns thinking off
for 2.5 models. The page does not mention temperature or max_tokens; they are
the standard chat-completions fields, and the full response is returned so
that a caller can keep it.
"""

import requests

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = "gemini-2.5-flash"
REASONING_EFFORT = "none"
TIMEOUT_S = 120


class ModelNotFound(RuntimeError):
    """The endpoint answered 404: the model is not served to this key."""


def chat_completion(
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
    *,
    api_key: str,
    model: str = MODEL,
    base_url: str = BASE_URL,
    session=None,
) -> tuple[dict, dict]:
    """Send one request. Returns (request body, response JSON).

    Raises ModelNotFound on 404, RuntimeError on any other failure or on an
    answer without text. No error message contains the key.
    """
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("an API key is required")
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": REASONING_EFFORT,
    }
    session = session or requests.Session()
    try:
        response = session.post(
            base_url.rstrip("/") + "/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=TIMEOUT_S,
        )
    except requests.RequestException as error:
        raise RuntimeError(_scrub(f"request failed: {error}", api_key)) from None
    if response.status_code == 404:
        raise ModelNotFound(_scrub(f"404 for model {model}: {response.text[:500]}", api_key))
    if response.status_code != 200:
        raise RuntimeError(_scrub(f"HTTP {response.status_code}: {response.text[:500]}", api_key))
    data = response.json()
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        text = None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(_scrub(f"answer without text: {str(data)[:500]}", api_key))
    return body, data


def make_complete(api_key: str, *, model: str = MODEL, base_url: str = BASE_URL, session=None):
    """A complete(system, user, temperature, max_tokens) -> str for sitelens.report."""

    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        _, data = chat_completion(
            system, user, temperature, max_tokens,
            api_key=api_key, model=model, base_url=base_url, session=session,
        )
        return data["choices"][0]["message"]["content"]

    return complete


def _scrub(message: str, api_key: str) -> str:
    return message.replace(api_key, "[key]")
