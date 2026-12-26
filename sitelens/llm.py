"""OpenAI-compatible chat-completions calls, made with requests: a complete()
for sitelens.report, and chat_with_tools() for the agent. The default endpoint
is Google's Gemini endpoint; base_url and model make it any other.

Google's page on OpenAI compatibility, read on 23 Dec 2026, shows function
calling with a tools array and tool_choice "auto", and calls the
compatibility layer beta.

The request follows Google's page on OpenAI compatibility
(https://ai.google.dev/gemini-api/docs/openai, read on 22 Dec 2026): base URL
and Bearer key as below. The page does not mention temperature or max_tokens;
they are the standard chat-completions fields, and the full response is
returned so that a caller can keep it.

The default model for reports is gemini-3.5-flash-lite, with no
reasoning_effort sent: the request DF made at 23:53 UTC on 23 Dec 2026, which
answered with no failed check (tests/fixtures/agent_runs/report_default.json). Until v1.1
the default was gemini-2.5-flash with reasoning_effort "none"; Google has
routed that name to gemini-3.5-flash-lite since 1 Dec 2026, and documents
"none" for 2.5 models only. The 12 report recordings of 23 Dec were made with
the old pair and keep it (tests/fixtures/report_cases.json).
"""

import requests

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = "gemini-3.5-flash-lite"
REASONING_EFFORT = None  # not sent by default; pass a value to send one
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
    reasoning_effort: str | None = REASONING_EFFORT,
    session=None,
) -> tuple[dict, dict]:
    """Send one request. Returns (request body, response JSON).

    reasoning_effort is sent as given; None leaves it out ("none" is
    documented for 2.5 models only). Raises ModelNotFound on 404,
    RuntimeError on any other failure or on an answer without text. No error
    message contains the key.
    """
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    data = _post(body, api_key=api_key, base_url=base_url, session=session)
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        text = None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(_scrub(f"answer without text: {str(data)[:500]}", api_key))
    return body, data


def chat_with_tools(
    messages: list[dict],
    tools: list[dict],
    *,
    api_key: str,
    model: str = MODEL,
    base_url: str = BASE_URL,
    tool_choice: str = "auto",
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    session=None,
) -> tuple[dict, dict]:
    """One chat-completions request that offers `tools`. Returns (request body,
    response JSON); the assistant message is response["choices"][0]["message"].

    `messages` is sent as given, so that an assistant message the caller puts
    back keeps every field it came with: for Gemini 3 and later a tool call
    carries extra_content.google.thought_signature, and a request that drops
    it is refused. temperature, max_tokens and reasoning_effort are sent only
    when given.

    The answer must be text, tool calls, or both, and each tool call must name
    a function and carry its arguments as a JSON string. Raises ModelNotFound
    on 404 and RuntimeError on any other failure; no message contains the key.
    """
    body = {"model": model, "messages": messages, "tools": tools, "tool_choice": tool_choice}
    for name, value in (("temperature", temperature), ("max_tokens", max_tokens),
                        ("reasoning_effort", reasoning_effort)):
        if value is not None:
            body[name] = value
    data = _post(body, api_key=api_key, base_url=base_url, session=session)
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(_scrub(f"answer without a message: {str(data)[:500]}", api_key)) from None
    calls = message.get("tool_calls") or []
    text = message.get("content")
    if not calls and not (isinstance(text, str) and text.strip()):
        raise RuntimeError(_scrub(f"answer with neither text nor tool calls: {str(data)[:500]}", api_key))
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not (isinstance(call, dict) and call.get("id") and isinstance(function, dict)
                and isinstance(function.get("name"), str) and isinstance(function.get("arguments"), str)):
            raise RuntimeError(_scrub(f"malformed tool call: {str(call)[:500]}", api_key))
    return body, data


def _post(body: dict, *, api_key: str, base_url: str, session) -> dict:
    """POST `body` to the chat-completions endpoint and return the JSON answer."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("an API key is required")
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
        raise ModelNotFound(_scrub(f"404 for model {body['model']}: {response.text[:500]}", api_key))
    if response.status_code != 200:
        raise RuntimeError(_scrub(f"HTTP {response.status_code}: {response.text[:500]}", api_key))
    return response.json()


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
