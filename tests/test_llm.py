import json
from pathlib import Path

import pytest
import requests

from sitelens import llm
from sitelens.llm import ModelNotFound, chat_completion, chat_with_tools, make_complete
from sitelens.report import report

FIXTURES = Path(__file__).parent / "fixtures"
KEY = "test-key-0000"


class Response:
    def __init__(self, status_code, data=None, text=""):
        self.status_code, self._data, self.text = status_code, data, text

    def json(self):
        return self._data


def answer(content="Building reference: x", **extra):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "model": "gemini-3.5-flash-lite"} | extra


class FakeSession:
    """Answers chat-completions requests without the network; records every call."""

    def __init__(self, response=None, fail=False):
        self.calls, self.response, self.fail = [], response or Response(200, answer()), fail

    def post(self, url, json, headers, timeout):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if self.fail:
            raise requests.ConnectionError(f"simulated failure for {headers['Authorization']}")
        return self.response


def test_the_request_follows_googles_openai_page():
    session = FakeSession()
    body, data = chat_completion("sys", "user", 0.2, 2048, api_key=KEY, session=session)
    (call,) = session.calls
    assert call["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert call["headers"] == {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    # The default since v1.1: the model named as it is served, and no reasoning_effort,
    # which is the request of tests/fixtures/agent_runs/report_default.json.
    assert call["json"] == body == {
        "model": "gemini-3.5-flash-lite",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}],
        "temperature": 0.2,
        "max_tokens": 2048,
    }
    assert call["timeout"] == llm.TIMEOUT_S
    assert data == answer()


def test_the_default_request_is_the_one_that_was_called():
    """A default nobody has called is a claim: DF called this one at 23:53 UTC on 23 Dec 2026."""
    recorded = json.loads((FIXTURES / "agent_runs" / "report_default.json").read_text(encoding="utf-8"))
    body, _ = chat_completion("sys", "user", 0.2, 2048, api_key=KEY, session=FakeSession())
    assert {k: v for k, v in body.items() if k != "messages"} == recorded["sent"]
    assert recorded["response"]["model"] == llm.MODEL and all(recorded["checks"].values())


def test_the_request_of_the_12_recordings_can_still_be_sent():
    """Until v1.1 the default was gemini-2.5-flash with reasoning_effort "none"."""
    cases = json.loads((FIXTURES / "report_cases.json").read_text(encoding="utf-8"))
    body, _ = chat_completion("sys", "user", 0.2, 2048, api_key=KEY, model=cases["model"],
                              reasoning_effort=cases["reasoning_effort"], session=FakeSession())
    assert (body["model"], body["reasoning_effort"]) == ("gemini-2.5-flash", "none")


def test_make_complete_returns_the_text_and_plugs_into_report():
    session = FakeSession(Response(200, answer("the answer")))
    record = {"s_fid": "a", "p_destroyed": 0.62, "predicted": "destroyed", "reference_label": "destroyed",
              "centroid_lat": 37.4, "centroid_lon": 136.9}
    out = report(record, "insurance", make_complete(KEY, session=session))
    assert out["answer"] == "the answer"
    assert session.calls[0]["json"]["messages"][1]["content"] == out["user"]


def test_a_404_says_the_model_is_not_served():
    session = FakeSession(Response(404, text="the model is not found"))
    with pytest.raises(ModelNotFound, match="404 for model gemini-3.5-flash-lite"):
        chat_completion("s", "u", 0.0, 10, api_key=KEY, session=session)


@pytest.mark.parametrize(
    "session",
    [
        FakeSession(Response(401, text=f"bad key {KEY}")),
        FakeSession(fail=True),
        FakeSession(Response(200, {"choices": []})),
        FakeSession(Response(200, answer(None))),
        FakeSession(Response(200, answer("  "))),
    ],
)
def test_failures_raise_without_the_key(session):
    with pytest.raises(RuntimeError) as error:
        chat_completion("s", "u", 0.0, 10, api_key=KEY, session=session)
    assert KEY not in str(error.value)


def test_a_key_is_required():
    with pytest.raises(ValueError):
        chat_completion("s", "u", 0.0, 10, api_key="", session=FakeSession())


TOOLS = [{"type": "function", "function": {"name": "get_building", "description": "One building.",
                                            "parameters": {"type": "object", "properties": {"fid": {"type": "integer"}},
                                                           "required": ["fid"]}}}]
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_building", "arguments": '{"fid": 74869}'}}


def tool_answer(**message):
    return {"choices": [{"message": {"role": "assistant"} | message, "finish_reason": "stop"}], "model": "m"}


def test_chat_with_tools_sends_the_messages_as_given_and_the_tools():
    signed = {"role": "assistant", "content": None, "tool_calls": [CALL],
              "extra_content": {"google": {"thought_signature": "c2ln"}}}
    messages = [{"role": "user", "content": "Building 74869?"}, signed,
                {"role": "tool", "tool_call_id": "call_1", "content": '{"fid": 74869}'}]
    session = FakeSession(Response(200, tool_answer(content="It is predicted destroyed.")))
    body, data = chat_with_tools(messages, TOOLS, api_key=KEY, model="gemini-3.8-flash", session=session)
    sent = session.calls[0]["json"]
    assert sent == body == {"model": "gemini-3.8-flash", "messages": messages, "tools": TOOLS, "tool_choice": "auto"}
    assert sent["messages"][1]["extra_content"] == {"google": {"thought_signature": "c2ln"}}
    assert data["choices"][0]["message"]["content"] == "It is predicted destroyed."


def test_chat_with_tools_sends_optional_settings_only_when_given():
    session = FakeSession(Response(200, tool_answer(content="ok")))
    body, _ = chat_with_tools([{"role": "user", "content": "x"}], TOOLS, api_key=KEY, temperature=0.0,
                              max_tokens=512, reasoning_effort="low", session=session)
    assert (body["temperature"], body["max_tokens"], body["reasoning_effort"]) == (0.0, 512, "low")


def test_chat_with_tools_returns_tool_calls_as_received():
    signed = tool_answer(content=None, tool_calls=[CALL], extra_content={"google": {"thought_signature": "c2ln"}})
    _, data = chat_with_tools([{"role": "user", "content": "x"}], TOOLS, api_key=KEY,
                              session=FakeSession(Response(200, signed)))
    assert data == signed


@pytest.mark.parametrize(
    "message",
    [
        {"content": None},
        {"content": "  "},
        {"content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f"}}]},
        {"content": None, "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"content": None, "tool_calls": ["get_building"]},
    ],
)
def test_chat_with_tools_refuses_an_answer_it_cannot_use(message):
    with pytest.raises(RuntimeError) as error:
        chat_with_tools([{"role": "user", "content": "x"}], TOOLS, api_key=KEY,
                        session=FakeSession(Response(200, tool_answer(**message))))
    assert KEY not in str(error.value)


def test_chat_with_tools_shares_the_error_handling():
    with pytest.raises(ModelNotFound, match="gemini-3.8-flash"):
        chat_with_tools([], TOOLS, api_key=KEY, model="gemini-3.8-flash",
                        session=FakeSession(Response(404, text="not found")))
    with pytest.raises(RuntimeError) as error:
        chat_with_tools([], TOOLS, api_key=KEY, session=FakeSession(Response(400, text=f"bad {KEY}")))
    assert KEY not in str(error.value)
    with pytest.raises(RuntimeError, match="without a message"):
        chat_with_tools([], TOOLS, api_key=KEY, session=FakeSession(Response(200, {"choices": []})))
