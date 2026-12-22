import pytest
import requests

from sitelens import llm
from sitelens.llm import ModelNotFound, chat_completion, make_complete
from sitelens.report import report

KEY = "test-key-0000"


class Response:
    def __init__(self, status_code, data=None, text=""):
        self.status_code, self._data, self.text = status_code, data, text

    def json(self):
        return self._data


def answer(content="Building reference: x", **extra):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "model": "gemini-2.5-flash"} | extra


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
    assert call["json"] == body == {
        "model": "gemini-2.5-flash",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}],
        "temperature": 0.2,
        "max_tokens": 2048,
        "reasoning_effort": "none",
    }
    assert call["timeout"] == llm.TIMEOUT_S
    assert data == answer()


def test_make_complete_returns_the_text_and_plugs_into_report():
    session = FakeSession(Response(200, answer("the answer")))
    record = {"s_fid": "a", "p_destroyed": 0.62, "predicted": "destroyed", "reference_label": "destroyed",
              "centroid_lat": 37.4, "centroid_lon": 136.9}
    out = report(record, "insurance", make_complete(KEY, session=session))
    assert out["answer"] == "the answer"
    assert session.calls[0]["json"]["messages"][1]["content"] == out["user"]


def test_a_404_says_the_model_is_not_served():
    session = FakeSession(Response(404, text="models/gemini-2.5-flash is not found"))
    with pytest.raises(ModelNotFound, match="gemini-2.5-flash"):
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
