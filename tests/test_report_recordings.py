"""The recorded report answers: tied to the committed requests, and graded."""

import json
from pathlib import Path

import pytest

from sitelens.report import grade, prompt_sha256

FIXTURES = Path(__file__).parent / "fixtures"
CASES = json.loads((FIXTURES / "report_cases.json").read_text(encoding="utf-8"))
MISSES = json.loads((FIXTURES / "report_misses.json").read_text(encoding="utf-8"))
RECORDS = {case["case"]: case["record"] for case in CASES["cases"]}


def recording(request):
    return json.loads((FIXTURES / "reports" / request["file"]).read_text(encoding="utf-8"))


def test_one_recording_per_request_and_nothing_else():
    assert sorted(p.name for p in (FIXTURES / "reports").iterdir()) == sorted(r["file"] for r in CASES["requests"])


@pytest.mark.parametrize("request_", CASES["requests"], ids=lambda r: r["file"])
def test_each_recording_answers_the_committed_request(request_):
    """Fails when a prompt or case text has changed since the recording, until it is re-recorded."""
    rec = recording(request_)
    assert (rec["case"], rec["audience"]) == (request_["case"], request_["audience"])
    assert rec["prompt_sha256"] == request_["prompt_sha256"] == prompt_sha256(request_["audience"])
    assert rec["user"] == request_["user"]
    assert rec["model"] == CASES["model"]
    assert rec["settings"] == {
        "temperature": request_["temperature"], "max_tokens": request_["max_tokens"],
        "reasoning_effort": CASES["reasoning_effort"],
    }
    assert rec["finish_reason"] == "stop"
    assert rec["answer"] == rec["response"]["choices"][0]["message"]["content"]


def test_every_grader_miss_is_in_the_committed_table():
    misses = []
    for request_ in CASES["requests"]:
        rec = recording(request_)
        result = grade(RECORDS[request_["case"]], request_["audience"], rec["user"], rec["answer"])
        misses += [{"file": request_["file"], "check": check} for check, passed in result.items() if not passed]
    assert misses == [{"file": m["file"], "check": m["check"]} for m in MISSES["graded"]]


def test_the_tabled_words_are_in_the_answers():
    by_file = {r["file"]: r for r in CASES["requests"]}
    for miss in MISSES["graded"] + MISSES["found_by_reading"]:
        assert miss["words"] in recording(by_file[miss["file"]])["answer"], miss["file"]
