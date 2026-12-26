import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from sitelens.llm import ModelNotFound
from sitelens.report import AUDIENCES, case_text, prompt_sha256

ROOT = Path(__file__).parents[1]
CASES = ROOT / "tests" / "fixtures" / "report_cases.json"
KEY = "test-key-0000"


def load_script():
    spec = importlib.util.spec_from_file_location("record_reports", ROOT / "scripts" / "record_reports.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cases():
    return json.loads(CASES.read_text(encoding="utf-8"))


def test_one_test_split_building_per_cell(cases):
    test_split = set(pd.read_csv(ROOT / "model" / "weights" / "test_split.csv")["s_fid"])
    cells = {c["case"]: c["record"] for c in cases["cases"]}
    assert all(r["s_fid"] in test_split for r in cells.values())
    assert [(r["predicted"], r["reference_label"]) for r in cells.values()] == [
        ("destroyed", "destroyed"), ("survived", "destroyed"), ("destroyed", "survived"), ("survived", "survived"),
    ]
    assert cells["both_destroyed_fire"]["gsi_fire"] == 1 and cells["missed_outside_fire"]["gsi_fire"] == 0
    assert all(r["provenance"]["raster_crs"] == "EPSG:3857" for r in cells.values())


def test_the_committed_requests_are_what_report_sends_today(cases):
    """Fails when a prompt or the case text is edited, until the cases are regenerated and re-recorded."""
    records = {c["case"]: c["record"] for c in cases["cases"]}
    # The model name and the reasoning setting are those the 12 answers were recorded
    # with on 23 Dec 2026. They do not follow the default of sitelens.llm, which changed
    # at v1.1: the recordings stay tied to the requests they were made with.
    assert (cases["model"], cases["reasoning_effort"]) == ("gemini-2.5-flash", "none")
    assert len(cases["requests"]) == 12
    for request in cases["requests"]:
        assert request["prompt_sha256"] == prompt_sha256(request["audience"]), request["file"]
        assert request["temperature"] == AUDIENCES[request["audience"]]["temperature"]
        assert request["user"] == case_text(records[request["case"]]), request["file"]


def fake_call(answer=lambda system, user: "the answer", fail_at=None, error=None):
    calls = []

    def chat_completion(system, user, temperature, max_tokens, *, api_key, model, reasoning_effort):
        calls.append(user)
        if fail_at is not None and len(calls) == fail_at:
            raise error
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort}
        return body, {"choices": [{"message": {"content": answer(system, user)}, "finish_reason": "stop"}],
                      "model": model, "usage": {"completion_tokens": 3}}

    return chat_completion, calls


def run(script, monkeypatch, tmp_path, call, key=KEY):
    monkeypatch.setattr(script, "chat_completion", call)
    monkeypatch.setenv("GEMINI_API_KEY", key) if key else monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["record_reports.py", "--out", str(tmp_path)])
    script.main()


def test_one_file_per_answer_and_no_re_rolls(monkeypatch, tmp_path, cases):
    script = load_script()
    call, calls = fake_call()
    run(script, monkeypatch, tmp_path, call)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == sorted(r["file"] for r in cases["requests"]) and len(calls) == 12
    recording = json.loads((tmp_path / cases["requests"][0]["file"]).read_text(encoding="utf-8"))
    # The script sends the cases file's model and reasoning setting, not today's defaults.
    assert recording["answer"] == "the answer" and recording["model"] == cases["model"] == "gemini-2.5-flash"
    assert recording["user"] == cases["requests"][0]["user"]
    assert recording["settings"] == {"temperature": 0.2, "max_tokens": 2048, "reasoning_effort": "none"}
    assert recording["recorded_utc"].endswith("+00:00")

    call, calls = fake_call()
    run(script, monkeypatch, tmp_path, call)
    assert calls == []


def test_a_404_stops_the_run(monkeypatch, tmp_path):
    script = load_script()
    call, calls = fake_call(fail_at=3, error=ModelNotFound("404 for model gemini-2.5-flash"))
    with pytest.raises(SystemExit) as stop:
        run(script, monkeypatch, tmp_path, call)
    assert stop.value.code == 2 and len(calls) == 3 and len(list(tmp_path.iterdir())) == 2


def test_an_answer_with_the_key_is_not_written(monkeypatch, tmp_path):
    script = load_script()
    call, _ = fake_call(answer=lambda system, user: f"echo {KEY}")
    with pytest.raises(SystemExit) as stop:
        run(script, monkeypatch, tmp_path, call)
    assert stop.value.code == 3 and list(tmp_path.iterdir()) == []


def test_no_key_and_a_stale_cases_file_stop_before_any_call(monkeypatch, tmp_path, cases):
    script = load_script()
    call, calls = fake_call()
    with pytest.raises(SystemExit, match="not set"):
        run(script, monkeypatch, tmp_path, call, key=None)
    cases["requests"][4]["user"] += " "
    with pytest.raises(SystemExit, match="case text changed"):
        script.check(cases)
    assert calls == []
