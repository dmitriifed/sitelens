"""The recorded agent runs, replayed with no network, and the recording script."""

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from sitelens.agent import agent_sha256, run_agent
from sitelens.evaluation import EvalToolbox, area_key, grade_task, load_assessment, load_tasks, recorded_reports

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
TASKS = {t["id"]: t for t in load_tasks(FIXTURES / "agent_tasks.json")["tasks"]}
AREA = load_tasks(FIXTURES / "agent_tasks.json")["area"]
RUNS = sorted((FIXTURES / "agent_runs").glob("*/*.json")) if (FIXTURES / "agent_runs").exists() else []
KEY = "test-key-0000"


def replay(run: dict) -> dict:
    """Run the task again with the recorded responses standing in for the model."""
    responses = copy.deepcopy(run["responses"])
    recorded_areas = {
        area_key(json.loads(c["arguments"])["bbox"]): c["result"]
        for c in run["result"]["tool_calls"]
        if c["name"] == "assess_area" and json.loads(c["arguments"]).get("bbox") != AREA
    }
    toolbox = EvalToolbox(assessment=load_assessment(FIXTURES / "agent_assessment.json.gz"), area=AREA,
                          report_answers=recorded_reports(FIXTURES / "report_cases.json", FIXTURES / "reports"),
                          recorded_areas=recorded_areas)
    return run_agent(run["task"], toolbox, lambda messages, tools: responses.pop(0))


def test_every_recorded_run_replays_to_the_same_conversation_and_grade():
    for path in RUNS:
        run = json.loads(path.read_text(encoding="utf-8"))
        assert run["agent_sha256"] == agent_sha256(), f"{path.name}: the prompt or the tools changed since"
        assert run["task"] == TASKS[run["task_id"]]["task"], f"{path.name}: the task changed since"
        if run["result"]["status"] == "raised":
            continue
        again = replay(run)
        assert again["messages"] == run["result"]["messages"], path.name
        assert again["status"] == run["result"]["status"], path.name
        assert grade_task(TASKS[run["task_id"]], again) == run["grade"], path.name


def test_the_recorded_answers_keep_their_recorded_checks():
    """The answer checks changed on 30 Dec 2026 (a grouping space as a thousands
    separator). Every recorded answer must still get the checks it got when it
    was recorded, and column one has no number written that way."""
    seen = 0
    for path in RUNS:
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["result"]["status"] == "raised":
            continue
        assert replay(run)["checks"] == run["result"]["checks"], path.name
        if path.parent.parent.name == "agent_runs":
            for answer in run["result"]["answers"]:
                assert not re.search(r"\d[\u202f\u00a0\u2009]\d", answer), path.name
            seen += 1
    assert seen == 25


# -- the published table, against the reported run --------------------------------

TABLE = json.loads((FIXTURES / "agent_table.json").read_text(encoding="utf-8"))
REPORTED = {json.loads(p.read_text(encoding="utf-8"))["task_id"]: json.loads(p.read_text(encoding="utf-8"))
            for p in RUNS if p.parent.name == "reported"}


def outcome(run: dict) -> str:
    if not run["passed"]:
        return "failed"
    return "passed at the first answer" if len(run["result"]["answers"]) == 1 else "passed after the correction"


def test_the_table_covers_the_reported_split_and_nothing_else():
    reported = sorted(t["id"] for t in TASKS.values() if t["split"] == "reported")
    assert sorted(REPORTED) == reported == [row["id"] for row in TABLE["tasks"]]


def test_each_row_of_the_table_is_what_grading_the_recording_gives():
    counts = {"passed at the first answer": 0, "passed after the correction": 0, "failed": 0}
    for row in TABLE["tasks"]:
        run = REPORTED[row["id"]]
        graded = grade_task(TASKS[row["id"]], run["result"])
        assert graded == run["grade"] and run["passed"] == all(graded.values()), row["id"]
        failed = [name for name, ok in {**run["result"].get("checks", {}), **graded}.items() if not ok]
        assert row == {"id": row["id"], "outcome": outcome(run), "failed": failed}
        counts[outcome(run)] += 1
    assert TABLE["summary"] == counts


def test_the_run_facts_of_the_table_are_those_of_the_recordings():
    runs, facts = list(REPORTED.values()), TABLE["run"]
    responses = [r for run in runs for r in run["responses"]]
    assert {r.get("model") for r in responses} == {facts["model"]}
    assert {run["agent_sha256"] for run in runs} == {facts["agent_sha256"]} == {agent_sha256()}
    assert all(run["settings"]["model"] == facts["model"] for run in runs)
    assert all({k: run["settings"][k] for k in facts["settings"]} == facts["settings"] for run in runs)
    assert [min(run["recorded_utc"] for run in runs), max(run["recorded_utc"] for run in runs)] == facts["recorded_utc"]
    assert (len(runs), len(responses), sum(len(run["result"]["tool_calls"]) for run in runs)) == (
        facts["tasks"], facts["model_turns"], facts["tool_calls"])
    usage = [r.get("usage", {}) for r in responses]
    assert (sum(u.get("prompt_tokens", 0) for u in usage), sum(u.get("completion_tokens", 0) for u in usage)) == (
        facts["tokens_in"], facts["tokens_out"])
    assert sum(u.get("total_tokens", 0) for u in usage) == facts["tokens_total"]


def test_what_reading_found_is_in_the_recorded_answers():
    found = TABLE["found_by_reading"]
    for entry in found["false_alarms"] + found["passed_with_a_fault"] + found["observations"]:
        result = REPORTED[entry["task"]]["result"]
        assert entry["words"] in result["answer"], entry["task"]
        reports = [c["result"]["answer"] for c in result["tool_calls"] if c["name"] == "write_report"]
        for words in entry.get("absent", []):
            assert words not in result["answer"], f"{entry['task']}: {words!r} is in the answer"
            assert any(words in report for report in reports), f"{entry['task']}: {words!r} is not in the checked report"


# -- the recording script, with stand-ins for the model -------------------------

def load_script():
    spec = importlib.util.spec_from_file_location("record_agent", ROOT / "scripts" / "record_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(script, monkeypatch, tmp_path, key=KEY, extra=()):
    monkeypatch.setenv("GEMINI_API_KEY", key) if key else monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["record_agent.py", "--split", "dev", "--gpkg", "unused.gpkg",
                                      "--weights", "unused.pt", "--out", str(tmp_path), *extra])
    script.main()


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}], "model": "gemini-3.8-flash",
            "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


@pytest.fixture
def script(monkeypatch):
    module = load_script()
    module.seen = []  # what the script asked its stand-ins for

    def list_models(key, base_url):
        module.seen.append(("models", key, base_url))
        return {"gemini-3.8-flash", "gemini-3.5-flash-lite"} if base_url == module.BASE_URL else {"local-model"}

    def make_chat(key, model, base_url):
        module.seen.append(("chat", key, base_url, model))
        return lambda messages, tools: answer("I cannot say.")

    monkeypatch.setattr(module, "list_models", list_models)
    monkeypatch.setattr(module, "report_default_check", lambda key: {"answer": "ok"})
    monkeypatch.setattr(module, "make_chat", make_chat)
    monkeypatch.setattr(module.EvalToolbox, "__init__", _toolbox_without_weights(module.EvalToolbox.__init__))
    return module


def _toolbox_without_weights(init):
    def patched(self, **kwargs):
        kwargs["weights"] = None
        init(self, **kwargs)
    return patched


def test_the_script_writes_one_graded_file_per_task_and_never_reruns_one(script, monkeypatch, tmp_path, capsys):
    run_script(script, monkeypatch, tmp_path)
    files = sorted(p.name for p in (tmp_path / "dev").iterdir())
    assert files == ["D01.json", "D02.json", "D03.json", "D04.json", "D05.json"]
    run = json.loads((tmp_path / "dev" / "D01.json").read_text(encoding="utf-8"))
    assert run["agent_sha256"] == agent_sha256() and run["result"]["status"] == "answered"
    assert run["passed"] is False and run["settings"]["model"] == "gemini-3.8-flash"
    assert (tmp_path / "report_default.json").exists()
    assert "tokens: 500 in, 50 out" in capsys.readouterr().out

    monkeypatch.setattr(script, "make_chat", lambda key, model, base_url: pytest.fail("a recorded task was rerun"))
    run_script(script, monkeypatch, tmp_path)


def test_the_script_stops_before_spending_when_the_model_is_not_listed(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "list_models", lambda key, base_url: {"gemini-3.5-flash-lite"})
    with pytest.raises(SystemExit) as stop:
        run_script(script, monkeypatch, tmp_path)
    assert stop.value.code == 2 and "not listed for this key: gemini-3.8-flash" in capsys.readouterr().out
    assert not (tmp_path / "report_default.json").exists() and not list((tmp_path / "dev").iterdir())


def test_the_script_needs_a_key_and_refuses_a_file_with_it(script, monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="not set"):
        run_script(script, monkeypatch, tmp_path, key=None)
    monkeypatch.setattr(script, "make_chat", lambda key, model, base_url: lambda messages, tools: answer(f"echo {KEY}"))
    with pytest.raises(SystemExit, match="would contain the key"):
        run_script(script, monkeypatch, tmp_path)


def test_a_transport_failure_stops_the_run_and_writes_nothing_for_that_task(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script.time, "sleep", lambda s: None)
    attempts = []

    def unavailable(key, model, base_url):
        def chat(messages, tools):
            attempts.append(1)
            raise RuntimeError("HTTP 503: unavailable")
        return chat

    monkeypatch.setattr(script, "make_chat", unavailable)
    with pytest.raises(SystemExit) as stop:
        run_script(script, monkeypatch, tmp_path)
    assert stop.value.code == 3 and len(attempts) == 3  # the first try and two retries
    assert list((tmp_path / "dev").iterdir()) == []
    assert "stopped at D01: transport failure, nothing written" in capsys.readouterr().out

    monkeypatch.setattr(script, "make_chat", lambda key, model, base_url: lambda messages, tools: answer("I cannot say."))
    run_script(script, monkeypatch, tmp_path)  # the next invocation continues there
    assert len(list((tmp_path / "dev").iterdir())) == 5


def test_a_task_whose_run_raises_is_recorded_as_a_miss(script, monkeypatch, tmp_path):
    def broken(key, model, base_url):
        def chat(messages, tools):
            raise RuntimeError("HTTP 400: bad request")
        return chat

    monkeypatch.setattr(script, "make_chat", broken)
    run_script(script, monkeypatch, tmp_path)
    run = json.loads((tmp_path / "dev" / "D01.json").read_text(encoding="utf-8"))
    assert run["result"]["status"] == "raised" and run["passed"] is False


def test_with_no_new_option_the_script_goes_to_googles_endpoint_with_the_gemini_key(script, monkeypatch, tmp_path):
    run_script(script, monkeypatch, tmp_path)
    assert script.seen[0] == ("models", KEY, script.BASE_URL)
    assert ("chat", KEY, script.BASE_URL, "gemini-3.8-flash") in script.seen
    run = json.loads((tmp_path / "dev" / "D01.json").read_text(encoding="utf-8"))
    assert run["settings"] == {"model": "gemini-3.8-flash", "base_url": script.BASE_URL, "temperature": None,
                               "reasoning_effort": None, "key": "from $GEMINI_API_KEY"}
    assert (tmp_path / "report_default.json").exists()


def test_another_endpoint_is_asked_for_its_own_models_and_gets_no_report_call(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "report_default_check", lambda key: pytest.fail("a report call left Google's endpoint"))
    local = "http://127.0.0.1:11434/v1"
    run_script(script, monkeypatch, tmp_path, key=None,
               extra=["--base-url", local, "--no-key", "--model", "local-model"])
    assert script.seen[0] == ("models", script.NO_KEY, local)
    assert ("chat", script.NO_KEY, local, "local-model") in script.seen
    assert not (tmp_path / "report_default.json").exists()
    run = json.loads((tmp_path / "dev" / "D01.json").read_text(encoding="utf-8"))
    assert run["settings"] == {"model": "local-model", "base_url": local, "temperature": None,
                               "reasoning_effort": None, "key": "none"}
    assert "no report-default call" in capsys.readouterr().out


def test_another_endpoint_stops_when_its_list_lacks_the_model(script, monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        run_script(script, monkeypatch, tmp_path, key=None,
                   extra=["--base-url", "http://127.0.0.1:11434/v1", "--no-key", "--model", "absent-model"])
    assert stop.value.code == 2 and "not listed for this key: absent-model" in capsys.readouterr().out
    assert list((tmp_path / "dev").iterdir()) == []


def test_the_key_can_come_from_another_variable(script, monkeypatch, tmp_path):
    monkeypatch.setenv("OTHER_KEY", "other-key-1111")
    other = "https://example.invalid/v1"
    with pytest.raises(SystemExit, match="OTHER_MISSING is not set"):
        run_script(script, monkeypatch, tmp_path, key=None, extra=["--base-url", other, "--key-env", "OTHER_MISSING"])
    run_script(script, monkeypatch, tmp_path, key=None,
               extra=["--base-url", other, "--key-env", "OTHER_KEY", "--model", "local-model"])
    assert script.seen[-1][:3] == ("chat", "other-key-1111", other)
    run = json.loads((tmp_path / "dev" / "D01.json").read_text(encoding="utf-8"))
    assert run["settings"]["key"] == "from $OTHER_KEY" and "other-key-1111" not in json.dumps(run)
