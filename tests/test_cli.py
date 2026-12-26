import copy
import json
from pathlib import Path

import pytest

from sitelens import cli
from sitelens.evaluation import EvalToolbox, load_assessment, recorded_reports

RESULT = {
    "records": [{"fid": 74869, "s_fid": "a", "p_destroyed": 0.87, "predicted": "destroyed",
                 "reference_label": "destroyed", "centroid_lat": 37.4, "centroid_lon": 136.9}],
    "skipped": [{"fid": 1, "reason": "edge_fill"}],
}


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def run_inference(bbox, **kwargs):
        seen.append((bbox, kwargs))
        return RESULT

    monkeypatch.setattr(cli, "run_inference", run_inference)
    monkeypatch.delenv("SITELENS_FOOTPRINTS", raising=False)
    monkeypatch.delenv("SITELENS_WEIGHTS", raising=False)
    return seen


def test_assess_a_bbox_writes_the_result(calls, tmp_path, capsys):
    out = tmp_path / "result.json"
    assert cli.main(["assess", "--bbox", "136.895", "37.394", "136.903", "37.399",
                     "--footprints", "f.gpkg", "--weights", "w.pt", "--out", str(out)]) == 0
    ((bbox, kwargs),) = calls
    assert bbox == (136.895, 37.394, 136.903, 37.399)
    assert kwargs["geotiff"] is None and kwargs["adjusted"] is False
    assert (kwargs["footprints"], kwargs["weights"]) == ("f.gpkg", "w.pt")
    assert json.loads(out.read_text(encoding="utf-8")) == RESULT
    assert "scored 1, skipped 1" in capsys.readouterr().err


def test_assess_an_adjusted_geotiff_with_paths_from_the_environment(calls, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SITELENS_FOOTPRINTS", "env.gpkg")
    monkeypatch.setenv("SITELENS_WEIGHTS", "env.pt")
    assert cli.main(["assess", "--geotiff", str(tmp_path / "m.tif"), "--adjusted"]) == 0
    ((bbox, kwargs),) = calls
    assert bbox is None and kwargs["geotiff"] == tmp_path / "m.tif" and kwargs["adjusted"] is True
    assert (kwargs["footprints"], kwargs["weights"]) == ("env.gpkg", "env.pt")
    assert json.loads(capsys.readouterr().out) == RESULT


@pytest.mark.parametrize(
    "argv, message",
    [
        (["assess", "--bbox", "1", "2", "3", "4", "--adjusted", "--footprints", "f", "--weights", "w"], "belongs to --geotiff"),
        (["assess", "--bbox", "1", "2", "3", "4", "--weights", "w"], "--footprints is required"),
        (["assess", "--bbox", "1", "2", "3", "4", "--geotiff", "m.tif"], "not allowed with"),
        (["assess", "--footprints", "f", "--weights", "w"], "one of the arguments"),
    ],
)
def test_assess_refuses_bad_arguments(calls, capsys, argv, message):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 2 and message in capsys.readouterr().err and calls == []


GOOD_LEGAL = (
    "Predicted condition: destroyed (model-predicted, p_destroyed = 0.87)\n"
    "Agreement with reference label: agrees (reference label: destroyed)\n"
    "Statement classes used: predicted\n"
    "Limitations:\n- Classifier: recall 0.86 inside the fire zone and 0.19 outside it."
)


def report_with(answer, monkeypatch, tmp_path):
    saved = tmp_path / "result.json"
    saved.write_text(json.dumps(RESULT), encoding="utf-8")
    keys = []

    def make_complete(key, model):
        keys.append((key, model))
        return lambda system, user, temperature, max_tokens: answer

    monkeypatch.setattr(cli, "make_complete", make_complete)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-0000")
    out = tmp_path / "report.json"
    status = cli.main(["report", str(saved), "--fid", "74869", "--audience", "legal", "--out", str(out)])
    return status, json.loads(out.read_text(encoding="utf-8")), out.read_text(encoding="utf-8"), keys


def test_report_writes_one_report_with_its_checks(monkeypatch, tmp_path):
    status, written, text, keys = report_with(GOOD_LEGAL, monkeypatch, tmp_path)
    assert status == 0
    assert written["answer"] == GOOD_LEGAL and written["audience"] == "legal"
    assert written["checks"] and all(written["checks"].values())
    assert written["model"] == "gemini-3.5-flash-lite" and keys == [("test-key-0000", "gemini-3.5-flash-lite")]
    assert "test-key-0000" not in text


def test_a_report_that_fails_a_check_is_written_and_exits_1(monkeypatch, tmp_path, capsys):
    status, written, _, _ = report_with("Predicted condition: destroyed", monkeypatch, tmp_path)
    assert status == 1
    assert written["checks"]["probability"] is False and written["checks"]["classifier_limits"] is False
    assert "the answer fails: " in capsys.readouterr().err


def test_report_needs_a_key_and_a_scored_building(monkeypatch, tmp_path, capsys):
    saved = tmp_path / "result.json"
    saved.write_text(json.dumps(RESULT), encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["report", str(saved), "--fid", "74869", "--audience", "legal"])
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().err
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with pytest.raises(SystemExit):
        cli.main(["report", str(saved), "--fid", "1", "--audience", "legal"])
    assert "no scored building with fid 1" in capsys.readouterr().err


def test_report_sends_the_default_request_to_googles_endpoint(monkeypatch, tmp_path):
    """The whole command down to the HTTP call: one request, to the model the README names."""
    saved = tmp_path / "result.json"
    saved.write_text(json.dumps(RESULT), encoding="utf-8")
    posts = []

    class Session:
        def post(self, url, json, headers, timeout):
            posts.append({"url": url, "json": json, "bearer": headers["Authorization"] == "Bearer test-key-0000"})

            class Answer:
                status_code = 200

                @staticmethod
                def json():
                    return {"choices": [{"message": {"role": "assistant", "content": GOOD_LEGAL}}]}

            return Answer

    monkeypatch.setattr("sitelens.llm.requests.Session", Session)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-0000")
    out = tmp_path / "report.json"
    assert cli.main(["report", str(saved), "--fid", "74869", "--audience", "legal", "--out", str(out)]) == 0
    (post,) = posts
    assert post["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions" and post["bearer"]
    assert {k: v for k, v in post["json"].items() if k != "messages"} == {
        "model": "gemini-3.5-flash-lite", "temperature": 0.0, "max_tokens": 2048}
    assert [m["role"] for m in post["json"]["messages"]] == ["system", "user"]


# -- sitelens agent, on the recorded runs of 26 Dec and on scripted answers ----------

FIXTURES = Path(__file__).parent / "fixtures"
AREA = [136.895, 37.394, 136.903, 37.399]
AGENT_KEY = "test-key-0000"


def recorded_run(task_id):
    return json.loads((FIXTURES / "agent_runs" / "reported" / f"{task_id}.json").read_text(encoding="utf-8"))


def checked_report(run):
    return next(c["result"]["answer"] for c in run["result"]["tool_calls"] if c["name"] == "write_report")


def say(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def run_agent_command(task, responses, monkeypatch, extra=(), key_env="GEMINI_API_KEY"):
    """`sitelens agent` with the committed assessment as its area and `responses` as the model."""
    responses, seen = copy.deepcopy(responses), {}

    def toolbox(**kwargs):
        seen["toolbox"] = kwargs
        return EvalToolbox(assessment=load_assessment(FIXTURES / "agent_assessment.json.gz"), area=AREA,
                           report_answers=recorded_reports(FIXTURES / "report_cases.json", FIXTURES / "reports"))

    def make_chat(key, model, base_url):
        seen["chat"] = {"key": key, "model": model, "base_url": base_url}
        return lambda messages, tools: responses.pop(0)

    def make_complete(key, model, base_url):
        seen["complete"] = {"key": key, "model": model, "base_url": base_url}

    monkeypatch.setattr(cli, "Toolbox", toolbox)
    monkeypatch.setattr(cli, "make_chat", make_chat)
    monkeypatch.setattr(cli, "make_complete", make_complete)
    monkeypatch.setenv(key_env, AGENT_KEY)
    return cli.main(["agent", task, "--footprints", "f.gpkg", "--weights", "w.pt", *extra]), seen


def test_agent_prints_each_report_as_checked_whatever_the_model_made_of_it(monkeypatch, capsys):
    """In the reported run, R20's answer re-worded the engineering report and lost the
    classifier's limits. The command prints the report as the code wrote it."""
    run = recorded_run("R20")
    status, _ = run_agent_command(run["task"], run["responses"], monkeypatch)
    out = capsys.readouterr()
    assert status == 0
    assert run["result"]["answer"] in out.out and "0.19" not in run["result"]["answer"]
    block = "--- engineering report on building 74869, as checked (failed checks: none) ---\n" + checked_report(run)
    assert block in out.out
    assert "Classifier limits: destroyed-class recall 0.86 inside the GSI fire zone (42 of 49) and 0.19" in out.out
    assert "3 tool calls; 226 buildings on the escalation list" in out.err


def test_agent_exits_1_and_names_the_check_when_a_report_fails_its_checks(monkeypatch, capsys):
    run = recorded_run("R07")
    status, _ = run_agent_command(run["task"], run["responses"], monkeypatch)
    out = capsys.readouterr()
    assert status == 1
    assert "--- legal report on building 64147, as checked (failed checks: evidence_basis) ---\n" + checked_report(run) in out.out
    assert "the legal report on building 64147 fails: evidence_basis" in out.err


def test_agent_marks_an_answer_that_failed_its_checks(monkeypatch, capsys):
    status, _ = run_agent_command("Can 65266 be cleared?", [say("Building 65266 can go to desk approval."),
                                                         say("Building 65266 is cleared.")], monkeypatch)
    out = capsys.readouterr()
    assert status == 1
    assert out.out.startswith("THIS ANSWER FAILED ITS CHECKS (no_clearance) AND IS SHOWN FOR INSPECTION ONLY.")
    assert "Building 65266 is cleared." in out.out and "the answer fails: no_clearance" in out.err


def test_agent_writes_the_whole_result_without_the_key(monkeypatch, tmp_path, capsys):
    run = recorded_run("R20")
    out = tmp_path / "run.json"
    status, seen = run_agent_command(run["task"], run["responses"], monkeypatch, extra=["--out", str(out)])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert status == 0 and saved["status"] == "answered" and saved["messages"] == run["result"]["messages"]
    assert saved["reports"] == [{"fid": 74869, "audience": "engineering", "answer": checked_report(run), "failed_checks": []}]
    assert (saved["model"], saved["report_model"]) == ("gemini-3.8-flash", "gemini-3.5-flash-lite")
    assert AGENT_KEY not in out.read_text(encoding="utf-8")
    assert seen["toolbox"]["footprints"] == "f.gpkg" and seen["toolbox"]["weights"] == "w.pt"


def test_agent_takes_the_key_the_models_and_the_endpoint_from_its_arguments(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    status, seen = run_agent_command("Hello.", [say("I answer questions about an assessed area.")], monkeypatch,
                                     extra=["--key-env", "OTHER_KEY", "--model", "m-agent", "--report-model", "m-report",
                                            "--base-url", "https://example.invalid/v1/"], key_env="OTHER_KEY")
    assert status == 0
    assert seen["chat"] == {"key": AGENT_KEY, "model": "m-agent", "base_url": "https://example.invalid/v1/"}
    assert seen["complete"] == {"key": AGENT_KEY, "model": "m-report", "base_url": "https://example.invalid/v1/"}


@pytest.mark.parametrize(
    "argv, message",
    [
        (["agent", "x", "--footprints", "f", "--weights", "w"], "GEMINI_API_KEY is not set"),
        (["agent", "x", "--footprints", "f", "--weights", "w", "--key-env", "OTHER_KEY"], "OTHER_KEY is not set"),
    ],
)
def test_agent_needs_a_key(monkeypatch, capsys, argv, message):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OTHER_KEY", raising=False)
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert message in capsys.readouterr().err


def test_agent_needs_the_footprints_and_the_weights(monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", AGENT_KEY)
    monkeypatch.delenv("SITELENS_FOOTPRINTS", raising=False)
    monkeypatch.delenv("SITELENS_WEIGHTS", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["agent", "x", "--weights", "w"])
    assert "--footprints is required" in capsys.readouterr().err
