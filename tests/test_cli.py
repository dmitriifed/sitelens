import json

import pytest

from sitelens import cli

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
    assert written["model"] == "gemini-2.5-flash" and keys == [("test-key-0000", "gemini-2.5-flash")]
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
