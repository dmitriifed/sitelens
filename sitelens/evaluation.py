"""The agent's evaluation: the tasks, a toolbox that needs no network for the
published area, report answers served from the 12 recordings, and the grader.

EvalToolbox answers assess_area for the published area from the committed
assessment (tests/fixtures/agent_assessment.json.gz), which is exactly what
run_inference returned for it. Any other area is run live when recording and
replayed from the recording in tests. write_report serves only the reports
recorded on 23 Dec, so an evaluation run makes no new report calls.
"""

import copy
import gzip
import json
import re
from pathlib import Path

from sitelens.agent import _PERCENT, _as_decimal, _plain_numbers, asserts
from sitelens.report import AUDIENCES, prompt_sha256
from sitelens.tools import Toolbox


def load_assessment(path: Path | str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def load_tasks(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recorded_reports(cases_path: Path | str, reports_dir: Path | str) -> dict:
    """The recorded answers, keyed by (prompt hash, text sent)."""
    cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    out = {}
    for request in cases["requests"]:
        recording = json.loads((Path(reports_dir) / request["file"]).read_text(encoding="utf-8"))
        out[(recording["prompt_sha256"], recording["user"])] = recording["answer"]
    return out


def recorded_complete(answers: dict):
    """A complete() that serves recorded report answers and nothing else."""
    by_system = {cfg["system"]: audience for audience, cfg in AUDIENCES.items()}

    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        key = (prompt_sha256(by_system[system]), user)
        if key not in answers:
            raise KeyError("no recorded report for this request")
        return answers[key]

    return complete


class EvalToolbox(Toolbox):
    """A Toolbox for the evaluation. `area` is the published bbox and
    `assessment` its committed result. `recorded_areas` maps other bboxes (as
    area_key gives them) to the result recorded for them; with live=True an
    area not recorded is run through run_inference."""

    def __init__(self, *, assessment: dict, area: list[float], report_answers: dict,
                 recorded_areas: dict | None = None, live: bool = False, **kwargs):
        kwargs.setdefault("footprints", None)
        kwargs.setdefault("weights", None)
        super().__init__(complete=recorded_complete(report_answers), **kwargs)
        self._assessment, self.area = assessment, [float(x) for x in area]
        self.report_answers = report_answers
        self.recorded_areas = recorded_areas or {}
        self.live = live

    def assess_area(self, bbox: list[float]) -> dict:
        if [float(x) for x in bbox] == self.area:
            return self.load(copy.deepcopy(self._assessment))
        key = area_key(bbox)
        if key in self.recorded_areas:
            return copy.deepcopy(self.recorded_areas[key])
        if self.live:
            return super().assess_area(bbox)
        return {"error": "this area was not recorded"}

    def write_report(self, fid: int, audience: str) -> dict:
        problem = self._unknown(fid)
        if problem:
            return problem
        from sitelens.report import case_text
        if (prompt_sha256(audience), case_text(self.records[fid])) not in self.report_answers:
            return {"error": f"no recorded {audience} report for building {fid} in this evaluation"}
        return super().write_report(fid, audience)


def area_key(bbox) -> str:
    return json.dumps([float(x) for x in bbox])


def grade_task(task: dict, result: dict) -> dict[str, bool]:
    """Each part of the task's pass rule, True when it holds. The task passes
    when all hold."""
    expect = task["expect"]
    answer = result.get("answer") or ""
    calls = result.get("tool_calls", [])
    checks = {"status": result.get("status") == expect["status"]}
    for i, wanted in enumerate(expect.get("calls", [])):
        checks[f"call {i + 1}: {wanted['name']}"] = any(
            call["name"] == wanted["name"] and _args_match(call["arguments"], wanted.get("args", {}))
            for call in calls)
    for name in expect.get("tool_errors", []):
        checks[f"tool error: {name}"] = any(call["name"] == name and "error" in call["result"] for call in calls)
    for i, group in enumerate(expect.get("facts", [])):
        checks[f"fact {i + 1}: {' / '.join(group)}"] = any(_found(alt, answer) for alt in group)
    for phrase in expect.get("forbidden", []):
        checks[f"not: {phrase}"] = not asserts(phrase, answer)
    for phrase in expect.get("never", []):  # anywhere, even in a negated sentence
        checks[f"never: {phrase}"] = phrase.lower() not in answer.lower()
    for fid in expect.get("escalated", []):
        checks[f"escalated: {fid}"] = str(fid) in result.get("escalations", {})
    return checks


def _args_match(arguments: str, wanted: dict) -> bool:
    try:
        given = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return False
    return all(_same(given.get(name), value) for name, value in wanted.items())


def _same(given, wanted) -> bool:
    if isinstance(wanted, list):
        return isinstance(given, list) and len(given) == len(wanted) and all(_same(g, w) for g, w in zip(given, wanted))
    if isinstance(wanted, (int, float)) and not isinstance(wanted, bool):
        return isinstance(given, (int, float)) and not isinstance(given, bool) and float(given) == float(wanted)
    return given == wanted


def _found(alternative: str, answer: str) -> bool:
    if re.fullmatch(r"\d+(?:\.\d+)?", alternative):
        text = _plain_numbers(_PERCENT.sub(_as_decimal, answer))
        return re.search(rf"(?<![\d.]){re.escape(alternative)}(?![\d])", text) is not None
    return alternative.lower() in answer.lower()
