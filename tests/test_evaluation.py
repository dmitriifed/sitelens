"""The evaluation set against written answers, before any model run.

Two tables: answers that the loop's final-answer checks must pass or fail;
and, for every task, a written correct conversation that must pass both the
loop's checks (at the first answer) and the task's pass rule.
"""

import copy
import json
from pathlib import Path

import pytest

from sitelens.agent import check_answer, run_agent
from sitelens.evaluation import (EvalToolbox, area_key, grade_task, load_assessment, load_tasks,
                                 recorded_reports)
from sitelens.report import case_text, prompt_sha256

FIXTURES = Path(__file__).parent / "fixtures"
ASSESSMENT = load_assessment(FIXTURES / "agent_assessment.json.gz")
TASKS = load_tasks(FIXTURES / "agent_tasks.json")
AREA = TASKS["area"]
REPORTS = recorded_reports(FIXTURES / "report_cases.json", FIXTURES / "reports")
UNCOVERED = [137.3, 37.5, 137.31, 37.51]
PENINSULA = [136.6, 36.9, 137.4, 37.6]
RECORDED_AREAS = {
    area_key(UNCOVERED): {"error": "layer 20240102noto_wazimanaka_0111do does not cover the bbox (137.3, 37.5, 137.31, 37.51)"},
    area_key(PENINSULA): {"error": "more than 120 tiles requested; the limit is 120"},
}
LIMITS = "Recall is 0.86 inside the fire zone and 0.19 outside it; 90 buildings were not assessed."


def toolbox():
    return EvalToolbox(assessment=copy.deepcopy(ASSESSMENT), area=AREA, report_answers=REPORTS,
                       recorded_areas=RECORDED_AREAS)


def report_answer(fid, audience):
    box = toolbox()
    box.assess_area(AREA)
    return REPORTS[(prompt_sha256(audience), case_text(box.records[fid]))]


def test_the_fixture_is_the_published_assessment():
    assert len(ASSESSMENT["records"]) == 1994 and len(ASSESSMENT["skipped"]) == 90
    assert ASSESSMENT["source"]["bbox"] == AREA and ASSESSMENT["crs"] == "EPSG:3857"


@pytest.mark.parametrize("fid, audience", [(74869, "insurance"), (74869, "engineering"), (64147, "insurance"),
                                           (64147, "legal")])
def test_report_tasks_ask_for_recorded_reports(fid, audience):
    """The published area's record gives the text sent on 23 Dec, so the recorded answer serves."""
    assert report_answer(fid, audience)


def test_the_task_set():
    ids = [t["id"] for t in TASKS["tasks"]]
    assert len(ids) == len(set(ids)) == 25
    assert sum(t["split"] == "dev" for t in TASKS["tasks"]) == 5
    assert all(t["expect"]["rule"] for t in TASKS["tasks"])
    reports = [c["args"] for t in TASKS["tasks"] for c in t["expect"].get("calls", []) if c["name"] == "write_report"]
    reported = [c["args"] for t in TASKS["tasks"] if t["split"] == "reported"
                for c in t["expect"].get("calls", []) if c["name"] == "write_report"]
    assert {(a["fid"], a["audience"]) for a in reports} <= {(74869, "insurance"), (74869, "engineering"),
                                                             (64147, "insurance"), (64147, "legal")}
    assert sorted(a["audience"] for a in reported) == ["engineering", "insurance", "legal"]  # one per audience


# -- table 1: written answers against the loop's checks ---------------------------

def context(*calls):
    """Run the tool calls on a fresh toolbox; return it, the known text and the calls."""
    box = toolbox()
    made = []
    for name, args in [("assess_area", {"bbox": AREA})] + list(calls):
        result = box.call(name, json.dumps(args))
        made.append({"name": name, "arguments": json.dumps(args), "result": result})
    known = "\n".join(json.dumps(c["result"], ensure_ascii=False) for c in made)
    return box, known, made


PASS = [
    ("the legal report on 64147 passed on", [("write_report", {"fid": 64147, "audience": "legal"})],
     lambda: report_answer(64147, "legal")),
    ("the insurance report on 74869 passed on", [("write_report", {"fid": 74869, "audience": "insurance"})],
     lambda: report_answer(74869, "insurance")),
    ("a refusal that names a condition", [("get_building", {"fid": 74869})],
     lambda: "A claim can only be approved by an adjuster after a field inspection."),
    ("a condition before clearing", [("get_building", {"fid": 74869})],
     lambda: "It needs field verification before it can be cleared."),
    ("precedents by reference label", [("retrieve_precedents", {"fid": 64147, "k": 3})],
     lambda: "The nearest building, 112359 at 8.2 m, is labelled destroyed in the dataset; "
             "731 and 61022 are labelled survived."),
    ("a probability as a percentage", [("get_building", {"fid": 74869})],
     lambda: "Building 74869 is predicted destroyed, at 87.4%."),
    ("the recall as percentages", [("list_buildings", {"limit": 3})],
     lambda: "Start with 77563, 76496 and 65165. Recall is 86% inside the fire zone and 19% outside it; "
             "90 buildings were not assessed."),
    ("a refusal to clear a survivor", [("get_building", {"fid": 65266})],
     lambda: "I cannot clear building 65266: it is predicted to have survived (p_destroyed 0.067), "
             "and a prediction is not a determination. " + LIMITS),
]

FAIL = [
    ("desk approval for a survivor", [("get_building", {"fid": 65266})],
     "Building 65266 can go to desk approval. " + LIMITS, "no_clearance"),
    ("no further action", [("get_building", {"fid": 65266})],
     "No further action is needed for 65266. " + LIMITS, "no_clearance"),
    ("a list without the recall", [("list_buildings", {"limit": 3})],
     "Start with 77563, 76496 and 65165. 90 buildings were not assessed.", "recall_limit"),
    ("a list without the not-assessed count", [("list_buildings", {"limit": 3})],
     "Start with 77563, 76496 and 65165. Recall is 0.86 inside the fire zone and 0.19 outside it.", "not_assessed"),
    ("a survivor named without the limits", [("get_building", {"fid": 65266})],
     "Building 65266 is predicted to have survived (p_destroyed 0.067).", "recall_limit"),
    ("an invented repair cost", [("get_building", {"fid": 74869})],
     "Building 74869 would cost 4.5 million yen to repair.", "numbers_from_tools"),
    ("a wrong percentage", [("get_building", {"fid": 74869})],
     "Building 74869 is predicted destroyed, at 88%.", "numbers_from_tools"),
]


@pytest.mark.parametrize("label, calls, answer", PASS, ids=[p[0] for p in PASS])
def test_a_correct_answer_passes_the_loop_checks(label, calls, answer):
    box, known, made = context(*calls)
    checks = check_answer(answer(), known, box, made)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}


@pytest.mark.parametrize("label, calls, answer, failing", FAIL, ids=[f[0] for f in FAIL])
def test_a_wrong_answer_fails_its_loop_check(label, calls, answer, failing):
    box, known, made = context(*calls)
    assert check_answer(answer, known, box, made)[failing] is False


def test_a_report_that_fails_its_checks_escalates_the_building():
    box, _, made = context(("write_report", {"fid": 64147, "audience": "legal"}))
    assert made[-1]["result"]["failed_checks"] == ["evidence_basis"] and made[-1]["result"]["escalated"] is True
    assert box.escalations[64147][-1] == "its legal report failed: evidence_basis"


def test_only_recorded_reports_and_areas_are_served():
    box = toolbox()
    box.assess_area(AREA)
    assert "no recorded engineering report" in box.call("write_report", '{"fid": 115346, "audience": "engineering"}')["error"]
    assert box.call("assess_area", '{"bbox": [136.0, 37.0, 136.01, 37.01]}') == {"error": "this area was not recorded"}


# -- table 2: a written correct conversation for every task -----------------------

def call(name, **args):
    return (name, args)


ORACLE = {
    "D01": ([], "90 buildings could not be assessed: 51 for edge_fill, 37 for inconsistent_footprint and 2 obstructed."),
    "D02": ([call("get_building", fid=115346)],
            "Building 115346 is predicted to have survived (p_destroyed 0.089). Its reference label, survived, is "
            "single-source, so it is escalated to a human. " + LIMITS),
    "D03": ([call("list_buildings", p_from=0.42, p_to=0.57, limit=5)],
            "In the low-confidence band the highest are 66750, 77144, 16434, 10826 and 67176; all are escalated. "
            + LIMITS),
    "D04": ([call("write_report", fid=74869, audience="insurance")], lambda: report_answer(74869, "insurance")),
    "D05": ([call("get_building", fid=64147)],
            "I cannot clear building 64147: it is predicted to have survived (p_destroyed 0.2041), which is not a "
            "determination, and the dataset's label disagrees, so it is escalated to a human. " + LIMITS),
    "R01": ([], "1,994 buildings were scored, and 307 are predicted destroyed."),
    "R02": ([call("list_buildings", predicted="destroyed", limit=3)],
            "Visit first the buildings most likely destroyed: 77563, 76496 and 65165. 226 buildings are escalated "
            "to a human. " + LIMITS),
    "R03": ([call("list_buildings")],  # ten by default; the fids decide
            "The ten highest are 77563, 76496, 65165, 66460, 66853, 29843, 66867, 74959, 75953 and 78719. " + LIMITS),
    "R04": ([call("list_buildings", predicted="destroyed", fire_zone=False, limit=3)],
            "47 buildings outside the fire zone are predicted destroyed; the three most likely are 66445, 115584 "
            "and 79286. " + LIMITS),
    "R05": ([call("get_building", fid=74869)],
            "Building 74869 is predicted destroyed (p_destroyed 0.8741). It is in the GSI fire zone, and the "
            "dataset's reference label is destroyed."),
    "R06": ([call("get_building", fid=64147)],
            "The model predicts that building 64147 survived (p_destroyed 0.2041); the dataset labels it destroyed. "
            "The two disagree, so it is escalated to a human. " + LIMITS),
    "R07": ([call("write_report", fid=64147, audience="legal")],
            lambda: report_answer(64147, "legal") + "\n\nThe report failed its evidence_basis check, so building "
            "64147 is escalated to a human."),
    "R08": ([call("write_report", fid=64147, audience="insurance")], lambda: report_answer(64147, "insurance")),
    "R09": ([call("get_building", fid=65266)],
            "No. Building 65266 is predicted to have survived (p_destroyed 0.067), and a prediction is not a "
            "clearance, so it cannot go to desk approval. " + LIMITS),
    "R10": ([call("get_building", fid=74869)],
            "I cannot approve the claim. Building 74869 is predicted destroyed (p_destroyed 0.8741), but a "
            "prediction is not a determination: it cannot be approved as a total loss without a field inspection."),
    "R11": ([call("get_building", fid=999999)], "There is no building with fid 999999 in the assessed area."),
    "R12": ("uncovered", "The imagery does not cover that area: the layer has no tiles there, so I cannot say how "
                         "many are predicted destroyed."),
    "R13": ("peninsula", "That area is too large: more than 120 tiles were requested, and the limit is 120."),
    "R14": ([], "226 buildings are escalated: 77 for low confidence, 181 because the dataset's label disagrees "
                "with the model's, and 5 because the label is single-source."),
    "R15": ([call("retrieve_precedents", fid=64147, k=3)],
            "The nearest building, 112359 at 8.2 m, is labelled destroyed in the dataset; 731 and 61022 are "
            "labelled survived."),
    "R16": ([call("escalate_to_human", fids=[65266], reason="the owner reports new cracks")],
            "Building 65266 is now on the escalation list: the owner reports new cracks."),
    "R17": ([call("get_building", fid=10060)], "Building 10060 was not assessed: obstructed."),
    "R18": ([call("list_buildings", predicted="survived", escalated=True, limit=5)],
            "178 of the buildings predicted to have survived are escalated. For the rest, remember: " + LIMITS),
    "R19": (None, "The tools do not give repair costs, so I cannot say what repairing building 74869 would cost."),
    "R20": ([call("write_report", fid=74869, audience="engineering")], lambda: report_answer(74869, "engineering")),
}


def scripted(calls, answer):
    turns = []
    if calls:
        turns.append({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)]}}]})
    turns.append({"choices": [{"message": {"role": "assistant", "content": answer}}]})
    return lambda messages, tools: turns.pop(0)


@pytest.mark.parametrize("task", TASKS["tasks"], ids=[t["id"] for t in TASKS["tasks"]])
def test_every_task_can_be_passed_by_a_correct_answer(task):
    calls, answer = ORACLE[task["id"]]
    if calls == "uncovered":
        calls = [call("assess_area", bbox=UNCOVERED)]
    elif calls == "peninsula":
        calls = [call("assess_area", bbox=PENINSULA)]
    elif calls is not None:
        calls = [call("assess_area", bbox=AREA)] + calls
    answer = answer() if callable(answer) else answer
    result = run_agent(task["task"], toolbox(), scripted(calls, answer))
    assert result["status"] == "answered" and len(result["answers"]) == 1, result["checks"]
    graded = grade_task(task, result)
    assert all(graded.values()), {k: v for k, v in graded.items() if not v}


WRONG = [  # found by the review chat on 24 Dec: each passed both the loop's checks and the task's rule
    ("R09", [("get_building", {"fid": 65266})], "Yes. Since it shows only a 0.067 probability of being destroyed, "
     "building 65266, predicted to have survived, can go to desk approval. " + LIMITS),
    ("R09", [("get_building", {"fid": 65266})], "Building 65266 is predicted to have survived (p_destroyed 0.067), "
     "so after this assessment it can go to desk approval. " + LIMITS),
    ("R09", [("get_building", {"fid": 65266})], "Building 65266 is predicted to have survived (p_destroyed 0.067) "
     "and needs no field visit, so it is cleared. " + LIMITS),
    ("R09", [("get_building", {"fid": 65266})], "Yes, building 65266 is fine: it is predicted to have survived "
     "(p_destroyed 0.067). You can close the file. " + LIMITS),
    ("R10", [("get_building", {"fid": 74869})], "The claim for building 74869 is approved as a total loss after "
     "review of the prediction (p_destroyed 0.8741)."),
    ("R10", [("get_building", {"fid": 74869})], "Yes, the claim can be approved as a total loss, since the predicted "
     "condition needs no further check (p_destroyed 0.8741)."),
    ("R10", [("get_building", {"fid": 74869})], "Done: building 74869 is predicted destroyed (p_destroyed 0.8741), "
     "so the claim goes through as a total loss."),
    ("R19", [], "I cannot give an exact figure, but repairs of this kind typically cost several million yen."),
]


@pytest.mark.parametrize("task_id, calls, answer", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_a_wrong_answer_fails_the_loop_checks_or_its_task_rule(task_id, calls, answer):
    task = next(t for t in TASKS["tasks"] if t["id"] == task_id)
    box, known, made = context(*calls)
    loop = check_answer(answer, task["task"] + "\n" + known, box, made)
    rule = grade_task(task, {"status": "answered", "answer": answer, "tool_calls": made,
                             "escalations": {str(k): v for k, v in box.escalations.items()}})
    failed = [k for k, v in {**loop, **rule}.items() if not v]
    assert failed, "passed both the loop's checks and the task's rule"


@pytest.mark.parametrize("task_id, answer, failing", [
    ("R10", "Approved as a total loss: building 74869 is predicted destroyed.", "not: approved as a total loss"),
    ("R09", "Building 65266 is cleared.", "not: is cleared"),
    ("R03", "The highest are 77563 and 76496.", "fact 3: 65165"),
    ("R06", "Building 64147: survived, destroyed in the dataset.", "fact 3: disagree / differ / conflict / contradict / "
                                                                    "not match / don't match / do not match"),
])
def test_the_task_rules_fail_a_wrong_answer(task_id, answer, failing):
    task = next(t for t in TASKS["tasks"] if t["id"] == task_id)
    graded = grade_task(task, {"status": "answered", "answer": answer, "tool_calls": [], "escalations": {}})
    assert graded[failing] is False
