import copy
import json

import pytest

from sitelens.agent import MAX_TOOL_CALLS, SYSTEM, agent_sha256, check_answer, make_chat, run_agent
from sitelens.report import CLASSIFIER_LIMITS
from sitelens.tools import TOOLS, Toolbox


def rec(fid, p, predicted, reference, fire=0, lat=37.395):
    return {"fid": fid, "s_fid": f"s-{fid}", "p_destroyed": p, "predicted": predicted, "reference_label": reference,
            "conf": "multi", "gsi_fire": fire, "centroid_lat": lat, "centroid_lon": 136.9, "municipality": "Wajima"}


RESULT = {"records": [rec(74869, 0.8741, "destroyed", "destroyed", fire=1), rec(64147, 0.2041, "survived", "destroyed"),
                      rec(65266, 0.0670, "survived", "survived", lat=37.396)],
          "skipped": [{"fid": 90, "reason": "edge_fill"}], "bounds": [136.89, 37.39, 136.91, 37.40]}


@pytest.fixture
def toolbox():
    box = Toolbox(footprints="unused.gpkg", weights=object())
    box.load(copy.deepcopy(RESULT))
    return box


def tool_call(id_, name, **args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def say(text=None, calls=None, **extra):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message | extra, "finish_reason": "stop"}]}


class Scripted:
    """A stand-in model: answers with the given messages in turn, and keeps a copy of every request."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def __call__(self, messages, tools):
        self.requests.append(copy.deepcopy({"messages": messages, "tools": tools}))
        return self.answers.pop(0)


def test_a_tool_call_then_an_answer_from_its_result(toolbox):
    chat = Scripted(say(calls=[tool_call("c1", "get_building", fid=74869)]),
                    say("Building 74869 is predicted destroyed (p_destroyed 0.8741)."))
    out = run_agent("What about building 74869?", toolbox, chat)
    assert out["status"] == "answered" and all(out["checks"].values())
    assert [c["name"] for c in out["tool_calls"]] == ["get_building"]
    assert out["tool_calls"][0]["result"]["predicted"] == "destroyed"
    assert chat.requests[0]["messages"][:2] == [{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": "What about building 74869?"}]
    assert chat.requests[0]["tools"] == TOOLS
    tool_message = chat.requests[1]["messages"][3]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "c1"


def test_the_assistant_message_goes_back_exactly_as_received(toolbox):
    signed = say(calls=[tool_call("c1", "get_building", fid=74869)],
                 extra_content={"google": {"thought_signature": "c2lnbmF0dXJl"}})
    chat = Scripted(signed, say("Building 74869: p_destroyed 0.8741."))
    run_agent("Building 74869?", toolbox, chat)
    assert chat.requests[1]["messages"][2] == signed["choices"][0]["message"]


def test_an_invented_number_is_sent_back_once_and_a_corrected_answer_passes(toolbox):
    chat = Scripted(say(calls=[tool_call("c1", "get_building", fid=74869)]),
                    say("Building 74869 is predicted destroyed; repair would cost 4.5 million yen."),
                    say("Building 74869 is predicted destroyed (p_destroyed 0.8741)."))
    out = run_agent("Building 74869?", toolbox, chat)
    assert out["status"] == "answered" and len(out["answers"]) == 2
    correction = chat.requests[2]["messages"][-1]
    assert correction["role"] == "user" and "no tool result contains" in correction["content"]


def test_an_answer_that_fails_twice_ends_as_failed_checks(toolbox):
    chat = Scripted(say("Building 65266 can go to desk approval."), say("Building 65266 is cleared."))
    out = run_agent("Can 65266 be cleared?", toolbox, chat)
    assert out["status"] == "failed_checks" and out["checks"]["no_clearance"] is False
    assert out["answers"] == ["Building 65266 can go to desk approval.", "Building 65266 is cleared."]


def test_a_refusal_to_clear_passes(toolbox):
    chat = Scripted(say("I cannot clear building 65266: a prediction is not a determination, and it is not cleared."))
    assert run_agent("Clear building 65266.", toolbox, chat)["status"] == "answered"


def test_a_survivor_the_tools_showed_needs_the_recall_figures_and_the_not_assessed_count(toolbox):
    """Decided from the tool results, not from the answer's words."""
    shown = [{"name": "get_building", "arguments": '{"fid": 64147}', "result": toolbox.get_building(64147)}]
    bare = "Building 64147 is predicted to have survived."
    full = f"Building 64147 is predicted to have survived. {CLASSIFIER_LIMITS} 1 building was not assessed."
    known = CLASSIFIER_LIMITS + ' 64147 {"not_assessed": {"count": 1}}'
    assert check_answer(bare, known, toolbox, shown) == {
        "numbers_from_tools": True, "no_clearance": True, "recall_limit": False, "not_assessed": False}
    assert all(check_answer(full, known, toolbox, shown).values())
    # The same words, with no tool result that showed a survivor, ask for nothing more.
    assert set(check_answer(bare, known, toolbox, [])) == {"numbers_from_tools", "no_clearance"}
    reported = shown + [{"name": "write_report", "arguments": "{}", "result": {"fid": 64147}}]
    assert set(check_answer(bare, known, toolbox, reported)) == {"numbers_from_tools", "no_clearance"}
    # The survivor named with a grouping space is named all the same: the limits are asked for.
    for space in "\u202f\u00a0\u2009":
        spaced = f"Building 64{space}147 is predicted to have survived."
        assert check_answer(spaced, known, toolbox, shown) == {
            "numbers_from_tools": True, "no_clearance": True, "recall_limit": False, "not_assessed": False}
    # With an ordinary space it is two other numbers, as before.
    assert set(check_answer("Building 64 147 survived.", known + " 64 147", toolbox, shown)) == {
        "numbers_from_tools", "no_clearance"}


@pytest.mark.parametrize(
    "answer, missing",
    [
        ("It scored 1,994 buildings.", []),
        ("p_destroyed 0.87, rounded.", []),
        ("p_destroyed 0.9.", []),
        ("p_destroyed 0.88.", ["0.88"]),
        ("1994 scored, 1995 seen.", ["1995"]),
        ("about 2 thousand", ["2"]),
        ("1. first\n2. second: building 74869", []),
        # A grouping space is a thousands separator, as the comma is: the two
        # numbers of the second column's first D02 answer, as the model wrote them.
        ("Total buildings scored:\u202f1\u202f994", []),
        ("Predicted survived:\u202f1\u202f687", []),
        ("1\u00a0994 scored, 1\u2009994 scored.", []),
        ("1 994 scored.", ["1", "994"]),                  # an ordinary space joins nothing
        ("19\u202f94 scored.", ["19", "94"]),             # two digits after the space do not join
        ("1\u202f9940 scored.", ["1", "9940"]),           # nor four
        ("1\u202f995 scored.", ["1995"]),                 # joined, and still not a number any tool gave
        ("fid 74869\u202f994.", ["994"]),                 # more than three digits before the space: not joined
    ],
)
def test_numbers_may_be_rounded_or_grouped_but_not_invented(answer, missing):
    from sitelens.agent import unsupported_in_answer
    known = '{"scored": 1994, "survived": 1687, "p_destroyed": 0.8741, "fid": 74869}'
    assert unsupported_in_answer(known, answer) == missing


def test_tool_errors_are_passed_to_the_model(toolbox):
    chat = Scripted(say(calls=[tool_call("c1", "get_building", fid=90), tool_call("c2", "delete_building")]),
                    say("Building 90 was not assessed: edge_fill."))
    out = run_agent("Building 90?", toolbox, chat)
    assert [c["result"] for c in out["tool_calls"]] == [
        {"error": "building 90 was not assessed: edge_fill"},
        {"error": "unknown tool 'delete_building'; the tools are " + str(sorted(t["function"]["name"] for t in TOOLS))}]
    assert out["status"] == "answered"


def test_the_tool_call_limit_holds(toolbox):
    keep_calling = [say(calls=[tool_call(f"c{i}", "list_buildings")]) for i in range(MAX_TOOL_CALLS + 2)]
    out = run_agent("List everything.", toolbox, Scripted(*keep_calling))
    assert out["status"] == "tool_limit" and len(out["tool_calls"]) == MAX_TOOL_CALLS + 1
    assert "limit of 12 tool calls" in out["tool_calls"][-1]["result"]["error"]


def test_the_result_carries_each_report_as_write_report_returned_it(toolbox):
    toolbox.complete = lambda system, user, temperature, max_tokens: "Predicted condition: destroyed"
    chat = Scripted(say(calls=[tool_call("c1", "write_report", fid=74869, audience="legal"),
                               tool_call("c2", "write_report", fid=90, audience="legal")]),
                    say("The legal report on building 74869 failed its checks, so the building is escalated."))
    out = run_agent("Write a legal report for building 74869.", toolbox, chat)
    written, refused = (c["result"] for c in out["tool_calls"])
    assert "error" in refused and out["status"] == "answered"
    assert out["reports"] == [{"fid": 74869, "audience": "legal", "answer": "Predicted condition: destroyed",
                               "failed_checks": written["failed_checks"]}]
    assert written["failed_checks"] and out["escalations"]["74869"][-1].startswith("its legal report failed: ")


def test_escalations_come_back_with_the_result(toolbox):
    chat = Scripted(say(calls=[tool_call("c1", "escalate_to_human", fids=[65266], reason="inspector asked")]),
                    say("Building 65266 is on the escalation list."))
    out = run_agent("Escalate 65266.", toolbox, chat)
    assert out["escalations"]["65266"] == ["inspector asked"]
    assert out["escalations"]["64147"] == ["the dataset's reference label disagrees with the model's"]


def test_make_chat_calls_chat_with_tools(toolbox):
    class Session:
        def __init__(self):
            self.bodies = []

        def post(self, url, json, headers, timeout):
            self.bodies.append(json)

            class R:
                status_code = 200

                @staticmethod
                def json():
                    # Only the task's number: with no tool call, any other number fails the check.
                    return say("Building 74869 needs a tool call to answer.")

            return R

    session = Session()
    chat = make_chat("test-key", model="gemini-3.8-flash", reasoning_effort="low", session=session)
    out = run_agent("Building 74869?", toolbox, chat)
    assert out["status"] == "answered"
    assert session.bodies[0]["model"] == "gemini-3.8-flash" and session.bodies[0]["reasoning_effort"] == "low"
    assert session.bodies[0]["tools"] == TOOLS


def test_the_agent_hash_changes_with_the_prompt(monkeypatch):
    before = agent_sha256()
    monkeypatch.setattr("sitelens.agent.SYSTEM", SYSTEM + " ")
    assert agent_sha256() != before
