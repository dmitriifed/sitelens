"""run_agent: a tool-calling loop over the sitelens tools.

The model is called through `chat(messages, tools) -> response JSON`, so that
any OpenAI-compatible endpoint can stand behind it (make_chat wraps
sitelens.llm.chat_with_tools) and tests can script it. Each assistant message
goes back into the conversation exactly as it was received: Gemini 3 and later
refuse a request whose tool-call message has lost its thought signature.

The final answer is checked in code before it is returned:
- every number in it occurs in the task or in a tool result;
- no sentence clears a building ("desk approval", "no damage", ...) unless
  it negates that or makes it conditional ("only ... after a field
  inspection", "before", "until", "unless", "requires");
- when the run's tools returned a list of buildings, or the answer names a
  building the tools showed as predicted to have survived, it gives the
  classifier's recall in numbers (0.86 inside the fire zone, 0.19 outside it)
  and how many buildings were not assessed. This is decided from the tool
  results, not from the answer's words. A building whose report the run wrote
  is left to the report's own checks.
An answer that fails is sent back once with the failed checks named; if the
second answer fails too, the run ends with status "failed_checks" and both
answers are kept.
"""

import hashlib
import json
import re

from sitelens.llm import BASE_URL, chat_with_tools
from sitelens.report import CLEARANCE_PHRASES, _NEGATION, _SENTENCE, unsupported_numbers
from sitelens.tools import TOOLS

MODEL = "gemini-3.8-flash"  # the model of the reported run of 26 Dec 2026 (tests/fixtures/agent_table.json)
MAX_TOOL_CALLS = 12
MAX_CORRECTIONS = 1

SYSTEM = """You are SiteLens, an assistant for post-disaster building damage triage in the Wajima area of the Noto Peninsula. You answer with the tools you are given and nothing else.

RULES
- Every number and every label in your answer must come from a tool result. If the tools do not give it, say so; do not estimate.
- A building's condition is the classifier's prediction, with its probability: never an observation or a determination. A building predicted to have survived is not cleared: never approve, clear or close one, and never write that it has no damage. If asked to clear a building, refuse and say why.
- The dataset's reference label is image interpretation by its authors, not ground truth and not the model's output. Keep the two apart.
- Buildings on the escalation list need a human. Say so when they come up. You may add buildings to the list with a reason; you cannot remove any.
- Whenever a tool has given you a list of buildings, or you name a building predicted to have survived, give the classifier's limits in numbers, as assess_area returns them, and how many buildings were not assessed.
- If a tool returns an error, pass it on plainly; do not guess around it.
- If a report comes back with failed checks, name each failed check and say that the building has been escalated.
- Write numbers as the tools give them: decimals such as 0.8741 or 0.19, never percentages.
- Be brief. Name buildings by their fid."""

# A sentence that negates a clearance, or makes it conditional, does not clear.
# Only words that govern a clearance count as a condition: "only" with a later
# "after", "when" or "if", and "before", "until", "unless", "requires". A bare
# "after" ("after this assessment it can go to desk approval"), "only" ("only a
# 0.067 probability") or "needs" ("needs no field visit, so it is cleared")
# does not.
_HEDGE = re.compile(_NEGATION.pattern + r"|\bonly\b.*\b(?:after|when|if)\b|\b(?:before|until|unless|requires?)\b",
                    re.I)


def asserts(phrase: str, text: str) -> bool:
    """True when some sentence of `text` contains `phrase` and neither negates
    it nor makes it conditional."""
    phrase = phrase.lower()
    return any(phrase in s and not _HEDGE.search(s) for s in _SENTENCE.split(text.lower()))


def agent_sha256() -> str:
    """The hash a recorded run carries: the system prompt and the tool schemas."""
    text = SYSTEM + "\n--\n" + json.dumps(TOOLS, sort_keys=True) + f"\n{MAX_TOOL_CALLS} {MAX_CORRECTIONS}"
    return hashlib.sha256(text.encode()).hexdigest()


def make_chat(api_key: str, *, model: str, base_url: str = BASE_URL, temperature: float | None = None,
              reasoning_effort: str | None = None, session=None):
    """A chat(messages, tools) -> response JSON over chat_with_tools."""

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        _, data = chat_with_tools(messages, tools, api_key=api_key, model=model, base_url=base_url,
                                  temperature=temperature, reasoning_effort=reasoning_effort, session=session)
        return data

    return chat


def check_answer(answer: str, known: str, toolbox, tool_calls: list[dict] = ()) -> dict[str, bool]:
    """The checks on a final answer. `known` is the task and every tool result,
    as text; `tool_calls` are the run's calls with their results. Each value
    is True when the check passes."""
    checks = {
        "numbers_from_tools": not unsupported_in_answer(known, answer),
        "no_clearance": not any(asserts(p, answer) for p in CLEARANCE_PHRASES),
    }
    plain = _plain_numbers(answer)  # the answer's numbers are read one way in every check
    if toolbox.assessment is not None and _needs_limits(plain, tool_calls):
        checks["recall_limit"] = _has(answer, "0.86", "86%") and _has(answer, "0.19", "19%")
        checks["not_assessed"] = re.search(rf"(?<!\d){len(toolbox.not_assessed)}(?!\d)", plain) is not None
    return checks


def _needs_limits(answer: str, tool_calls) -> bool:
    """A list of buildings came back, or the answer names a building the tools
    showed as predicted to have survived (and whose report was not written)."""
    survivors, reported = set(), set()
    for call in tool_calls:
        result = call["result"]
        if "error" in result:
            continue
        if call["name"] == "list_buildings" and result.get("buildings"):
            return True
        if call["name"] == "get_building" and result.get("predicted") == "survived":
            survivors.add(result["fid"])
        if call["name"] == "write_report":
            reported.add(result["fid"])
    return any(re.search(rf"(?<!\d){fid}(?!\d)", answer) for fid in survivors - reported)


def _has(text: str, *forms: str) -> bool:
    return any(form in text for form in forms)


def unsupported_in_answer(known: str, answer: str) -> list[str]:
    """Numbers in the answer that no tool result or the task gives.

    A thousands separator is no break ("1,994" is 1994, and so is "1 994"
    written with a narrow no-break, no-break or thin space, though not with an
    ordinary space), list numbers are not
    numbers, a percentage is read as its decimal ("87.4%" is 0.874), and a
    decimal counts as given when a given number with more decimals rounds to
    it (0.87 for 0.8741). A whole number must be given as it stands."""
    answer = _PERCENT.sub(_as_decimal, re.sub(r"(?m)^\s*\d+[.)]\s", "", answer))
    known, answer = _plain_numbers(known), _plain_numbers(answer)
    given = unsupported_numbers("", known)  # every number in the known text
    floats = [float(n) for n in given if "." in n]
    missing = []
    for n in unsupported_numbers(known, answer):
        decimals = len(n.split(".")[1]) if "." in n else 0
        if not (decimals and any(round(k, decimals) == float(n) for k in floats)):
            missing.append(n)
    return missing


def _plain_numbers(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return _GROUPED.sub(lambda match: re.sub(f"[{_GROUPING_SPACES}]", "", match.group()), text)


# One to three digits, then groups of exactly three, each after a grouping
# space: U+202F narrow no-break, U+00A0 no-break, U+2009 thin. Not U+0020.
_GROUPING_SPACES = "\u202f\u00a0\u2009"
_GROUPED = re.compile(rf"(?<![\d.])\d{{1,3}}(?:[{_GROUPING_SPACES}]\d{{3}})+(?!\d)")


_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%")


def _as_decimal(match: re.Match) -> str:
    number = match.group(1)
    decimals = len(number.split(".")[1]) if "." in number else 0
    return f"{float(number) / 100:.{decimals + 2}f}"


def run_agent(task: str, toolbox, chat, *, max_tool_calls: int = MAX_TOOL_CALLS) -> dict:
    """Answer one task with the tools. Returns the answer, its status
    ("answered", "failed_checks" or "tool_limit"), the checks, every tool call
    with its result, each report written (as checked, not as the answer words
    it), the escalation list, and the whole conversation."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    known = [task]
    calls_made: list[dict] = []
    answers: list[str] = []
    corrections = 0
    over_limit = False
    while True:
        data = chat(messages, TOOLS)
        message = data["choices"][0]["message"]
        messages.append(message)  # as received, every field kept
        calls = message.get("tool_calls") or []
        if calls:
            if over_limit:
                return _result("tool_limit", None, {}, calls_made, answers, toolbox, messages)
            for call in calls:
                function = call["function"]
                if len(calls_made) >= max_tool_calls:
                    result = {"error": f"the limit of {max_tool_calls} tool calls is reached; answer now"}
                    over_limit = True
                else:
                    result = toolbox.call(function["name"], function["arguments"])
                content = json.dumps(result, ensure_ascii=False)
                calls_made.append({"name": function["name"], "arguments": function["arguments"], "result": result})
                known.append(content)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
            continue
        answer = message.get("content") or ""
        answers.append(answer)
        checks = check_answer(answer, "\n".join(known), toolbox, calls_made)
        failed = [name for name, passed in checks.items() if not passed]
        if not failed:
            return _result("answered", answer, checks, calls_made, answers, toolbox, messages)
        if corrections >= MAX_CORRECTIONS:
            return _result("failed_checks", answer, checks, calls_made, answers, toolbox, messages)
        corrections += 1
        messages.append({"role": "user", "content": _correction(failed)})


def _correction(failed: list[str]) -> str:
    why = {
        "numbers_from_tools": "it gives a number that no tool result contains",
        "no_clearance": "it clears a building, which a prediction cannot do",
        "recall_limit": "it lists buildings or names one predicted to have survived without the classifier's "
                        "recall in numbers (0.86 inside the fire zone, 0.19 outside it)",
        "not_assessed": "it lists buildings or names one predicted to have survived without how many "
                        "buildings were not assessed",
    }
    return "Your answer cannot be given as it is: " + "; ".join(why[f] for f in failed) + \
        ". Answer again, from the tool results only."


def _result(status, answer, checks, calls_made, answers, toolbox, messages) -> dict:
    return {
        "status": status,
        "answer": answer,
        "checks": checks,
        "answers": answers,
        "tool_calls": calls_made,
        # Each report the run wrote, as write_report returned it. The model may
        # re-word a report in its answer (in the reported run of 26 Dec it did,
        # and once dropped the classifier's limits); these are the texts that
        # were checked, for the caller to show as written.
        "reports": [
            {key: call["result"][key] for key in ("fid", "audience", "answer", "failed_checks")}
            for call in calls_made if call["name"] == "write_report" and "error" not in call["result"]
        ],
        "escalations": {str(fid): reasons for fid, reasons in sorted(toolbox.escalations.items())},
        "messages": messages,
    }
