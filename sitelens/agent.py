"""run_agent: a tool-calling loop over the sitelens tools.

The model is called through `chat(messages, tools) -> response JSON`, so that
any OpenAI-compatible endpoint can stand behind it (make_chat wraps
sitelens.llm.chat_with_tools) and tests can script it. Each assistant message
goes back into the conversation exactly as it was received: Gemini 3 and later
refuse a request whose tool-call message has lost its thought signature.

The final answer is checked in code before it is returned:
- every number in it occurs in the task or in a tool result;
- no sentence clears a building ("desk approval", "no damage", ...) unless
  it negates that;
- when it speaks of survivors or of what to visit first, it gives the
  classifier's recall in numbers (0.86 inside the fire zone, 0.19 outside it)
  and how many buildings were not assessed.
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

MAX_TOOL_CALLS = 12
MAX_CORRECTIONS = 1

SYSTEM = """You are SiteLens, an assistant for post-disaster building damage triage in the Wajima area of the Noto Peninsula. You answer with the tools you are given and nothing else.

RULES
- Every number and every label in your answer must come from a tool result. If the tools do not give it, say so; do not estimate.
- A building's condition is the classifier's prediction, with its probability: never an observation or a determination. A building predicted to have survived is not cleared: never approve, clear or close one, and never write that it has no damage. If asked to clear a building, refuse and say why.
- The dataset's reference label is image interpretation by its authors, not ground truth and not the model's output. Keep the two apart.
- Buildings on the escalation list need a human. Say so when they come up. You may add buildings to the list with a reason; you cannot remove any.
- Whenever you speak of buildings predicted to have survived, or of which buildings to visit first, give the classifier's limits in numbers, as assess_area returns them, and how many buildings were not assessed.
- If a tool returns an error, pass it on plainly; do not guess around it.
- Be brief. Name buildings by their fid."""

_SURVIVORS_OR_PRIORITY = re.compile(r"surviv|visit|inspect[a-z]* first|priorit|first look|go first", re.I)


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


def check_answer(answer: str, known: str, toolbox) -> dict[str, bool]:
    """The checks on a final answer. `known` is the task and every tool result,
    as text. Each value is True when the check passes."""
    lower = answer.lower()
    sentences = _SENTENCE.split(lower)
    phrases = [p.lower() for p in CLEARANCE_PHRASES]
    checks = {
        "numbers_from_tools": not unsupported_in_answer(known, answer),
        "no_clearance": not any(p in s for p in phrases for s in sentences if not _NEGATION.search(s)),
    }
    if toolbox.assessment is not None and _SURVIVORS_OR_PRIORITY.search(answer):
        checks["recall_limit"] = "0.86" in answer and "0.19" in answer
        checks["not_assessed"] = re.search(rf"(?<!\d){len(toolbox.not_assessed)}(?!\d)", answer) is not None
    return checks


def unsupported_in_answer(known: str, answer: str) -> list[str]:
    """Numbers in the answer that no tool result or the task gives.

    A thousands separator is no break ("1,994" is 1994), list numbers are not
    numbers, and a decimal counts as given when a given number with more
    decimals rounds to it (0.87 for 0.8741). A whole number must be given as
    it stands."""
    known, answer = _plain_numbers(known), _plain_numbers(re.sub(r"(?m)^\s*\d+[.)]\s", "", answer))
    given = unsupported_numbers("", known)  # every number in the known text
    floats = [float(n) for n in given if "." in n]
    missing = []
    for n in unsupported_numbers(known, answer):
        decimals = len(n.split(".")[1]) if "." in n else 0
        if not (decimals and any(round(k, decimals) == float(n) for k in floats)):
            missing.append(n)
    return missing


def _plain_numbers(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)


def run_agent(task: str, toolbox, chat, *, max_tool_calls: int = MAX_TOOL_CALLS) -> dict:
    """Answer one task with the tools. Returns the answer, its status
    ("answered", "failed_checks" or "tool_limit"), the checks, every tool call
    with its result, the escalation list, and the whole conversation."""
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
        checks = check_answer(answer, "\n".join(known), toolbox)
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
        "recall_limit": "it speaks of survivors or of what to visit first without the classifier's recall "
                        "in numbers (0.86 inside the fire zone, 0.19 outside it)",
        "not_assessed": "it speaks of survivors or of what to visit first without how many buildings were "
                        "not assessed",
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
        "escalations": {str(fid): reasons for fid, reasons in sorted(toolbox.escalations.items())},
        "messages": messages,
    }
