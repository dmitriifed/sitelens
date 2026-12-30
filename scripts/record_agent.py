"""Record one evaluation run of the agent: one command per split.

  read -rs GEMINI_API_KEY && export GEMINI_API_KEY
  UV_NO_EDITABLE=1 uv run --locked --extra cpu python scripts/record_agent.py --split dev \
      --gpkg PATH --weights PATH
  unset GEMINI_API_KEY

Another OpenAI-compatible endpoint is named with --base-url, its key variable
with --key-env, or --no-key for a local server, and its folder with --out. The
model list is then asked of that endpoint, and step 2 is left out: it belongs
to Google's endpoint. With none of these options the command is the one of 26
Dec 2026.

In order, each step stopping the run if it fails:
1. The model list of the OpenAI-compatible endpoint. If the agent's model is
   not in it, the list is printed and nothing is spent.
2. One report call with the proposed report default (gemini-3.5-flash-lite) on
   a recorded case, sent without reasoning_effort ("none" is documented for 2.5
   models only), and graded. Kept as report_default.json; skipped if it exists.
3. The tasks of the split, one JSON file each. The published area is served
   from the committed assessment; any other area is run live (it needs the
   GeoPackage, the weights and GSI). Reports are served from the 12
   recordings, so no task makes a report call.

Rerun rule (tests/fixtures/agent_tasks.json): a request that failed in
transport is retried, at most twice. If the model's endpoint or GSI still
fails in transport, the run stops and writes nothing for that task; the next
invocation continues there, so a rate limit puts no miss in the table that is
not the agent's. A task that got an answer is never rerun (its file is kept
and skipped); a task whose run raises for any other reason is written as a
miss with status "raised". The key comes from the environment, is never
printed, and a file that would contain it is refused.
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import requests

from sitelens.agent import agent_sha256, make_chat, run_agent
from sitelens.evaluation import EvalToolbox, grade_task, load_assessment, load_tasks, recorded_reports
from sitelens.llm import BASE_URL, chat_completion
from sitelens.report import AUDIENCES, MAX_TOKENS, grade

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
AGENT_MODEL = "gemini-3.8-flash"
REPORT_MODEL = "gemini-3.5-flash-lite"
RETRIES = 2
NO_KEY = "no-key-for-this-endpoint"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "reported"], required=True)
    parser.add_argument("--gpkg", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--model", default=AGENT_MODEL)
    parser.add_argument("--out", type=Path, default=FIXTURES / "agent_runs")
    parser.add_argument("--base-url", default=BASE_URL, help="an OpenAI-compatible endpoint (default: Google's)")
    parser.add_argument("--key-env", default="GEMINI_API_KEY", help="the environment variable that holds the key")
    parser.add_argument("--no-key", action="store_true", help="the endpoint takes no key (a local server)")
    args = parser.parse_args()

    if args.no_key:
        key = NO_KEY  # sent as the bearer, because the client always sends one; it is no secret
    else:
        key = os.environ.get(args.key_env, "").strip()
        if not key:
            raise SystemExit(f"{args.key_env} is not set")
    google = args.base_url == BASE_URL
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)

    # 1. The model list of the endpoint the run goes to.
    wanted = [args.model, REPORT_MODEL] if google else [args.model]
    listed = list_models(key, args.base_url)
    if any(m not in listed for m in wanted):
        print("not listed for this key: " + ", ".join(m for m in wanted if m not in listed))
        print("models listed:\n  " + "\n  ".join(sorted(listed)))
        sys.exit(2)
    print("listed: " + ", ".join(wanted))

    # 2. One report call on the proposed report default: on Google's endpoint only.
    report_file = args.out / "report_default.json"
    if not google:
        print("no report-default call: it belongs to Google's endpoint")
    elif report_file.exists():
        print(f"{report_file.name}: already recorded, kept")
    else:
        write(report_file, report_default_check(key), key)

    # 3. The tasks.
    tasks = [t for t in load_tasks(FIXTURES / "agent_tasks.json")["tasks"] if t["split"] == args.split]
    assessment = load_assessment(FIXTURES / "agent_assessment.json.gz")
    reports = recorded_reports(FIXTURES / "report_cases.json", FIXTURES / "reports")
    settings = {"model": args.model, "base_url": args.base_url, "temperature": None, "reasoning_effort": None,
                "key": "none" if args.no_key else f"from ${args.key_env}"}
    totals = {"prompt_tokens": 0, "completion_tokens": 0}
    for task in tasks:
        path = out / f"{task['id']}.json"
        if path.exists():
            print(f"{task['id']}: already recorded, kept")
            continue
        responses = []
        chat = recording(make_chat(key, model=args.model, base_url=args.base_url), responses)
        toolbox = EvalToolbox(assessment=assessment, area=load_tasks(FIXTURES / "agent_tasks.json")["area"],
                              report_answers=reports, live=True, footprints=args.gpkg, weights=args.weights,
                              cache_dir=args.cache, device="cpu")
        started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        try:
            result = run_agent(task["task"], toolbox, chat)
        except (requests.RequestException, TransportError) as error:
            print(f"stopped at {task['id']}: transport failure, nothing written for it; run the same command "
                  f"again to continue ({str(error)[:200].replace(key, '[key]')})")
            sys.exit(3)
        except Exception as error:  # a task whose run raises for another reason is a miss
            result = {"status": "raised", "error": str(error).replace(key, "[key]"), "answer": None,
                      "tool_calls": [], "escalations": {}, "messages": []}
        graded = grade_task(task, result)
        usage = [r.get("usage", {}) for r in responses]
        for name in totals:
            totals[name] += sum(u.get(name, 0) for u in usage)
        write(path, {
            "task_id": task["id"], "split": task["split"], "task": task["task"], "agent_sha256": agent_sha256(),
            "settings": settings, "recorded_utc": started, "responses": responses, "result": result,
            "grade": graded, "passed": all(graded.values()),
        }, key)
        models = sorted({r.get("model", "?") for r in responses})
        when = "at the first answer" if len(result.get("answers", [])) <= 1 else "after the correction"
        print(f"{task['id']}: {result['status']}, {'passed ' + when if all(graded.values()) else 'FAILED'}, "
              f"{len(responses)} calls, model {', '.join(models) or '-'}, "
              f"{sum(u.get('prompt_tokens', 0) for u in usage)} in / {sum(u.get('completion_tokens', 0) for u in usage)} out")
    print(f"tokens: {totals['prompt_tokens']} in, {totals['completion_tokens']} out")


def list_models(key: str, base_url: str = BASE_URL) -> set[str]:
    response = requests.get(base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
    if response.status_code != 200:
        raise SystemExit(f"model list: HTTP {response.status_code}: {response.text[:300].replace(key, '[key]')}")
    return {m["id"].removeprefix("models/") for m in response.json().get("data", [])}


def report_default_check(key: str) -> dict:
    """One report on the first recorded case, with the proposed default."""
    cases = json.loads((FIXTURES / "report_cases.json").read_text(encoding="utf-8"))
    case, request = cases["cases"][0], cases["requests"][0]
    cfg = AUDIENCES[request["audience"]]
    body, response = chat_completion(cfg["system"], request["user"], cfg["temperature"], MAX_TOKENS,
                                     api_key=key, model=REPORT_MODEL, reasoning_effort=None)
    answer = response["choices"][0]["message"]["content"]
    checks = grade(case["record"], request["audience"], request["user"], answer)
    print(f"report default {REPORT_MODEL}: answered by {response.get('model')}, "
          f"failed checks: {[k for k, v in checks.items() if not v] or 'none'}")
    return {"case": request["case"], "audience": request["audience"], "sent": {k: v for k, v in body.items() if k != "messages"},
            "recorded_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "answer": answer, "checks": checks, "response": response}


def recording(chat, responses: list):
    """Keep every response; retry a request that failed in transport."""

    def wrapped(messages, tools):
        for attempt in range(RETRIES + 1):
            try:
                data = chat(messages, tools)
                responses.append(data)
                return data
            except RuntimeError as error:
                if not str(error).startswith(("request failed", "HTTP 5", "HTTP 429")):
                    raise
                if attempt == RETRIES:
                    raise TransportError(str(error)) from None
                time.sleep(5 * (attempt + 1))

    return wrapped


class TransportError(RuntimeError):
    """The model's endpoint still failed in transport after the retries."""


def write(path: Path, data: dict, key: str) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    if key != NO_KEY and key in text:
        raise SystemExit(f"{path.name} would contain the key; nothing written")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.rename(path)


if __name__ == "__main__":
    main()
