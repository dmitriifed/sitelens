"""Send the committed report requests to Gemini once and keep every answer.

Reads GEMINI_API_KEY from the environment and never prints it. Before any call
it checks that tests/fixtures/report_cases.json still matches sitelens.report:
the same text for every case and the same prompt hash for every audience.

One run, no re-rolls: an answer already on disk is never requested again or
overwritten. On the first 404 the script stops, because the model is then not
served to this key and the replacement is to be decided first. Any other
failure also stops the run; files already written stay.

Each answer is written as one JSON file holding the case, the audience, the
text sent, the model, the settings, the UTC time, the answer and the full
response. A file whose text would contain the key is refused.

  uv run --locked --extra cpu python scripts/record_reports.py
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

from sitelens.llm import ModelNotFound, chat_completion
from sitelens.report import AUDIENCES, case_text, prompt_sha256

ROOT = Path(__file__).resolve().parents[1]


def check(cases: dict) -> None:
    """Stop unless the cases file is what sitelens.report would send today."""
    records = {case["case"]: case["record"] for case in cases["cases"]}
    for request in cases["requests"]:
        if request["prompt_sha256"] != prompt_sha256(request["audience"]):
            raise SystemExit(f"{request['file']}: the {request['audience']} prompt changed; regenerate the cases file")
        if request["user"] != case_text(records[request["case"]]):
            raise SystemExit(f"{request['file']}: the case text changed; regenerate the cases file")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=ROOT / "tests/fixtures/report_cases.json")
    parser.add_argument("--out", type=Path, default=ROOT / "tests/fixtures/reports")
    args = parser.parse_args()

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    check(cases)
    args.out.mkdir(parents=True, exist_ok=True)

    for request in cases["requests"]:
        path = args.out / request["file"]
        if path.exists():
            print(f"{request['file']}: already recorded, kept")
            continue
        system = AUDIENCES[request["audience"]]["system"]
        try:
            # The model and the reasoning setting are those of the cases file, not
            # today's defaults: a recording is made with the request that is committed.
            body, response = chat_completion(
                system, request["user"], request["temperature"], request["max_tokens"],
                api_key=key, model=cases["model"], reasoning_effort=cases["reasoning_effort"],
            )
        except ModelNotFound as error:
            print(f"stopped: {error}", file=sys.stderr)
            sys.exit(2)
        except RuntimeError as error:
            print(f"stopped at {request['file']}: {error}", file=sys.stderr)
            sys.exit(1)
        choice = response["choices"][0]
        recording = {
            "case": request["case"],
            "audience": request["audience"],
            "prompt_sha256": request["prompt_sha256"],
            "model": body["model"],
            "settings": {k: body[k] for k in ("temperature", "max_tokens", "reasoning_effort")},
            "recorded_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "user": request["user"],
            "answer": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"),
            "response": response,
        }
        text = json.dumps(recording, ensure_ascii=False, indent=1) + "\n"
        if key in text:
            print(f"stopped: the answer for {request['file']} contains the key; nothing written", file=sys.stderr)
            sys.exit(3)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.rename(path)
        usage = response.get("usage") or {}
        print(f"{request['file']}: {recording['finish_reason']}, "
              f"{usage.get('completion_tokens', '?')} tokens out, model {response.get('model', '?')}")
    print("done")


if __name__ == "__main__":
    main()
