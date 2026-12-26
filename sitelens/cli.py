"""The sitelens command line.

  sitelens assess --bbox W S E N --out result.json
  sitelens assess --geotiff mosaic.tif [--adjusted] --out result.json
  sitelens report result.json --fid 74869 --audience legal
  sitelens agent "Area: 136.895, 37.394, 136.903, 37.399. Which buildings should a field team visit first?"

`assess` runs run_inference and writes its result as JSON; it calls no
language model. `report` writes one audience report for one building of a
saved result. It sends one request to Gemini and needs GEMINI_API_KEY in the
environment; the key is never printed. The answer is written with the result
of sitelens.report.grade() beside it, and the exit status is 1 when a check
fails.

`agent` answers a question in words with the tools of sitelens.tools: it
assesses the area named in the question, looks buildings up, and writes a
report when asked. It calls a language model several times (and once more for
each report), with the key from the environment. It prints the model's answer
and then each report exactly as the code wrote and checked it, because the
model may re-word a report in its answer. The exit status is 1 when the
answer failed its checks, the tool-call limit was reached, or a report failed
its own checks.

The footprints and weights come from --footprints and --weights, or from the
environment variables SITELENS_FOOTPRINTS and SITELENS_WEIGHTS.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from sitelens.agent import MODEL as AGENT_MODEL
from sitelens.agent import make_chat, run_agent
from sitelens.inference import LAYER, ZOOM, run_inference
from sitelens.llm import BASE_URL, MODEL, make_complete
from sitelens.report import AUDIENCES, grade, report
from sitelens.tools import Toolbox


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sitelens", description="Per-building damage assessment from GSI imagery.")
    commands = parser.add_subparsers(dest="command", required=True)

    assess = commands.add_parser("assess", help="score every building in a bbox or a GeoTIFF")
    where = assess.add_mutually_exclusive_group(required=True)
    where.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                       help="in degrees; the whole GSI tiles that cover it are scored")
    where.add_argument("--geotiff", type=Path, help="a georeferenced RGB GeoTIFF, kept in its own CRS")
    assess.add_argument("--adjusted", action="store_true",
                        help="the GeoTIFF is already adjusted; only with --geotiff")
    assess.add_argument("--footprints", default=os.environ.get("SITELENS_FOOTPRINTS"),
                        help="the Vescovo GeoPackage (default: $SITELENS_FOOTPRINTS)")
    assess.add_argument("--weights", default=os.environ.get("SITELENS_WEIGHTS"),
                        help="the published weights (default: $SITELENS_WEIGHTS)")
    assess.add_argument("--layer", default=LAYER)
    assess.add_argument("--zoom", type=int, default=ZOOM)
    assess.add_argument("--cache", type=Path, help="a folder to cache GSI tiles in")
    assess.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    assess.add_argument("--out", type=Path, help="write the JSON here instead of to standard output")

    one = commands.add_parser("report", help="one audience report for one building (calls Gemini)")
    one.add_argument("result", type=Path, help="a JSON result written by `sitelens assess`")
    one.add_argument("--fid", type=int, required=True, help="the building's GeoPackage feature id")
    one.add_argument("--audience", choices=list(AUDIENCES), required=True)
    one.add_argument("--model", default=MODEL)
    one.add_argument("--out", type=Path, help="write the JSON here instead of to standard output")

    talk = commands.add_parser("agent", help="answer a question about an area with the tools (calls a language model)")
    talk.add_argument("task", help='the question in words, naming the area: "Area: W, S, E, N. Which buildings ...?"')
    talk.add_argument("--footprints", default=os.environ.get("SITELENS_FOOTPRINTS"),
                      help="the Vescovo GeoPackage (default: $SITELENS_FOOTPRINTS)")
    talk.add_argument("--weights", default=os.environ.get("SITELENS_WEIGHTS"),
                      help="the published weights (default: $SITELENS_WEIGHTS)")
    talk.add_argument("--cache", type=Path, help="a folder to cache GSI tiles in")
    talk.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    talk.add_argument("--model", default=AGENT_MODEL,
                      help=f"the model that chooses the tools (default: {AGENT_MODEL}, the model of the reported run)")
    talk.add_argument("--report-model", default=MODEL, help="the model that words a report, when one is asked for")
    talk.add_argument("--base-url", default=BASE_URL, help="an OpenAI-compatible endpoint")
    talk.add_argument("--key-env", default="GEMINI_API_KEY", help="the environment variable that holds the API key")
    talk.add_argument("--out", type=Path, help="also write the whole result (conversation, tool calls, reports) as JSON")

    args = parser.parse_args(argv)
    if args.command == "agent":
        return _agent(args, parser)
    if args.command == "assess":
        if args.adjusted and args.geotiff is None:
            parser.error("--adjusted belongs to --geotiff; GSI tiles are always raw")
        for name in ("footprints", "weights"):
            if not getattr(args, name):
                parser.error(f"--{name} is required (or set SITELENS_{name.upper()})")
        result = run_inference(
            tuple(args.bbox) if args.bbox else None, geotiff=args.geotiff, adjusted=args.adjusted,
            footprints=args.footprints, weights=args.weights, layer=args.layer, zoom=args.zoom,
            cache_dir=args.cache, device=args.device,
        )
        _write(result, args.out)
        print(f"scored {len(result['records'])}, skipped {len(result['skipped'])}", file=sys.stderr)
        return 0

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        parser.error("GEMINI_API_KEY is not set")
    records = json.loads(args.result.read_text(encoding="utf-8"))["records"]
    matches = [r for r in records if r["fid"] == args.fid]
    if not matches:
        parser.error(f"no scored building with fid {args.fid} in {args.result}")
    out = report(matches[0], args.audience, make_complete(key, model=args.model)) | {"model": args.model}
    out["checks"] = grade(matches[0], args.audience, out["user"], out["answer"])
    _write(out, args.out)
    failed = [name for name, passed in out["checks"].items() if not passed]
    if failed:
        print(f"the answer fails: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _agent(args, parser) -> int:
    key = os.environ.get(args.key_env, "").strip()
    if not key:
        parser.error(f"{args.key_env} is not set")
    for name in ("footprints", "weights"):
        if not getattr(args, name):
            parser.error(f"--{name} is required (or set SITELENS_{name.upper()})")
    toolbox = Toolbox(footprints=args.footprints, weights=args.weights, cache_dir=args.cache, device=args.device,
                      complete=make_complete(key, model=args.report_model, base_url=args.base_url))
    result = run_agent(args.task, toolbox, make_chat(key, model=args.model, base_url=args.base_url))

    problems = []
    if result["status"] == "failed_checks":
        failed = ", ".join(name for name, passed in result["checks"].items() if not passed)
        problems.append(f"the answer fails: {failed}")
        # On standard output too: the answer below must not be read as a good one.
        print(f"THIS ANSWER FAILED ITS CHECKS ({failed}) AND IS SHOWN FOR INSPECTION ONLY.\n")
    elif result["status"] == "tool_limit":
        problems.append("the tool-call limit was reached before an answer")
    print(result["answer"] or "(no answer)")
    for written in result["reports"]:
        failed = ", ".join(written["failed_checks"])
        print(f"\n--- {written['audience']} report on building {written['fid']}, as checked "
              f"(failed checks: {failed or 'none'}) ---")
        print(written["answer"])
        if failed:
            problems.append(f"the {written['audience']} report on building {written['fid']} fails: {failed}")

    if args.out:
        saved = result | {"model": args.model, "report_model": args.report_model}
        if key in json.dumps(saved, ensure_ascii=False):
            parser.error("the result would contain the key; nothing written")
        _write(saved, args.out)
    print(f"{len(result['tool_calls'])} tool calls; {len(result['escalations'])} buildings on the escalation list",
          file=sys.stderr)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


def _write(data: dict, path: Path | None) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    if path is None:
        sys.stdout.write(text)
    else:
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
