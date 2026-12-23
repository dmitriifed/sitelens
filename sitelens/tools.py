"""The agent's tools: plain functions over one conversation's state.

A Toolbox holds the area assessed last, the escalation list and the reports
written. Each tool takes JSON-ready arguments and returns a JSON-ready dict
that is short enough to send back to the model. A fault of the caller (a bad
argument, an unknown building, an area the layer does not cover) comes back
as {"error": ...}, so that the model can read it and correct itself; a fault
of the server raises.

Two rules hold in code, whatever the model asks:
- assess_area escalates every building that meets an escalation rule, and
  write_report escalates a building whose report fails its own checks; the
  model may add buildings to the list and has no way to remove one.
- precedents carry the dataset's reference label and the distance only, never
  the model's label: most published buildings were training crops, so the
  model's labels on neighbours would flatter it.
"""

import json
import math
from pathlib import Path

import numpy as np
from rasterio.warp import transform as reproject_points

from sitelens.classify import load_weights
from sitelens.errors import BadInput
from sitelens.inference import run_inference
from sitelens.report import AUDIENCES, CLASSIFIER_LIMITS, grade, report

TOOL_MAX_TILES = 120  # as the API: one request runs the model on the machine
LOW_CONFIDENCE = (0.42, 0.57)  # p_destroyed where a sub-pixel move flips the label (build log, section 18)
METRIC_CRS = "EPSG:6675"  # JGD2011 / Japan Plane Rectangular CS VII, for distances at Wajima
MAX_LIST = 50
MAX_PRECEDENTS = 10
MAX_REASON = 300

RULES = {
    "low_confidence": f"p_destroyed in {LOW_CONFIDENCE[0]} to {LOW_CONFIDENCE[1]}, where a sub-pixel move "
                      "of the crop window flips the label",
    "label_disagreement": "the dataset's reference label disagrees with the model's",
    "single_source": "the dataset's reference label is single-source",
}
ORDERS = ("p_destroyed_desc", "p_destroyed_asc", "fid")

TOOLS = [
    {"type": "function", "function": {
        "name": "assess_area",
        "description": "Score every building in a bounding box over the GSI layer (whole tiles that cover it, "
                       "at most 120). Replaces the previous assessment. Returns counts, the escalation list's "
                       "size by rule, the buildings not assessed, and the classifier's limits.",
        "parameters": {"type": "object", "properties": {
            "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                     "description": "west, south, east, north in degrees"}},
            "required": ["bbox"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "get_building",
        "description": "One building of the assessed area by its feature id (fid): the model's prediction, "
                       "the dataset's reference label, the hazard attributes, and why it is escalated, if it is.",
        "parameters": {"type": "object", "properties": {"fid": {"type": "integer"}},
                       "required": ["fid"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "list_buildings",
        "description": "Buildings of the assessed area that meet every condition given, in a fixed order. "
                       "Says how many matched in all.",
        "parameters": {"type": "object", "properties": {
            "predicted": {"type": "string", "enum": ["destroyed", "survived"]},
            "fire_zone": {"type": "boolean", "description": "inside the GSI fire zone"},
            "escalated": {"type": "boolean"},
            "p_from": {"type": "number", "minimum": 0, "maximum": 1, "description": "lowest p_destroyed"},
            "p_to": {"type": "number", "minimum": 0, "maximum": 1, "description": "highest p_destroyed"},
            "order": {"type": "string", "enum": list(ORDERS)},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIST}},
            "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "retrieve_precedents",
        "description": "The nearest buildings of the assessed area in the same fire-zone class, with the "
                       "dataset's reference label and the distance in metres. Not the model's labels.",
        "parameters": {"type": "object", "properties": {
            "fid": {"type": "integer"},
            "k": {"type": "integer", "minimum": 1, "maximum": MAX_PRECEDENTS}},
            "required": ["fid"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "write_report",
        "description": "One audience report on one building, with its automated checks.",
        "parameters": {"type": "object", "properties": {
            "fid": {"type": "integer"},
            "audience": {"type": "string", "enum": list(AUDIENCES)}},
            "required": ["fid", "audience"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "escalate_to_human",
        "description": "Add buildings of the assessed area to the escalation list, with a reason. Buildings "
                       "are never removed from the list.",
        "parameters": {"type": "object", "properties": {
            "fids": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": MAX_LIST},
            "reason": {"type": "string", "maxLength": MAX_REASON}},
            "required": ["fids", "reason"], "additionalProperties": False}}},
]
_ARGUMENTS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


class Toolbox:
    """The tools for one conversation. `complete` is the model call that
    write_report uses; without it, write_report answers with an error."""

    def __init__(self, *, footprints: Path | str, weights, complete=None, session=None,
                 cache_dir: Path | None = None, device=None):
        self.footprints, self.complete = footprints, complete
        self.session, self.cache_dir, self.device = session, cache_dir, device
        self.model = load_weights(weights) if isinstance(weights, (str, Path)) else weights
        self.assessment = None
        self.records: dict[int, dict] = {}
        self.not_assessed: dict[int, str] = {}
        self.escalations: dict[int, list[str]] = {}
        self.reports: list[dict] = []
        self._metric: dict[int, tuple[float, float]] = {}

    # -- dispatch --------------------------------------------------------------

    def call(self, name: str, arguments: str) -> dict:
        """Run one tool call as the model sent it: a name and a JSON string."""
        if name not in _ARGUMENTS:
            return {"error": f"unknown tool {name!r}; the tools are {sorted(_ARGUMENTS)}"}
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {"error": f"the arguments of {name} are not valid JSON"}
        problem = _check(args, _ARGUMENTS[name])
        if problem:
            return {"error": f"{name}: {problem}"}
        return getattr(self, name)(**args)

    # -- tools -----------------------------------------------------------------

    def assess_area(self, bbox: list[float]) -> dict:
        try:
            result = run_inference(tuple(bbox), footprints=self.footprints, weights=self.model,
                                   session=self.session, cache_dir=self.cache_dir,
                                   max_tiles=TOOL_MAX_TILES, device=self.device)
        except BadInput as error:
            return {"error": str(error)}
        return self.load(result)

    def load(self, result: dict) -> dict:
        """Take a run_inference result as the assessed area, escalate by the
        rules, and return the summary assess_area gives the model."""
        self.assessment = result
        self.records = {r["fid"]: r for r in result["records"]}
        self.not_assessed = {s["fid"]: s["reason"] for s in result["skipped"]}
        self.escalations = {}
        for fid, record in self.records.items():
            for rule in _rules_met(record):
                self.escalations.setdefault(fid, []).append(RULES[rule])
        self.reports = []
        self._metric = _metric_points(result["records"])
        return self.summary()

    def summary(self) -> dict:
        records = self.records.values()
        by_rule = {rule: sum(1 for r in records if rule in _rules_met(r)) for rule in RULES}
        reasons: dict[str, int] = {}
        for reason in self.not_assessed.values():
            reasons[reason] = reasons.get(reason, 0) + 1
        return {
            "bounds": self.assessment["bounds"],
            "scored": len(self.records),
            "predicted": {label: sum(1 for r in records if r["predicted"] == label)
                          for label in ("destroyed", "survived")},
            "not_assessed": {"count": len(self.not_assessed), "by_reason": reasons},
            "escalated": {"count": len(self.escalations), "by_rule": by_rule},
            "classifier_limits": CLASSIFIER_LIMITS,
        }

    def get_building(self, fid: int) -> dict:
        problem = self._unknown(fid)
        if problem:
            return problem
        record = self.records[fid]
        out = {k: v for k, v in record.items() if k not in ("provenance", "window")}
        out["p_destroyed"] = round(record["p_destroyed"], 4)  # as list_buildings gives it
        out["escalated"] = self.escalations.get(fid, [])
        return out

    def list_buildings(self, predicted: str | None = None, fire_zone: bool | None = None,
                       escalated: bool | None = None, p_from: float = 0.0, p_to: float = 1.0,
                       order: str = "p_destroyed_desc", limit: int = 10) -> dict:
        if self.assessment is None:
            return {"error": "no area has been assessed yet; call assess_area first"}
        if p_from > p_to:
            return {"error": "p_from is higher than p_to"}
        found = [
            r for r in self.records.values()
            if (predicted is None or r["predicted"] == predicted)
            and (fire_zone is None or bool(r.get("gsi_fire")) == fire_zone)
            and (escalated is None or (r["fid"] in self.escalations) == escalated)
            and p_from <= r["p_destroyed"] <= p_to
        ]
        if order == "fid":
            found.sort(key=lambda r: r["fid"])
        else:
            found.sort(key=lambda r: (r["p_destroyed"], -r["fid"]), reverse=order == "p_destroyed_desc")
        return {
            "matched": len(found),
            "returned": min(limit, len(found)),
            "buildings": [
                {"fid": r["fid"], "predicted": r["predicted"], "p_destroyed": round(r["p_destroyed"], 4),
                 "fire_zone": bool(r.get("gsi_fire")), "escalated": r["fid"] in self.escalations}
                for r in found[:limit]
            ],
        }

    def retrieve_precedents(self, fid: int, k: int = 5) -> dict:
        problem = self._unknown(fid)
        if problem:
            return problem
        target = self.records[fid]
        x0, y0 = self._metric[fid]
        same = [
            r for r in self.records.values()
            if r["fid"] != fid and r.get("reference_label") is not None
            and bool(r.get("gsi_fire")) == bool(target.get("gsi_fire"))
        ]
        near = sorted(same, key=lambda r: (math.dist((x0, y0), self._metric[r["fid"]]), r["fid"]))[:k]
        return {
            "fid": fid,
            "fire_zone": bool(target.get("gsi_fire")),
            "precedents": [
                {"fid": r["fid"], "distance_m": round(math.dist((x0, y0), self._metric[r["fid"]]), 1),
                 "reference_label": r["reference_label"]}
                for r in near
            ],
            "note": "reference labels are the dataset's image interpretation, not the model's predictions",
        }

    def write_report(self, fid: int, audience: str) -> dict:
        problem = self._unknown(fid)
        if problem:
            return problem
        if self.complete is None:
            return {"error": "reports cannot be written in this session"}
        out = report(self.records[fid], audience, self.complete)
        checks = grade(self.records[fid], audience, out["user"], out["answer"])
        self.reports.append(out | {"fid": fid, "checks": checks})
        failed = [name for name, passed in checks.items() if not passed]
        if failed:  # a report that fails its own checks needs a human
            self.escalations.setdefault(fid, []).append(f"its {audience} report failed: {', '.join(failed)}")
        return {"fid": fid, "audience": audience, "answer": out["answer"], "failed_checks": failed,
                "escalated": fid in self.escalations}

    def escalate_to_human(self, fids: list[int], reason: str) -> dict:
        if self.assessment is None:
            return {"error": "no area has been assessed yet; call assess_area first"}
        if not reason.strip():
            return {"error": "a reason is required"}
        unknown = [f for f in fids if f not in self.records and f not in self.not_assessed]
        if unknown:
            return {"error": f"not in the assessed area: {unknown}"}
        added = [f for f in dict.fromkeys(fids) if f not in self.escalations]
        for f in dict.fromkeys(fids):
            self.escalations.setdefault(f, []).append(reason.strip())
        return {"added": len(added), "escalated": len(self.escalations)}

    # -- helpers ---------------------------------------------------------------

    def _unknown(self, fid: int) -> dict | None:
        if self.assessment is None:
            return {"error": "no area has been assessed yet; call assess_area first"}
        if fid in self.not_assessed:
            return {"error": f"building {fid} was not assessed: {self.not_assessed[fid]}"}
        if fid not in self.records:
            return {"error": f"no building with fid {fid} in the assessed area"}
        return None


def _rules_met(record: dict) -> list[str]:
    met = []
    if LOW_CONFIDENCE[0] <= record["p_destroyed"] <= LOW_CONFIDENCE[1]:
        met.append("low_confidence")
    if record.get("reference_label") is not None and record["reference_label"] != record["predicted"]:
        met.append("label_disagreement")
    if record.get("conf") == "single":
        met.append("single_source")
    return met


def _metric_points(records: list[dict]) -> dict[int, tuple[float, float]]:
    if not records:
        return {}
    xs, ys = reproject_points("EPSG:4326", METRIC_CRS, [r["centroid_lon"] for r in records],
                              [r["centroid_lat"] for r in records])
    return {r["fid"]: (float(x), float(y)) for r, x, y in zip(records, xs, ys)}


def _check(args, schema: dict) -> str | None:
    """Check arguments against a tool's schema: known names only, required
    ones present, each of its type, choice and range. No expression is ever
    evaluated."""
    if not isinstance(args, dict):
        return "the arguments must be a JSON object"
    properties = schema["properties"]
    unknown = sorted(set(args) - set(properties))
    if unknown:
        return f"unknown argument(s) {unknown}; allowed: {sorted(properties)}"
    missing = [name for name in schema.get("required", []) if name not in args]
    if missing:
        return f"missing argument(s) {missing}"
    for name, value in args.items():
        problem = _check_value(name, value, properties[name])
        if problem:
            return problem
    return None


def _check_value(name: str, value, spec: dict) -> str | None:
    kind = spec["type"]
    if kind == "integer" and not (isinstance(value, int) and not isinstance(value, bool)):
        return f"{name} must be an integer"
    if kind == "number" and not (isinstance(value, (int, float)) and not isinstance(value, bool)
                                 and np.isfinite(value)):
        return f"{name} must be a number"
    if kind == "boolean" and not isinstance(value, bool):
        return f"{name} must be true or false"
    if kind == "string" and not isinstance(value, str):
        return f"{name} must be a string"
    if "enum" in spec and value not in spec["enum"]:
        return f"{name} must be one of {spec['enum']}"
    if "minimum" in spec and value < spec["minimum"]:
        return f"{name} must be at least {spec['minimum']}"
    if "maximum" in spec and value > spec["maximum"]:
        return f"{name} must be at most {spec['maximum']}"
    if "maxLength" in spec and len(value) > spec["maxLength"]:
        return f"{name} must be at most {spec['maxLength']} characters"
    if kind == "array":
        if not isinstance(value, list):
            return f"{name} must be a list"
        if not spec["minItems"] <= len(value) <= spec["maxItems"]:
            return f"{name} must have {spec['minItems']} to {spec['maxItems']} items"
        for item in value:
            problem = _check_value(f"each item of {name}", item, spec["items"])
            if problem:
                return problem
    return None
