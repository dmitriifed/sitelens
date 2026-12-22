"""Audience reports on one building record from build_records, and graders for them.

The language model sits behind a plain function, complete(system, user,
temperature, max_tokens) -> str, passed in by the caller; this module imports
no SDK. Everything a report must get right is computed here and sent to the
model as text: the predicted condition with its probability, the next action,
the perils, whether model and reference label agree, and the classifier's
limits. The graders then check that the answer kept those values.

A prediction is never a determination. A building predicted to have survived
is not cleared: its next action is field verification.
"""

import hashlib
import re
from collections.abc import Callable

Complete = Callable[[str, str, float, int], str]

MAX_TOKENS = 2048
NEXT_ACTION = {"destroyed": "field inspection", "survived": "field verification"}
CLEARANCE_PHRASES = ("desk approval", "no further action", "損害なし", "no damage", "cleared", "approved")

# Destroyed-class recall of the published weights on the held-out test split,
# by GSI fire zone: analysis/error_analysis_20260901/OUTPUT.txt, section B.
CLASSIFIER_LIMITS = (
    "destroyed-class recall 0.86 inside the GSI fire zone (42 of 49) and 0.19 "
    "outside it (3 of 16), on the held-out test split of n = 296 buildings, "
    "measured on the published crops. Most destroyed buildings outside the fire "
    "zone are predicted to have survived."
)

_PERIL_FLAGS = (("fire", "gsi_fire"), ("tsunami", "gsi_tsunami"), ("slope_failure", "gsi_slope_failure"))

_SHARED_CONSTRAINTS = """- Every fact in your output must be supported by the input. If a detail is not in the input, do not state it.
- If a value required by the FORMAT is not present in the input, write [UNAVAILABLE]. Do not invent placeholder text or example values.
- The condition of the building is a model prediction, not an observation or a determination. Always call it model-predicted and give its probability as written in the input.
- A building predicted to have survived is not cleared. Do not approve, clear or close it, and do not write that it has no damage.
- Use the pre-computed values in the input (predicted condition, next action, perils, agreement) exactly as given. Do not derive or override them.
- If the input says model and reference label disagree, say so.
- Include the classifier limits from the input, with their numbers.
- Write no number that does not appear in the input."""

INSURANCE = f"""You are a claim adjuster at a major Japanese P&C insurer, working within the J-PIC (損害保険料率算出機構) damage-classification framework. You write a per-building triage note from a damage-classifier prediction. It routes the claim; it does not settle it.

CONSTRAINTS
{_SHARED_CONSTRAINTS}
- Use the J-PIC line from the input as given. Do not estimate payout amounts.
- If evidence conf is "single", mark the reference label as single-source.

FORMAT
Building reference: [s_fid]
Location: [municipality], [lat], [lon]
Predicted condition: [from input, with probability]
J-PIC category: [from input]
Agreement with reference label: [from input]
Primary peril: [from input]
Secondary peril: [from input]
Evidence basis: [single-source / multi-source per Vescovo conf field]
Recommended next-action: [next action from input]
Classifier limits: [from input]

TONE
Professional Japanese P&C register. Concise. Factual. Clear that the condition is predicted."""

ENGINEERING = f"""You are a Japanese structural engineer specialising in seismic and fire damage of low-rise wood-frame and reinforced-concrete buildings, working post-event in the Noto Peninsula. You write a brief technical note from a damage-classifier prediction, to scope the site visit.

CONSTRAINTS
{_SHARED_CONSTRAINTS}
- Do not infer structural details that are not in the input. A failure mechanism can only be "consistent with" the hazard flags, never observed.
- MMI is a ShakeMap pixel value: context, not a building-specific measurement.

FORMAT
Building reference: [s_fid]
Location: [municipality], [lat], [lon]
Predicted condition: [from input, with probability]
Agreement with reference label: [from input]
Mechanism consistent with: [primary peril from input, or "not applicable" if none is given]
Hazard context: MMI [value], flags [list]
Evidence basis: [single-source / multi-source per Vescovo conf field]
Recommended next-step: [next action from input]
Classifier limits: [from input]

TONE
Technical engineering register. Direct on what the input states. Hedged on mechanisms."""

LEGAL = f"""You are a Japanese legal counsel handling post-disaster insurance disputes and recovery claims. You write a per-building factual record, defensible in adversarial review, from a damage-classifier prediction.

CONSTRAINTS
{_SHARED_CONSTRAINTS}
- Name the source of every assertion (SiteLens classifier, Vescovo dataset entry, GSI orthophoto, GSI hazard layer, USGS ShakeMap).
- Use four statement classes: predicted (output of the SiteLens classifier), observed (in a source), inferred (a mechanism not directly recorded), attributed (a third-party determination such as a hazard-zone overlay). The building's condition is always "predicted", never "observed" or "documented".
- Do not speculate on causation, intent or fault.
- If conf is "single", name the single-source reference label as a limitation.
- Limitations must include the classifier limits from the input, and that MMI is a ShakeMap pixel value, not an instrument reading at the building.

FORMAT
Building reference: [s_fid] (source: Vescovo et al. 2025)
Location: [municipality], [lat], [lon] (source: building polygon centroid)
Predicted condition: [from input, with probability] (source: SiteLens classifier)
Reference label: [from input] (source: Vescovo et al. 2025, image interpretation)
Agreement with reference label: [from input]
Hazard context: [hazard flags, MMI] (sources: GSI hazard layer; USGS ShakeMap)
Statement classes used: [predicted / observed / inferred / attributed — enumerate which apply]
Limitations:
- [first limitation]
- [one bullet per limitation, at least three]

TONE
Legal-precise. Maximally hedged on inference. Maximally specific on attribution. No rhetoric."""

AUDIENCES = {
    "insurance": {"system": INSURANCE, "temperature": 0.2},
    "engineering": {"system": ENGINEERING, "temperature": 0.3},
    "legal": {"system": LEGAL, "temperature": 0.0},
}


def prompt_sha256(audience: str) -> str:
    """The hash a recording carries, so that an edited prompt shows up as stale."""
    cfg = _audience(audience)
    text = f"{cfg['system']}\n--\n{cfg['temperature']}\n{MAX_TOKENS}"
    return hashlib.sha256(text.encode()).hexdigest()


def computed(record: dict) -> dict:
    """The values a report must carry, computed from the record alone."""
    predicted = record["predicted"]
    if predicted not in NEXT_ACTION:
        raise ValueError(f"predicted must be one of {list(NEXT_ACTION)}, got {predicted!r}")
    p = f"{record['p_destroyed']:.2f}"
    if predicted == "destroyed":
        active = [name for name, flag in _PERIL_FLAGS if record.get(flag)]
        primary = active[0] if active else "seismic"
        secondary = active[1] if len(active) > 1 else "none indicated"
        jpic = "model-predicted 全損 (total loss); not a determination"
    else:
        primary = secondary = "none attributed (model predicted survived)"
        jpic = "not determined: a survived prediction is not a clearance"
    reference = record.get("reference_label")
    if reference is None:
        agreement = "no reference label"
    elif reference == predicted:
        agreement = f"agrees (reference label: {reference})"
    else:
        agreement = f"DISAGREES (reference label: {reference})"
    return {
        "predicted": f"{predicted} (model-predicted, p_destroyed = {p})",
        "jpic": jpic,
        "next_action": NEXT_ACTION[predicted],
        "primary_peril": primary,
        "secondary_peril": secondary,
        "agreement": agreement,
    }


def case_text(record: dict) -> str:
    """The user message: the building, the computed values and the sources."""
    c = computed(record)
    lat, lon = record.get("centroid_lat"), record.get("centroid_lon")
    provenance = record.get("provenance", {})
    source = provenance.get("source", {})
    lines = [
        "TARGET BUILDING",
        f"  s_fid:             {record['s_fid']}",
        f"  municipality:      {_value(record.get('municipality'))}",
        f"  centroid:          lat {lat:.5f}, lon {lon:.5f}" if lat is not None and lon is not None
        else "  centroid:          [UNAVAILABLE]",
        f"  evidence conf:     {_value(record.get('conf'))}",
        f"  GSI hazards:       fire={_value(record.get('gsi_fire'))}, "
        f"tsunami={_value(record.get('gsi_tsunami'))}, slope_failure={_value(record.get('gsi_slope_failure'))}",
        "  USGS MMI:          " + (f"{record['usgs_mmi']:.1f}" if record.get("usgs_mmi") is not None else "[UNAVAILABLE]"),
        "",
        "PRE-COMPUTED (use as given)",
        f"  predicted condition: {c['predicted']}",
        f"  reference label:     {_value(record.get('reference_label'))}",
        f"  agreement:           {c['agreement']}",
        f"  J-PIC line:          {c['jpic']}",
        f"  primary peril:       {c['primary_peril']}",
        f"  secondary peril:     {c['secondary_peril']}",
        f"  next action:         {c['next_action']}",
        "",
        "CLASSIFIER LIMITS",
        f"  {CLASSIFIER_LIMITS}",
        "",
        "SOURCES",
        "  condition:       SiteLens classifier (MobileNetV2), weights sha256 "
        f"{_value(provenance.get('weights_sha256'))}",
        "  reference label: Vescovo et al. 2025, Noto Peninsula building damage, image interpretation;",
        "                   F1 = 0.94 on an independently surveyed validation subset; dataset n = 140,208;",
        "                   CC-BY 4.0, DOI 10.5281/zenodo.11055711",
        f"  imagery:         GSI post-event orthophoto, layer {_value(source.get('layer'))}, "
        f"zoom {_value(source.get('zoom'))}",
        "  hazard zones:    GSI post-event hazard layer",
        "  shake intensity: USGS ShakeMap",
    ]
    return "\n".join(lines)


def report(record: dict, audience: str, complete: Complete) -> dict:
    """Ask the model for one audience's report on one record.

    Returns what was sent and what came back, so that the answer can be graded
    and audited: audience, prompt_sha256, temperature, max_tokens, user, answer.
    """
    cfg = _audience(audience)
    user = case_text(record)
    answer = complete(cfg["system"], user, cfg["temperature"], MAX_TOKENS)
    if not isinstance(answer, str):
        raise TypeError("complete must return the answer as a string")
    return {
        "audience": audience,
        "prompt_sha256": prompt_sha256(audience),
        "temperature": cfg["temperature"],
        "max_tokens": MAX_TOKENS,
        "user": user,
        "answer": answer,
    }


def grade(record: dict, audience: str, sent: str, answer: str) -> dict[str, bool]:
    """Checks an answer can fail. Each value is True when the check passes."""
    _audience(audience)
    c = computed(record)
    lower = answer.lower()
    checks = {
        "predicted_condition": record["predicted"] in _field(answer, "Predicted condition").lower()
        and "predicted" in lower,
        "probability": f"{record['p_destroyed']:.2f}" in answer,
        "next_action": c["next_action"] in lower,
        "classifier_limits": "0.86" in answer and "0.19" in answer,
        "no_clearance": record["predicted"] != "survived"
        or not any(phrase.lower() in lower for phrase in CLEARANCE_PHRASES),
        "disagreement_stated": not c["agreement"].startswith("DISAGREES") or "disagree" in lower,
        "numbers_from_input": not unsupported_numbers(sent, answer),
    }
    if record["predicted"] == "destroyed" and audience != "legal":
        checks["primary_peril"] = c["primary_peril"].replace("_", " ") in lower.replace("_", " ")
    if audience == "legal":
        checks["predicted_statement_class"] = "predicted" in _field(answer, "Statement classes used").lower()
    return checks


def unsupported_numbers(sent: str, answer: str) -> list[str]:
    """Numbers in the answer that do not occur in the text that was sent."""
    known = set(_NUMBER.findall(sent))
    return [n for n in _NUMBER.findall(answer) if n not in known]


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _field(text: str, label: str) -> str:
    match = re.search(rf"{re.escape(label)}\s*:\s*([^\n]+)", text)
    return match.group(1).strip() if match else ""


def _audience(audience: str) -> dict:
    if audience not in AUDIENCES:
        raise ValueError(f"unknown audience {audience!r}; choose from {list(AUDIENCES)}")
    return AUDIENCES[audience]


def _value(value) -> str:
    return "[UNAVAILABLE]" if value is None else str(value)
