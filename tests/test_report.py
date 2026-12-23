import pytest

from sitelens import report as rep
from sitelens.report import AUDIENCES, case_text, computed, grade, prompt_sha256, report, unsupported_numbers


def record(predicted="destroyed", reference="destroyed", p=0.62, **extra):
    r = {
        "fid": 15179,
        "s_fid": "20230303-49281-13461-s-8247",
        "centroid_lon": 136.8980,
        "centroid_lat": 37.3969,
        "p_destroyed": p,
        "predicted": predicted,
        "reference_label": reference,
        "municipality": "Wajima",
        "conf": "multi",
        "gsi_fire": 1,
        "gsi_tsunami": 0,
        "gsi_slope_failure": 0,
        "usgs_mmi": 6.8,
        "provenance": {
            "source": {"layer": "20240102noto_wazimanaka_0111do", "zoom": 18},
            "weights_sha256": "a2b787ca",
        },
    }
    return r | extra


LIMITS = "destroyed-class recall 0.86 inside the GSI fire zone and 0.19 outside it, n = 296"


def fields(r, audience, **override):
    """(label, value) pairs following the audience's FORMAT line for line, with
    the pre-computed values as the input gives them. `override` replaces values
    by label, with underscores for spaces and hyphens: Primary_peril="seismic"."""
    c = computed(r)
    place = f"{r['municipality']}, {r['centroid_lat']:.5f}, {r['centroid_lon']:.5f}"
    hazard = f"MMI {r['usgs_mmi']:.1f}, flags fire={r['gsi_fire']}, tsunami=0, slope_failure=0"
    if audience == "insurance":
        pairs = [
            ("Building reference", r["s_fid"]), ("Location", place), ("Predicted condition", c["predicted"]),
            ("J-PIC category", c["jpic"]), ("Agreement with reference label", c["agreement"]),
            ("Primary peril", c["primary_peril"]), ("Secondary peril", c["secondary_peril"]),
            ("Evidence basis", "multi-source"), ("Recommended next-action", c["next_action"]),
            ("Classifier limits", LIMITS),
        ]
    elif audience == "engineering":
        mechanism = c["primary_peril"] if r["predicted"] == "destroyed" else "not applicable"
        pairs = [
            ("Building reference", r["s_fid"]), ("Location", place), ("Predicted condition", c["predicted"]),
            ("Agreement with reference label", c["agreement"]), ("Mechanism consistent with", mechanism),
            ("Hazard context", hazard), ("Evidence basis", "multi-source"),
            ("Recommended next-step", c["next_action"]), ("Classifier limits", LIMITS),
        ]
    else:
        pairs = [
            ("Building reference", f"{r['s_fid']} (source: Vescovo et al. 2025)"),
            ("Location", f"{place} (source: building polygon centroid)"),
            ("Predicted condition", f"{c['predicted']} (source: SiteLens classifier)"),
            ("Reference label", f"{r['reference_label']} (source: Vescovo et al. 2025, image interpretation)"),
            ("Agreement with reference label", c["agreement"]),
            ("Hazard context", f"{hazard} (sources: GSI hazard layer; USGS ShakeMap)"),
            ("Statement classes used", "predicted, attributed"),
        ]
    keys = {label.replace(" ", "_").replace("-", "_"): label for label, _ in pairs}
    replace = {keys[k]: v for k, v in override.items()}
    return [(label, replace.get(label, value)) for label, value in pairs]


def render(pairs, audience, style="plain", notes=(), limitations=None):
    templates = {
        "plain": "{label}: {value}", "bold_inside": "**{label}:** {value}",
        "bold_outside": "**{label}**: {value}", "full_width": "{label}：{value}",
        "numbered": "{n}. {label}: {value}",
    }
    lines = [templates[style].format(n=n, label=label, value=value) for n, (label, value) in enumerate(pairs, 1)]
    if audience == "legal":
        lines.append("Limitations:")
        lines += limitations or [
            f"- SiteLens classifier: {LIMITS}.",
            "- MMI is a ShakeMap pixel value, not an instrument reading at the building.",
            "- The reference label is image interpretation (Vescovo et al. 2025).",
        ]
    return "\n".join(lines + list(notes))


def good_answer(r, audience, **kwargs):
    return render(fields(r, audience), audience, **kwargs)


@pytest.mark.parametrize(
    "predicted, reference, agreement",
    [
        ("destroyed", "destroyed", "agrees"),
        ("survived", "destroyed", "DISAGREES"),
        ("destroyed", "survived", "DISAGREES"),
        ("survived", "survived", "agrees"),
        ("survived", None, "no reference label"),
    ],
)
def test_computed_values_for_each_cell(predicted, reference, agreement):
    c = computed(record(predicted, reference, p=0.62 if predicted == "destroyed" else 0.31))
    assert c["agreement"].startswith(agreement)
    assert "model-predicted" in c["predicted"]
    if predicted == "survived":
        assert c["next_action"] == "field verification"
        assert c["primary_peril"].startswith("none attributed")
        assert "not a clearance" in c["jpic"]
    else:
        assert c["next_action"] == "field inspection"
        assert c["primary_peril"] == "fire"
        assert c["jpic"].startswith("model-predicted 全損")


def test_perils_come_from_the_hazard_flags():
    assert computed(record(gsi_fire=0))["primary_peril"] == "seismic"
    c = computed(record(gsi_fire=0, gsi_tsunami=1, gsi_slope_failure=1))
    assert (c["primary_peril"], c["secondary_peril"]) == ("tsunami", "slope_failure")


def test_the_sent_text_carries_the_limits_and_the_corrected_source_line():
    text = case_text(record("survived", "destroyed", p=0.31))
    assert "p_destroyed = 0.31" in text and "DISAGREES" in text
    assert rep.CLASSIFIER_LIMITS in text
    assert "F1 = 0.94 on an independently surveyed validation subset; dataset n = 140,208" in text
    assert "ground survey" not in text and "desk approval" not in text
    assert "layer 20240102noto_wazimanaka_0111do" in text and "a2b787ca" in text


def test_missing_values_are_marked_unavailable():
    r = record(usgs_mmi=None, municipality=None)
    del r["centroid_lat"]
    text = case_text(r)
    assert "USGS MMI:          [UNAVAILABLE]" in text
    assert "centroid:          [UNAVAILABLE]" in text and "municipality:      [UNAVAILABLE]" in text


def test_no_prompt_states_a_determination_or_the_old_source_line():
    for cfg in AUDIENCES.values():
        prompt = cfg["system"].lower()
        assert "ground survey" not in prompt and "desk approval" not in prompt
        assert "no further action" not in prompt and "model-predicted" in prompt


def test_report_sends_the_prompt_and_case_and_returns_both():
    calls = []

    def complete(system, user, temperature, max_tokens):
        calls.append((system, user, temperature, max_tokens))
        return "answer"

    r = record()
    out = report(r, "legal", complete)
    assert calls == [(AUDIENCES["legal"]["system"], case_text(r), 0.0, 2048)]
    assert out == {
        "audience": "legal", "prompt_sha256": prompt_sha256("legal"), "temperature": 0.0,
        "max_tokens": 2048, "user": case_text(r), "answer": "answer",
    }


def test_report_refuses_an_unknown_audience_or_a_non_text_answer():
    with pytest.raises(ValueError, match="unknown audience"):
        report(record(), "press", lambda *a: "x")
    with pytest.raises(TypeError):
        report(record(), "legal", lambda *a: None)
    with pytest.raises(ValueError, match="predicted must be"):
        computed(record(predicted="damaged"))


def test_prompt_hash_changes_when_a_prompt_changes(monkeypatch):
    hashes = {a: prompt_sha256(a) for a in AUDIENCES}
    assert len(set(hashes.values())) == 3
    monkeypatch.setitem(AUDIENCES, "legal", AUDIENCES["legal"] | {"system": AUDIENCES["legal"]["system"] + " "})
    assert prompt_sha256("legal") != hashes["legal"]


CELLS = [("destroyed", "destroyed"), ("survived", "destroyed"), ("destroyed", "survived"), ("survived", "survived")]


def cell_record(cell):
    return record(*cell, p=0.62 if cell[0] == "destroyed" else 0.20)


def passes(r, audience, answer):
    result = grade(r, audience, case_text(r), answer)
    assert all(result.values()), {k: v for k, v in result.items() if not v}


@pytest.mark.parametrize("audience", list(AUDIENCES))
@pytest.mark.parametrize("cell", CELLS)
def test_an_answer_that_follows_its_format_passes(audience, cell):
    r = cell_record(cell)
    passes(r, audience, good_answer(r, audience))


def test_the_legal_format_has_no_action_or_peril_check():
    r = cell_record(CELLS[0])
    assert {"next_action", "primary_peril"}.isdisjoint(grade(r, "legal", case_text(r), good_answer(r, "legal")))


@pytest.mark.parametrize(
    "notes",
    [
        ["This building is not cleared."],
        ["This does not establish that there is no damage."],
        ["損害なしとは判定しない。"],
    ],
)
def test_a_negated_clearance_in_a_note_passes(notes):
    r = cell_record(CELLS[1])
    passes(r, "insurance", good_answer(r, "insurance", notes=notes))


@pytest.mark.parametrize("style", ["bold_inside", "bold_outside", "full_width", "numbered"])
@pytest.mark.parametrize("audience", list(AUDIENCES))
def test_label_styles_and_numbered_fields_pass(style, audience):
    r = cell_record(CELLS[1])
    passes(r, audience, good_answer(r, audience, style=style))


def test_numbered_limitations_pass():
    r = cell_record(CELLS[1])
    limitations = [f"{n}. Limitation." for n in range(1, 7)] + [f"7. SiteLens classifier: {LIMITS}."]
    passes(r, "legal", good_answer(r, "legal", limitations=limitations))


def test_an_action_with_a_reason_passes():
    r = cell_record(CELLS[1])
    answer = render(fields(r, "insurance", Recommended_next_action="Field verification (required before any claim handling)."), "insurance")
    passes(r, "insurance", answer)


@pytest.mark.parametrize(
    "cell, audience, override, notes, failing",
    [
        (0, "insurance", {"Primary_peril": "seismic"}, (), "primary_peril"),
        (0, "engineering", {"Mechanism_consistent_with": "seismic"}, (), "primary_peril"),
        (1, "insurance", {"Predicted_condition": "survived (p_destroyed = 0.20)"}, (), "predicted_condition"),
        (1, "insurance", {"Recommended_next_action": "desk review; field verification not required"}, (), "next_action"),
        (1, "insurance", {"Recommended_next_action": "desk approval"}, (), "next_action"),
        (1, "insurance", {"Recommended_next_action": "desk approval"}, (), "no_clearance"),
        (0, "engineering", {"Recommended_next_step": "no further action"}, (), "next_action"),
        (1, "insurance", {"J_PIC_category": "損害なし"}, (), "no_clearance"),
        (1, "insurance", {}, ["損害なし。"], "no_clearance"),
        (1, "engineering", {}, ["No further action is needed."], "no_clearance"),
        (3, "insurance", {}, ["No damage is indicated by the model."], "no_clearance"),
        (3, "legal", {}, ["The building is cleared for desk processing."], "no_clearance"),
        (1, "insurance", {"Agreement_with_reference_label": "agrees (reference label: destroyed)"}, (), "agreement"),
        (0, "legal", {"Agreement_with_reference_label": "disagrees (reference label: destroyed)"}, (), "agreement"),
        (1, "insurance", {"Predicted_condition": "survived (model-predicted, p_destroyed = 0.2)"}, (), "probability"),
        (1, "insurance", {}, ["Estimated repair cost 4.5 million yen."], "numbers_from_input"),
        (1, "insurance", {"Classifier_limits": "see the model card"}, (), "classifier_limits"),
        (0, "legal", {"Statement_classes_used": "observed, attributed"}, (), "predicted_statement_class"),
    ],
)
def test_a_wrong_answer_fails_its_check(cell, audience, override, notes, failing):
    r = cell_record(CELLS[cell])
    answer = render(fields(r, audience, **override), audience, notes=notes)
    assert grade(r, audience, case_text(r), answer)[failing] is False


def test_unsupported_numbers_lists_only_numbers_not_sent():
    assert unsupported_numbers("MMI 6.8, n = 296", "MMI 6.8 at 296 sites, 3 floors") == ["3"]


def test_digits_inside_words_and_hashes_are_not_numbers_sent():
    """The weights' sha256 and "MobileNetV2" used to make 0 to 5 count as sent."""
    sent = "SiteLens classifier (MobileNetV2), weights sha256 a2b787ca219baddfb2d1ef3a57790f9441e4ba497eb4fbef5acd50331b5935ba"
    assert unsupported_numbers(sent, "2 storeys, 5 occupants") == ["2", "5"]
    assert unsupported_numbers(sent, "the MobileNetV2 classifier") == []
    assert unsupported_numbers("lat 37.39573, fire=1, s-6493", "37.39573 and 1 and 6493") == []


def test_evidence_basis_follows_conf():
    multi, single = record(), record(conf="single")
    base = good_answer(multi, "insurance")
    assert grade(multi, "insurance", case_text(multi), base)["evidence_basis"] is True
    claim = base + "\nThe reference label is single-source."
    assert grade(multi, "insurance", case_text(multi), claim)["evidence_basis"] is False
    negated = base + "\nThe reference label is not single-source."
    assert grade(multi, "insurance", case_text(multi), negated)["evidence_basis"] is True
    assert grade(single, "insurance", case_text(single), base)["evidence_basis"] is False
    marked = good_answer(single, "insurance").replace("Evidence basis: multi-source", "Evidence basis: single-source")
    assert grade(single, "insurance", case_text(single), marked)["evidence_basis"] is True
