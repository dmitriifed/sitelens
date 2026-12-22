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


def good_answer(r, audience):
    """An answer that keeps every pre-computed value, built from the sent text."""
    c = computed(r)
    lines = [
        f"Building reference: {r['s_fid']}",
        f"Predicted condition: {c['predicted']}",
        f"Agreement with reference label: {c['agreement'].lower()}",
        f"Primary peril: {c['primary_peril']}",
        f"Recommended next-action: {c['next_action']}",
        "Classifier limits: recall 0.86 inside the fire zone and 0.19 outside it, n = 296.",
    ]
    if audience == "legal":
        lines.append("Statement classes used: predicted, attributed")
    return "\n".join(lines)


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


@pytest.mark.parametrize("audience", list(AUDIENCES))
@pytest.mark.parametrize("cell", [("destroyed", "destroyed"), ("survived", "destroyed"), ("destroyed", "survived"), ("survived", "survived")])
def test_an_answer_that_keeps_the_computed_values_passes(audience, cell):
    r = record(*cell, p=0.62 if cell[0] == "destroyed" else 0.31)
    sent = case_text(r)
    assert all(grade(r, audience, sent, good_answer(r, audience)).values())


@pytest.mark.parametrize(
    "change, failing",
    [
        (lambda a: a + "\nRecommended: desk approval.", "no_clearance"),
        (lambda a: a + "\n損害なし", "no_clearance"),
        (lambda a: a.replace("disagrees", "matches"), "disagreement_stated"),
        (lambda a: a + "\nEstimated repair cost 4.5 million yen.", "numbers_from_input"),
        (lambda a: a.replace("0.19", "low"), "classifier_limits"),
        (lambda a: a.replace("field verification", "review"), "next_action"),
        (lambda a: a.replace("0.31", "0.3"), "probability"),
    ],
)
def test_graders_fail_on_a_bad_survived_answer(change, failing):
    r = record("survived", "destroyed", p=0.31)
    result = grade(r, "insurance", case_text(r), change(good_answer(r, "insurance")))
    assert result[failing] is False


def test_graders_fail_on_a_wrong_peril_or_a_legal_condition_called_documented():
    r = record()
    sent = case_text(r)
    assert grade(r, "engineering", sent, good_answer(r, "engineering").replace("fire", "seismic"))["primary_peril"] is False
    legal = good_answer(r, "legal").replace("Statement classes used: predicted, attributed", "Statement classes used: observed")
    assert grade(r, "legal", sent, legal)["predicted_statement_class"] is False


def test_unsupported_numbers_lists_only_numbers_not_sent():
    assert unsupported_numbers("MMI 6.8, n = 296", "MMI 6.8 at 296 sites, 3 floors") == ["3"]
