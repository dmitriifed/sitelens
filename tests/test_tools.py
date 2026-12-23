import json
from pathlib import Path

import geopandas as gpd
import mercantile
import pytest
import torch

from sitelens import tiles as tiles_module
from sitelens.classify import build_model
from sitelens.report import CLASSIFIER_LIMITS
from sitelens.tools import MAX_LIST, RULES, TOOLS, Toolbox

FIXTURES = Path(__file__).parent / "fixtures"


def rec(fid, p, predicted, reference, *, fire=0, conf="multi", lat=37.395, lon=136.900):
    return {"fid": fid, "s_fid": f"s-{fid}", "name": f"bldg_{fid:06d}.png", "p_destroyed": p, "predicted": predicted,
            "reference_label": reference, "reference_damage_val": {"survived": 0, "destroyed": 1}.get(reference),
            "conf": conf, "gsi_fire": fire, "gsi_tsunami": 0, "gsi_slope_failure": 0, "usgs_mmi": 8.4,
            "municipality": "Wajima", "centroid_lat": lat, "centroid_lon": lon,
            "window": {"col_off": 0.0, "row_off": 0.0, "width": 10.0, "height": 10.0},
            "provenance": {"source": {"layer": "x", "zoom": 18}, "weights_sha256": "ab" * 32}}


RECORDS = [
    rec(1, 0.95, "destroyed", "destroyed", fire=1, lat=37.3950),
    rec(2, 0.50, "destroyed", "destroyed", fire=1, lat=37.3951),            # low confidence
    rec(3, 0.10, "survived", "destroyed", lat=37.3960),                      # label disagreement
    rec(4, 0.05, "survived", "survived", conf="single", lat=37.3961),        # single source
    rec(5, 0.30, "survived", "survived", lat=37.3970),
    rec(6, 0.45, "survived", "destroyed", lat=37.3980),                      # band and disagreement
    rec(7, 0.80, "destroyed", "destroyed", fire=1, lat=37.3990),
]
SKIPPED = [{"fid": 90, "reason": "edge_fill"}, {"fid": 91, "reason": "obstructed"}, {"fid": 92, "reason": "edge_fill"}]
RESULT = {"records": RECORDS, "skipped": SKIPPED, "bounds": [136.89, 37.39, 136.91, 37.40], "crs": "EPSG:3857",
          "source": {"layer": "x", "zoom": 18}, "pivot": {"used": 86, "own": 86}}


@pytest.fixture
def box():
    toolbox = Toolbox(footprints="unused.gpkg", weights=object())
    toolbox.load(json.loads(json.dumps(RESULT)))
    return toolbox


def call(toolbox, name, **args):
    return toolbox.call(name, json.dumps(args))


def test_six_tools_each_with_a_closed_schema():
    names = [t["function"]["name"] for t in TOOLS]
    assert names == ["assess_area", "get_building", "list_buildings", "retrieve_precedents", "write_report",
                     "escalate_to_human"]
    assert all(t["function"]["parameters"]["additionalProperties"] is False for t in TOOLS)


def test_the_summary_gives_counts_escalations_not_assessed_and_limits(box):
    summary = box.summary()
    assert summary["scored"] == 7 and summary["predicted"] == {"destroyed": 3, "survived": 4}
    assert summary["not_assessed"] == {"count": 3, "by_reason": {"edge_fill": 2, "obstructed": 1}}
    assert summary["escalated"] == {"count": 4, "by_rule": {"low_confidence": 2, "label_disagreement": 2,
                                                            "single_source": 1}}
    assert summary["classifier_limits"] == CLASSIFIER_LIMITS
    # No agreement rate over the area: most published buildings were training crops.
    assert set(summary) == {"bounds", "scored", "predicted", "not_assessed", "escalated", "classifier_limits"}


def test_escalation_rules_are_applied_in_code(box):
    assert sorted(box.escalations) == [2, 3, 4, 6]
    assert box.escalations[6] == [RULES["low_confidence"], RULES["label_disagreement"]]
    assert box.escalations[4] == [RULES["single_source"]]


def test_no_reference_label_means_no_disagreement_rule():
    toolbox = Toolbox(footprints="unused.gpkg", weights=object())
    toolbox.load(RESULT | {"records": [rec(8, 0.10, "survived", None)], "skipped": []})
    assert toolbox.escalations == {}


def test_the_model_may_add_escalations_and_never_remove_them(box):
    assert call(box, "escalate_to_human", fids=[5, 90], reason="inspector asked") == {"added": 2, "escalated": 6}
    assert call(box, "escalate_to_human", fids=[2], reason="second look") == {"added": 0, "escalated": 6}
    assert box.escalations[2] == [RULES["low_confidence"], "second look"]
    assert not any("remove" in t["function"]["name"] or "clear" in t["function"]["name"] for t in TOOLS)
    assert "error" in call(box, "escalate_to_human", fids=[999], reason="x")
    assert "error" in call(box, "escalate_to_human", fids=[5], reason="  ")


def test_get_building_gives_the_record_without_its_provenance(box):
    building = call(box, "get_building", fid=6)
    assert building["predicted"] == "survived" and building["reference_label"] == "destroyed"
    assert "provenance" not in building and "window" not in building
    assert building["escalated"] == [RULES["low_confidence"], RULES["label_disagreement"]]
    assert call(box, "get_building", fid=91) == {"error": "building 91 was not assessed: obstructed"}
    assert call(box, "get_building", fid=999) == {"error": "no building with fid 999 in the assessed area"}


def test_list_buildings_filters_orders_and_counts(box):
    out = call(box, "list_buildings", predicted="destroyed", fire_zone=True)
    assert out["matched"] == 3 and [b["fid"] for b in out["buildings"]] == [1, 7, 2]
    assert out["buildings"][0] == {"fid": 1, "predicted": "destroyed", "p_destroyed": 0.95, "fire_zone": True,
                                   "escalated": False}
    out = call(box, "list_buildings", escalated=True, order="fid", limit=2)
    assert (out["matched"], out["returned"], [b["fid"] for b in out["buildings"]]) == (4, 2, [2, 3])
    out = call(box, "list_buildings", p_from=0.4, p_to=0.6, order="p_destroyed_asc")
    assert [b["fid"] for b in out["buildings"]] == [6, 2]
    assert call(box, "list_buildings", fire_zone=False, predicted="destroyed")["matched"] == 0


@pytest.mark.parametrize(
    "args, message",
    [
        ({"limit": MAX_LIST + 1}, f"limit must be at most {MAX_LIST}"),
        ({"where": "p_destroyed > 0.5"}, "unknown argument(s) ['where']"),
        ({"predicted": "destroyed or 1==1"}, "predicted must be one of"),
        ({"order": "p_destroyed; drop"}, "order must be one of"),
        ({"fire_zone": "yes"}, "fire_zone must be true or false"),
        ({"p_from": 0.8, "p_to": 0.2}, "p_from is higher than p_to"),
        ({"p_to": 1.5}, "p_to must be at most 1"),
    ],
)
def test_list_buildings_refuses_anything_outside_its_closed_set(box, args, message):
    out = call(box, "list_buildings", **args)
    assert message in out["error"]


def test_precedents_are_the_nearest_of_the_same_fire_class_with_reference_labels_only(box):
    out = call(box, "retrieve_precedents", fid=3, k=2)
    assert out["fire_zone"] is False
    assert [p["fid"] for p in out["precedents"]] == [4, 5]
    assert set(out["precedents"][0]) == {"fid", "distance_m", "reference_label"}
    assert out["precedents"][0]["distance_m"] == pytest.approx(11.1, abs=0.3)  # 0.0001 degree of latitude
    fire = call(box, "retrieve_precedents", fid=1)
    assert [p["fid"] for p in fire["precedents"]] == [2, 7]
    assert "predicted" not in json.dumps(out["precedents"])


def test_write_report_returns_the_answer_and_its_failed_checks(box):
    assert call(box, "write_report", fid=1, audience="legal") == {"error": "reports cannot be written in this session"}
    box.complete = lambda system, user, temperature, max_tokens: "Predicted condition: destroyed"
    out = call(box, "write_report", fid=1, audience="legal")
    assert out["answer"] == "Predicted condition: destroyed" and "probability" in out["failed_checks"]
    assert len(box.reports) == 1 and box.reports[0]["fid"] == 1
    assert "error" in call(box, "write_report", fid=1, audience="press")


@pytest.mark.parametrize(
    "name, arguments, message",
    [
        ("delete_building", "{}", "unknown tool"),
        ("get_building", "{fid: 1", "not valid JSON"),
        ("get_building", "{}", "missing argument(s) ['fid']"),
        ("get_building", '{"fid": true}', "fid must be an integer"),
        ("get_building", '{"fid": 1.5}', "fid must be an integer"),
        ("assess_area", '{"bbox": [1, 2, 3]}', "bbox must have 4 to 4 items"),
        ("escalate_to_human", '{"fids": [], "reason": "x"}', "fids must have 1 to"),
    ],
)
def test_malformed_calls_come_back_as_errors(box, name, arguments, message):
    assert message in box.call(name, arguments)["error"]


def test_tools_before_any_assessment_say_so():
    toolbox = Toolbox(footprints="unused.gpkg", weights=object())
    for name, args in [("get_building", {"fid": 1}), ("list_buildings", {}), ("retrieve_precedents", {"fid": 1}),
                       ("escalate_to_human", {"fids": [1], "reason": "x"})]:
        assert "assess_area first" in call(toolbox, name, **args)["error"]


# -- assess_area through run_inference, on the fixture tile ------------------------

TILE = mercantile.Tile(230758, 101671, 18)


class Response:
    def __init__(self, status_code, content):
        self.status_code, self.content = status_code, content


class FakeSession:
    def get(self, url, timeout, headers):
        z, x, y = (int(p) for p in url.removesuffix(".png").split("/")[-3:])
        png = (FIXTURES / "tile_18_230758_101671.png").read_bytes()
        return Response(200, png) if (x, y) == (TILE.x, TILE.y) else Response(404, b"")


@pytest.fixture
def area_toolbox(tmp_path, monkeypatch):
    monkeypatch.setattr(tiles_module.time, "sleep", lambda s: None)
    frame = gpd.read_file(FIXTURES / "footprints_18_230758_101671.geojson").sort_values("read_index")
    gpkg = tmp_path / "noto.gpkg"
    frame.drop(columns="read_index").to_file(gpkg, layer="v2.5", driver="GPKG")
    torch.manual_seed(0)
    return Toolbox(footprints=gpkg, weights=build_model().eval(), session=FakeSession())


def test_assess_area_runs_inference_and_keeps_the_area(area_toolbox):
    b = mercantile.bounds(TILE)
    out = call(area_toolbox, "assess_area", bbox=[b.west + 1e-5, b.south + 1e-5, b.east - 1e-5, b.north - 1e-5])
    assert out["scored"] == 3 and out["not_assessed"] == {"count": 2, "by_reason": {"edge_fill": 2}}
    assert sorted(area_toolbox.records) == [9907, 15179, 29428]
    assert call(area_toolbox, "get_building", fid=60797)["error"].endswith("edge_fill")


def test_assess_area_passes_on_an_uncovered_area_as_an_error(area_toolbox):
    b = mercantile.bounds(mercantile.Tile(TILE.x + 3, TILE.y, 18))
    out = call(area_toolbox, "assess_area", bbox=[b.west + 1e-5, b.south + 1e-5, b.east - 1e-5, b.north - 1e-5])
    assert "does not cover" in out["error"]
    out = call(area_toolbox, "assess_area", bbox=[136.0, 37.0, 137.0, 38.0])
    assert "the limit is 120" in out["error"]
