import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path

import geopandas as gpd
import mercantile
import pytest
import requests
import torch
from fastapi.testclient import TestClient
from PIL import Image

from sitelens import api as api_module
from sitelens import tiles as tiles_module
from sitelens.api import API_MAX_TILES, create_app
from sitelens.classify import build_model

FIXTURES = Path(__file__).parent / "fixtures"
TILE = mercantile.Tile(230758, 101671, 18)
TILE_PNG = (FIXTURES / "tile_18_230758_101671.png").read_bytes()


class Response:
    def __init__(self, status_code, content):
        self.status_code, self.content = status_code, content


class FakeSession:
    """Serves the fixture tile and nothing else; or fails every request."""

    def __init__(self, fail=False):
        self.fail = fail

    def get(self, url, timeout, headers):
        if self.fail:
            raise requests.ConnectionError("simulated failure")
        z, x, y = (int(p) for p in url.removesuffix(".png").split("/")[-3:])
        return Response(200, TILE_PNG) if (x, y) == (TILE.x, TILE.y) else Response(404, b"")


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    monkeypatch.setattr(tiles_module.time, "sleep", lambda s: None)


@pytest.fixture
def gpkg(tmp_path):
    frame = gpd.read_file(FIXTURES / "footprints_18_230758_101671.geojson").sort_values("read_index")
    path = tmp_path / "noto.gpkg"
    frame.drop(columns="read_index").to_file(path, layer="v2.5", driver="GPKG")
    return path


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model().eval()


def client(gpkg, model, **kwargs):
    app = create_app(footprints=gpkg, weights=model, session=kwargs.pop("session", FakeSession()), **kwargs)
    return TestClient(app, raise_server_exceptions=False)


def inner_bbox():
    b = mercantile.bounds(TILE)
    dx, dy = (b.east - b.west) / 4, (b.north - b.south) / 4
    return [b.west + dx, b.south + dy, b.east - dx, b.north - dy]


def test_health_names_the_weights_and_the_limit(gpkg, model):
    body = client(gpkg, model).get("/health").json()
    assert body == {"status": "ok", "busy": False, "weights_sha256": None, "layer": "20240102noto_wazimanaka_0111do",
                    "zoom": 18, "max_tiles": API_MAX_TILES}
    model.weights_sha256 = "ab" * 32
    assert client(gpkg, model).get("/health").json()["weights_sha256"] == "ab" * 32


def test_while_an_assessment_runs_another_is_refused_at_once_and_health_still_answers(gpkg, model, monkeypatch):
    """The second request does not wait on the lock: 503 with Retry-After, while /health says busy."""
    started, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return {"records": [], "skipped": []}

    monkeypatch.setattr(api_module, "run_inference", slow)
    api = client(gpkg, model)
    first = {}
    worker = threading.Thread(target=lambda: first.update(response=api.post("/assess", json={"bbox": inner_bbox()})))
    worker.start()
    assert started.wait(10)
    try:
        began = time.perf_counter()
        second = api.post("/assess", json={"bbox": inner_bbox()})
        health = api.get("/health")
        waited = time.perf_counter() - began
    finally:
        release.set()
        worker.join(10)
    assert second.status_code == 503 and second.headers["retry-after"] == str(api_module.RETRY_AFTER_S)
    assert "an assessment is running" in second.json()["detail"]
    assert health.status_code == 200 and health.json()["busy"] is True and waited < 5
    assert first["response"].status_code == 200
    # The lock is free again, also after an assessment that failed.
    assert api.get("/health").json()["busy"] is False
    monkeypatch.setattr(api_module, "run_inference", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert api.post("/assess", json={"bbox": inner_bbox()}).status_code == 500
    assert api.get("/health").json()["busy"] is False


def test_assess_returns_the_buildings_of_the_bbox(gpkg, model):
    response = client(gpkg, model).post("/assess", json={"bbox": inner_bbox()})
    assert response.status_code == 200
    body = response.json()
    assert {r["fid"] for r in body["records"]} == {15179, 29428, 9907}
    assert {r["fid"] for r in body["skipped"]} == {60797, 12488}
    assert body["crs"] == "EPSG:3857" and body["pivot"]["used"] == 86


@pytest.mark.parametrize(
    "body, detail",
    [
        ({"bbox": [136.0, 37.0, 136.1]}, None),
        ({"bbox": [136.9, 37.4, 136.8, 37.5]}, "west, south, east, north"),
        ({"bbox": [136.8, 37.3, 137.0, 37.5]}, "the limit is 120"),
    ],
)
def test_bad_bboxes_are_422(gpkg, model, body, detail):
    response = client(gpkg, model).post("/assess", json=body)
    assert response.status_code == 422
    if detail:
        assert detail in response.json()["detail"]


def test_an_uncovered_bbox_is_422_and_a_failed_fetch_502(gpkg, model):
    b = mercantile.bounds(mercantile.Tile(TILE.x + 3, TILE.y, 18))
    uncovered = client(gpkg, model).post("/assess", json={"bbox": [b.west + 1e-5, b.south + 1e-5, b.east - 1e-5, b.north - 1e-5]})
    assert uncovered.status_code == 422 and "does not cover" in uncovered.json()["detail"]
    failed = client(gpkg, model, session=FakeSession(fail=True)).post("/assess", json={"bbox": inner_bbox()})
    assert failed.status_code == 502 and "fetching the imagery failed" in failed.json()["detail"]


def test_a_wrong_footprints_file_stops_the_start(tmp_path, model):
    with pytest.raises(FileNotFoundError):
        create_app(footprints=tmp_path / "missing.gpkg", weights=model)
    other = tmp_path / "other.gpkg"
    gpd.read_file(FIXTURES / "footprints_18_230758_101671.geojson").to_file(other, layer="v2.4", driver="GPKG")
    with pytest.raises(ValueError, match="no layer 'v2.5'"):
        create_app(footprints=other, weights=model)


def test_a_fault_of_the_server_is_a_plain_500(gpkg, model, monkeypatch):
    """Neither the model's error nor a bad tile from GSI is the caller's fault or a failed fetch."""
    def out_of_memory(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(api_module, "run_inference", out_of_memory)
    response = client(gpkg, model).post("/assess", json={"bbox": inner_bbox()})
    assert response.status_code == 500 and "CUDA" not in response.text


def test_a_tile_of_the_wrong_size_is_500_not_422(gpkg, model, monkeypatch):
    small = Image.new("RGB", (128, 128), (90, 90, 90))
    buffer = BytesIO()
    small.save(buffer, format="PNG")
    monkeypatch.setattr(FakeSession, "get", lambda self, url, timeout, headers: Response(200, buffer.getvalue()))
    response = client(gpkg, model).post("/assess", json={"bbox": inner_bbox()})
    assert response.status_code == 500


def test_the_api_loads_no_language_model_code():
    code = "import sys, sitelens.api; print(sorted(m for m in sys.modules if m in ('sitelens.llm', 'sitelens.report')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_main_serves_one_worker_on_the_host_and_port_of_the_environment(monkeypatch):
    started = []
    monkeypatch.setattr(api_module, "app_from_env", lambda: "the app")
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: started.append((app, kwargs)))
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    api_module.main()
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("PORT", "9000")
    api_module.main()
    assert started == [("the app", {"host": "0.0.0.0", "port": 8000, "workers": 1}),
                       ("the app", {"host": "127.0.0.1", "port": 9000, "workers": 1})]


def test_app_from_env_needs_both_paths(monkeypatch):
    monkeypatch.delenv("SITELENS_FOOTPRINTS", raising=False)
    monkeypatch.setenv("SITELENS_WEIGHTS", "w.pt")
    with pytest.raises(RuntimeError, match="SITELENS_FOOTPRINTS"):
        api_module.app_from_env()
