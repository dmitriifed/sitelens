import time as time_module
from io import BytesIO

import mercantile
import numpy as np
import pytest
import requests
from PIL import Image

import sitelens.tiles as tiles_module
from sitelens.tiles import USER_AGENT, fetch_tiles

PUBLISHED_BBOX = (136.895, 37.394, 136.903, 37.399)
PUBLISHED_LAYER = "20240102noto_wazimanaka_0111do"


def tile_png(x, y):
    """A 256 x 256 PNG whose colour encodes its tile position."""
    image = Image.new("RGBA", (256, 256), (x % 256, y % 256, 77, 255))
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class Response:
    def __init__(self, status_code, content):
        self.status_code = status_code
        self.content = content


class FakeSession:
    """Answers tile requests without the network; records every call."""

    def __init__(self, empty=(), missing=(), fail=(), unavailable=()):
        self.calls = []
        self.empty, self.missing, self.fail = set(empty), set(missing), set(fail)
        self.unavailable = set(unavailable)

    def get(self, url, timeout, headers):
        self.calls.append((url, timeout, headers))
        z, x, y = (int(part) for part in url.removesuffix(".png").split("/")[-3:])
        if (x, y) in self.fail:
            raise requests.ConnectionError("simulated failure")
        if (x, y) in self.unavailable:
            return Response(503, b"service unavailable")
        if (x, y) in self.missing:
            return Response(404, b"not found")
        if (x, y) in self.empty:
            return Response(200, b"\x89PNG tiny")
        return Response(200, tile_png(x, y))


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    sleeps = []
    monkeypatch.setattr(tiles_module.time, "sleep", sleeps.append)
    return sleeps


def test_published_bbox_gives_the_published_tile_grid():
    session = FakeSession()
    mosaic = fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=session)

    xs = sorted({t.x for t in mosaic.tiles})
    ys = sorted({t.y for t in mosaic.tiles})
    assert len(mosaic.tiles) == 42 and mosaic.empty == []
    assert (xs[0], xs[-1], ys[0], ys[-1]) == (230755, 230761, 101669, 101674)
    assert mosaic.image.shape == (1536, 1792, 3) and mosaic.image.dtype == np.uint8
    # Each tile sits at its place in the grid.
    for tile in mosaic.tiles:
        row, col = (tile.y - 101669) * 256, (tile.x - 230755) * 256
        assert tuple(mosaic.image[row + 128, col + 128]) == (tile.x % 256, tile.y % 256, 77)


def test_transform_is_web_mercator_from_the_tile_grid():
    mosaic = fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=FakeSession())

    upper_left = mercantile.xy_bounds(230755, 101669, 18)
    lower_right = mercantile.xy_bounds(230761, 101674, 18)
    assert mosaic.crs == "EPSG:3857"
    assert mosaic.transform @ (0, 0) == pytest.approx((upper_left.left, upper_left.top), abs=1e-6)
    assert mosaic.transform @ (1792, 1536) == pytest.approx(
        (lower_right.right, lower_right.bottom), abs=1e-6
    )
    # Square pixels in Web Mercator, about 0.6 m at zoom 18.
    assert mosaic.transform.a == pytest.approx(-mosaic.transform.e)
    assert mosaic.transform.a == pytest.approx(0.597, abs=1e-3)


def test_request_url_user_agent_and_delay(no_delay):
    session = FakeSession()
    fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=session)

    url, timeout, headers = session.calls[0]
    assert url.startswith(f"https://cyberjapandata.gsi.go.jp/xyz/{PUBLISHED_LAYER}/18/")
    assert headers == {"User-Agent": USER_AGENT} and timeout == 15
    assert USER_AGENT.startswith("SiteLens") and "github.com/dmitriifed/sitelens" in USER_AGENT
    assert no_delay == [0.1] * 42


def test_empty_tiles_stay_black_and_are_listed():
    session = FakeSession(empty={(230756, 101670)}, missing={(230760, 101673)})
    mosaic = fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=session)

    assert {(t.x, t.y) for t in mosaic.empty} == {(230756, 101670), (230760, 101673)}
    assert not mosaic.image[256:512, 256:512].any()
    assert not mosaic.image[1024:1280, 1280:1536].any()
    assert mosaic.image[0:256, 0:256].all()


def test_cache_serves_the_second_call_without_requests(tmp_path):
    first = FakeSession(missing={(230756, 101670)})
    mosaic = fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=first, cache_dir=tmp_path)
    marker = tmp_path / PUBLISHED_LAYER / "18_230756_101670.png"
    assert len(first.calls) == 42 and marker.exists() and marker.stat().st_size == 0

    second = FakeSession()
    again = fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=second, cache_dir=tmp_path)

    assert second.calls == []
    np.testing.assert_array_equal(again.image, mosaic.image)
    assert again.empty == mosaic.empty


def test_failed_request_raises_and_is_not_cached(tmp_path):
    session = FakeSession(fail={(230758, 101671)})
    with pytest.raises(requests.ConnectionError):
        fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=session, cache_dir=tmp_path)
    assert not (tmp_path / PUBLISHED_LAYER / "18_230758_101671.png").exists()


def test_a_server_error_raises_is_not_cached_and_is_asked_again(tmp_path):
    with pytest.raises(requests.HTTPError, match="HTTP 503"):
        fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=FakeSession(unavailable={(230758, 101671)}),
                    cache_dir=tmp_path)
    assert not (tmp_path / PUBLISHED_LAYER / "18_230758_101671.png").exists()

    healthy = FakeSession()
    mosaic = fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=healthy, cache_dir=tmp_path)
    asked = {tuple(int(p) for p in url.removesuffix(".png").split("/")[-2:]) for url, _, _ in healthy.calls}
    assert (230758, 101671) in asked and mosaic.empty == []


@pytest.mark.parametrize("status", [204, 301, 403, 410, 500])
def test_only_404_and_a_tiny_200_mean_empty(status, monkeypatch):
    monkeypatch.setattr(FakeSession, "get", lambda self, url, timeout, headers: Response(status, b"x" * 1000))
    with pytest.raises(requests.HTTPError, match=f"HTTP {status}"):
        fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=FakeSession())


def test_all_tiles_empty_raises():
    session = FakeSession(missing={(x, y) for x in range(230755, 230762) for y in range(101669, 101675)})
    with pytest.raises(tiles_module.NotCovered, match="no tile"):
        fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=session)


def test_request_above_the_tile_limit_is_refused_before_any_request():
    session = FakeSession()
    with pytest.raises(ValueError, match="limit is 41"):
        fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=session, max_tiles=41)
    with pytest.raises(ValueError, match="limit"):
        fetch_tiles((136.0, 37.0, 137.0, 38.0), PUBLISHED_LAYER, session=session)
    assert session.calls == []


def test_a_huge_bbox_is_refused_without_listing_its_tiles():
    """30 degrees square is about 820 million tiles at zoom 18; listing them took minutes and gigabytes."""
    session = FakeSession()
    started = time_module.perf_counter()
    with pytest.raises(ValueError, match="more than 1000 tiles"):
        fetch_tiles((120.0, 20.0, 150.0, 50.0), PUBLISHED_LAYER, session=session)
    assert time_module.perf_counter() - started < 2 and session.calls == []


@pytest.mark.parametrize(
    "bbox, layer",
    [
        ((136.903, 37.394, 136.895, 37.399), PUBLISHED_LAYER),
        (PUBLISHED_BBOX, "../etc"),
        (PUBLISHED_BBOX, "a/b"),
    ],
    ids=["swapped-bbox", "dots", "slash"],
)
def test_bad_bbox_or_layer_raises(bbox, layer):
    with pytest.raises(ValueError):
        fetch_tiles(bbox, layer, session=FakeSession())


def test_tile_of_the_wrong_size_raises():
    class SmallTiles(FakeSession):
        def get(self, url, timeout, headers):
            buffer = BytesIO()
            Image.new("RGB", (128, 128), (1, 2, 3)).save(buffer, "PNG")
            return Response(200, buffer.getvalue() + b"\0" * 300)

    with pytest.raises(ValueError, match="not 256"):
        fetch_tiles(PUBLISHED_BBOX, PUBLISHED_LAYER, session=SmallTiles())
