"""Fetch GSI orthophoto tiles for a bounding box and stitch them into one mosaic.

GSI tiles (地理院タイル) are published by the Geospatial Information Authority of
Japan. Attribution: "Map tiles by GSI", https://maps.gsi.go.jp/.
"""

import re
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import mercantile
import numpy as np
import requests
from PIL import Image
from rasterio.transform import Affine, from_bounds

TILE_URL = "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.png"
TILE_SIZE = 256
MAX_TILES = 1000
REQUEST_DELAY_S = 0.1  # GSI is a government server: at most 10 requests a second
REQUEST_TIMEOUT_S = 15
USER_AGENT = "SensingRisk-prototype/0.1 (research, contact: Dmitrii Fedorov)"
MIN_TILE_BYTES = 200  # a response this small is a blank tile, as in the legacy fetcher

_LAYER_NAME = re.compile(r"[A-Za-z0-9_-]+")


class NotCovered(RuntimeError):
    """No tile of the layer has content in the requested bbox."""


@dataclass(frozen=True)
class Mosaic:
    """A stitched mosaic: raw tile pixels, not adjusted, and where they are."""

    image: np.ndarray  # H x W x 3 uint8; empty tiles are 0
    transform: Affine  # pixel grid in `crs`, taken from the tile grid
    crs: str
    tiles: list[mercantile.Tile]  # the tiles of the grid, row by row
    empty: list[mercantile.Tile]  # the tiles that had no content


def fetch_tiles(
    bbox: tuple[float, float, float, float],
    layer: str,
    zoom: int = 18,
    session: requests.Session | None = None,
    cache_dir: Path | None = None,
    *,
    max_tiles: int = MAX_TILES,
) -> Mosaic:
    """Fetch the tiles of `layer` covering `bbox` (west, south, east, north in
    degrees) and stitch them. The mosaic covers whole tiles, so it can be larger
    than `bbox`. Its transform is in EPSG:3857, the tiles' own projection.

    A tile that answers with an error status or almost no bytes is empty: it
    stays black and, with a cache, is remembered as empty. A failed request
    raises instead, so a network error never shows up as a black tile.
    """
    west, south, east, north = bbox
    if not (west < east and south < north):
        raise ValueError(f"bbox must be (west, south, east, north); got {bbox}")
    if not _LAYER_NAME.fullmatch(layer):
        raise ValueError(f"unexpected layer name {layer!r}")

    tiles = list(mercantile.tiles(west, south, east, north, zooms=zoom))
    if len(tiles) > max_tiles:
        raise ValueError(f"{len(tiles)} tiles requested; the limit is {max_tiles}")

    x_min, x_max = min(t.x for t in tiles), max(t.x for t in tiles)
    y_min, y_max = min(t.y for t in tiles), max(t.y for t in tiles)
    width = (x_max - x_min + 1) * TILE_SIZE
    height = (y_max - y_min + 1) * TILE_SIZE
    upper_left = mercantile.xy_bounds(mercantile.Tile(x_min, y_min, zoom))
    lower_right = mercantile.xy_bounds(mercantile.Tile(x_max, y_max, zoom))
    transform = from_bounds(
        upper_left.left, lower_right.bottom, lower_right.right, upper_left.top, width, height
    )

    if session is None:
        session = requests.Session()
    if cache_dir is not None:
        cache_dir = Path(cache_dir) / layer
        cache_dir.mkdir(parents=True, exist_ok=True)

    image = np.zeros((height, width, 3), dtype=np.uint8)
    empty = []
    for tile in tiles:
        content = _get_tile(tile, layer, session, cache_dir)
        if content is None:
            empty.append(tile)
            continue
        row = (tile.y - y_min) * TILE_SIZE
        col = (tile.x - x_min) * TILE_SIZE
        image[row : row + TILE_SIZE, col : col + TILE_SIZE] = _decode(content, tile)

    if len(empty) == len(tiles):
        raise NotCovered(f"no tile of layer {layer!r} at zoom {zoom} has content in {bbox}")
    return Mosaic(image, transform, "EPSG:3857", tiles, empty)


def _get_tile(tile, layer, session, cache_dir) -> bytes | None:
    """The tile's PNG bytes, or None for an empty tile."""
    cached = None if cache_dir is None else cache_dir / f"{tile.z}_{tile.x}_{tile.y}.png"
    if cached is not None and cached.exists():
        content = cached.read_bytes()
        return content or None

    url = TILE_URL.format(layer=layer, z=tile.z, x=tile.x, y=tile.y)
    response = session.get(url, timeout=REQUEST_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    time.sleep(REQUEST_DELAY_S)
    has_content = response.status_code == 200 and len(response.content) > MIN_TILE_BYTES
    content = response.content if has_content else b""
    if cached is not None:
        cached.write_bytes(content)  # zero bytes marks a known-empty tile
    return content or None


def _decode(content: bytes, tile) -> np.ndarray:
    # RGBA first, then drop alpha: what the legacy fetcher's RGBA mosaic kept as RGB.
    rgb = np.asarray(Image.open(BytesIO(content)).convert("RGBA"))[..., :3]
    if rgb.shape != (TILE_SIZE, TILE_SIZE, 3):
        raise ValueError(f"tile {tile} is {rgb.shape[1]} x {rgb.shape[0]} px, not {TILE_SIZE}")
    return rgb
