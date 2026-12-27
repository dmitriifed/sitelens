"""Smoke test of the API image, with no request to GSI.

Starts the container with the fixture footprints mounted in place of the baked
GeoPackage (so the override is tested too) and the fixture tile in its tile
cache, with a read-only root filesystem. Then:

1. the process is not root, and `sitelens` is imported from the virtual
   environment, not from a source tree;
2. no nvidia or cuda distribution is installed;
3. /health names the sha256 of the release weights baked into the image;
4. POST /assess for a bbox inside the fixture tile returns the same records as
   run_inference gives in this process, on this checkout, with the same inputs:
   every text and label equal, every number within 1e-6 (the largest difference
   between the image and the host was 1.6e-09, on 27 Dec 2026).

  uv run --locked --extra cpu python scripts/smoke_image.py --image sitelens-api:dev \
      --weights model/weights/mobilenetv2_noto.pt [--tool podman]
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import geopandas as gpd
import mercantile

from sitelens.classify import WEIGHTS_SHA256
from sitelens.inference import LAYER, run_inference

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
TILE = mercantile.Tile(230758, 101671, 18)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True)
    parser.add_argument("--weights", required=True, help="the release weights, for the in-process run")
    parser.add_argument("--tool", default=shutil.which("docker") and "docker" or "podman")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tmp.chmod(0o755)
        gpkg = tmp / "noto.gpkg"
        frame = gpd.read_file(FIXTURES / "footprints_18_230758_101671.geojson").sort_values("read_index")
        frame.drop(columns="read_index").to_file(gpkg, layer="v2.5", driver="GPKG")
        tiles = tmp / "tiles"
        (tiles / LAYER).mkdir(parents=True)
        shutil.copy(FIXTURES / "tile_18_230758_101671.png", tiles / LAYER / f"{TILE.z}_{TILE.x}_{TILE.y}.png")
        for path in [gpkg, tiles, tiles / LAYER, *(tiles / LAYER).iterdir()]:
            path.chmod(0o755 if path.is_dir() else 0o644)

        b = mercantile.bounds(TILE)
        dx, dy = (b.east - b.west) / 4, (b.north - b.south) / 4
        bbox = [b.west + dx, b.south + dy, b.east - dx, b.north - dy]
        expected = json.loads(json.dumps(run_inference(
            tuple(bbox), footprints=gpkg, weights=args.weights, cache_dir=tiles, device="cpu")))

        container = subprocess.run(
            [args.tool, "run", "--detach", "--rm", "--read-only", "-p", f"127.0.0.1:{args.port}:8000",
             "-v", f"{gpkg}:/fixtures/noto.gpkg:ro,z", "-e", "SITELENS_FOOTPRINTS=/fixtures/noto.gpkg",
             "-v", f"{tiles}:/var/cache/sitelens/tiles:ro,z", args.image],
            check=True, capture_output=True, text=True).stdout.strip()
        try:
            started = time.time()
            health = wait_for_health(args.port, args.tool, container)
            print(f"/health after {time.time() - started:.1f} s: {health}")
            inside = lambda code: subprocess.run([args.tool, "exec", container, "python", "-c", code],
                                                 check=True, capture_output=True, text=True).stdout.strip()
            uid = inside("import os; print(os.getuid())")
            where = inside("import sitelens; print(sitelens.__file__)")
            gpu = inside("import importlib.metadata as m; print(sorted(d.metadata['Name'] for d in m.distributions() "
                         "if 'nvidia' in d.metadata['Name'].lower() or 'cuda' in d.metadata['Name'].lower()))")
            print(f"uid {uid}; sitelens from {where}; nvidia or cuda distributions: {gpu}")
            body = post(args.port, "/assess", {"bbox": bbox})

            problems = []
            if uid == "0":
                problems.append("the process runs as root")
            if not where.startswith("/opt/sitelens/venv/"):
                problems.append(f"sitelens is imported from {where}, not from the virtual environment")
            if gpu != "[]":
                problems.append(f"GPU distributions in the image: {gpu}")
            if health.get("weights_sha256") != WEIGHTS_SHA256:
                problems.append(f"/health names weights {health.get('weights_sha256')}, not the release's")
            largest = [0.0]
            differs = difference(body, expected, largest=largest)
            if differs:
                problems.append("POST /assess differs from run_inference in process: " + differs)
            print(f"/assess: {len(body.get('records', []))} records, {len(body.get('skipped', []))} skipped; "
                  f"in process: {len(expected['records'])} and {len(expected['skipped'])}; "
                  f"largest difference in any number {largest[0]:.2g}")
        finally:
            subprocess.run([args.tool, "stop", "--time", "5", container], capture_output=True)
    if problems:
        sys.exit("FAILED:\n  " + "\n  ".join(problems))
    print("the image answers as the checkout does")


def wait_for_health(port: int, tool: str, container: str, seconds: int = 90) -> dict:
    for _ in range(seconds * 2):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                return json.load(response)
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(0.5)
    logs = subprocess.run([tool, "logs", container], capture_output=True, text=True)
    sys.exit(f"/health did not answer in {seconds} s; the container's log:\n{logs.stdout[-2000:]}{logs.stderr[-2000:]}")


def post(port: int, path: str, payload: dict) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


TOLERANCE = 1e-6  # for numbers: the image's system libraries round differently in the ninth decimal


def difference(got, expected, path: str = "", largest: list | None = None) -> str | None:
    """Where two JSON values first differ, as a path with both values, or None.
    Numbers may differ by TOLERANCE; `largest` collects the largest difference seen."""
    if isinstance(got, dict) and isinstance(expected, dict):
        for key in sorted(set(got) | set(expected)):
            found = difference(got.get(key), expected.get(key), f"{path}.{key}", largest)
            if found:
                return found
        return None
    if isinstance(got, list) and isinstance(expected, list) and len(got) == len(expected):
        for i, (a, b) in enumerate(zip(got, expected)):
            found = difference(a, b, f"{path}[{i}]", largest)
            if found:
                return found
        return None
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if number(got) and number(expected):
        if largest is not None:
            largest[0] = max(largest[0], abs(got - expected))
        if abs(got - expected) <= TOLERANCE:
            return None
    elif got == expected:
        return None
    return f"{path or 'the answer'}: {str(got)[:160]!r} in the image, {str(expected)[:160]!r} in process"


if __name__ == "__main__":
    main()
