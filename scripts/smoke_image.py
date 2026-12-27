"""Smoke test of the API image, with no request to GSI.

Two containers are started, one after the other, each with a read-only root
filesystem and the fixture tile in its tile cache.

A. With the fixture footprints mounted in place of the baked GeoPackage, so
   that the override is tested too:

1. the process is not root, and `sitelens` is imported from the virtual
   environment, not from a source tree;
2. no nvidia or cuda distribution is installed;
3. /health names the sha256 of the release weights baked into the image;
4. POST /assess for a bbox inside the fixture tile returns the same records as
   run_inference gives in this process, on this checkout, with the same inputs:
   every text and label equal, every number within 1e-6 (the largest difference
   between the image and the host was 1.6e-09, on 27 Dec 2026).

B. As the image ships: no footprints mounted and SITELENS_FOOTPRINTS not set,
   so the answer comes from the dataset inside the image. The file the image
   names is copied out of it, run_inference is run on that copy in this
   process, and POST /assess for the same bbox must return the same records. A
   wrong path for the dataset in the image stops this container at its start.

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
        tile_cache = ["-v", f"{tiles}:/var/cache/sitelens/tiles:ro,z"]
        problems = []

        # A. The fixture footprints mounted in place of the baked GeoPackage.
        expected = in_process(bbox, gpkg, args.weights, tiles)
        container = start(args.tool, args.image, args.port, [
            "-v", f"{gpkg}:/fixtures/noto.gpkg:ro,z", "-e", "SITELENS_FOOTPRINTS=/fixtures/noto.gpkg", *tile_cache])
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
            stop(args.tool, container)

        # B. The image as it ships: its own footprints, nothing set.
        baked = tmp / "baked.gpkg"
        path_in_image = copy_baked_footprints(args.tool, args.image, baked)
        expected = in_process(bbox, baked, args.weights, tiles)
        container = start(args.tool, args.image, args.port + 1, tile_cache)
        try:
            started = time.time()
            wait_for_health(args.port + 1, args.tool, container)
            print(f"as it ships, with {path_in_image} ({baked.stat().st_size:,} bytes): "
                  f"/health after {time.time() - started:.1f} s")
            body = post(args.port + 1, "/assess", {"bbox": bbox})
            largest = [0.0]
            differs = difference(body, expected, largest=largest)
            if differs:
                problems.append("as it ships, POST /assess differs from run_inference on the image's own footprints: " + differs)
            records = body.get("records", [])
            top = max(records, key=lambda record: record["p_destroyed"], default=None)
            print(f"/assess: {len(records)} records, {len(body.get('skipped', []))} skipped; "
                  f"in process on that file: {len(expected['records'])} and {len(expected['skipped'])}; "
                  f"largest difference in any number {largest[0]:.2g}; "
                  f"{sum(record['predicted'] == 'destroyed' for record in records)} predicted destroyed; "
                  + (f"highest probability fid {top['fid']} at {top['p_destroyed']:.4f}" if top else "no record"))
            if not records:
                problems.append("as it ships, POST /assess returned no record for a bbox with buildings in it")
        finally:
            stop(args.tool, container)
    if problems:
        sys.exit("FAILED:\n  " + "\n  ".join(problems))
    print("the image answers as the checkout does, with mounted footprints and with its own")


def in_process(bbox, footprints: Path, weights: str, tiles: Path) -> dict:
    """What run_inference gives here, as the JSON the API would send."""
    return json.loads(json.dumps(run_inference(
        tuple(bbox), footprints=footprints, weights=weights, cache_dir=tiles, device="cpu")))


def start(tool: str, image: str, port: int, options: list[str]) -> str:
    """Start the image detached, with a read-only root filesystem. Returns the container's id.
    The container is kept when it stops, so that its log can still be read; stop() removes it."""
    return subprocess.run(
        [tool, "run", "--detach", "--read-only", "-p", f"127.0.0.1:{port}:8000", *options, image],
        check=True, capture_output=True, text=True).stdout.strip()


def stop(tool: str, container: str) -> None:
    subprocess.run([tool, "stop", "--time", "5", container], capture_output=True)
    subprocess.run([tool, "rm", "--force", container], capture_output=True)


def copy_baked_footprints(tool: str, image: str, target: Path) -> str:
    """Copy the file the image names in SITELENS_FOOTPRINTS out of it. Returns its path in the image."""
    env = json.loads(subprocess.run([tool, "image", "inspect", "--format", "{{json .Config.Env}}", image],
                                    check=True, capture_output=True, text=True).stdout)
    path = dict(item.split("=", 1) for item in env).get("SITELENS_FOOTPRINTS")
    if not path:
        sys.exit("FAILED: the image does not set SITELENS_FOOTPRINTS")
    holder = subprocess.run([tool, "create", image], check=True, capture_output=True, text=True).stdout.strip()
    try:
        copied = subprocess.run([tool, "cp", f"{holder}:{path}", str(target)], capture_output=True, text=True)
    finally:
        subprocess.run([tool, "rm", holder], capture_output=True)
    if copied.returncode or not target.is_file():
        sys.exit(f"FAILED: the image names {path} in SITELENS_FOOTPRINTS, and no such file could be copied "
                 f"out of it: {copied.stderr.strip()[-300:]}")
    return path


def wait_for_health(port: int, tool: str, container: str, seconds: int = 90) -> dict:
    """The answer of /health, once it comes. Gives up at once if the container has stopped."""
    why = f"/health did not answer in {seconds} s"
    for _ in range(seconds * 2):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                return json.load(response)
        except (urllib.error.URLError, ConnectionError, OSError):
            running = subprocess.run([tool, "inspect", "--format", "{{.State.Running}}", container],
                                     capture_output=True, text=True).stdout.strip()
            if running != "true":
                why = "the container stopped before /health answered"
                break
            time.sleep(0.5)
    logs = subprocess.run([tool, "logs", container], capture_output=True, text=True)
    sys.exit(f"FAILED: {why}; the container's log:\n{logs.stdout[-2000:]}{logs.stderr[-2000:]}")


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
