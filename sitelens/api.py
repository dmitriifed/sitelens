"""The SiteLens HTTP API: score the buildings in a bbox. Never calls a language model.

  SITELENS_FOOTPRINTS=... SITELENS_WEIGHTS=... uvicorn --factory sitelens.api:app_from_env

  GET  /health   the weights' sha256, the layer and the tile limit
  POST /assess   {"bbox": [west, south, east, north]}  ->  the result of run_inference

The weights are loaded once, when the app is made, and checked by sha256. A
request is limited to API_MAX_TILES tiles, since one request runs the model on
the server. One assessment runs at a time: while it runs, another /assess is
answered 503 with Retry-After at once, and /health still answers, with
"busy": true.
"""

import os
import threading
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sitelens.classify import load_weights
from sitelens.errors import BadInput
from sitelens.footprints import check_footprints
from sitelens.inference import LAYER, ZOOM, run_inference

API_MAX_TILES = 120  # about three times the published mosaic of 42 tiles
# A hint, not a promise: the published request took 24 s alone on a CPU, and
# 77 s with 60 refused requests alongside it (build log, sections 20 and 32).
RETRY_AFTER_S = 60


class AssessRequest(BaseModel):
    bbox: list[float] = Field(min_length=4, max_length=4, description="west, south, east, north in degrees")


def create_app(*, footprints: Path | str, weights, max_tiles: int = API_MAX_TILES, cache_dir: Path | None = None,
               session=None, device=None) -> FastAPI:
    """The app. `weights` is a path to the published weights, loaded here once,
    or a loaded model; `session` and `cache_dir` are passed to fetch_tiles.

    The footprints file is checked here, so that a wrong path or a missing layer
    stops the start instead of failing every request.

    The caller's faults (BadInput: a malformed bbox, too many tiles, an area the
    layer does not cover) are 422 and a failed request to GSI is 502. Anything
    else is a plain 500, with the detail in the server's log, not in the answer.
    """
    check_footprints(footprints)
    model = load_weights(weights) if isinstance(weights, (str, Path)) else weights
    lock = threading.Lock()
    app = FastAPI(title="SiteLens", summary="Per-building damage predictions from GSI post-event imagery.")

    # async, so that it runs on the event loop and never waits for a worker
    # thread: the threads may all be busy with assessments or their refusals.
    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "busy": lock.locked(), "weights_sha256": getattr(model, "weights_sha256", None),
                "layer": LAYER, "zoom": ZOOM, "max_tiles": max_tiles}

    @app.post("/assess")
    def assess(request: AssessRequest) -> dict:
        # One assessment at a time. A second request is refused at once, with
        # when to come back, instead of waiting on the lock and holding a thread.
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="an assessment is running; try again shortly",
                                headers={"Retry-After": str(RETRY_AFTER_S)})
        try:
            return run_inference(tuple(request.bbox), footprints=footprints, weights=model, session=session,
                                 cache_dir=cache_dir, max_tiles=max_tiles, device=device)
        except BadInput as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        except requests.RequestException as error:
            raise HTTPException(status_code=502, detail=f"fetching the imagery failed: {error}") from None
        finally:
            lock.release()

    return app


def app_from_env() -> FastAPI:
    """The app for uvicorn --factory, from SITELENS_FOOTPRINTS, SITELENS_WEIGHTS
    and, if set, SITELENS_TILE_CACHE."""
    missing = [name for name in ("SITELENS_FOOTPRINTS", "SITELENS_WEIGHTS") if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"set {' and '.join(missing)}")
    cache = os.environ.get("SITELENS_TILE_CACHE")
    return create_app(footprints=os.environ["SITELENS_FOOTPRINTS"], weights=os.environ["SITELENS_WEIGHTS"],
                      cache_dir=Path(cache) if cache else None)


def main() -> None:
    """Serve the app: `python -m sitelens.api`, as the container image does.

    HOST and PORT come from the environment (0.0.0.0 and 8000 by default). One
    process and one worker: the model is held in memory once, and a lock lets
    one assessment run at a time, so a second worker would only double the
    memory and let two assessments compete for the same CPU.
    """
    import uvicorn

    uvicorn.run(app_from_env(), host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")),
                workers=1)


if __name__ == "__main__":
    main()
