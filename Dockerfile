# The SiteLens API as a container image: CPU only, installed from uv.lock.
#
#   docker build -t sitelens-api .
#   docker run --rm -p 8000:8000 sitelens-api
#   curl localhost:8000/health
#   curl -X POST localhost:8000/assess -H 'Content-Type: application/json' \
#        -d '{"bbox": [136.895, 37.394, 136.903, 37.399]}'
#
# The weights and the footprints are in the image, each fetched at build and
# checked by sha256. Either can be replaced: mount a file and set
# SITELENS_WEIGHTS or SITELENS_FOOTPRINTS to it. See /opt/sitelens/NOTICE.md
# in the image for whose data it is.

# Both base images are pinned by the digest of their multi-platform index
# (read on 27 Dec 2026). uv 0.12.3 is the version that wrote uv.lock.
ARG PYTHON_IMAGE=docker.io/library/python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.3@sha256:2d890623d310b57771ce840f0da5eed5fc6d657da05ffaa45d82797b53fa3abc

FROM ${UV_IMAGE} AS uv

# -- the two downloads, below the code so that they stay cached -----------------
FROM ${PYTHON_IMAGE} AS data
# The published weights: the release weights-v1 of this repository.
# Mode 0644: a downloaded file is 0600 by default, which the image's user could not read.
ADD --checksum=sha256:a2b787ca219baddfb2d1ef3a57790f9441e4ba497eb4fbef5acd50331b5935ba --chmod=0644 \
    https://github.com/dmitriifed/sitelens/releases/download/weights-v1/mobilenetv2_noto.pt \
    /data/mobilenetv2_noto.pt
# The footprints: Vescovo et al. 2025, version 2.5, Zenodo record 15192949,
# CC-BY 4.0, the whole file as published (47,853,568 bytes).
ADD --checksum=sha256:1adf3ff883951db42728448e6f338f93c9d0343d11de11fd8274dabfc27aaf9d --chmod=0644 \
    https://zenodo.org/api/records/15192949/files/Noto_Peninsula_Damage_2_5.gpkg/content \
    /data/Noto_Peninsula_Damage_2_5.gpkg

# -- the virtual environment, from the lock only --------------------------------
FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_EDITABLE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/sitelens/venv
WORKDIR /src
# The dependencies first, so that a change of code does not reinstall torch.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra cpu --extra api --no-install-project
COPY sitelens/ sitelens/
RUN uv sync --locked --no-dev --extra cpu --extra api
# CPU only: the build fails if any nvidia or cuda distribution was installed.
RUN /opt/sitelens/venv/bin/python -c "import importlib.metadata as m, sys; \
bad = sorted(d.metadata['Name'] for d in m.distributions() if 'nvidia' in d.metadata['Name'].lower() or 'cuda' in d.metadata['Name'].lower()); \
sys.exit(f'GPU distributions in a CPU image: {bad}') if bad else print('no nvidia or cuda distribution')"

# -- the image ---------------------------------------------------------------
FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.title="SiteLens API" \
      org.opencontainers.image.description="Per-building damage predictions from GSI post-event imagery (CPU). Contains the Vescovo et al. 2025 Noto Peninsula building damage dataset, version 2.5, CC-BY 4.0: see /opt/sitelens/NOTICE.md." \
      org.opencontainers.image.source="https://github.com/dmitriifed/sitelens" \
      org.opencontainers.image.licenses="MIT AND CC-BY-4.0" \
      io.sitelens.footprints.citation="Vescovo, R. et al. (2025). 2024 Noto Peninsula Earthquake Building Damage Visual Assesment, version 2.5. Zenodo. https://zenodo.org/records/15192949. CC-BY 4.0." \
      io.sitelens.imagery.attribution="Map tiles by GSI (地理院タイル), https://maps.gsi.go.jp/"

# The one system library the wheels need and the slim image lacks: the GDAL
# inside the rasterio wheel loads libexpat. Without it the API cannot start.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# Not root. The process writes under /var/cache/sitelens only: the tile cache,
# and a temporary directory that torch probes for at import (it finds none on
# a read-only root filesystem and the API would not start).
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin sitelens \
    && mkdir -p /var/cache/sitelens/tiles /var/cache/sitelens/tmp /srv/sitelens \
    && chown -R sitelens /var/cache/sitelens
COPY --from=data /data/ /opt/sitelens/data/
COPY docker/NOTICE.md /opt/sitelens/NOTICE.md
COPY --from=build /opt/sitelens/venv /opt/sitelens/venv

ENV PATH=/opt/sitelens/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    SITELENS_WEIGHTS=/opt/sitelens/data/mobilenetv2_noto.pt \
    SITELENS_FOOTPRINTS=/opt/sitelens/data/Noto_Peninsula_Damage_2_5.gpkg \
    SITELENS_TILE_CACHE=/var/cache/sitelens/tiles \
    TMPDIR=/var/cache/sitelens/tmp \
    HOST=0.0.0.0 PORT=8000
# A volume, so that both are writable when the root filesystem is read-only.
VOLUME ["/var/cache/sitelens"]
# An empty directory: uvicorn puts the working directory on the import path,
# and the package must come from the virtual environment, not from a source tree.
WORKDIR /srv/sitelens
USER 10001
EXPOSE 8000
# With Python, not curl: the image has no curl. /health is async and answers
# while an assessment runs.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4)"]
# One process, one worker (sitelens.api.main): the model is held in memory once
# and a lock lets one assessment run at a time.
ENTRYPOINT ["python", "-m", "sitelens.api"]
