"""The suite runs against sitelens as installed from its wheel.

An editable install puts the repository root on the import path, so a module in
sitelens/ that imported from src/ or pipeline/ would pass there and fail from the
wheel. These tests fail in an editable install; run the suite with
UV_NO_EDITABLE=1, as the test workflow does.
"""

import importlib.util
from pathlib import Path

import sitelens

HOW_TO_RUN = "run the suite with UV_NO_EDITABLE=1 through uv run pytest"


def test_sitelens_comes_from_site_packages():
    where = Path(sitelens.__file__)
    assert "site-packages" in where.parts, (
        f"sitelens was imported from the checkout ({where}); {HOW_TO_RUN}"
    )


def test_repository_folders_are_not_importable():
    for name in ("src", "pipeline", "model", "app"):
        assert importlib.util.find_spec(name) is None, (
            f"{name} is importable, so the repository root is on the path; {HOW_TO_RUN}"
        )
