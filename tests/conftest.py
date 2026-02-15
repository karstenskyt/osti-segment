"""Root conftest: ensure tests run inside the project .venv."""

import os
import sys
from pathlib import Path

import pytest

_VENV_DIR = Path(__file__).resolve().parent.parent / ".venv"


def pytest_configure(config):
    """Abort early if the interpreter is not the project .venv Python."""
    exe = Path(sys.executable).resolve()
    if not str(exe).startswith(str(_VENV_DIR)):
        raise SystemExit(
            f"\n  Tests must run inside the project virtual environment.\n"
            f"  Active interpreter: {exe}\n"
            f"  Expected prefix:    {_VENV_DIR}\n\n"
            f"  Fix (Windows):  .venv\\Scripts\\python -m pytest tests/ -v\n"
            f"  Fix (Linux):    .venv/bin/python -m pytest tests/ -v\n"
        )

    config.addinivalue_line(
        "markers", "integration: requires test data or external services"
    )


@pytest.fixture
def test_data_dir():
    """Discover test data directory dynamically.

    Searches for the test data directory containing ground truth
    fixtures.  Checks the OSTI_TEST_DATA environment variable first,
    then scans sibling directories for the expected fixture structure.
    """
    # Check environment variable first
    env_path = os.environ.get("OSTI_TEST_DATA")
    if env_path:
        p = Path(env_path)
        if p.is_dir():
            return p

    # Scan adjacent directories for test data structure
    project_root = Path(__file__).resolve().parent.parent
    parent = project_root.parent
    for d in sorted(parent.iterdir()):
        if not d.is_dir():
            continue
        # Look for any session folder with segment fixtures
        for sub in d.iterdir():
            if sub.is_dir() and (sub / "segment" / "expected.json").exists():
                return d

    pytest.skip("Test data directory not found")
