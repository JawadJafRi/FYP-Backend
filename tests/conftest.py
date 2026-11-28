"""Test setup: every test session uses its own empty storage folder."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="aeronav-test-"))
os.environ["AERONAV_STORAGE"] = str(_TMP)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

FYP_TEST_MAP = Path(os.environ.get("AERONAV_TEST_MAP", "D:/FYP Test/data/maps/isb.tif"))


def pytest_sessionfinish(session, exitstatus):
    from app import db
    db.close()
    shutil.rmtree(_TMP, ignore_errors=True)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def storage():
    return _TMP
