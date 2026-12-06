"""Shared fixtures."""

import time

import pytest

from backend import create_app
from backend.guide import Guide


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    """A Flask test client that serves a tiny stand-in for the built frontend."""
    dist = tmp_path_factory.mktemp("dist")
    (dist / "index.html").write_text("<!doctype html><title>test</title>", encoding="utf-8")
    (dist / "assets").mkdir()
    (dist / "assets" / "app.js").write_text("console.log('x')", encoding="utf-8")
    # The guide has no key here, so no test can reach the network by accident.
    app = create_app(dist_dir=dist, guide=Guide())
    app.testing = True
    return app.test_client()


@pytest.fixture(scope="session")
def run_job(client):
    """Start a job, wait for it and return its result."""

    def run(module, params, timeout=120.0):
        response = client.post(f"/api/jobs/{module}", json=params)
        assert response.status_code == 202, response.get_json()
        job_id = response.get_json()["job_id"]
        deadline = time.time() + timeout
        while time.time() < deadline:
            state = client.get(f"/api/jobs/{job_id}").get_json()
            if state["status"] == "done":
                return state["result"]
            if state["status"] == "error":
                raise AssertionError(state["error"])
            time.sleep(0.05)
        raise AssertionError("job did not finish in time")

    return run
