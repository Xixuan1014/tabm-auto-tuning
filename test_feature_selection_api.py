import time

from fastapi.testclient import TestClient

from tabm_feature_selection_api import create_app


def test_feature_selection_job_runs_outside_request() -> None:
    def fake_selector(records):
        time.sleep(0.05)
        return [key for key in records[0] if key not in {"role", "flagy"}]

    app = create_app(selector=fake_selector)
    with TestClient(app) as client:
        response = client.post(
            "/feature-selection/jobs",
            json={
                "records": [
                    {"role": "train", "flagy": 0, "feature_a": 1.0},
                    {"role": "test", "flagy": 1, "feature_a": 2.0},
                ]
            },
        )
        assert response.status_code == 202
        job_id = response.json()["job_id"]

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            job = client.get(f"/feature-selection/jobs/{job_id}").json()
            if job["status"] == "succeeded":
                break
            time.sleep(0.01)

        assert job["status"] == "succeeded"
        assert job["result"] == ["feature_a"]


def test_feature_selection_rejects_missing_required_columns() -> None:
    app = create_app(selector=lambda records: [])
    with TestClient(app) as client:
        response = client.post(
            "/feature-selection/jobs",
            json={"records": [{"feature_a": 1.0}]},
        )
        assert response.status_code == 422
