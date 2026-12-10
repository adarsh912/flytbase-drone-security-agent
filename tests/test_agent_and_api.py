"""Automated unit and integration tests for the FlytBase Drone Security Analyst Agent."""

from __future__ import annotations

import io
from pathlib import Path
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(db_path=tmp_path / "test_index.db", frames_dir=tmp_path / "frames")
    return TestClient(app)


def test_truck_logged_and_indexed_correctly(client: TestClient) -> None:
    res = client.post("/api/scenarios/patrol_24h/run", json={"use_local_ollama": False})
    assert res.status_code == 200
    data = res.json()

    assert data["total_frames"] == 12
    assert any("Ford F150" in r for r in data["repeat_entities"])

    search_res = client.get("/api/index/search", params={"run_id": data["run_id"], "object": "truck"})
    assert search_res.status_code == 200
    hits = search_res.json()
    assert len(hits) >= 2
    assert any(h["log_entry"] == "Blue Ford F150 spotted at Garage, 12:00." for h in hits)


def test_alert_raised_at_midnight(client: TestClient) -> None:
    res = client.post("/api/scenarios/patrol_24h/run", json={"use_local_ollama": False})
    assert res.status_code == 200
    data = res.json()

    midnight_alerts = [a for a in data["alerts"] if a["timestamp"] <= "00:05"]
    assert len(midnight_alerts) >= 2
    assert any(
        a["severity"] == "CRITICAL" and a["rule_triggered"] == "AFTER_HOURS_LOITERING"
        for a in midnight_alerts
    )


def test_daytime_logistics_avoids_false_loitering(client: TestClient) -> None:
    res = client.post("/api/scenarios/daytime_logistics/run", json={"use_local_ollama": False})
    assert res.status_code == 200
    data = res.json()

    loitering = [
        a for a in data["alerts"] if "LOITER" in a["rule_triggered"] or "DWELL" in a["rule_triggered"]
    ]
    assert loitering == []
    assert any("Blue Ford F150" in r for r in data["repeat_entities"])


def test_edge_triage_savings_and_followup_qa(client: TestClient) -> None:
    res = client.post("/api/scenarios/patrol_24h/run", json={"use_local_ollama": False})
    data = res.json()
    assert data["edge_skipped_frames"] >= 4
    assert data["compute_savings_pct"] > 30.0

    qa = client.post(
        "/api/qa",
        json={
            "run_id": data["run_id"],
            "question": "What objects were in the video?",
            "use_local_ollama": False,
        },
    )
    assert qa.status_code == 200
    qa_data = qa.json()
    assert "truck" in qa_data["answer"].lower()
    assert len(qa_data["cited_frames"]) > 0


def test_dynamic_injection_and_emergency_alerts(client: TestClient) -> None:
    run = client.post("/api/scenarios/patrol_24h/run", json={"use_local_ollama": False}).json()

    inj = client.post(
        "/api/frames/analyze",
        json={
            "run_id": run["run_id"],
            "timestamp": "23:45",
            "zone": "Warehouse",
            "altitude_m": 15.0,
            "battery_pct": 14.0,
            "wind_mps": 4.0,
            "motion_score": 0.9,
            "scene_description": "Blue Ford F150 near Warehouse smoke plume.",
            "detected_objects": ["truck", "smoke"],
            "entity_label": "Blue Ford F150",
            "thermal_anomaly": True,
            "use_local_ollama": False,
        },
    )
    assert inj.status_code == 200
    updated = inj.json()
    assert updated["total_frames"] == 13
    last_frame = updated["frames"][-1]
    assert last_frame["visit_count"] == 3
    rules = {a["rule_triggered"] for a in last_frame["alerts"]}
    assert "CROSS_FRAME_REPEAT_ENTITY" in rules
    assert "THERMAL_FIRE_HAZARD" in rules
    assert "DRONE_TELEMETRY_SAFETY" in rules


def test_image_upload_free_cv_endpoint(client: TestClient) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (80, 60), (220, 60, 20)).save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/frames/upload",
        data={"timestamp": "00:01", "zone": "Main Gate", "use_local_ollama": "false"},
        files={"file": ("thermal.png", buf, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["total_frames"] == 1
    assert data["frames"][0]["image_url"].startswith("/frames/uploads/")
    assert "thermal" in data["frames"][0]["detected_objects"]


def test_benchmark_and_selftest_endpoints(client: TestClient) -> None:
    bench = client.post("/api/experiments/benchmark").json()
    assert bench["baseline"]["heavy_inferences"] == 12
    assert bench["hybrid"]["heavy_inferences"] < 12
    assert bench["hybrid"]["api_cost_usd"] == 0.0
    assert "100%" in bench["hybrid"]["repeat_visit_accuracy"]

    self_res = client.post("/api/selftest").json()
    assert self_res["all_passed"] is True
    assert self_res["passed_count"] == self_res["total_count"]
