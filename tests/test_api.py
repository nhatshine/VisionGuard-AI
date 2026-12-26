"""Integration tests for VisionGuard AI FastAPI endpoints."""
from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_and_meta_endpoints():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert "active_model" in body

        r_meta = client.get("/api/meta")
        assert r_meta.status_code == 200
        meta = r_meta.json()
        assert len(meta["models"]) >= 1
        assert len(meta["samples"]["videos"]) >= 1
        assert len(meta["samples"]["images"]) >= 1


def test_zones_and_settings_crud():
    with TestClient(app) as client:
        # Create ROI zone
        r = client.post(
            "/api/zones",
            json={
                "name": "Test Zone ROI",
                "zone_type": "restricted",
                "points": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
                "color": "#ef4444",
                "enabled": True,
            },
        )
        assert r.status_code == 200
        zone_id = r.json()["id"]

        r_list = client.get("/api/zones")
        assert any(z["id"] == zone_id for z in r_list.json()["zones"])

        # Delete test ROI zone
        r_del = client.delete(f"/api/zones/{zone_id}")
        assert r_del.status_code == 200

        # Settings round-trip
        orig = client.get("/api/settings").json()
        r_upd = client.put("/api/settings", json={"conf_threshold": orig["conf_threshold"]})
        assert r_upd.status_code == 200


def test_sample_image_analysis_yolo_only():
    with TestClient(app) as client:
        r = client.post("/api/analyze/sample-image?name=construction_workers_2.jpg&run_vlm=false")
        assert r.status_code == 200
        data = r.json()
        assert data["annotated_url"].startswith("/snapshots/")
        assert data["total_workers"] >= 1
        # Clean up any test violations created during test
        for v in data.get("violations", []):
            client.delete(f"/api/violations/{v['id']}")


def test_root_html_served():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "VisionGuard AI" in r.text
