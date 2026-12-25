"""Tests for v2 features: fall/harness/fire-smoke rules, equipment safety, camera slots, equipment API."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from fastapi.testclient import TestClient

from backend.app.ai.detector import Detection, normalize_class_name
from backend.app.ai.safety_engine import SafetyRulesEngine, SlotObjectTracker
from backend.app.config import DEFAULT_SETTINGS
from backend.app.db import SafetyDatabase
from backend.app.main import app

CLASSES = {"person", "hardhat", "no_hardhat", "vest", "no_vest", "no_harness", "harness",
           "fall_detected", "fire", "smoke", "machinery", "safety_cone"}


def _settings(**kw):
    s = dict(DEFAULT_SETTINGS)
    s.update(kw)
    return s


def test_normalize_v2_classes():
    assert normalize_class_name("Fall-Detected") == "fall_detected"
    assert normalize_class_name("No_Harness") == "no_harness"
    assert normalize_class_name("Fire") == "fire"
    assert normalize_class_name("smoke") == "smoke"
    assert normalize_class_name("default") == "ignore"
    assert normalize_class_name("NO-Hardhat") == "no_hardhat"


def test_no_harness_inside_scaffolding_zone():
    eng = SafetyRulesEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    zone = {"id": 1, "name": "Giàn giáo T5", "zone_type": "scaffolding_height", "enabled": True,
            "points": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]], "color": "#a855f7"}
    dets = [
        Detection("person", "Person", 0.9, (100, 100, 220, 380), track_id=1),
        Detection("hardhat", "Hardhat", 0.9, (130, 95, 190, 150)),
        Detection("vest", "Vest", 0.9, (115, 170, 205, 290)),
    ]
    r = eng.evaluate_frame(frame, dets, zones=[zone], settings=_settings(), model_classes=CLASSES, use_temporal=False)
    assert "NO_HARNESS" in r.workers[0].confirmed_violations
    assert r.new_events[0].severity == "critical"


def test_yolo_fall_detected_is_critical():
    eng = SafetyRulesEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [Detection("fall_detected", "Fall-Detected", 0.8, (100, 300, 330, 400))]
    r = eng.evaluate_frame(frame, dets, zones=[], settings=_settings(), model_classes=CLASSES, use_temporal=False)
    assert r.fall_count == 1
    assert any("FALL_DETECTED" in e.violation_types for e in r.new_events)


def test_kinematic_fall_detection():
    t = SlotObjectTracker()
    boxes = [(100, 100, 160, 300), (100, 140, 170, 300), (100, 220, 220, 300), (90, 260, 300, 320)]
    for b in boxes:
        d = [Detection("person", "Person", 0.9, b)]
        t.update(d, "person")
    assert t.did_person_fall_kinematics(d[0].track_id)


def test_fire_and_smoke_events_and_vest_suppression():
    eng = SafetyRulesEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [Detection("fire", "fire", 0.8, (300, 100, 400, 220)), Detection("smoke", "smoke", 0.7, (280, 20, 420, 110))]
    r = eng.evaluate_frame(frame, dets, zones=[], settings=_settings(), model_classes=CLASSES, use_temporal=False)
    codes = {c for e in r.new_events for c in e.violation_types}
    assert {"FIRE_DETECTED", "SMOKE_DETECTED"} <= codes

    # orange vest falsely detected as fire must be suppressed
    eng2 = SafetyRulesEngine()
    dets2 = [Detection("person", "Person", 0.9, (100, 100, 220, 380), track_id=1),
             Detection("vest", "Vest", 0.9, (115, 170, 205, 290)),
             Detection("fire", "fire", 0.6, (120, 180, 200, 280))]
    r2 = eng2.evaluate_frame(frame, dets2, zones=[], settings=_settings(), model_classes=CLASSES, use_temporal=False)
    assert not any("FIRE_DETECTED" in e.violation_types for e in r2.new_events)


def test_equipment_unsafe_op_and_barricade():
    eng = SafetyRulesEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [Detection("machinery", "machinery", 0.9, (200, 150, 420, 380))]
    unsafe = [{"code": "TB-VT-04"}]
    r = eng.evaluate_frame(frame, dets, zones=[], settings=_settings(check_equipment_barricade=True),
                           model_classes=CLASSES, unsafe_slot_equipment=unsafe, use_temporal=False)
    ev = next(e for e in r.new_events if "EQUIPMENT_UNSAFE_OP" in e.violation_types)
    assert "EQUIPMENT_NO_BARRICADE" in ev.violation_types
    assert ev.equipment_code == "TB-VT-04"
    assert ev.severity == "critical"


def test_db_equipment_health_and_slots(tmp_path):
    db = SafetyDatabase(db_path=tmp_path / "v2.db")
    assert len(db.list_camera_slots()) == 4
    eqs = {e["code"]: e for e in db.list_equipment()}
    assert eqs["TB-VT-04"]["inspection_health"] == "expired"
    assert eqs["TB-MX-02"]["inspection_health"] == "expiring_soon"
    assert [e["code"] for e in db.get_unsafe_equipment_for_slot(3)] == ["TB-VT-04"]
    assert db.get_equipment_summary()["expired"] >= 1
    z = db.create_zone("G", "scaffolding_height", [[0, 0], [1, 0], [1, 1]], camera_slot=2)
    assert z["camera_slot"] == 2 and db.list_zones(camera_slot=1) == []
    v = db.create_violation(camera_name="c", camera_slot=2, track_id=1, violation_types=["FIRE_DETECTED"],
                            severity="critical", status="confirmed", yolo_confidence=0.9)
    assert v["category"] == "fire_smoke"
    assert db.get_stats()["by_category"]["fire_smoke"] == 1


def test_camera_and_equipment_api():
    with TestClient(app) as c:
        cams = c.get("/api/cameras").json()
        assert set(cams["slots"].keys()) == {"1", "2", "3", "4"}
        assert c.put("/api/cameras/9", json={"name": "x"}).status_code == 400
        assert c.post("/api/cameras/2/start", json={"source_type": "rtsp", "source_value": "", "slot_id": 2}).status_code in (400, 422)

        code = f"TB-TEST-{date.today().strftime('%H%M%S%f')}"
        body = {"code": code, "name": "Xe tải ben test", "category": "vehicle", "camera_slot": 1,
                "last_inspection_date": date.today().isoformat(),
                "next_inspection_date": (date.today() + timedelta(days=200)).isoformat()}
        r = c.post("/api/equipment", json=body)
        assert r.status_code == 200 and r.json()["inspection_health"] == "valid"
        assert c.post("/api/equipment", json=body).status_code == 409
        eq_id = r.json()["id"]
        assert c.put(f"/api/equipment/{eq_id}", json={"status": "suspended"}).json()["status"] == "suspended"
        assert any(e["id"] == eq_id for e in c.get("/api/equipment").json()["equipment"])
        assert c.delete(f"/api/equipment/{eq_id}").status_code == 200
        assert c.delete(f"/api/equipment/{eq_id}").status_code == 404

        z = c.post("/api/zones", json={"camera_slot": 2, "name": "T", "zone_type": "scaffolding_height",
                                       "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}).json()
        assert z["camera_slot"] == 2
        c.delete(f"/api/zones/{z['id']}")


def test_multi_camera_grid_runs_and_stops():
    import time
    with TestClient(app) as c:
        st = c.post("/api/cameras/start-grid-demo").json()
        assert st["active_cameras"] == 4
        time.sleep(4)
        st = c.get("/api/cameras").json()
        assert all(s["running"] for s in st["slots"].values())
        assert sum(1 for s in st["slots"].values() if s["fps"] > 0) >= 3
        st = c.post("/api/cameras/stop-all").json()
        assert st["active_cameras"] == 0
