"""Unit tests for VisionGuard AI rules engine, class normalization, ROI, machinery proximity, and DB."""
from __future__ import annotations

import numpy as np
import pytest

from backend.app.ai.detector import Detection, normalize_class_name
from backend.app.ai.safety_engine import SafetyRulesEngine
from backend.app.ai.vlm_verifier import _extract_json_object
from backend.app.config import DEFAULT_SETTINGS
from backend.app.db import SafetyDatabase


def test_normalize_class_names():
    assert normalize_class_name("Hardhat") == "hardhat"
    assert normalize_class_name("NO-Hardhat") == "no_hardhat"
    assert normalize_class_name("Safety Vest") == "vest"
    assert normalize_class_name("NO-Safety Vest") == "no_vest"
    assert normalize_class_name("Mask") == "mask"
    assert normalize_class_name("NO-Mask") == "no_mask"
    assert normalize_class_name("Person") == "person"
    assert normalize_class_name("machinery") == "machinery"
    assert normalize_class_name("vehicle") == "vehicle"
    assert normalize_class_name("Safety Cone") == "safety_cone"


def test_ppe_violation_and_temporal_hysteresis():
    engine = SafetyRulesEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    settings = dict(DEFAULT_SETTINGS)
    settings["hysteresis_window"] = 4
    settings["hysteresis_min_hits"] = 3
    settings["alert_cooldown_sec"] = 30

    dets = [
        Detection("person", "Person", 0.92, (100, 100, 220, 360), track_id=7),
        Detection("no_hardhat", "NO-Hardhat", 0.88, (130, 95, 190, 150), track_id=None),
        Detection("vest", "Safety Vest", 0.85, (115, 170, 205, 290), track_id=None),
    ]
    model_classes = {"person", "hardhat", "no_hardhat", "vest", "no_vest"}

    # Frames 1 and 2: still checking (below min_hits=3)
    r1 = engine.evaluate_frame(frame, dets, zones=[], settings=settings, model_classes=model_classes, use_temporal=True)
    r2 = engine.evaluate_frame(frame, dets, zones=[], settings=settings, model_classes=model_classes, use_temporal=True)
    assert r1.workers[0].status == "checking"
    assert len(r1.new_events) == 0
    assert r2.workers[0].status == "checking"
    assert len(r2.new_events) == 0

    # Frame 3: confirmed! Event fired once
    r3 = engine.evaluate_frame(frame, dets, zones=[], settings=settings, model_classes=model_classes, use_temporal=True)
    assert r3.workers[0].status == "violation"
    assert r3.workers[0].confirmed_violations == ["NO_HARDHAT"]
    assert len(r3.new_events) == 1
    assert r3.new_events[0].track_id == 7

    # Frame 4: still violation, but suppressed by cooldown
    r4 = engine.evaluate_frame(frame, dets, zones=[], settings=settings, model_classes=model_classes, use_temporal=True)
    assert r4.workers[0].status == "violation"
    assert len(r4.new_events) == 0


def test_roi_intrusion_and_machinery_proximity():
    engine = SafetyRulesEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    settings = dict(DEFAULT_SETTINGS)
    zones = [
        {
            "id": 1,
            "name": "Vùng cần cẩu A",
            "zone_type": "crane_danger",
            "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.9], [0.1, 0.9]],
            "color": "#ef4444",
            "enabled": True,
        }
    ]
    dets = [
        Detection("person", "Person", 0.9, (120, 150, 220, 360), track_id=3),
        Detection("hardhat", "Hardhat", 0.9, (145, 140, 195, 185)),
        Detection("vest", "Safety Vest", 0.9, (130, 200, 210, 300)),
        Detection("machinery", "machinery", 0.87, (235, 140, 420, 380)),
    ]
    res = engine.evaluate_frame(
        frame,
        dets,
        zones=zones,
        settings=settings,
        model_classes={"person", "hardhat", "no_hardhat", "vest", "no_vest", "machinery"},
        use_temporal=False,
    )
    assert res.violating_workers == 1
    codes = set(res.workers[0].confirmed_violations)
    assert "ROI_INTRUSION" in codes
    assert "MACHINERY_PROXIMITY" in codes
    assert res.new_events[0].severity == "critical"


def test_json_extraction_from_vlm():
    raw = '<think>thinking...</think>\n```json\n{"confirmed": false, "severity": "low", "summary_vi": "Có đội mũ."}\n```'
    parsed = _extract_json_object(raw)
    assert parsed is not None
    assert parsed["confirmed"] is False
    assert parsed["summary_vi"] == "Có đội mũ."


def test_sqlite_database_crud(tmp_path):
    db = SafetyDatabase(db_path=tmp_path / "test.db")
    st = db.get_settings()
    assert st["vlm_provider"] == "ollama"

    db.update_settings({"conf_threshold": 0.42})
    assert db.get_settings()["conf_threshold"] == 0.42

    z = db.create_zone("Khu cấm 1", "restricted", [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]])
    assert z["id"] > 0
    assert len(db.list_zones()) == 1

    vio = db.create_violation(
        camera_name="CAM-1",
        track_id=5,
        violation_types=["NO_HARDHAT"],
        severity="high",
        status="pending_vlm",
        yolo_confidence=0.81,
    )
    updated = db.update_violation_vlm(
        vio["id"],
        status="confirmed",
        vlm_provider="ollama",
        vlm_model="qwen4:35b-a3b",
        vlm_confirmed=True,
        vlm_summary="Không đội mũ bảo hộ.",
    )
    assert updated["status"] == "confirmed"
    assert updated["vlm_confirmed"] is True
    assert db.get_stats()["confirmed_violations"] == 1
    csv_text = db.export_violations_csv()
    assert "Không đội mũ bảo hộ." in csv_text
