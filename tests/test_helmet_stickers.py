"""Tests for helmet safety sticker / label compliance detection, rules engine, VLM prompt, and settings."""
from __future__ import annotations

import cv2
import numpy as np

from backend.app.ai.detector import Detection, normalize_class_name
from backend.app.ai.helmet_inspector import HelmetStickerAnalyzer
from backend.app.ai.safety_engine import SafetyRulesEngine
from backend.app.ai.vlm_verifier import _build_verification_prompt
from backend.app.config import DEFAULT_SETTINGS, VIOLATION_META
from backend.app.db import SafetyDatabase


def _make_helmet_scene(
    *,
    helmet_box: tuple[int, int, int, int] = (140, 80, 260, 170),
    shell_bgr: tuple[int, int, int] = (20, 200, 240),  # yellow safety helmet
    stickers: list[tuple[float, float, float, float, tuple[int, int, int]]] | None = None,
    add_soft_glare: bool = False,
) -> np.ndarray:
    """Create a realistic synthetic BGR frame containing a construction helmet dome + optional stickers.

    `stickers` entries are `(rx1, ry1, rx2, ry2, bgr)` relative to `helmet_box` in [0, 1].
    """
    frame = np.full((480, 640, 3), (65, 72, 82), dtype=np.uint8)
    x1, y1, x2, y2 = helmet_box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, y1 + int(bh * 0.52)
    cv2.ellipse(frame, (cx, cy), (int(bw * 0.46), int(bh * 0.44)), 0, 0, 360, shell_bgr, -1)
    # Subtle helmet outline & brim so the crop has natural sharpness
    cv2.ellipse(frame, (cx, cy), (int(bw * 0.46), int(bh * 0.44)), 0, 0, 360, (15, 130, 160), 2)
    cv2.line(frame, (x1 + 4, y2 - 8), (x2 - 4, y2 - 8), (15, 110, 140), 3)

    if add_soft_glare:
        # Smooth bright white specular sheen (no sharp sticker border)
        glare = np.zeros_like(frame, dtype=np.float32)
        cv2.circle(glare, (cx - int(bw * 0.14), cy - int(bh * 0.12)), max(6, int(bw * 0.11)), (255, 255, 255), -1)
        glare = cv2.GaussianBlur(glare, (21, 21), 8.0)
        frame = np.clip(frame.astype(np.float32) + glare * 0.65, 0, 255).astype(np.uint8)

    for rx1, ry1, rx2, ry2, sbgr in stickers or []:
        sx1 = x1 + int(rx1 * bw)
        sy1 = y1 + int(ry1 * bh)
        sx2 = x1 + int(rx2 * bw)
        sy2 = y1 + int(ry2 * bh)
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), sbgr, -1)
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (25, 25, 25), 1)
    return frame


def test_normalize_helmet_sticker_classes():
    assert normalize_class_name("Helmet-Sticker") == "helmet_sticker"
    assert normalize_class_name("Reflective_Strip") == "helmet_sticker"
    assert normalize_class_name("Safety_Label") == "helmet_sticker"
    assert normalize_class_name("No_Sticker") == "no_helmet_sticker"
    assert normalize_class_name("Missing-Sticker") == "no_helmet_sticker"
    assert normalize_class_name("Unsafe Helmet") == "no_helmet_sticker"
    assert normalize_class_name("Hardhat") == "hardhat"
    assert "HELMET_MISSING_STICKERS" in VIOLATION_META


def test_helmet_analyzer_bare_helmet_flagged():
    hbox = (140, 80, 260, 170)
    frame = _make_helmet_scene(helmet_box=hbox, stickers=[])
    res = HelmetStickerAnalyzer.analyze(frame, hbox, min_required=2, min_px=36, sensitivity=0.50)
    assert res.inspectable is True
    assert res.dominant_color_vi == "Vàng"
    assert res.detected_count == 0
    assert res.missing_count == 2
    assert res.is_compliant is False
    assert "0/2" in res.summary_vi


def test_helmet_analyzer_one_of_two_stickers_flagged():
    hbox = (140, 80, 260, 170)
    # Only 1 green induction sticker on yellow helmet when 2 are required
    frame = _make_helmet_scene(
        helmet_box=hbox,
        stickers=[(0.25, 0.34, 0.43, 0.56, (35, 165, 35))],
    )
    res = HelmetStickerAnalyzer.analyze(frame, hbox, min_required=2, min_px=36, sensitivity=0.50)
    assert res.inspectable is True
    assert res.detected_count == 1
    assert res.missing_count == 1
    assert res.is_compliant is False
    assert len(res.sticker_boxes) == 1


def test_helmet_analyzer_two_stickers_passes():
    hbox = (140, 80, 260, 170)
    # 1 green induction sticker + 1 red/blue CR stamp + 1 white reflective strip
    frame = _make_helmet_scene(
        helmet_box=hbox,
        stickers=[
            (0.22, 0.34, 0.39, 0.54, (35, 165, 35)),   # green induction sticker
            (0.56, 0.34, 0.74, 0.54, (195, 45, 30)),   # blue CR / contractor decal
        ],
    )
    res = HelmetStickerAnalyzer.analyze(frame, hbox, min_required=2, min_px=36, sensitivity=0.50)
    assert res.inspectable is True
    assert res.detected_count >= 2
    assert res.missing_count == 0
    assert res.is_compliant is True


def test_helmet_analyzer_skips_distant_small_helmet():
    hbox = (100, 100, 122, 118)  # 22x18 px < min_px=36
    frame = _make_helmet_scene(helmet_box=hbox, stickers=[])
    res = HelmetStickerAnalyzer.analyze(frame, hbox, min_required=2, min_px=36)
    assert res.inspectable is False
    assert res.is_compliant is True
    assert res.method == "skipped_small"


def test_helmet_analyzer_rejects_soft_specular_glare():
    hbox = (140, 80, 260, 170)
    frame = _make_helmet_scene(helmet_box=hbox, stickers=[], add_soft_glare=True)
    res = HelmetStickerAnalyzer.analyze(frame, hbox, min_required=2, min_px=36, sensitivity=0.50)
    assert res.inspectable is True
    assert res.detected_count == 0
    assert res.is_compliant is False


def test_helmet_analyzer_fuses_yolo_sticker_detections():
    hbox = (140, 80, 260, 170)
    frame = _make_helmet_scene(helmet_box=hbox, stickers=[])
    yolo_stickers = [
        Detection("helmet_sticker", "Helmet-Sticker", 0.88, (165, 105, 188, 128)),
        Detection("helmet_sticker", "Reflective-Strip", 0.84, (205, 108, 232, 126)),
    ]
    res = HelmetStickerAnalyzer.analyze(frame, hbox, yolo_stickers=yolo_stickers, min_required=2)
    assert res.inspectable is True
    assert res.detected_count == 2
    assert res.is_compliant is True
    assert res.method == "yolo_sticker"


def test_rules_engine_triggers_helmet_missing_stickers_and_dual_zoom_snapshot():
    eng = SafetyRulesEngine()
    hbox = (150, 80, 260, 165)
    frame = _make_helmet_scene(helmet_box=hbox, stickers=[])
    settings = dict(DEFAULT_SETTINGS)
    settings["check_helmet_stickers"] = True
    settings["helmet_min_stickers"] = 2
    settings["helmet_sticker_min_px"] = 36

    dets = [
        Detection("person", "Person", 0.94, (120, 85, 290, 420), track_id=5),
        Detection("hardhat", "Hardhat", 0.91, hbox),
        Detection("vest", "Safety Vest", 0.89, (140, 200, 270, 340)),
    ]
    classes = {"person", "hardhat", "no_hardhat", "vest", "no_vest"}

    analysis = eng.evaluate_frame(frame, dets, zones=[], settings=settings, model_classes=classes, use_temporal=False)
    assert analysis.substandard_helmet_count == 1
    assert analysis.violating_workers == 1
    assert "HELMET_MISSING_STICKERS" in analysis.workers[0].confirmed_violations
    assert "NO_HARDHAT" not in analysis.workers[0].confirmed_violations
    assert len(analysis.new_events) == 1

    ev = analysis.new_events[0]
    assert ev.focus_bbox == hbox
    assert ev.metadata["detected_stickers"] == 0
    assert ev.metadata["required_stickers"] == 2
    assert "0 trên 2 tem dán" in ev.voice_alert

    # Dual-zoom evidence snapshot should be wider than scene-only and valid BGR image
    snap = SafetyRulesEngine.build_evidence_snapshot(
        frame,
        analysis.annotated_frame,
        ev.bbox,
        focus_bbox=ev.focus_bbox,
    )
    assert snap.shape[0] == 480
    assert snap.shape[1] > 640 + 300


def test_rules_engine_respects_toggle_off():
    eng = SafetyRulesEngine()
    hbox = (150, 80, 260, 165)
    frame = _make_helmet_scene(helmet_box=hbox, stickers=[])
    settings = dict(DEFAULT_SETTINGS)
    settings["check_helmet_stickers"] = False

    dets = [
        Detection("person", "Person", 0.94, (120, 85, 290, 420), track_id=5),
        Detection("hardhat", "Hardhat", 0.91, hbox),
        Detection("vest", "Safety Vest", 0.89, (140, 200, 270, 340)),
    ]
    classes = {"person", "hardhat", "no_hardhat", "vest", "no_vest"}
    analysis = eng.evaluate_frame(frame, dets, zones=[], settings=settings, model_classes=classes, use_temporal=False)
    assert analysis.violating_workers == 0
    assert analysis.substandard_helmet_count == 0


def test_vlm_prompt_includes_helmet_sticker_policy():
    prompt = _build_verification_prompt(
        violation_types=["HELMET_MISSING_STICKERS"],
        roi_name="",
        camera_name="CAM-01",
        track_id=5,
        helmet_context={
            "required_stickers": 3,
            "detected_stickers": 1,
            "required_labels": "Tem ATLĐ, Tem phản quang, Tem CR",
            "sticker_summary_vi": "Mũ Vàng: chỉ phát hiện 1/3 tem dán",
        },
    )
    assert "CHÍNH SÁCH TEM MŨ BẢO HỘ" in prompt
    assert "3 tem dán" in prompt
    assert "Tem ATLĐ, Tem phản quang, Tem CR" in prompt
    assert "helmet_stickers_found" in prompt
    assert "helmet_missing_labels" in prompt


def test_db_persists_helmet_sticker_settings(tmp_path):
    db = SafetyDatabase(db_path=tmp_path / "helmet.db")
    st = db.get_settings()
    assert st["check_helmet_stickers"] is True
    assert st["helmet_min_stickers"] == 2

    updated = db.update_settings(
        {
            "helmet_min_stickers": 3,
            "helmet_required_labels": "Tem đầu vào, Tem phản quang, Tem CR",
            "helmet_sticker_min_px": 44,
        }
    )
    assert updated["helmet_min_stickers"] == 3
    assert updated["helmet_required_labels"] == "Tem đầu vào, Tem phản quang, Tem CR"
    assert updated["helmet_sticker_min_px"] == 44
