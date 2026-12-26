"""Safety & Equipment Rules Engine:
- Per-camera isolated multi-object IoU + centroid tracker (safe for 2x2 simultaneous cameras)
- PPE-to-worker association + Safety Harness + Scaffolding Fall (YOLO + posture kinematics)
- Fire & Smoke hazard detection (with hi-vis vest false-alarm suppression)
- Equipment Safety rules (Machinery proximity, Missing safety-cone barricade, Expired/Suspended equipment operation)
- Per-camera ROI polygon enforcement & Unicode Vietnamese frame annotation
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..config import SEVERITY_RANK, VIOLATION_META
from .detector import Detection
from .helmet_inspector import HelmetStickerAnalyzer, HelmetStickerResult


def _box_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    inter = _intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / max(1e-6, union)


def _containment(
    item: tuple[float, float, float, float],
    container: tuple[float, float, float, float],
    *,
    expand_top_ratio: float = 0.0,
    expand_side_ratio: float = 0.08,
) -> float:
    px1, py1, px2, py2 = container
    ph = max(1.0, py2 - py1)
    pw = max(1.0, px2 - px1)
    expanded = (
        px1 - pw * expand_side_ratio,
        py1 - ph * expand_top_ratio,
        px2 + pw * expand_side_ratio,
        py2 + ph * 0.06,
    )
    area = _box_area(item)
    if area <= 1e-6:
        return 0.0
    return _intersection_area(item, expanded) / area


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return (68, 68, 239)
    r = int(c[0:2], 16)
    g = int(c[2:4], 16)
    b = int(c[4:6], 16)
    return (b, g, r)


def _load_vietnamese_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = _load_vietnamese_font(size)
    return _FONT_CACHE[size]


@dataclass
class _TrackState:
    track_id: int
    cls_group: str
    bbox: tuple[float, float, float, float]
    missed: int = 0
    bbox_history: deque[tuple[float, float, float, float]] = field(
        default_factory=lambda: deque(maxlen=10)
    )


class SlotObjectTracker:
    """Lightweight per-camera IoU + centroid multi-object tracker.

    Guarantees complete track isolation across 4 concurrent cameras in a 2x2 grid
    and retains recent bbox history for kinematic scaffolding-fall detection.
    """

    def __init__(self, max_missed: int = 12, iou_thresh: float = 0.22) -> None:
        self.max_missed = max_missed
        self.iou_thresh = iou_thresh
        self._next_id = 1
        self._tracks: dict[int, _TrackState] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection], cls_group: str) -> list[Detection]:
        group_tracks = [t for t in self._tracks.values() if t.cls_group == cls_group]

        # Build candidate score matrix (IoU + normalized center proximity bonus)
        pairs: list[tuple[float, int, int]] = []
        for d_idx, det in enumerate(detections):
            if det.track_id is not None:
                continue
            dx = 0.5 * (det.bbox[0] + det.bbox[2])
            dy = 0.5 * (det.bbox[1] + det.bbox[3])
            diag = max(20.0, math.hypot(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1]))
            for t_idx, tr in enumerate(group_tracks):
                ov = _iou(det.bbox, tr.bbox)
                tx = 0.5 * (tr.bbox[0] + tr.bbox[2])
                ty = 0.5 * (tr.bbox[1] + tr.bbox[3])
                dist_ratio = math.hypot(dx - tx, dy - ty) / diag
                score = ov + (max(0.0, 0.35 - dist_ratio * 0.35) if dist_ratio < 0.9 else 0.0)
                if ov >= self.iou_thresh or dist_ratio < 0.55:
                    pairs.append((score, d_idx, t_idx))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matched_dets: set[int] = set()
        matched_tracks: set[int] = set()

        for _, d_idx, t_idx in pairs:
            if d_idx in matched_dets or t_idx in matched_tracks:
                continue
            tr = group_tracks[t_idx]
            det = detections[d_idx]
            det.track_id = tr.track_id
            tr.bbox = det.bbox
            tr.missed = 0
            tr.bbox_history.append(det.bbox)
            matched_dets.add(d_idx)
            matched_tracks.add(t_idx)

        # Initialize new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if det.track_id is not None:
                # Caller already provided an explicit track_id (e.g. unit test)
                tid = det.track_id
                tr = self._tracks.get(tid)
                if tr is None:
                    tr = _TrackState(track_id=tid, cls_group=cls_group, bbox=det.bbox)
                    self._tracks[tid] = tr
                else:
                    tr.bbox = det.bbox
                    tr.missed = 0
                tr.bbox_history.append(det.bbox)
                continue
            if d_idx not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                det.track_id = tid
                tr = _TrackState(track_id=tid, cls_group=cls_group, bbox=det.bbox)
                tr.bbox_history.append(det.bbox)
                self._tracks[tid] = tr

        # Age unmatched tracks in this group
        for t_idx, tr in enumerate(group_tracks):
            if t_idx not in matched_tracks:
                tr.missed += 1
                if tr.missed > self.max_missed:
                    self._tracks.pop(tr.track_id, None)

        return detections

    def did_person_fall_kinematics(self, track_id: int) -> bool:
        """Detect rapid upright -> horizontal transition indicative of falling from scaffolding."""
        tr = self._tracks.get(track_id)
        if tr is None or len(tr.bbox_history) < 4:
            return False
        oldest = tr.bbox_history[0]
        latest = tr.bbox_history[-1]
        ow = max(1.0, oldest[2] - oldest[0])
        oh = max(1.0, oldest[3] - oldest[1])
        lw = max(1.0, latest[2] - latest[0])
        lh = max(1.0, latest[3] - latest[1])
        was_upright = (oh / ow) >= 1.35
        now_horizontal = (lw / lh) >= 1.30
        old_cy = 0.5 * (oldest[1] + oldest[3])
        new_cy = 0.5 * (latest[1] + latest[3])
        dropped_down = (new_cy - old_cy) >= (0.20 * oh)
        return bool(was_upright and now_horizontal and dropped_down)


@dataclass
class WorkerEvaluation:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    ppe_items: list[str] = field(default_factory=list)
    raw_violations: list[str] = field(default_factory=list)
    confirmed_violations: list[str] = field(default_factory=list)
    roi_names: list[str] = field(default_factory=list)
    near_machinery: bool = False
    is_fallen: bool = False
    helmet_bbox: tuple[float, float, float, float] | None = None
    helmet_sticker_info: HelmetStickerResult | None = None
    status: str = "ok"  # ok | checking | violation
    max_violation_conf: float = 0.0


@dataclass
class ViolationEvent:
    track_id: int
    bbox: tuple[float, float, float, float]
    violation_types: list[str]
    severity: str
    confidence: float
    roi_name: str
    voice_alert: str
    equipment_code: str = ""
    focus_bbox: tuple[float, float, float, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameAnalysis:
    annotated_frame: np.ndarray
    workers: list[WorkerEvaluation]
    machinery_count: int
    cone_count: int
    fire_smoke_count: int
    fall_count: int
    total_workers: int
    compliant_workers: int
    violating_workers: int
    compliance_rate: float
    new_events: list[ViolationEvent]
    active_violation_counts: dict[str, int]
    substandard_helmet_count: int = 0


class SafetyRulesEngine:
    """Evaluates PPE, Fall/Harness, Fire/Smoke, ROI zones, and Equipment Safety per camera."""

    def __init__(self) -> None:
        self.tracker = SlotObjectTracker()
        self._history: dict[tuple[int, str], deque[bool]] = {}
        self._last_seen: dict[int, float] = {}
        self._cooldowns: dict[tuple[int, str], float] = {}
        self._virtual_id_counter = 90000

    def reset(self) -> None:
        self.tracker.reset()
        self._history.clear()
        self._last_seen.clear()
        self._cooldowns.clear()
        self._virtual_id_counter = 90000

    def _confirm_with_hysteresis(
        self,
        entity_id: int,
        code: str,
        is_hit: bool,
        *,
        win_size: int,
        min_hits: int,
        fast_confirm: bool = False,
    ) -> bool:
        key = (entity_id, code)
        dq = self._history.get(key)
        if dq is None or dq.maxlen != win_size:
            dq = deque(dq or [], maxlen=win_size)
            self._history[key] = dq
        dq.append(is_hit)
        req = max(2, min_hits - 1) if fast_confirm else min_hits
        return sum(dq) >= min(win_size, req)

    def _can_emit_alert(self, entity_id: int, codes: list[str], cooldown_sec: float, use_temporal: bool) -> bool:
        now = time.monotonic()
        v_key = "+".join(sorted(codes))
        cd_key = (entity_id, v_key)
        last_alert = self._cooldowns.get(cd_key, 0.0)
        if (not use_temporal) or (now - last_alert >= cooldown_sec):
            self._cooldowns[cd_key] = now
            return True
        return False

    def evaluate_frame(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        *,
        zones: list[dict[str, Any]],
        settings: dict[str, Any],
        model_classes: set[str],
        unsafe_slot_equipment: list[dict[str, Any]] | None = None,
        camera_label: str = "VisionGuard AI",
        use_temporal: bool = True,
        fps: float = 0.0,
    ) -> FrameAnalysis:
        h, w = frame.shape[:2]
        now = time.monotonic()

        persons = [d for d in detections if d.cls_key == "person"]
        ppe_items = [
            d
            for d in detections
            if d.cls_key
            in ("hardhat", "no_hardhat", "vest", "no_vest", "mask", "no_mask", "harness", "no_harness")
        ]
        yolo_sticker_dets = [d for d in detections if d.cls_key == "helmet_sticker"]
        yolo_no_sticker_dets = [d for d in detections if d.cls_key == "no_helmet_sticker"]
        fall_boxes = [d for d in detections if d.cls_key == "fall_detected"]
        machinery = [d for d in detections if d.cls_key in ("machinery", "vehicle")]
        cones = [d for d in detections if d.cls_key == "safety_cone"]
        raw_fire_smoke = [d for d in detections if d.cls_key in ("fire", "smoke")]

        # Suppress false 'fire' detections that simply sit on orange hi-vis vests or hardhats
        vest_or_hat_boxes = [d.bbox for d in ppe_items if d.cls_key in ("vest", "hardhat", "no_vest")]
        fire_smoke: list[Detection] = []
        for fs in raw_fire_smoke:
            if fs.cls_key == "fire" and any(_containment(fs.bbox, vb) >= 0.55 for vb in vest_or_hat_boxes):
                continue
            fire_smoke.append(fs)

        if use_temporal:
            persons = self.tracker.update(persons, "person")
            machinery = self.tracker.update(machinery, "equipment")
            fire_smoke = self.tracker.update(fire_smoke, "fire_smoke")
            fall_boxes = self.tracker.update(fall_boxes, "fall")

        workers: list[WorkerEvaluation] = []
        for idx, p in enumerate(persons):
            tid = p.track_id if p.track_id is not None else (idx + 1)
            workers.append(WorkerEvaluation(track_id=tid, bbox=p.bbox, confidence=p.confidence))

        # 1. Associate PPE & Harness boxes with tracked workers
        worker_item_scores: list[dict[str, float]] = [{} for _ in workers]
        worker_helmet_boxes: list[tuple[float, float, float, float] | None] = [None for _ in workers]
        unmatched_negative_items: list[Detection] = []

        for item in ppe_items:
            expand_top = 0.22 if "hardhat" in item.cls_key else 0.05
            best_idx = -1
            best_score = 0.0
            for idx, wk in enumerate(workers):
                score = _containment(item.bbox, wk.bbox, expand_top_ratio=expand_top)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx >= 0 and best_score >= 0.18:
                prev = worker_item_scores[best_idx].get(item.cls_key, 0.0)
                if item.confidence > prev:
                    worker_item_scores[best_idx][item.cls_key] = item.confidence
                    if item.cls_key == "hardhat":
                        worker_helmet_boxes[best_idx] = item.bbox
            elif item.cls_key in ("no_hardhat", "no_vest", "no_mask", "no_harness") and item.confidence >= max(
                0.42, float(settings.get("conf_threshold", 0.35))
            ):
                unmatched_negative_items.append(item)

        for item in unmatched_negative_items:
            if any(_containment(item.bbox, wk.bbox, expand_top_ratio=0.25) >= 0.15 for wk in workers):
                continue
            ix1, iy1, ix2, iy2 = item.bbox
            iw, ih = ix2 - ix1, iy2 - iy1
            vx1 = max(0.0, ix1 - iw * 0.4)
            vy1 = max(0.0, iy1 - ih * 0.2)
            vx2 = min(float(w), ix2 + iw * 0.4)
            vy2 = min(float(h), iy2 + ih * 2.0)
            tid = item.track_id if item.track_id is not None else (self._virtual_id_counter + len(workers))
            workers.append(WorkerEvaluation(track_id=tid, bbox=(vx1, vy1, vx2, vy2), confidence=item.confidence))
            worker_item_scores.append({item.cls_key: item.confidence})
            worker_helmet_boxes.append(None)

        # Standalone positive hardhat (close-up helmet photo where no full-body `person` box was detected)
        if not workers:
            for item in ppe_items:
                if item.cls_key != "hardhat":
                    continue
                ix1, iy1, ix2, iy2 = item.bbox
                iw, ih = ix2 - ix1, iy2 - iy1
                vx1 = max(0.0, ix1 - iw * 0.35)
                vy1 = max(0.0, iy1 - ih * 0.15)
                vx2 = min(float(w), ix2 + iw * 0.35)
                vy2 = min(float(h), iy2 + ih * 1.4)
                tid = item.track_id if item.track_id is not None else (self._virtual_id_counter + len(workers))
                workers.append(WorkerEvaluation(track_id=tid, bbox=(vx1, vy1, vx2, vy2), confidence=item.confidence))
                worker_item_scores.append({"hardhat": item.confidence})
                worker_helmet_boxes.append(item.bbox)

        # Associate Fall-Detected boxes to workers (or create virtual fallen worker if standalone)
        unmatched_falls: list[Detection] = []
        for fb in fall_boxes:
            best_idx = -1
            best_ov = 0.0
            for idx, wk in enumerate(workers):
                ov = max(_iou(fb.bbox, wk.bbox), _containment(fb.bbox, wk.bbox, expand_side_ratio=0.15))
                if ov > best_ov:
                    best_ov = ov
                    best_idx = idx
            if best_idx >= 0 and best_ov >= 0.18:
                worker_item_scores[best_idx]["fall_detected"] = max(
                    worker_item_scores[best_idx].get("fall_detected", 0.0), fb.confidence
                )
            else:
                unmatched_falls.append(fb)

        for fb in unmatched_falls:
            tid = (fb.track_id + 70000) if fb.track_id is not None else (75000 + len(workers))
            workers.append(WorkerEvaluation(track_id=tid, bbox=fb.bbox, confidence=fb.confidence, is_fallen=True))
            worker_item_scores.append({"fall_detected": fb.confidence})
            worker_helmet_boxes.append(None)

        # 2. Precompute pixel polygons for enabled ROI zones
        active_zones: list[tuple[dict[str, Any], np.ndarray]] = []
        for z in zones:
            if not z.get("enabled", True):
                continue
            pts = z.get("points") or []
            if len(pts) < 3:
                continue
            poly = np.array([[int(px * w), int(py * h)] for px, py in pts], dtype=np.int32)
            active_zones.append((z, poly))

        # 3. Precompute expanded danger zones around machinery / vehicles
        buf_ratio = float(settings.get("machinery_buffer_ratio", 0.30))
        machinery_danger_boxes: list[tuple[Detection, tuple[float, float, float, float]]] = []
        for m in machinery:
            mx1, my1, mx2, my2 = m.bbox
            diag = math.hypot(mx2 - mx1, my2 - my1)
            pad = diag * buf_ratio * 0.5
            danger = (
                max(0.0, mx1 - pad),
                max(0.0, my1 - pad * 0.6),
                min(float(w), mx2 + pad),
                min(float(h), my2 + pad * 0.6),
            )
            machinery_danger_boxes.append((m, danger))

        # 4. Enabled rule flags
        check_hardhat = bool(settings.get("check_no_hardhat", True))
        check_helmet_stickers = bool(settings.get("check_helmet_stickers", True))
        helmet_min_stickers = max(1, int(settings.get("helmet_min_stickers", 2)))
        helmet_sticker_min_px = max(16, int(settings.get("helmet_sticker_min_px", 36)))
        helmet_sticker_sensitivity = float(settings.get("helmet_sticker_sensitivity", 0.50))
        helmet_required_labels = str(
            settings.get("helmet_required_labels", "Tem huấn luyện ATLĐ, Tem phản quang, Tem kiểm định CR")
        ).strip()
        check_vest = bool(settings.get("check_no_vest", True))
        check_mask = bool(settings.get("check_no_mask", False))
        check_harness = bool(settings.get("check_no_harness", True))
        check_fall = bool(settings.get("check_fall_detected", True))
        check_fire = bool(settings.get("check_fire_smoke", True))
        check_roi = bool(settings.get("check_roi_intrusion", True))
        check_machinery = bool(settings.get("check_machinery_proximity", True))
        check_barricade = bool(settings.get("check_equipment_barricade", False))
        check_unsafe_eq = bool(settings.get("check_equipment_unsafe_op", True))

        model_has_no_hardhat = "no_hardhat" in model_classes
        model_has_no_vest = "no_vest" in model_classes
        model_has_no_mask = "no_mask" in model_classes
        model_has_no_harness = "no_harness" in model_classes

        win_size = max(1, int(settings.get("hysteresis_window", 6)))
        min_hits = max(1, min(win_size, int(settings.get("hysteresis_min_hits", 3))))
        cooldown_sec = max(3.0, float(settings.get("alert_cooldown_sec", 20)))

        new_events: list[ViolationEvent] = []
        active_violation_counts: dict[str, int] = {}

        # 5. Evaluate each worker (PPE + Helmet Sticker Compliance + Scaffolding Height Harness + Fall + ROI + Machinery Proximity)
        for wk, scores, hbox in zip(workers, worker_item_scores, worker_helmet_boxes):
            self._last_seen[wk.track_id] = now
            wk.ppe_items = sorted(scores.keys())
            wk.helmet_bbox = hbox
            raw_viols: list[tuple[str, float]] = []

            x1, y1, x2, y2 = wk.bbox
            foot_pt = (float((x1 + x2) / 2.0), float(y2))
            center_pt = (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))
            in_restricted_zones: list[str] = []
            in_scaffolding_zones: list[str] = []

            for z, poly in active_zones:
                inside_foot = cv2.pointPolygonTest(poly, foot_pt, False) >= 0
                inside_center = cv2.pointPolygonTest(poly, center_pt, False) >= 0
                if inside_foot or inside_center:
                    wk.roi_names.append(z["name"])
                    ztype = z.get("zone_type", "restricted")
                    if ztype in ("restricted", "crane_danger"):
                        in_restricted_zones.append(z["name"])
                    elif ztype == "scaffolding_height":
                        in_scaffolding_zones.append(z["name"])

            # Hardhat
            missing_hardhat = False
            if check_hardhat:
                pos = scores.get("hardhat", 0.0)
                neg = scores.get("no_hardhat", 0.0)
                if model_has_no_hardhat:
                    if neg > 0.0 and neg >= pos:
                        missing_hardhat = True
                        raw_viols.append(("NO_HARDHAT", neg))
                elif pos == 0.0 and "fall_detected" not in scores:
                    missing_hardhat = True
                    raw_viols.append(("NO_HARDHAT", wk.confidence))

            # Helmet safety stickers / labels check (only when wearing a detected hardhat)
            if check_helmet_stickers and hbox is not None and not missing_hardhat:
                matched_stickers = [
                    sd
                    for sd in yolo_sticker_dets
                    if _containment(sd.bbox, hbox, expand_top_ratio=0.10, expand_side_ratio=0.10) >= 0.30
                ]
                matched_no_sticker_conf = max(
                    (
                        ns.confidence
                        for ns in yolo_no_sticker_dets
                        if _containment(ns.bbox, hbox, expand_top_ratio=0.12, expand_side_ratio=0.12) >= 0.25
                        or _iou(ns.bbox, hbox) >= 0.25
                    ),
                    default=0.0,
                )
                sticker_res = HelmetStickerAnalyzer.analyze(
                    frame,
                    hbox,
                    yolo_stickers=matched_stickers,
                    yolo_missing_conf=matched_no_sticker_conf,
                    min_required=helmet_min_stickers,
                    min_px=helmet_sticker_min_px,
                    sensitivity=helmet_sticker_sensitivity,
                )
                wk.helmet_sticker_info = sticker_res
                if sticker_res.inspectable and not sticker_res.is_compliant:
                    raw_viols.append(("HELMET_MISSING_STICKERS", sticker_res.confidence))

            # Vest
            if check_vest:
                pos = scores.get("vest", 0.0)
                neg = scores.get("no_vest", 0.0)
                if model_has_no_vest:
                    if neg > 0.0 and neg >= pos:
                        raw_viols.append(("NO_VEST", neg))
                elif pos == 0.0 and "fall_detected" not in scores:
                    raw_viols.append(("NO_VEST", wk.confidence))

            # Mask
            if check_mask:
                pos = scores.get("mask", 0.0)
                neg = scores.get("no_mask", 0.0)
                if model_has_no_mask:
                    if neg > 0.0 and neg >= pos:
                        raw_viols.append(("NO_MASK", neg))
                elif pos == 0.0:
                    raw_viols.append(("NO_MASK", wk.confidence))

            # Safety Harness (direct No_Harness detection OR working inside scaffolding_height ROI without harness)
            if check_harness:
                pos_h = scores.get("harness", 0.0)
                neg_h = scores.get("no_harness", 0.0)
                if neg_h >= 0.40 and neg_h >= pos_h:
                    raw_viols.append(("NO_HARNESS", neg_h))
                elif in_scaffolding_zones and pos_h == 0.0:
                    # No model detects a positive harness reliably, so inside a mandatory-harness
                    # scaffolding zone absence of evidence is flagged and the VLM verifies it.
                    raw_viols.append(("NO_HARNESS", max(0.75, neg_h or wk.confidence)))

            # Scaffolding Fall / Man-down (YOLO Fall-Detected OR kinematic rapid upright->horizontal drop)
            if check_fall:
                fall_conf = scores.get("fall_detected", 0.0)
                kinematic_fall = use_temporal and self.tracker.did_person_fall_kinematics(wk.track_id)
                if fall_conf >= 0.35 or kinematic_fall:
                    wk.is_fallen = True
                    raw_viols.append(("FALL_DETECTED", max(fall_conf, 0.82 if kinematic_fall else 0.0)))

            # ROI intrusion
            if check_roi and in_restricted_zones:
                raw_viols.append(("ROI_INTRUSION", max(0.85, wk.confidence)))

            # Machinery proximity
            if check_machinery and machinery_danger_boxes:
                for m_det, danger_box in machinery_danger_boxes:
                    if _intersection_area(wk.bbox, danger_box) > 0.0:
                        wk.near_machinery = True
                        raw_viols.append(("MACHINERY_PROXIMITY", min(wk.confidence, m_det.confidence)))
                        break

            raw_codes = [code for code, _ in raw_viols]
            wk.raw_violations = raw_codes
            wk.max_violation_conf = max((c for _, c in raw_viols), default=wk.confidence)

            all_worker_codes = (
                "NO_HARDHAT",
                "HELMET_MISSING_STICKERS",
                "NO_VEST",
                "NO_MASK",
                "NO_HARNESS",
                "FALL_DETECTED",
                "ROI_INTRUSION",
                "MACHINERY_PROXIMITY",
            )
            fast_codes = {"FALL_DETECTED", "ROI_INTRUSION", "MACHINERY_PROXIMITY"}

            if use_temporal:
                confirmed: list[str] = []
                for code in all_worker_codes:
                    if self._confirm_with_hysteresis(
                        wk.track_id,
                        code,
                        code in raw_codes,
                        win_size=win_size,
                        min_hits=min_hits,
                        fast_confirm=(code in fast_codes),
                    ):
                        confirmed.append(code)
                wk.confirmed_violations = confirmed
                wk.status = "violation" if confirmed else ("checking" if raw_codes else "ok")
            else:
                wk.confirmed_violations = list(raw_codes)
                wk.status = "violation" if raw_codes else "ok"

            for code in wk.confirmed_violations:
                active_violation_counts[code] = active_violation_counts.get(code, 0) + 1

            if wk.confirmed_violations and self._can_emit_alert(
                wk.track_id, wk.confirmed_violations, cooldown_sec, use_temporal
            ):
                sev = self._highest_severity(wk.confirmed_violations)
                roi_str = ", ".join(wk.roi_names)
                ev_meta: dict[str, Any] = {}
                focus_box: tuple[float, float, float, float] | None = None
                if "HELMET_MISSING_STICKERS" in wk.confirmed_violations and wk.helmet_sticker_info is not None:
                    hsi = wk.helmet_sticker_info
                    focus_box = wk.helmet_bbox
                    ev_meta = {
                        "helmet_color_vi": hsi.dominant_color_vi,
                        "detected_stickers": hsi.detected_count,
                        "required_stickers": hsi.required_count,
                        "missing_stickers": hsi.missing_count,
                        "sticker_method": hsi.method,
                        "sticker_summary_vi": hsi.summary_vi,
                        "required_labels": helmet_required_labels,
                    }
                voice = self._build_default_voice_alert(
                    wk.track_id,
                    wk.confirmed_violations,
                    roi_str,
                    helmet_info=wk.helmet_sticker_info,
                )
                new_events.append(
                    ViolationEvent(
                        track_id=wk.track_id,
                        bbox=wk.bbox,
                        violation_types=list(wk.confirmed_violations),
                        severity=sev,
                        confidence=wk.max_violation_conf,
                        roi_name=roi_str,
                        voice_alert=voice,
                        focus_bbox=focus_box,
                        metadata=ev_meta,
                    )
                )

        # 6. Scene-level Fire & Smoke Events
        confirmed_fire_smoke: list[Detection] = []
        if check_fire:
            for idx, fs in enumerate(fire_smoke):
                fs_id = 80000 + (fs.track_id if fs.track_id is not None else (idx + 1))
                code = "FIRE_DETECTED" if fs.cls_key == "fire" else "SMOKE_DETECTED"
                is_conf = (
                    self._confirm_with_hysteresis(
                        fs_id, code, True, win_size=win_size, min_hits=min_hits, fast_confirm=True
                    )
                    if use_temporal
                    else True
                )
                if is_conf:
                    confirmed_fire_smoke.append(fs)
                    active_violation_counts[code] = active_violation_counts.get(code, 0) + 1
                    if self._can_emit_alert(fs_id, [code], cooldown_sec, use_temporal):
                        new_events.append(
                            ViolationEvent(
                                track_id=fs.track_id or (idx + 1),
                                bbox=fs.bbox,
                                violation_types=[code],
                                severity=VIOLATION_META[code]["severity"],
                                confidence=fs.confidence,
                                roi_name="",
                                voice_alert=f"Báo động khẩn cấp! {VIOLATION_META[code]['label_vi']} tại {camera_label}.",
                            )
                        )

        # 7. Dedicated Equipment Safety Rules (Expired/Suspended Operation & Missing Barricade Cones)
        unsafe_eq_list = unsafe_slot_equipment or []
        if machinery:
            for idx, m_det in enumerate(machinery):
                eq_entity_id = 60000 + (m_det.track_id if m_det.track_id is not None else (idx + 1))
                eq_codes: list[str] = []
                linked_eq_code = ""

                if check_unsafe_eq and unsafe_eq_list:
                    linked_eq_code = unsafe_eq_list[0]["code"]
                    is_conf = (
                        self._confirm_with_hysteresis(
                            eq_entity_id,
                            "EQUIPMENT_UNSAFE_OP",
                            True,
                            win_size=win_size,
                            min_hits=min_hits,
                            fast_confirm=True,
                        )
                        if use_temporal
                        else True
                    )
                    if is_conf:
                        eq_codes.append("EQUIPMENT_UNSAFE_OP")

                if check_barricade and len(cones) == 0:
                    is_conf_b = (
                        self._confirm_with_hysteresis(
                            eq_entity_id,
                            "EQUIPMENT_NO_BARRICADE",
                            True,
                            win_size=win_size,
                            min_hits=min_hits,
                        )
                        if use_temporal
                        else True
                    )
                    if is_conf_b:
                        eq_codes.append("EQUIPMENT_NO_BARRICADE")

                for c in eq_codes:
                    active_violation_counts[c] = active_violation_counts.get(c, 0) + 1

                if eq_codes and self._can_emit_alert(eq_entity_id, eq_codes, max(30.0, cooldown_sec), use_temporal):
                    sev = self._highest_severity(eq_codes)
                    eq_title = f" ({linked_eq_code})" if linked_eq_code else ""
                    labels = " và ".join(VIOLATION_META[c]["voice_vi"] for c in eq_codes)
                    new_events.append(
                        ViolationEvent(
                            track_id=m_det.track_id or (idx + 1),
                            bbox=m_det.bbox,
                            violation_types=eq_codes,
                            severity=sev,
                            confidence=m_det.confidence,
                            roi_name="",
                            equipment_code=linked_eq_code,
                            voice_alert=f"Cảnh báo an toàn thiết bị{eq_title}! Phát hiện {labels}.",
                        )
                    )

        # Periodic GC
        if use_temporal and len(self._last_seen) > 120:
            stale = [tid for tid, ts in self._last_seen.items() if now - ts > 60.0]
            for tid in stale:
                self._last_seen.pop(tid, None)
                for k in [hk for hk in self._history if hk[0] == tid]:
                    self._history.pop(k, None)

        total_workers = len(workers)
        violating_workers = sum(1 for wk in workers if wk.status == "violation")
        compliant_workers = max(0, total_workers - violating_workers)
        compliance_rate = round((compliant_workers / total_workers) * 100.0, 1) if total_workers > 0 else 100.0
        fall_cnt = sum(1 for wk in workers if "FALL_DETECTED" in wk.confirmed_violations or wk.is_fallen)
        substandard_helmet_cnt = sum(1 for wk in workers if "HELMET_MISSING_STICKERS" in wk.confirmed_violations)

        annotated = self.annotate_frame(
            frame,
            workers=workers,
            ppe_items=ppe_items,
            machinery_danger_boxes=machinery_danger_boxes,
            fire_smoke=fire_smoke if check_fire else [],
            cones=cones,
            active_zones=active_zones,
            unsafe_slot_equipment=unsafe_eq_list if check_unsafe_eq else [],
            camera_label=camera_label,
            fps=fps,
            compliance_rate=compliance_rate,
        )

        return FrameAnalysis(
            annotated_frame=annotated,
            workers=workers,
            machinery_count=len(machinery),
            cone_count=len(cones),
            fire_smoke_count=len(confirmed_fire_smoke) if use_temporal else len(fire_smoke),
            fall_count=fall_cnt,
            total_workers=total_workers,
            compliant_workers=compliant_workers,
            violating_workers=violating_workers,
            compliance_rate=compliance_rate,
            new_events=new_events,
            active_violation_counts=active_violation_counts,
            substandard_helmet_count=substandard_helmet_cnt,
        )

    @staticmethod
    def _highest_severity(codes: list[str]) -> str:
        best = "low"
        best_rank = 0
        for code in codes:
            sev = VIOLATION_META.get(code, {}).get("severity", "medium")
            rank = SEVERITY_RANK.get(sev, 2)
            if rank > best_rank:
                best_rank = rank
                best = sev
        return best

    @staticmethod
    def _build_default_voice_alert(
        track_id: int,
        codes: list[str],
        roi_name: str,
        *,
        helmet_info: HelmetStickerResult | None = None,
    ) -> str:
        parts: list[str] = []
        for c in codes:
            if c == "HELMET_MISSING_STICKERS" and helmet_info is not None and helmet_info.inspectable:
                parts.append(
                    f"đội mũ bảo hộ chỉ có {helmet_info.detected_count} trên {helmet_info.required_count} tem dán, không đủ đảm bảo an toàn"
                )
            else:
                parts.append(VIOLATION_META.get(c, {}).get("voice_vi", c))
        joined = " và ".join(parts)
        loc = f" tại {roi_name}" if roi_name else ""
        return f"Cảnh báo an toàn! Phát hiện công nhân mã {track_id} {joined}{loc}."

    @staticmethod
    def annotate_frame(
        frame: np.ndarray,
        *,
        workers: list[WorkerEvaluation],
        ppe_items: list[Detection],
        machinery_danger_boxes: list[tuple[Detection, tuple[float, float, float, float]]],
        fire_smoke: list[Detection],
        cones: list[Detection],
        active_zones: list[tuple[dict[str, Any], np.ndarray]],
        unsafe_slot_equipment: list[dict[str, Any]],
        camera_label: str,
        fps: float,
        compliance_rate: float,
    ) -> np.ndarray:
        canvas = frame.copy()
        overlay = frame.copy()

        # 1. Translucent ROI polygons
        for z, poly in active_zones:
            bgr = _hex_to_bgr(z.get("color", "#ef4444"))
            cv2.fillPoly(overlay, [poly], bgr)
            cv2.polylines(canvas, [poly], isClosed=True, color=bgr, thickness=2, lineType=cv2.LINE_AA)

        # 2. Machinery danger perimeters
        has_expired_eq = len(unsafe_slot_equipment) > 0
        for m_det, dbox in machinery_danger_boxes:
            dx1, dy1, dx2, dy2 = (int(v) for v in dbox)
            halo_bgr = (38, 38, 220) if has_expired_eq else (22, 115, 249)
            cv2.rectangle(overlay, (dx1, dy1), (dx2, dy2), halo_bgr, -1)
            cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), halo_bgr, 2, cv2.LINE_AA)
            mx1, my1, mx2, my2 = (int(v) for v in m_det.bbox)
            cv2.rectangle(canvas, (mx1, my1), (mx2, my2), (0, 165, 255), 2, cv2.LINE_AA)

        # 3. Fire & Smoke translucent highlight
        for fs in fire_smoke:
            fx1, fy1, fx2, fy2 = (int(v) for v in fs.bbox)
            fs_bgr = (0, 36, 255) if fs.cls_key == "fire" else (110, 110, 235)
            cv2.rectangle(overlay, (fx1, fy1), (fx2, fy2), fs_bgr, -1)
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), fs_bgr, 3, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

        # 4. Safety cones & raw PPE boxes
        for cone in cones:
            cx1, cy1, cx2, cy2 = (int(v) for v in cone.bbox)
            cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), (0, 200, 255), 2, cv2.LINE_AA)

        for item in ppe_items:
            x1, y1, x2, y2 = (int(v) for v in item.bbox)
            is_neg = item.cls_key.startswith("no_")
            color = (60, 60, 235) if is_neg else (80, 210, 100)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        # 4b. Highlight helmet sticker detections & substandard helmets
        for wk in workers:
            hsi = wk.helmet_sticker_info
            if hsi is None or not hsi.inspectable:
                continue
            hx1, hy1, hx2, hy2 = (int(v) for v in hsi.helmet_bbox)
            if "HELMET_MISSING_STICKERS" in wk.confirmed_violations or not hsi.is_compliant:
                cv2.rectangle(canvas, (hx1, hy1), (hx2, hy2), (0, 140, 255), 2, cv2.LINE_AA)
            for sx1, sy1, sx2, sy2 in hsi.sticker_boxes:
                cv2.rectangle(canvas, (int(sx1), int(sy1)), (int(sx2), int(sy2)), (255, 220, 40), 2, cv2.LINE_AA)

        # 5. Worker bounding boxes
        for wk in workers:
            x1, y1, x2, y2 = (int(v) for v in wk.bbox)
            if "FALL_DETECTED" in wk.confirmed_violations or wk.is_fallen:
                color = (255, 0, 220)  # High-visibility Magenta-Red for emergency fall!
                thick = 4
            elif wk.status == "violation":
                color = (68, 68, 239)
                thick = 3
            elif wk.status == "checking":
                color = (11, 158, 245)
                thick = 2
            else:
                color = (129, 185, 16)
                thick = 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)

        # 6. Crisp Unicode Vietnamese labels via Pillow
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img, "RGBA")
        font_sm = _get_font(14)
        font_hud = _get_font(15)

        def draw_pill(x: int, y: int, text: str, bg_rgba: tuple[int, int, int, int], font: Any) -> None:
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            px = max(4, min(x, pil_img.width - tw - 14))
            py = max(4, min(y, pil_img.height - th - 10))
            draw.rounded_rectangle([px, py, px + tw + 12, py + th + 8], radius=5, fill=bg_rgba)
            draw.text((px + 6, py + 3), text, fill=(255, 255, 255, 255), font=font)

        # ROI tags
        for z, poly in active_zones:
            bgr = _hex_to_bgr(z.get("color", "#ef4444"))
            rgb = (bgr[2], bgr[1], bgr[0], 220)
            zx, zy = int(poly[:, 0].min()), int(poly[:, 1].min())
            prefix = "[GIÀN GIÁO]" if z.get("zone_type") == "scaffolding_height" else "[ROI]"
            draw_pill(zx, max(4, zy - 26), f"{prefix} {z['name']}", rgb, font_sm)

        # Equipment / Machinery tags
        for m_det, _ in machinery_danger_boxes:
            mx1, my1 = int(m_det.bbox[0]), int(m_det.bbox[1])
            tid_s = f"#M{m_det.track_id} " if m_det.track_id else ""
            if has_expired_eq:
                eq_c = unsafe_slot_equipment[0]["code"]
                draw_pill(mx1, max(4, my1 - 26), f"{tid_s}THIẾT BỊ QUÁ HẠN KĐ ({eq_c})", (185, 28, 28, 240), font_sm)
            else:
                draw_pill(mx1, max(4, my1 - 26), f"{tid_s}THIẾT BỊ / VÙNG NGUY HIỂM", (234, 88, 12, 225), font_sm)

        # Fire & Smoke tags
        for fs in fire_smoke:
            fx1, fy1 = int(fs.bbox[0]), int(fs.bbox[1])
            lbl = (
                f"[KHẨN CẤP] CHÁY / LỬA {int(fs.confidence * 100)}%"
                if fs.cls_key == "fire"
                else f"[CẢNH BÁO] KHÓI BẤT THƯỜNG {int(fs.confidence * 100)}%"
            )
            bg = (220, 38, 38, 245) if fs.cls_key == "fire" else (180, 83, 9, 235)
            draw_pill(fx1, max(4, fy1 - 28), lbl, bg, font_sm)

        # Worker tags
        for wk in workers:
            x1, y1 = int(wk.bbox[0]), int(wk.bbox[1])
            hsi = wk.helmet_sticker_info
            if wk.status == "violation":
                short_labels = []
                for c in wk.confirmed_violations:
                    if c == "HELMET_MISSING_STICKERS" and hsi is not None and hsi.inspectable:
                        short_labels.append(f"Mũ thiếu tem ({hsi.detected_count}/{hsi.required_count})")
                    else:
                        short_labels.append(VIOLATION_META.get(c, {}).get("short_vi", c))
                txt = f"ID #{wk.track_id} • {', '.join(short_labels)}"
                bg = (190, 24, 93, 245) if "FALL_DETECTED" in wk.confirmed_violations else (220, 38, 38, 235)
            elif wk.status == "checking":
                txt = f"ID #{wk.track_id} • Đang kiểm tra..."
                bg = (217, 119, 6, 225)
            else:
                if hsi is not None and hsi.inspectable and hsi.is_compliant:
                    txt = f"ID #{wk.track_id} • An toàn ({hsi.detected_count}/{hsi.required_count} tem)"
                else:
                    txt = f"ID #{wk.track_id} • An toàn"
                bg = (5, 150, 105, 215)
            draw_pill(x1, max(4, y1 - 26), txt, bg, font_sm)

        # Top-Left HUD
        viol_cnt = sum(1 for w_ in workers if w_.status == "violation") + len(fire_smoke)
        hud_parts = [
            camera_label,
            f"CN: {len(workers)}",
            f"TB: {len(machinery_danger_boxes)}",
            f"Vi phạm: {viol_cnt}",
            f"Tuân thủ: {compliance_rate:.0f}%",
        ]
        if fire_smoke:
            hud_parts.append(f"CHÁY/KHÓI: {len(fire_smoke)}")
        if fps > 0:
            hud_parts.append(f"{fps:.1f} FPS")
        hud_bg = (185, 28, 28, 230) if viol_cnt > 0 else (15, 23, 42, 210)
        draw_pill(10, 10, "  |  ".join(hud_parts), hud_bg, font_hud)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    @staticmethod
    def build_evidence_snapshot(
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        target_bbox: tuple[float, float, float, float],
        *,
        focus_bbox: tuple[float, float, float, float] | None = None,
    ) -> np.ndarray:
        """Create composite evidence image: annotated scene + zoomed crop of worker/fire/equipment.

        When `focus_bbox` is provided (e.g. a safety helmet bbox for sticker verification),
        the right panel is split vertically into:
        - TOP: ultra-zoomed close-up of the helmet for crystal-clear sticker inspection
        - BOTTOM: full worker context crop
        """
        h, w = raw_frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in target_bbox)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = int(bw * 0.35)
        pad_y = int(bh * 0.25)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop = raw_frame[cy1:cy2, cx1:cx2]

        target_h = min(540, h)
        scale = target_h / float(h)
        scene_resized = cv2.resize(annotated_frame, (int(w * scale), target_h), interpolation=cv2.INTER_AREA)

        if crop.size == 0:
            return scene_resized

        sep = np.full((target_h, 6, 3), (30, 41, 59), dtype=np.uint8)

        if focus_bbox is not None:
            fx1, fy1, fx2, fy2 = (int(v) for v in focus_bbox)
            fbw, fbh = max(1, fx2 - fx1), max(1, fy2 - fy1)
            fpad_x = max(8, int(fbw * 0.28))
            fpad_y = max(8, int(fbh * 0.28))
            hx1 = max(0, fx1 - fpad_x)
            hy1 = max(0, fy1 - fpad_y)
            hx2 = min(w, fx2 + fpad_x)
            hy2 = min(h, fy2 + fpad_y)
            helmet_crop = raw_frame[hy1:hy2, hx1:hx2]
            if helmet_crop.size > 0:
                panel_w = 320
                top_h = target_h // 2
                bot_h = target_h - top_h

                def _fit_tile(src: np.ndarray, tw: int, th: int, border_bgr: tuple[int, int, int]) -> np.ndarray:
                    sh, sw = src.shape[:2]
                    s = min(tw / float(max(1, sw)), th / float(max(1, sh)))
                    nw = max(1, min(tw, int(round(sw * s))))
                    nh = max(1, min(th, int(round(sh * s))))
                    interp = cv2.INTER_CUBIC if s > 1.0 else cv2.INTER_AREA
                    resized = cv2.resize(src, (nw, nh), interpolation=interp)
                    tile = np.full((th, tw, 3), (18, 24, 38), dtype=np.uint8)
                    ox = (tw - nw) // 2
                    oy = (th - nh) // 2
                    tile[oy : oy + nh, ox : ox + nw] = resized
                    cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), border_bgr, 3)
                    return tile

                top_tile = _fit_tile(helmet_crop, panel_w, top_h, (0, 165, 255))
                bot_tile = _fit_tile(crop, panel_w, bot_h, (68, 68, 239))
                right_panel = np.vstack([top_tile, bot_tile])
                return np.hstack([scene_resized, sep, right_panel])

        ch, cw = crop.shape[:2]
        crop_scale = target_h / float(max(1, ch))
        crop_w = max(140, min(360, int(cw * crop_scale)))
        crop_resized = cv2.resize(crop, (crop_w, target_h), interpolation=cv2.INTER_CUBIC)

        cv2.rectangle(crop_resized, (0, 0), (crop_w - 1, target_h - 1), (68, 68, 239), 3)
        return np.hstack([scene_resized, sep, crop_resized])
