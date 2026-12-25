"""Helmet Safety Sticker / Label Compliance Analyzer (Hybrid CV + Optional YOLO).

Evaluates whether a detected construction safety helmet (`hardhat`) carries the
minimum required number of safety stickers/labels (e.g., safety induction sticker,
reflective strip, CR quality certification stamp, contractor ID/blood-type decal).

Design goals:
- Works immediately out-of-the-box without requiring custom YOLO sticker weights
  by analyzing CIE Lab color contrast, edge-bounded decal patches, and reflective
  strips on the helmet dome surface.
- Seamlessly fuses detections from an optional custom YOLO sticker model when
  provided (`helmet_sticker` / `no_helmet_sticker` classes).
- Guards against false alarms on distant or motion-blurred helmets via minimum
  pixel size and sharpness thresholds, and suppresses specular light glare.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from .detector import Detection


@dataclass
class HelmetStickerResult:
    """Inspection result for a single detected safety helmet."""

    inspectable: bool
    helmet_bbox: tuple[float, float, float, float]
    helmet_size_px: tuple[int, int]
    sharpness: float
    dominant_color_vi: str
    detected_count: int
    required_count: int
    missing_count: int
    is_compliant: bool
    confidence: float
    method: str  # "cv_patch" | "yolo_sticker" | "yolo+cv" | "skipped_small" | "skipped_blurry"
    sticker_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    summary_vi: str = ""


def _classify_helmet_color_vi(median_hsv: np.ndarray) -> str:
    """Map median OpenCV HSV (H:0-179, S:0-255, V:0-255) to Vietnamese helmet color name."""
    h, s, v = float(median_hsv[0]), float(median_hsv[1]), float(median_hsv[2])
    if v < 55:
        return "Đen/Tối"
    if s < 42:
        return "Trắng" if v >= 155 else "Xám"
    if h < 10 or h >= 168:
        return "Đỏ"
    if 10 <= h < 22:
        return "Cam"
    if 22 <= h < 38:
        return "Vàng"
    if 38 <= h < 85:
        return "Xanh lá"
    if 85 <= h < 132:
        return "Xanh dương"
    return "Tím/Khác"


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def _merge_boxes(
    boxes: list[tuple[float, float, float, float]],
    *,
    iou_thresh: float = 0.25,
    contain_thresh: float = 0.65,
) -> list[tuple[float, float, float, float]]:
    """Merge overlapping or nested candidate boxes so a multi-part sticker counts once."""
    if len(boxes) <= 1:
        return list(boxes)

    # Sort largest first so small sub-parts inside a sticker merge into the main patch
    sorted_boxes = sorted(
        boxes,
        key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
        reverse=True,
    )
    merged: list[tuple[float, float, float, float]] = []
    for box in sorted_boxes:
        area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
        matched_idx = -1
        for i, existing in enumerate(merged):
            if _box_iou(box, existing) >= iou_thresh:
                matched_idx = i
                break
            x1 = max(box[0], existing[0])
            y1 = max(box[1], existing[1])
            x2 = min(box[2], existing[2])
            y2 = min(box[3], existing[3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if inter / area >= contain_thresh:
                matched_idx = i
                break
        if matched_idx >= 0:
            ex = merged[matched_idx]
            merged[matched_idx] = (
                min(ex[0], box[0]),
                min(ex[1], box[1]),
                max(ex[2], box[2]),
                max(ex[3], box[3]),
            )
        else:
            merged.append(box)
    return merged


class HelmetStickerAnalyzer:
    """Inspects safety helmet crops to count visible compliance stickers & reflective labels."""

    @staticmethod
    def analyze(
        frame: np.ndarray,
        helmet_bbox: tuple[float, float, float, float],
        *,
        yolo_stickers: Sequence[Detection] = (),
        yolo_missing_conf: float = 0.0,
        min_required: int = 2,
        min_px: int = 36,
        sensitivity: float = 0.50,
        min_sharpness: float = 12.0,
    ) -> HelmetStickerResult:
        """Analyze a helmet bounding box for required safety stickers.

        Parameters
        ----------
        frame:
            Full BGR video/image frame.
        helmet_bbox:
            (x1, y1, x2, y2) pixel coordinates of the detected `hardhat`.
        yolo_stickers:
            Optional `helmet_sticker` detections already associated with this helmet.
        yolo_missing_conf:
            Confidence if a specialist YOLO model directly detected `no_helmet_sticker`.
        min_required:
            Minimum number of safety stickers required on the helmet (default 2).
        min_px:
            Minimum helmet bbox width/height in pixels to allow reliable CV inspection.
        sensitivity:
            0.20 (strict, only vivid stickers) .. 0.90 (sensitive, detects fainter decals).
        min_sharpness:
            Minimum Laplacian variance on the helmet dome to avoid false alarms on motion blur.
        """
        req = max(1, int(min_required))
        min_dim_req = max(16, int(min_px))
        sens = float(np.clip(sensitivity, 0.20, 0.90))

        fh, fw = frame.shape[:2]
        x1 = max(0, min(fw - 1, int(round(helmet_bbox[0]))))
        y1 = max(0, min(fh - 1, int(round(helmet_bbox[1]))))
        x2 = max(x1 + 1, min(fw, int(round(helmet_bbox[2]))))
        y2 = max(y1 + 1, min(fh, int(round(helmet_bbox[3]))))
        bw, bh = x2 - x1, y2 - y1

        yolo_boxes = [d.bbox for d in yolo_stickers]

        # If a dedicated YOLO model explicitly flagged missing sticker, honor it even on smaller crops
        if yolo_missing_conf >= 0.45 and len(yolo_boxes) < req:
            missing = max(1, req - len(yolo_boxes))
            return HelmetStickerResult(
                inspectable=True,
                helmet_bbox=helmet_bbox,
                helmet_size_px=(bw, bh),
                sharpness=0.0,
                dominant_color_vi="Không rõ",
                detected_count=len(yolo_boxes),
                required_count=req,
                missing_count=missing,
                is_compliant=False,
                confidence=round(float(yolo_missing_conf), 3),
                method="yolo_sticker",
                sticker_boxes=yolo_boxes,
                summary_vi=f"YOLO phát hiện mũ thiếu tem ({len(yolo_boxes)}/{req} tem)",
            )

        # Size gate: helmets too far away cannot have stickers reliably inspected by CV
        if max(bw, bh) < min_dim_req or min(bw, bh) < max(16, int(min_dim_req * 0.65)):
            if yolo_boxes:
                cnt = len(yolo_boxes)
                compliant = cnt >= req
                return HelmetStickerResult(
                    inspectable=True,
                    helmet_bbox=helmet_bbox,
                    helmet_size_px=(bw, bh),
                    sharpness=0.0,
                    dominant_color_vi="Không rõ",
                    detected_count=cnt,
                    required_count=req,
                    missing_count=max(0, req - cnt),
                    is_compliant=compliant,
                    confidence=0.75,
                    method="yolo_sticker",
                    sticker_boxes=yolo_boxes,
                    summary_vi=f"Mũ: phát hiện {cnt}/{req} tem dán",
                )
            return HelmetStickerResult(
                inspectable=False,
                helmet_bbox=helmet_bbox,
                helmet_size_px=(bw, bh),
                sharpness=0.0,
                dominant_color_vi="Không rõ",
                detected_count=0,
                required_count=req,
                missing_count=0,
                is_compliant=True,
                confidence=0.0,
                method="skipped_small",
                sticker_boxes=[],
                summary_vi=f"Mũ quá xa ({bw}×{bh}px < {min_dim_req}px), chưa đủ độ nét để soi tem",
            )

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return HelmetStickerResult(
                inspectable=False,
                helmet_bbox=helmet_bbox,
                helmet_size_px=(bw, bh),
                sharpness=0.0,
                dominant_color_vi="Không rõ",
                detected_count=0,
                required_count=req,
                missing_count=0,
                is_compliant=True,
                confidence=0.0,
                method="skipped_small",
            )

        # Normalize working resolution so morphological kernels & thresholds behave consistently
        work_w = 160
        scale = work_w / float(max(1, bw))
        work_h = max(48, min(220, int(round(bh * scale))))
        work = cv2.resize(crop, (work_w, work_h), interpolation=cv2.INTER_CUBIC if bw < work_w else cv2.INTER_AREA)

        # Build elliptical helmet-dome mask (exclude background corners and bottom visor/forehead rim)
        dome_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        center = (work_w // 2, int(work_h * 0.48))
        axes = (max(8, int(work_w * 0.40)), max(8, int(work_h * 0.36)))
        cv2.ellipse(dome_mask, center, axes, 0, 0, 360, 255, -1)
        dome_pixels = dome_mask > 0
        dome_area = int(np.count_nonzero(dome_pixels))
        if dome_area < 200:
            return HelmetStickerResult(
                inspectable=False,
                helmet_bbox=helmet_bbox,
                helmet_size_px=(bw, bh),
                sharpness=0.0,
                dominant_color_vi="Không rõ",
                detected_count=0,
                required_count=req,
                missing_count=0,
                is_compliant=True,
                confidence=0.0,
                method="skipped_small",
            )

        # Sharpness / motion-blur check on native crop dome (only skip genuinely blurry frames,
        # note: a clean uniform helmet naturally has low texture inside, so check edges over whole crop)
        gray_native = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray_native, cv2.CV_64F).var())
        if sharpness < min_sharpness and not yolo_boxes:
            # Check if the crop is genuinely uniform/flat vs blurry:
            # A clean helmet against a background still has strong silhouette gradient (>15) unless blurred.
            grad_x = cv2.Sobel(gray_native, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray_native, cv2.CV_32F, 0, 1, ksize=3)
            max_grad = float(np.percentile(cv2.magnitude(grad_x, grad_y), 98))
            if max_grad < 28.0:
                return HelmetStickerResult(
                    inspectable=False,
                    helmet_bbox=helmet_bbox,
                    helmet_size_px=(bw, bh),
                    sharpness=round(sharpness, 1),
                    dominant_color_vi="Không rõ",
                    detected_count=0,
                    required_count=req,
                    missing_count=0,
                    is_compliant=True,
                    confidence=0.0,
                    method="skipped_blurry",
                    summary_vi="Khung hình mũ bị mờ, bỏ qua kiểm tra tem",
                )

        # Smooth minor camera sensor noise while preserving sharp sticker edges
        smooth = cv2.bilateralFilter(work, d=5, sigmaColor=35, sigmaSpace=35)
        lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)

        dome_lab = lab[dome_pixels]
        dome_hsv = hsv[dome_pixels]
        median_lab = np.median(dome_lab, axis=0)
        median_hsv = np.median(dome_hsv, axis=0)
        color_vi = _classify_helmet_color_vi(median_hsv)

        # Per-pixel color difference from dominant helmet shell color
        # Down-weight lightness (L) slightly compared to chromatic channels (a, b) so
        # curved-surface shading on the dome does not trigger false stickers!
        dL = lab[:, :, 0] - median_lab[0]
        da = lab[:, :, 1] - median_lab[1]
        db = lab[:, :, 2] - median_lab[2]
        chroma_dist = np.sqrt(da * da + db * db)
        # Full weighted perceptual distance (strong on chromatic stickers + dark/bright reflective labels)
        delta_e = np.sqrt((0.55 * dL) ** 2 + (1.35 * da) ** 2 + (1.35 * db) ** 2)

        # Robust spread of the shell itself (MAD) to adapt to uneven outdoor lighting
        dome_de = delta_e[dome_pixels]
        mad_de = float(np.median(np.abs(dome_de - np.median(dome_de)))) + 1e-4

        # Threshold tuned by sensitivity (0.50 -> ~24-28 Lab units; higher sensitivity lowers threshold)
        base_thresh = 34.0 - sens * 20.0  # sens=0.50 -> 24.0; sens=0.20 -> 30.0; sens=0.80 -> 18.0
        de_thresh = max(base_thresh, float(np.median(dome_de)) + (4.2 - sens * 1.8) * mad_de)

        # Detect glare / specular reflection: brighter than shell, very low chroma & smooth interior
        # (Whereas a white/silver reflective sticker has sharp edges and uniform boundary contrast.)
        gray_work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_work, 55, 145)
        edge_near = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

        # Specular highlight mask: high brightness, low saturation on a colored helmet, NOT strongly edged
        is_colored_shell = float(median_hsv[1]) >= 45.0
        glare_mask = np.zeros((work_h, work_w), dtype=bool)
        if is_colored_shell:
            glare_mask = (hsv[:, :, 2] > max(215.0, float(median_hsv[2]) + 35.0)) & (hsv[:, :, 1] < 45.0)

        # Deep shadow mask along edges of the dome
        shadow_mask = (lab[:, :, 0] < max(25.0, float(median_lab[0]) - 58.0)) & (chroma_dist < 14.0)

        # Candidate sticker mask: significant color/luminance deviation inside the dome
        cand_mask = (delta_e > de_thresh) & dome_pixels & (~shadow_mask)
        # Also include strong chromatic contrast even if luminance matches shell
        chroma_thresh = 24.0 - sens * 12.0  # sens=0.50 -> 18.0
        cand_mask |= (chroma_dist > chroma_thresh) & dome_pixels & (~shadow_mask)

        # Morphological cleanup: remove tiny speckle, close small gaps (e.g. text inside a sticker)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cand_u8 = (cand_mask.astype(np.uint8) * 255)
        cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_OPEN, k_open)
        cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, k_close)

        contours, _ = cv2.findContours(cand_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv_boxes: list[tuple[float, float, float, float]] = []

        min_area_px = max(24.0, dome_area * 0.0085)
        max_area_px = dome_area * 0.32

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px or area > max_area_px:
                continue

            rx, ry, rw, rh = cv2.boundingRect(cnt)
            aspect = rw / float(max(1, rh))
            if aspect < 0.18 or aspect > 6.5:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / max(1.0, hull_area)
            if solidity < 0.40:
                continue

            # Build mask for this component + immediate ring around it
            comp_mask = np.zeros((work_h, work_w), dtype=np.uint8)
            cv2.drawContours(comp_mask, [cnt], -1, 255, -1)
            comp_bool = comp_mask > 0

            # Reject soft specular glare blobs: if mostly glare AND weak boundary edge support
            glare_ratio = float(np.count_nonzero(comp_bool & glare_mask)) / max(1, int(np.count_nonzero(comp_bool)))
            border_mask = (cv2.dilate(comp_mask, k_open) > 0) & (~comp_bool)
            border_pixels = max(1, int(np.count_nonzero(border_mask)))
            edge_support = float(np.count_nonzero(border_mask & edge_near)) / border_pixels

            if glare_ratio > 0.55 and edge_support < 0.42:
                continue

            # Verify local contrast against immediate surrounding helmet surface (reject gradual lighting gradients)
            ring_outer = cv2.dilate(comp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            ring_mask = ring_outer & (~comp_bool) & dome_pixels
            if np.count_nonzero(ring_mask) >= 12:
                comp_lab_mean = lab[comp_bool].mean(axis=0)
                ring_lab_mean = lab[ring_mask].mean(axis=0)
                local_diff = float(
                    np.sqrt(
                        (0.60 * (comp_lab_mean[0] - ring_lab_mean[0])) ** 2
                        + (1.25 * (comp_lab_mean[1] - ring_lab_mean[1])) ** 2
                        + (1.25 * (comp_lab_mean[2] - ring_lab_mean[2])) ** 2
                    )
                )
                min_local_diff = 17.5 - sens * 8.0  # sens=0.50 -> 13.5
                if local_diff < min_local_diff:
                    continue
                # Must have at least modest edge definition unless chromatic contrast is unmistakable
                local_chroma = float(
                    np.hypot(comp_lab_mean[1] - ring_lab_mean[1], comp_lab_mean[2] - ring_lab_mean[2])
                )
                if edge_support < 0.16 and local_chroma < 22.0:
                    continue

            # Map back to full-frame coordinates
            fx1 = x1 + (rx / float(work_w)) * bw
            fy1 = y1 + (ry / float(work_h)) * bh
            fx2 = x1 + ((rx + rw) / float(work_w)) * bw
            fy2 = y1 + ((ry + rh) / float(work_h)) * bh
            cv_boxes.append((fx1, fy1, fx2, fy2))

        # Fuse YOLO sticker detections with CV-detected sticker patches
        if yolo_boxes:
            all_boxes = _merge_boxes(list(yolo_boxes) + cv_boxes)
            method = "yolo+cv" if cv_boxes else "yolo_sticker"
        else:
            all_boxes = _merge_boxes(cv_boxes)
            method = "cv_patch"

        detected_count = len(all_boxes)
        missing_count = max(0, req - detected_count)
        is_compliant = detected_count >= req

        # Confidence grows with helmet pixel resolution and degree of sticker deficit
        size_factor = min(1.0, min(bw, bh) / max(1.0, float(min_dim_req) * 2.0))
        if is_compliant:
            conf = round(0.65 + 0.25 * size_factor, 3)
            summary_vi = f"Mũ {color_vi}: đạt chuẩn ({detected_count}/{req} tem dán)"
        else:
            deficit_factor = missing_count / float(req)
            conf = round(min(0.95, 0.58 + 0.20 * size_factor + 0.16 * deficit_factor), 3)
            summary_vi = (
                f"Mũ {color_vi}: chỉ phát hiện {detected_count}/{req} tem dán "
                f"(thiếu {missing_count} tem so với quy định)"
            )

        return HelmetStickerResult(
            inspectable=True,
            helmet_bbox=helmet_bbox,
            helmet_size_px=(bw, bh),
            sharpness=round(sharpness, 1),
            dominant_color_vi=color_vi,
            detected_count=detected_count,
            required_count=req,
            missing_count=missing_count,
            is_compliant=is_compliant,
            confidence=conf,
            method=method,
            sticker_boxes=all_boxes,
            summary_vi=summary_vi,
        )
