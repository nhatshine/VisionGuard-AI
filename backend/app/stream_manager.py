"""Multi-Camera (4-slot 2x2 RTSP/Video/Webcam) Stream Pipeline, Single-Image Inspection,
Equipment VLM Diagnostics, Background VLM Verifier, and WebSocket Broadcast Hub.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import WebSocket

from .ai.detector import Detection, SafetyYOLODetector
from .ai.safety_engine import FrameAnalysis, SafetyRulesEngine, ViolationEvent
from .ai.vlm_verifier import VLMVerifier
from .alerts.dispatcher import AlertDispatcher
from .config import SAMPLES_DIR, SNAPSHOTS_DIR, VIOLATION_META
from .db import SafetyDatabase

logger = logging.getLogger(__name__)


class WebSocketHub:
    """Manages active WebSocket clients and pushes live JSON telemetry & alerts."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            clients = list(self._clients)
        if not clients:
            return
        dead: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._clients.discard(ws)


class CameraSlotRunner:
    """Independent capture, tracking, ROI & safety evaluation worker for one camera slot (1..4)."""

    def __init__(self, slot_id: int, camera_name: str, parent: "StreamManager") -> None:
        self.slot_id = slot_id
        self.camera_name = camera_name
        self.parent = parent
        self.rules = SafetyRulesEngine()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes = self._make_placeholder_jpeg(
            camera_name, "Sẵn sàng — Nhập RTSP / Chọn Video / Webcam để giám sát"
        )
        self._frame_seq: int = 0

        self._lock = threading.RLock()
        self.telemetry: dict[str, Any] = {
            "slot_id": slot_id,
            "camera_name": camera_name,
            "running": False,
            "source_type": "sample",
            "source_value": "",
            "source_label": "Chưa kết nối",
            "fps": 0.0,
            "total_workers": 0,
            "compliant_workers": 0,
            "violating_workers": 0,
            "compliance_rate": 100.0,
            "machinery_count": 0,
            "cone_count": 0,
            "fire_smoke_count": 0,
            "fall_count": 0,
            "substandard_helmet_count": 0,
            "active_violation_counts": {},
            "frame_width": 1280,
            "frame_height": 720,
        }

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.telemetry)

    def set_camera_name(self, name: str) -> None:
        with self._lock:
            self.camera_name = name
            self.telemetry["camera_name"] = name
            if not self.telemetry["running"]:
                self.publish_jpeg(
                    self._make_placeholder_jpeg(name, "Sẵn sàng — Nhập RTSP / Chọn Video / Webcam")
                )

    def start(
        self,
        *,
        source_type: str,
        source_value: str = "",
        camera_name: str | None = None,
        loop_video: bool = True,
        start_offset_ratio: float = 0.0,
    ) -> dict[str, Any]:
        self.stop(silent=True)

        if camera_name and camera_name.strip():
            self.camera_name = camera_name.strip()

        cap_target: int | str
        label: str
        is_file = False

        if source_type == "sample":
            fname = source_value or ("ppe_tracking_site2.mp4" if self.slot_id % 2 == 0 else "hardhat_site_demo.mp4")
            sample_path = SAMPLES_DIR / Path(fname).name
            if not sample_path.exists():
                # Fallback to any available sample mp4
                mp4s = sorted(SAMPLES_DIR.glob("*.mp4"))
                if not mp4s:
                    raise FileNotFoundError(f"Không tìm thấy video mẫu: {fname}")
                sample_path = mp4s[0]
            cap_target = str(sample_path)
            label = f"Mẫu: {sample_path.name}"
            is_file = True
        elif source_type == "file":
            p = Path(source_value)
            if not p.exists():
                raise FileNotFoundError(f"Không tìm thấy file video: {source_value}")
            cap_target = str(p)
            label = f"File: {p.name}"
            is_file = True
        elif source_type == "webcam":
            idx = int(source_value) if str(source_value).strip().isdigit() else 0
            cap_target = idx
            label = f"Webcam #{idx}"
        elif source_type == "rtsp":
            url = source_value.strip()
            if not url:
                raise ValueError("Vui lòng nhập đường dẫn RTSP / HTTP Stream")
            cap_target = url
            label = f"RTSP ({url[:30]}...)" if len(url) > 33 else f"RTSP ({url})"
        else:
            raise ValueError(f"Loại nguồn không hợp lệ: {source_type}")

        cap = cv2.VideoCapture(cap_target)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Không thể mở nguồn video trên {self.camera_name}: {label}")

        if is_file and 0.0 < start_offset_ratio < 0.95:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames > 30:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * start_offset_ratio))

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

        self.rules.reset()
        self._stop_event.clear()

        with self._lock:
            self.telemetry.update(
                {
                    "camera_name": self.camera_name,
                    "running": True,
                    "source_type": source_type,
                    "source_value": source_value,
                    "source_label": label,
                    "frame_width": w,
                    "frame_height": h,
                }
            )

        self._thread = threading.Thread(
            target=self._loop,
            args=(cap, cap_target, is_file, loop_video),
            name=f"SafeSiteCamSlot{self.slot_id}",
            daemon=True,
        )
        self._thread.start()
        return self.get_telemetry()

    def stop(self, *, silent: bool = False) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        with self._lock:
            self.telemetry.update(
                {
                    "running": False,
                    "fps": 0.0,
                    "source_label": "Đã dừng giám sát",
                    "total_workers": 0,
                    "compliant_workers": 0,
                    "violating_workers": 0,
                    "machinery_count": 0,
                    "fire_smoke_count": 0,
                    "fall_count": 0,
                    "substandard_helmet_count": 0,
                    "active_violation_counts": {},
                }
            )
        if not silent:
            self.publish_jpeg(self._make_placeholder_jpeg(self.camera_name, "Đã dừng giám sát"))
        return self.get_telemetry()

    def _loop(self, cap: cv2.VideoCapture, cap_target: int | str, is_file: bool, loop_video: bool) -> None:
        fps_smooth = 0.0
        frame_idx = 0
        cached_aux: list[Detection] = []
        last_push = 0.0

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file and loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.rules.tracker.reset()
                        continue
                    if not is_file:
                        logger.warning("[%s] Stream lost, reconnecting...", self.camera_name)
                        cap.release()
                        time.sleep(1.5)
                        if self._stop_event.is_set():
                            break
                        cap = cv2.VideoCapture(cap_target)
                        continue
                    break

                settings = self.parent.db.get_settings()
                zones = self.parent.db.list_zones(enabled_only=True, camera_slot=self.slot_id)
                unsafe_eq = self.parent.db.get_unsafe_equipment_for_slot(self.slot_id)

                aux_stride = max(1, int(settings.get("aux_stride", 2)))
                run_aux = (frame_idx % aux_stride) == 0
                frame_idx += 1

                primary_dets, aux_dets = self.parent.detector.infer_ensemble(
                    frame,
                    settings=settings,
                    run_aux=run_aux,
                )
                if run_aux:
                    cached_aux = aux_dets
                merged_dets = primary_dets + [
                    Detection(
                        cls_key=d.cls_key,
                        raw_name=d.raw_name,
                        confidence=d.confidence,
                        bbox=d.bbox,
                        track_id=None,
                        source_model=d.source_model,
                    )
                    for d in cached_aux
                ]

                eff_classes = self.parent.detector.get_effective_classes(settings)
                short_cam = f"CAM-0{self.slot_id}"
                analysis = self.rules.evaluate_frame(
                    frame,
                    merged_dets,
                    zones=zones,
                    settings=settings,
                    model_classes=eff_classes,
                    unsafe_slot_equipment=unsafe_eq,
                    camera_label=short_cam,
                    use_temporal=True,
                    fps=fps_smooth,
                )

                ok_enc, buf = cv2.imencode(".jpg", analysis.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_enc:
                    self.publish_jpeg(buf.tobytes())

                if analysis.new_events:
                    for ev in analysis.new_events:
                        self.parent.handle_slot_violation_event(
                            slot_id=self.slot_id,
                            camera_name=self.camera_name,
                            raw_frame=frame,
                            annotated_frame=analysis.annotated_frame,
                            ev=ev,
                            settings=settings,
                        )

                elapsed = time.perf_counter() - t0
                target_fps = max(1.0, float(settings.get("target_fps", 14)))
                min_dt = 1.0 / target_fps
                if is_file and elapsed < min_dt:
                    time.sleep(min_dt - elapsed)
                dt = max(1e-4, time.perf_counter() - t0)
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (fps_smooth * 0.8 + inst_fps * 0.2)

                h, w = frame.shape[:2]
                with self._lock:
                    self.telemetry.update(
                        {
                            "running": True,
                            "camera_name": self.camera_name,
                            "fps": round(fps_smooth, 1),
                            "total_workers": analysis.total_workers,
                            "compliant_workers": analysis.compliant_workers,
                            "violating_workers": analysis.violating_workers,
                            "compliance_rate": analysis.compliance_rate,
                            "machinery_count": analysis.machinery_count,
                            "cone_count": analysis.cone_count,
                            "fire_smoke_count": analysis.fire_smoke_count,
                            "fall_count": analysis.fall_count,
                            "substandard_helmet_count": analysis.substandard_helmet_count,
                            "active_violation_counts": analysis.active_violation_counts,
                            "frame_width": w,
                            "frame_height": h,
                        }
                    )

                now = time.monotonic()
                if now - last_push >= 0.32:
                    last_push = now
                    self.parent.push_aggregated_telemetry()
        except Exception:
            logger.exception("Error inside camera slot %d capture loop", self.slot_id)
        finally:
            cap.release()
            with self._lock:
                self.telemetry["running"] = False
                self.telemetry["fps"] = 0.0
            self.parent.push_aggregated_telemetry()

    def publish_jpeg(self, jpeg_bytes: bytes) -> None:
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def mjpeg_generator(self):
        last_seq = -1
        while True:
            with self._frame_cond:
                if self._frame_seq == last_seq:
                    self._frame_cond.wait(timeout=1.0)
                data = self._latest_jpeg
                last_seq = self._frame_seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n\r\n"
                + data
                + b"\r\n"
            )

    @staticmethod
    def _make_placeholder_jpeg(title: str, subtitle: str) -> bytes:
        img = np.full((540, 960, 3), (23, 18, 15), dtype=np.uint8)
        for x in range(0, 960, 48):
            cv2.line(img, (x, 0), (x, 540), (36, 29, 25), 1)
        for y in range(0, 540, 48):
            cv2.line(img, (0, y), (960, y), (36, 29, 25), 1)

        from PIL import Image, ImageDraw
        from .ai.safety_engine import _get_font

        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        f_title = _get_font(24)
        f_sub = _get_font(15)
        b1 = draw.textbbox((0, 0), title, font=f_title)
        draw.text(((960 - (b1[2] - b1[0])) // 2, 224), title, fill=(245, 158, 11), font=f_title)
        b2 = draw.textbbox((0, 0), subtitle, font=f_sub)
        draw.text(((960 - (b2[2] - b2[0])) // 2, 268), subtitle, fill=(203, 213, 225), font=f_sub)
        out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        return buf.tobytes()


class StreamManager:
    """Coordinates 4 simultaneous camera slots (2x2 Grid), VLM verification, equipment inspection, & alerts."""

    def __init__(self, db: SafetyDatabase) -> None:
        self.db = db
        settings = db.get_settings()
        self.detector = SafetyYOLODetector(model_name=str(settings.get("yolo_model", "ppe_construction_m.pt")))
        self.vlm = VLMVerifier()
        self.alerts = AlertDispatcher()
        self.ws_hub = WebSocketHub()

        self._loop: asyncio.AbstractEventLoop | None = None
        self._vlm_semaphore: asyncio.Semaphore | None = None

        saved_slots = {s["slot_id"]: s for s in db.list_camera_slots()}
        self.slots: dict[int, CameraSlotRunner] = {}
        for sid in (1, 2, 3, 4):
            name = saved_slots.get(sid, {}).get("name") or f"CAM-0{sid}"
            self.slots[sid] = CameraSlotRunner(sid, name, self)

    def attach_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._vlm_semaphore = asyncio.Semaphore(2)

    def reload_model_if_needed(self, model_name: str) -> None:
        if model_name and model_name != self.detector.model_name:
            self.detector.load_model(model_name)

    def get_slot(self, slot_id: int) -> CameraSlotRunner:
        sid = max(1, min(4, int(slot_id)))
        return self.slots[sid]

    def get_status(self) -> dict[str, Any]:
        """Aggregated multi-camera status across all 4 slots + backward-compatible top-level keys."""
        slot_data = {sid: runner.get_telemetry() for sid, runner in self.slots.items()}
        saved_cfg = {s["slot_id"]: s for s in self.db.list_camera_slots()}
        for sid, td in slot_data.items():
            cfg = saved_cfg.get(sid, {})
            if not td["running"]:
                td["source_type"] = cfg.get("source_type", td["source_type"])
                td["source_value"] = cfg.get("source_value", td["source_value"])

        running_slots = [td for td in slot_data.values() if td["running"]]
        total_workers = sum(td["total_workers"] for td in running_slots)
        violating_workers = sum(td["violating_workers"] for td in running_slots)
        compliant_workers = max(0, total_workers - violating_workers)
        compliance_rate = round((compliant_workers / total_workers) * 100.0, 1) if total_workers > 0 else 100.0
        total_fps = round(sum(td["fps"] for td in running_slots), 1)
        machinery_cnt = sum(td["machinery_count"] for td in running_slots)
        fire_cnt = sum(td["fire_smoke_count"] for td in running_slots)
        fall_cnt = sum(td["fall_count"] for td in running_slots)
        substandard_helmet_cnt = sum(td.get("substandard_helmet_count", 0) for td in running_slots)

        merged_active_viols: dict[str, int] = {}
        for td in running_slots:
            for k, v in td["active_violation_counts"].items():
                merged_active_viols[k] = merged_active_viols.get(k, 0) + v

        if not running_slots:
            src_label = "Chưa kết nối nguồn"
        elif len(running_slots) == 1:
            only = running_slots[0]
            src_label = f"CAM-0{only['slot_id']}: {only['source_label']}"
        else:
            src_label = f"Đang chạy {len(running_slots)}/4 Camera đồng thời (Lưới 2×2)"

        return {
            "running": len(running_slots) > 0,
            "active_cameras": len(running_slots),
            "source_label": src_label,
            "fps": total_fps,
            "total_workers": total_workers,
            "compliant_workers": compliant_workers,
            "violating_workers": violating_workers,
            "compliance_rate": compliance_rate,
            "machinery_count": machinery_cnt,
            "cone_count": sum(td["cone_count"] for td in running_slots),
            "fire_smoke_count": fire_cnt,
            "fall_count": fall_cnt,
            "substandard_helmet_count": substandard_helmet_cnt,
            "active_violation_counts": merged_active_viols,
            "frame_width": slot_data[1]["frame_width"],
            "frame_height": slot_data[1]["frame_height"],
            "slots": slot_data,
        }

    def start_slot(
        self,
        slot_id: int,
        *,
        source_type: str,
        source_value: str = "",
        camera_name: str | None = None,
        loop_video: bool = True,
        start_offset_ratio: float = 0.0,
    ) -> dict[str, Any]:
        runner = self.get_slot(slot_id)
        cfg = self.db.upsert_camera_slot(
            runner.slot_id,
            name=camera_name,
            source_type=source_type,
            source_value=source_value,
        )
        runner.start(
            source_type=source_type,
            source_value=source_value,
            camera_name=cfg["name"],
            loop_video=loop_video,
            start_offset_ratio=start_offset_ratio,
        )
        self.push_aggregated_telemetry()
        return self.get_status()

    def stop_slot(self, slot_id: int) -> dict[str, Any]:
        self.get_slot(slot_id).stop()
        self.push_aggregated_telemetry()
        return self.get_status()

    def start_grid_demo(self) -> dict[str, Any]:
        """Start all 4 camera slots concurrently using sample construction videos with staggered offsets."""
        samples = sorted(p.name for p in SAMPLES_DIR.glob("*.mp4"))
        if not samples:
            raise FileNotFoundError("Không tìm thấy video mẫu trong data/samples")
        saved = {s["slot_id"]: s for s in self.db.list_camera_slots()}
        offsets = {1: 0.0, 2: 0.0, 3: 0.48, 4: 0.52}
        for sid in (1, 2, 3, 4):
            vid = samples[(sid - 1) % len(samples)]
            cam_name = saved.get(sid, {}).get("name") or f"CAM-0{sid}"
            self.start_slot(
                sid,
                source_type="sample",
                source_value=vid,
                camera_name=cam_name,
                loop_video=True,
                start_offset_ratio=offsets[sid],
            )
        return self.get_status()

    def stop_all_streams(self) -> dict[str, Any]:
        for runner in self.slots.values():
            runner.stop()
        self.push_aggregated_telemetry()
        return self.get_status()

    # Backward-compatible aliases (default to Slot 1)
    def start_stream(
        self,
        *,
        source_type: str,
        source_value: str = "",
        camera_name: str | None = None,
        loop_video: bool = True,
        slot_id: int = 1,
    ) -> dict[str, Any]:
        return self.start_slot(
            slot_id,
            source_type=source_type,
            source_value=source_value,
            camera_name=camera_name,
            loop_video=loop_video,
        )

    def stop_stream(self) -> dict[str, Any]:
        return self.stop_all_streams()

    def mjpeg_generator(self, slot_id: int = 1):
        return self.get_slot(slot_id).mjpeg_generator()

    def push_aggregated_telemetry(self) -> None:
        self._schedule_broadcast({"type": "telemetry", "data": self.get_status()})

    # ------------------------------------------------------------------
    # Violation Persistence + Async VLM Verification + Multi-Channel Alert
    # ------------------------------------------------------------------
    def handle_slot_violation_event(
        self,
        *,
        slot_id: int,
        camera_name: str,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
        ev: ViolationEvent,
        settings: dict[str, Any],
    ) -> None:
        composite = SafetyRulesEngine.build_evidence_snapshot(
            raw_frame,
            annotated_frame,
            ev.bbox,
            focus_bbox=ev.focus_bbox,
        )
        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_name = f"vio_c{slot_id}_{ts_tag}_{uuid.uuid4().hex[:6]}.jpg"
        snap_path = SNAPSHOTS_DIR / snap_name
        cv2.imwrite(str(snap_path), composite, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        vlm_enabled = bool(settings.get("vlm_enabled", True))
        init_status = "pending_vlm" if vlm_enabled else "yolo_only"
        default_reg = VIOLATION_META.get(ev.violation_types[0], {}).get("regulation", "QCVN 18:2021/BXD")
        init_summary = str(ev.metadata.get("sticker_summary_vi", "")).strip()
        init_rec = (
            f"Kiểm tra mũ bảo hộ và bổ sung đầy đủ tem dán quy định ({ev.metadata.get('required_labels', 'tem ATLĐ/CR/phản quang')}) trước khi tiếp tục thi công."
            if "HELMET_MISSING_STICKERS" in ev.violation_types
            else ""
        )

        record = self.db.create_violation(
            camera_slot=slot_id,
            camera_name=camera_name,
            track_id=ev.track_id,
            violation_types=ev.violation_types,
            severity=ev.severity,
            status=init_status,
            yolo_confidence=ev.confidence,
            roi_name=ev.roi_name,
            equipment_code=ev.equipment_code,
            snapshot_file=snap_name,
            voice_alert=ev.voice_alert,
            vlm_summary=init_summary,
            vlm_recommendation=init_rec,
            vlm_regulation=default_reg,
        )

        if vlm_enabled:
            self._schedule_broadcast({"type": "violation_pending", "data": record})
            if self._loop and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    self._verify_and_alert_async(record["id"], snap_path, helmet_context=ev.metadata or None),
                    self._loop,
                )
        else:
            self._schedule_broadcast({"type": "alert_confirmed", "data": record})
            if self._loop and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    self._dispatch_external_alerts_async(record["id"]),
                    self._loop,
                )

    async def _verify_and_alert_async(
        self,
        violation_id: int,
        snapshot_path: Path,
        *,
        helmet_context: dict[str, Any] | None = None,
    ) -> None:
        sem = self._vlm_semaphore or asyncio.Semaphore(2)
        async with sem:
            record = self.db.get_violation(violation_id)
            if not record:
                return
            settings = self.db.get_settings()
            effective_helmet_ctx = dict(helmet_context or {})
            if "HELMET_MISSING_STICKERS" in (record.get("violation_types") or []) and not effective_helmet_ctx.get(
                "sticker_summary_vi"
            ):
                if record.get("vlm_summary"):
                    effective_helmet_ctx["sticker_summary_vi"] = record["vlm_summary"]

            vlm_res = await self.vlm.verify_violation(
                image_path=snapshot_path,
                violation_types=record["violation_types"],
                roi_name=record["roi_name"],
                camera_name=record["camera_name"],
                track_id=record["track_id"],
                equipment_code=record.get("equipment_code", ""),
                helmet_context=effective_helmet_ctx or None,
                settings=settings,
            )

            if not vlm_res.get("ok"):
                existing_note = (record.get("vlm_summary") or "").strip()
                fallback_msg = (
                    f"{existing_note} | VLM tạm không khả dụng ({vlm_res.get('error', 'lỗi kết nối')}) — sử dụng kết quả phân tích tự động."
                    if existing_note
                    else f"VLM tạm không khả dụng ({vlm_res.get('error', 'lỗi kết nối')}) — sử dụng kết quả YOLO."
                )
                updated = self.db.update_violation_vlm(
                    violation_id,
                    status="yolo_only",
                    vlm_provider=str(vlm_res.get("provider", "")),
                    vlm_summary=fallback_msg,
                    vlm_recommendation=record.get("vlm_recommendation", ""),
                )
                if updated:
                    await self.ws_hub.broadcast({"type": "alert_confirmed", "data": updated})
                    await self._dispatch_external_alerts_async(violation_id)
                return

            confirmed = bool(vlm_res.get("confirmed", True))
            filter_fp = bool(settings.get("vlm_filter_false_positives", True))
            final_status = "confirmed" if (confirmed or not filter_fp) else "false_positive"

            updated = self.db.update_violation_vlm(
                violation_id,
                status=final_status,
                severity=vlm_res.get("severity") or record["severity"],
                vlm_provider=str(vlm_res.get("provider", "")),
                vlm_model=str(vlm_res.get("model", "")),
                vlm_confirmed=confirmed,
                vlm_confidence=vlm_res.get("confidence"),
                vlm_summary=str(vlm_res.get("summary_vi", "")),
                vlm_recommendation=str(vlm_res.get("recommendation_vi", "")),
                vlm_regulation=str(vlm_res.get("regulation_ref", "")) or record["vlm_regulation"],
                voice_alert=str(vlm_res.get("voice_alert_vi", "")) or record["voice_alert"],
            )
            if not updated:
                return

            if final_status == "false_positive":
                await self.ws_hub.broadcast({"type": "violation_updated", "data": updated})
            else:
                await self.ws_hub.broadcast({"type": "alert_confirmed", "data": updated})
                await self._dispatch_external_alerts_async(violation_id)

    async def _dispatch_external_alerts_async(self, violation_id: int) -> None:
        record = self.db.get_violation(violation_id)
        if not record:
            return
        settings = self.db.get_settings()
        channels = await self.alerts.dispatch_violation(record, settings)
        if channels:
            self.db.update_violation_channels(violation_id, channels)
            updated = self.db.get_violation(violation_id)
            if updated:
                await self.ws_hub.broadcast({"type": "violation_updated", "data": updated})

    async def reverify_violation(self, violation_id: int) -> dict[str, Any] | None:
        record = self.db.get_violation(violation_id)
        if not record or not record.get("snapshot_file"):
            return None
        snap_path = SNAPSHOTS_DIR / record["snapshot_file"]
        await self._verify_and_alert_async(violation_id, snap_path)
        return self.db.get_violation(violation_id)

    # ------------------------------------------------------------------
    # Single-Image Safety Analysis & Equipment VLM Inspection
    # ------------------------------------------------------------------
    async def analyze_single_image(
        self,
        image_bytes: bytes,
        filename: str = "upload.jpg",
        run_vlm: bool = True,
        slot_id: int = 1,
    ) -> dict[str, Any]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Không thể giải mã tệp ảnh hợp lệ (JPG/PNG/WEBP).")

        settings = self.db.get_settings()
        zones = self.db.list_zones(enabled_only=True, camera_slot=slot_id)
        unsafe_eq = self.db.get_unsafe_equipment_for_slot(slot_id)

        p_dets, a_dets = await asyncio.to_thread(
            self.detector.infer_ensemble,
            frame,
            settings=settings,
            run_aux=True,
        )
        detections = p_dets + a_dets
        eff_classes = self.detector.get_effective_classes(settings)

        img_engine = SafetyRulesEngine()
        analysis: FrameAnalysis = await asyncio.to_thread(
            img_engine.evaluate_frame,
            frame,
            detections,
            zones=zones,
            settings=settings,
            model_classes=eff_classes,
            unsafe_slot_equipment=unsafe_eq,
            camera_label=f"Ảnh ({Path(filename).name[:18]})",
            use_temporal=False,
            fps=0.0,
        )

        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = f"img_{ts_tag}_{uuid.uuid4().hex[:6]}.jpg"
        out_path = SNAPSHOTS_DIR / out_name
        cv2.imwrite(str(out_path), analysis.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        runner = self.get_slot(slot_id)
        if not runner.get_telemetry()["running"]:
            ok_enc, buf = cv2.imencode(".jpg", analysis.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:
                runner.publish_jpeg(buf.tobytes())

        created_violations: list[dict[str, Any]] = []
        vlm_enabled = run_vlm and bool(settings.get("vlm_enabled", True))

        for ev in analysis.new_events:
            comp = SafetyRulesEngine.build_evidence_snapshot(
                frame,
                analysis.annotated_frame,
                ev.bbox,
                focus_bbox=ev.focus_bbox,
            )
            vsnap = f"vio_{ts_tag}_{uuid.uuid4().hex[:6]}.jpg"
            vpath = SNAPSHOTS_DIR / vsnap
            cv2.imwrite(str(vpath), comp, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            default_reg = VIOLATION_META.get(ev.violation_types[0], {}).get("regulation", "QCVN 18:2021/BXD")
            init_summary = str(ev.metadata.get("sticker_summary_vi", "")).strip()
            init_rec = (
                f"Kiểm tra mũ bảo hộ và bổ sung đầy đủ tem dán quy định ({ev.metadata.get('required_labels', 'tem ATLĐ/CR/phản quang')}) trước khi tiếp tục thi công."
                if "HELMET_MISSING_STICKERS" in ev.violation_types
                else ""
            )
            rec = self.db.create_violation(
                camera_slot=slot_id,
                camera_name=f"Ảnh kiểm tra ({Path(filename).name})",
                track_id=ev.track_id,
                violation_types=ev.violation_types,
                severity=ev.severity,
                status="pending_vlm" if vlm_enabled else "yolo_only",
                yolo_confidence=ev.confidence,
                roi_name=ev.roi_name,
                equipment_code=ev.equipment_code,
                snapshot_file=vsnap,
                voice_alert=ev.voice_alert,
                vlm_summary=init_summary,
                vlm_recommendation=init_rec,
                vlm_regulation=default_reg,
            )
            if vlm_enabled:
                await self._verify_and_alert_async(rec["id"], vpath, helmet_context=ev.metadata or None)
                rec = self.db.get_violation(rec["id"]) or rec
            else:
                await self.ws_hub.broadcast({"type": "alert_confirmed", "data": rec})
                await self._dispatch_external_alerts_async(rec["id"])
            created_violations.append(rec)

        helmet_sticker_details = [
            {
                "track_id": wk.track_id,
                "inspectable": wk.helmet_sticker_info.inspectable,
                "dominant_color_vi": wk.helmet_sticker_info.dominant_color_vi,
                "detected_count": wk.helmet_sticker_info.detected_count,
                "required_count": wk.helmet_sticker_info.required_count,
                "missing_count": wk.helmet_sticker_info.missing_count,
                "is_compliant": wk.helmet_sticker_info.is_compliant,
                "method": wk.helmet_sticker_info.method,
                "summary_vi": wk.helmet_sticker_info.summary_vi,
            }
            for wk in analysis.workers
            if wk.helmet_sticker_info is not None
        ]

        return {
            "annotated_url": f"/snapshots/{out_name}",
            "total_workers": analysis.total_workers,
            "compliant_workers": analysis.compliant_workers,
            "violating_workers": analysis.violating_workers,
            "compliance_rate": analysis.compliance_rate,
            "machinery_count": analysis.machinery_count,
            "cone_count": analysis.cone_count,
            "fire_smoke_count": analysis.fire_smoke_count,
            "fall_count": analysis.fall_count,
            "substandard_helmet_count": analysis.substandard_helmet_count,
            "helmet_sticker_details": helmet_sticker_details,
            "raw_detections_count": len(detections),
            "violations": created_violations,
        }

    async def inspect_equipment_photo(
        self,
        *,
        image_bytes: bytes,
        filename: str = "equipment.jpg",
        equipment_id: int | None = None,
    ) -> dict[str, Any]:
        """Dedicated Equipment Safety Inspection (YOLO object scan + VLM technical equipment audit)."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Không thể giải mã tệp ảnh thiết bị hợp lệ.")

        settings = self.db.get_settings()
        equipment = self.db.get_equipment(equipment_id) if equipment_id else None

        p_dets, a_dets = await asyncio.to_thread(
            self.detector.infer_ensemble,
            frame,
            settings=settings,
            run_aux=True,
        )
        detections = p_dets + a_dets
        counts = Counter(d.cls_key for d in detections)
        yolo_summary = [f"{k}: {v}" for k, v in sorted(counts.items())]

        eff_classes = self.detector.get_effective_classes(settings)
        img_engine = SafetyRulesEngine()
        analysis = await asyncio.to_thread(
            img_engine.evaluate_frame,
            frame,
            detections,
            zones=[],
            settings=settings,
            model_classes=eff_classes,
            unsafe_slot_equipment=[equipment] if (equipment and equipment["inspection_health"] == "expired") else [],
            camera_label=equipment["code"] if equipment else "Kiểm định Thiết bị",
            use_temporal=False,
            fps=0.0,
        )

        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_name = f"eq_{ts_tag}_{uuid.uuid4().hex[:6]}.jpg"
        snap_path = SNAPSHOTS_DIR / snap_name
        cv2.imwrite(str(snap_path), analysis.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        vlm_res = await self.vlm.inspect_equipment_image(
            image_path=snap_path,
            equipment=equipment,
            yolo_summary=yolo_summary,
            settings=settings,
        )

        record = self.db.create_equipment_inspection(
            equipment_id=equipment["id"] if equipment else None,
            equipment_code=equipment["code"] if equipment else "CHẨN ĐOÁN ẢNH",
            equipment_name=equipment["name"] if equipment else f"Ảnh thiết bị ({Path(filename).name})",
            inspector_type="vlm_ai",
            result_status=vlm_res.get("result_status", "warning") if vlm_res.get("ok") else "warning",
            snapshot_file=snap_name,
            yolo_findings=yolo_summary,
            vlm_provider=str(vlm_res.get("provider", "")),
            vlm_model=str(vlm_res.get("model", "")),
            summary_vi=str(vlm_res.get("summary_vi") or vlm_res.get("error") or "Đã quét YOLO thiết bị."),
            defects=vlm_res.get("defects", []),
            recommendation_vi=str(vlm_res.get("recommendation_vi", "")),
            regulation_ref=str(vlm_res.get("regulation_ref", "QCVN 18:2021/BXD & Nghị định 44/2016/NĐ-CP")),
        )
        await self.ws_hub.broadcast({"type": "equipment_inspection_created", "data": record})
        return record

    def _schedule_broadcast(self, payload: dict[str, Any]) -> None:
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.ws_hub.broadcast(payload), self._loop)
