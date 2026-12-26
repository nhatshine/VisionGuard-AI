"""FastAPI application entrypoint for VisionGuard AI v2.0:
- 4-Camera Simultaneous RTSP/Video/Webcam 2x2 Grid Monitoring
- PPE, Scaffolding Fall, Safety Harness, Fire & Smoke Detection
- Dedicated Equipment Safety Registry & VLM Equipment Technical Inspection
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import sqlite3
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (
    EQUIPMENT_CATEGORY_META,
    FRONTEND_DIR,
    SAMPLES_DIR,
    SNAPSHOTS_DIR,
    UPLOADS_DIR,
    VIOLATION_META,
    ZONE_TYPE_META,
)
from .db import SafetyDatabase
from .stream_manager import StreamManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

db = SafetyDatabase()
manager = StreamManager(db)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    manager.attach_event_loop(asyncio.get_running_loop())
    logger.info("VisionGuard AI v2.0 started on %s (%s)", manager.detector.device, manager.detector.gpu_name)
    try:
        yield
    finally:
        manager.stop_all_streams()
        logger.info("VisionGuard AI stopped cleanly")


app = FastAPI(
    title="VisionGuard AI v2.0 — Hệ thống Cảnh báo ATLĐ, PCCC & An toàn Thiết bị Công trường",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOTS_DIR)), name="snapshots")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ------------------------------------------------------------------
# Request schemas
# ------------------------------------------------------------------
class StreamStartRequest(BaseModel):
    source_type: str = Field(..., pattern="^(sample|file|webcam|rtsp)$")
    source_value: str = ""
    camera_name: str | None = None
    loop_video: bool = True
    slot_id: int = Field(1, ge=1, le=4)


class CameraSlotConfigUpdate(BaseModel):
    name: str | None = None
    source_type: str | None = Field(None, pattern="^(sample|file|webcam|rtsp)$")
    source_value: str | None = None


class ZoneCreateRequest(BaseModel):
    camera_slot: int = Field(1, ge=1, le=4)
    name: str = Field(..., min_length=1, max_length=80)
    zone_type: str = Field(
        "restricted",
        pattern="^(restricted|scaffolding_height|crane_danger|mandatory_ppe)$",
    )
    points: list[list[float]] = Field(..., min_length=3)
    color: str = "#ef4444"
    enabled: bool = True


class ZoneUpdateRequest(BaseModel):
    camera_slot: int | None = Field(None, ge=1, le=4)
    name: str | None = None
    zone_type: str | None = None
    points: list[list[float]] | None = None
    color: str | None = None
    enabled: bool | None = None


class EquipmentCreateRequest(BaseModel):
    code: str = Field(..., min_length=2, max_length=32)
    name: str = Field(..., min_length=2, max_length=120)
    category: str = Field("excavator", pattern="^(crane|excavator|scaffold|lifting|vehicle|electrical)$")
    camera_slot: int = Field(1, ge=1, le=4)
    serial_or_plate: str = ""
    operator_name: str = ""
    operator_cert: str = ""
    last_inspection_date: str = ""
    next_inspection_date: str = ""
    safety_radius_m: float = Field(5.0, ge=0.5, le=100.0)
    status: str = Field("active", pattern="^(active|maintenance|suspended)$")
    notes: str = ""


class EquipmentUpdateRequest(BaseModel):
    code: str | None = None
    name: str | None = None
    category: str | None = Field(None, pattern="^(crane|excavator|scaffold|lifting|vehicle|electrical)$")
    camera_slot: int | None = Field(None, ge=1, le=4)
    serial_or_plate: str | None = None
    operator_name: str | None = None
    operator_cert: str | None = None
    last_inspection_date: str | None = None
    next_inspection_date: str | None = None
    safety_radius_m: float | None = Field(None, ge=0.5, le=100.0)
    status: str | None = Field(None, pattern="^(active|maintenance|suspended)$")
    notes: str | None = None


class AcknowledgeRequest(BaseModel):
    note: str = ""


class AlertTestRequest(BaseModel):
    channel: str = Field(..., pattern="^(telegram|webhook|email)$")


# ------------------------------------------------------------------
# Root UI
# ------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root_page():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path))


# ------------------------------------------------------------------
# Health & Metadata
# ------------------------------------------------------------------
@app.get("/api/health")
async def get_health():
    settings = db.get_settings()
    ollama = await manager.vlm.check_ollama(str(settings.get("ollama_base_url", "http://127.0.0.1:11434")))
    eff_classes = sorted(manager.detector.get_effective_classes(settings))
    return {
        "status": "ok",
        "device": manager.detector.device,
        "gpu_name": manager.detector.gpu_name,
        "active_model": manager.detector.model_name,
        "aux_fall_harness_model": settings.get("aux_fall_harness_model") if settings.get("aux_fall_harness_enabled") else None,
        "aux_fire_smoke_model": settings.get("aux_fire_smoke_model") if settings.get("aux_fire_smoke_enabled") else None,
        "aux_helmet_sticker_model": settings.get("aux_helmet_sticker_model") if settings.get("aux_helmet_sticker_enabled") else None,
        "effective_classes": eff_classes,
        "model_classes": manager.detector.raw_names,
        "ollama": ollama,
        "stream": manager.get_status(),
    }


@app.get("/api/meta")
async def get_meta():
    return {
        "violation_meta": VIOLATION_META,
        "zone_type_meta": ZONE_TYPE_META,
        "equipment_category_meta": EQUIPMENT_CATEGORY_META,
        "models": manager.detector.list_available_models(),
        "samples": _list_samples(),
        "camera_slots": db.list_camera_slots(),
    }


def _list_samples() -> dict[str, list[dict[str, Any]]]:
    videos: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            info = {"name": p.name, "size_kb": round(p.stat().st_size / 1024, 1), "url": f"/samples/{p.name}"}
            if ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                videos.append(info)
            elif ext in (".jpg", ".jpeg", ".png", ".webp"):
                images.append(info)
    return {"videos": videos, "images": images}


# ------------------------------------------------------------------
# Multi-Camera 2x2 RTSP / Video / Webcam Endpoints (+ v1 aliases)
# ------------------------------------------------------------------
@app.get("/api/cameras")
async def list_cameras():
    return manager.get_status()


@app.put("/api/cameras/{slot_id}")
async def update_camera_slot_config(slot_id: int, req: CameraSlotConfigUpdate):
    if slot_id < 1 or slot_id > 4:
        raise HTTPException(status_code=400, detail="slot_id phải từ 1 đến 4.")
    cfg = db.upsert_camera_slot(
        slot_id,
        name=req.name,
        source_type=req.source_type,
        source_value=req.source_value,
    )
    if req.name:
        manager.get_slot(slot_id).set_camera_name(cfg["name"])
    manager.push_aggregated_telemetry()
    return cfg


@app.post("/api/cameras/{slot_id}/start")
async def start_camera_slot(slot_id: int, req: StreamStartRequest):
    if slot_id < 1 or slot_id > 4:
        raise HTTPException(status_code=400, detail="slot_id phải từ 1 đến 4.")
    try:
        return manager.start_slot(
            slot_id,
            source_type=req.source_type,
            source_value=req.source_value,
            camera_name=req.camera_name,
            loop_video=req.loop_video,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/cameras/{slot_id}/stop")
async def stop_camera_slot(slot_id: int):
    if slot_id < 1 or slot_id > 4:
        raise HTTPException(status_code=400, detail="slot_id phải từ 1 đến 4.")
    return manager.stop_slot(slot_id)


@app.post("/api/cameras/start-grid-demo")
async def start_grid_demo():
    try:
        return manager.start_grid_demo()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/cameras/stop-all")
async def stop_all_cameras():
    return manager.stop_all_streams()


@app.get("/api/cameras/{slot_id}/video")
async def stream_camera_slot_video(slot_id: int):
    if slot_id < 1 or slot_id > 4:
        raise HTTPException(status_code=400, detail="slot_id phải từ 1 đến 4.")
    return StreamingResponse(
        manager.mjpeg_generator(slot_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/cameras/{slot_id}/upload-video")
async def upload_video_to_slot(
    slot_id: int,
    file: UploadFile = File(...),
    camera_name: str | None = Query(None),
):
    if slot_id < 1 or slot_id > 4:
        raise HTTPException(status_code=400, detail="slot_id phải từ 1 đến 4.")
    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng video MP4, AVI, MOV, MKV, WEBM.")
    saved = UPLOADS_DIR / f"vid_s{slot_id}_{uuid.uuid4().hex[:8]}{ext}"
    with saved.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        status = manager.start_slot(
            slot_id,
            source_type="file",
            source_value=str(saved),
            camera_name=camera_name,
            loop_video=True,
        )
        return {"ok": True, "slot_id": slot_id, "file": saved.name, "stream": status}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# Backward-compatible single-stream aliases
@app.get("/api/stream/status")
async def stream_status():
    return manager.get_status()


@app.post("/api/stream/start")
async def start_stream(req: StreamStartRequest):
    return await start_camera_slot(req.slot_id, req)


@app.post("/api/stream/stop")
async def stop_stream():
    return manager.stop_all_streams()


@app.get("/api/stream/video")
async def stream_video(slot_id: int = Query(1, ge=1, le=4)):
    return StreamingResponse(
        manager.mjpeg_generator(slot_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/upload/video")
async def upload_and_start_video(
    file: UploadFile = File(...),
    camera_name: str | None = Query(None),
    slot_id: int = Query(1, ge=1, le=4),
):
    return await upload_video_to_slot(slot_id, file, camera_name)


@app.post("/api/analyze/image")
async def analyze_uploaded_image(
    file: UploadFile = File(...),
    run_vlm: bool = Query(True),
    slot_id: int = Query(1, ge=1, le=4),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Tệp ảnh rỗng.")
    try:
        return await manager.analyze_single_image(
            raw, filename=file.filename or "image.jpg", run_vlm=run_vlm, slot_id=slot_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze/sample-image")
async def analyze_sample_image(
    name: str = Query(...),
    run_vlm: bool = Query(True),
    slot_id: int = Query(1, ge=1, le=4),
):
    p = SAMPLES_DIR / Path(name).name
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu: {name}")
    return await manager.analyze_single_image(p.read_bytes(), filename=p.name, run_vlm=run_vlm, slot_id=slot_id)


# ------------------------------------------------------------------
# Danger Zones (ROI Polygons per Camera Slot)
# ------------------------------------------------------------------
@app.get("/api/zones")
async def list_zones(camera_slot: int | None = Query(None, ge=1, le=4)):
    return {"zones": db.list_zones(camera_slot=camera_slot)}


@app.post("/api/zones")
async def create_zone(req: ZoneCreateRequest):
    zone = db.create_zone(
        camera_slot=req.camera_slot,
        name=req.name,
        zone_type=req.zone_type,
        points=req.points,
        color=req.color,
        enabled=req.enabled,
    )
    await manager.ws_hub.broadcast({"type": "zones_updated", "data": db.list_zones()})
    return zone


@app.put("/api/zones/{zone_id}")
async def update_zone(zone_id: int, req: ZoneUpdateRequest):
    updated = db.update_zone(zone_id, req.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Không tìm thấy vùng ROI.")
    await manager.ws_hub.broadcast({"type": "zones_updated", "data": db.list_zones()})
    return updated


@app.delete("/api/zones/{zone_id}")
async def delete_zone(zone_id: int):
    if not db.delete_zone(zone_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy vùng ROI.")
    await manager.ws_hub.broadcast({"type": "zones_updated", "data": db.list_zones()})
    return {"ok": True}


# ------------------------------------------------------------------
# Dedicated Equipment Safety Module Endpoints (/api/equipment)
# ------------------------------------------------------------------
@app.get("/api/equipment")
async def list_equipment_overview():
    status = manager.get_status()
    slot_machinery = {sid: td["machinery_count"] for sid, td in status["slots"].items()}
    return {
        "equipment": db.list_equipment(),
        "summary": db.get_equipment_summary(),
        "inspections": db.list_equipment_inspections(limit=30),
        "live_slot_machinery": slot_machinery,
    }


@app.post("/api/equipment")
async def create_equipment(req: EquipmentCreateRequest):
    try:
        eq = db.create_equipment(req.model_dump())
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail=f"Mã thiết bị '{req.code}' đã tồn tại.") from exc
    await manager.ws_hub.broadcast({"type": "equipment_updated", "data": db.list_equipment()})
    return eq


@app.put("/api/equipment/{equipment_id}")
async def update_equipment(equipment_id: int, req: EquipmentUpdateRequest):
    try:
        updated = db.update_equipment(equipment_id, req.model_dump(exclude_none=True))
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Mã thiết bị bị trùng lặp.") from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Không tìm thấy thiết bị.")
    await manager.ws_hub.broadcast({"type": "equipment_updated", "data": db.list_equipment()})
    return updated


@app.delete("/api/equipment/{equipment_id}")
async def delete_equipment(equipment_id: int):
    if not db.delete_equipment(equipment_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy thiết bị.")
    await manager.ws_hub.broadcast({"type": "equipment_updated", "data": db.list_equipment()})
    return {"ok": True}


@app.post("/api/equipment/inspect-image")
async def inspect_uploaded_equipment_image(
    file: UploadFile = File(...),
    equipment_id: int | None = Form(None),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Tệp ảnh thiết bị rỗng.")
    try:
        return await manager.inspect_equipment_photo(
            image_bytes=raw,
            filename=file.filename or "equipment.jpg",
            equipment_id=equipment_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/equipment/inspect-sample")
async def inspect_sample_equipment_image(
    name: str = Query("construction_workers_1.jpg"),
    equipment_id: int | None = Query(None),
):
    p = SAMPLES_DIR / Path(name).name
    if not p.exists():
        imgs = sorted(SAMPLES_DIR.glob("*.jpg"))
        if not imgs:
            raise HTTPException(status_code=404, detail="Không có ảnh mẫu.")
        p = imgs[0]
    return await manager.inspect_equipment_photo(
        image_bytes=p.read_bytes(),
        filename=p.name,
        equipment_id=equipment_id,
    )


# ------------------------------------------------------------------
# Violations & Analytics
# ------------------------------------------------------------------
@app.get("/api/violations")
async def list_violations(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
    severity: str | None = Query(None),
    category: str | None = Query(None),
    camera_slot: int | None = Query(None, ge=1, le=4),
):
    return {
        "violations": db.list_violations(
            limit=limit,
            offset=offset,
            status=status,
            severity=severity,
            category=category,
            camera_slot=camera_slot,
        ),
        "stats": db.get_stats(),
    }


@app.get("/api/violations/export/csv")
async def export_violations_csv():
    csv_data = db.export_violations_csv()
    return PlainTextResponse(
        content=csv_data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="safesite_violations.csv"'},
    )


@app.get("/api/violations/{violation_id}")
async def get_violation(violation_id: int):
    rec = db.get_violation(violation_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi vi phạm.")
    return rec


@app.post("/api/violations/{violation_id}/ack")
async def ack_violation(violation_id: int, req: AcknowledgeRequest):
    rec = db.acknowledge_violation(violation_id, req.note)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi vi phạm.")
    await manager.ws_hub.broadcast({"type": "violation_updated", "data": rec})
    return rec


@app.post("/api/violations/{violation_id}/reverify")
async def reverify_violation(violation_id: int):
    rec = await manager.reverify_violation(violation_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi hoặc ảnh vi phạm.")
    return rec


@app.delete("/api/violations/{violation_id}")
async def delete_violation(violation_id: int):
    if not db.delete_violation(violation_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi vi phạm.")
    return {"ok": True}


@app.delete("/api/violations")
async def clear_violations():
    deleted = db.clear_violations()
    return {"ok": True, "deleted": deleted}


@app.get("/api/stats")
async def get_stats():
    return db.get_stats()


# ------------------------------------------------------------------
# Settings, Alerts Test & LLM Shift Summary Report
# ------------------------------------------------------------------
@app.get("/api/settings")
async def get_settings():
    return db.get_settings()


@app.put("/api/settings")
async def update_settings(payload: dict[str, Any]):
    updated = db.update_settings(payload)
    if "yolo_model" in payload:
        try:
            manager.reload_model_if_needed(str(updated["yolo_model"]))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi nạp model YOLO: {exc}") from exc
    return updated


@app.post("/api/alerts/test")
async def test_alert_channel(req: AlertTestRequest):
    settings = db.get_settings()
    return await manager.alerts.send_test_alert(req.channel, settings)


@app.post("/api/reports/llm-summary")
async def generate_llm_shift_report():
    settings = db.get_settings()
    stats = db.get_stats()
    eq_summary = db.get_equipment_summary()
    recent = db.list_violations(limit=25)
    return await manager.vlm.generate_shift_summary(
        settings=settings,
        stats=stats,
        equipment_summary=eq_summary,
        violations=recent,
    )


# ------------------------------------------------------------------
# Live WebSocket
# ------------------------------------------------------------------
@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    await manager.ws_hub.connect(ws)
    try:
        await ws.send_json({"type": "telemetry", "data": manager.get_status()})
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        pass
    finally:
        await manager.ws_hub.disconnect(ws)
