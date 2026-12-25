"""Multi-Model GPU YOLO Detector for Construction PPE, Scaffolding Fall, Safety Harness,
Heavy Equipment/Machinery, and Fire/Smoke Detection.

Thread-safe for concurrent 4-camera (2x2 RTSP/Video) inference on a single GPU.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from ..config import WEIGHTS_DIR

logger = logging.getLogger(__name__)


def normalize_class_name(raw_name: str) -> str:
    """Normalize heterogeneous class names across PPE, Fall/Harness, Machinery, and Fire/Smoke models."""
    s = raw_name.strip().lower().replace("_", " ").replace("-", " ")
    s = " ".join(s.split())

    if s in ("default", "none", "background", "normal"):
        return "ignore"

    # Fall & Safety Harness classes
    if any(k in s for k in ("fall detected", "fall", "fallen", "person fall", "man down")):
        return "fall_detected"
    if any(k in s for k in ("no harness", "without harness", "missing harness", "no safety harness", "no belt")):
        return "no_harness"
    if any(k in s for k in ("safety harness", "harness", "safety belt", "lifeline")):
        return "harness"

    # Fire & Smoke classes
    if s in ("fire", "flame", "flames") or "fire" in s:
        return "fire"
    if "smoke" in s:
        return "smoke"

    # Negative PPE classes (must precede positive substring checks)
    if any(
        k in s
        for k in (
            "no helmet sticker",
            "no sticker",
            "missing sticker",
            "no label",
            "no tem",
            "thieu tem",
            "unsafe helmet",
            "substandard helmet",
        )
    ):
        return "no_helmet_sticker"
    if any(k in s for k in ("no hardhat", "no helmet", "without helmet", "without hardhat", "missing helmet")):
        return "no_hardhat"
    if any(k in s for k in ("no safety vest", "no vest", "without vest", "missing vest")):
        return "no_vest"
    if any(k in s for k in ("no mask", "without mask", "missing mask")):
        return "no_mask"
    if any(k in s for k in ("no glove", "without glove")):
        return "no_gloves"
    if any(k in s for k in ("no goggle", "without goggle")):
        return "no_goggles"

    # Positive Helmet Sticker / Safety Label classes (must precede generic hardhat check)
    if any(
        k in s
        for k in (
            "helmet sticker",
            "safety sticker",
            "induction sticker",
            "reflective strip",
            "reflective tape",
            "safety label",
            "helmet label",
            "cr stamp",
            "sticker",
            "decal",
            "tem an toan",
            "tem mu",
        )
    ):
        return "helmet_sticker"

    # Positive PPE classes
    if any(k in s for k in ("hardhat", "hard hat", "helmet")):
        return "hardhat"
    if any(k in s for k in ("safety vest", "vest", "hi vis", "high vis")):
        return "vest"
    if "mask" in s:
        return "mask"
    if "glove" in s:
        return "gloves"
    if "goggle" in s or "glass" in s:
        return "goggles"
    if "cone" in s or "barricade" in s or "barrier" in s:
        return "safety_cone"

    # Persons & Heavy Equipment
    if s in ("person", "worker", "people", "human"):
        return "person"
    if any(k in s for k in ("machinery", "excavator", "crane", "bulldozer", "forklift", "loader", "roller", "scaffold")):
        return "machinery"
    if any(k in s for k in ("vehicle", "truck", "car", "bus", "van", "mixer", "tractor", "dump")):
        return "vehicle"

    return s.replace(" ", "_")


@dataclass
class Detection:
    """Single detected/tracked object in pixel coordinates."""

    cls_key: str
    raw_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    track_id: int | None = None
    source_model: str = ""


@dataclass
class _LoadedModel:
    name: str
    yolo: YOLO
    raw_names: dict[int, str]
    class_map: dict[int, str]
    canonical_set: set[str]


class SafetyYOLODetector:
    """Thread-safe Multi-Model Ultralytics YOLO ensemble for 4-camera concurrent inference."""

    def __init__(self, model_name: str = "ppe_construction_m.pt") -> None:
        self._lock = threading.RLock()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self._cache: dict[str, _LoadedModel] = {}

        self.model_name: str = ""
        self.model: YOLO | None = None
        self.class_map: dict[int, str] = {}
        self.raw_names: dict[int, str] = {}
        self.available_canonical_classes: set[str] = set()
        self.load_model(model_name)

    @staticmethod
    def list_available_models() -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        if WEIGHTS_DIR.exists():
            for p in sorted(WEIGHTS_DIR.glob("*.pt")):
                models.append(
                    {
                        "name": p.name,
                        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                        "path": str(p),
                    }
                )
        return models

    def _resolve_model_path(self, model_name: str) -> Path | None:
        if not model_name:
            return None
        candidate = WEIGHTS_DIR / model_name
        if candidate.exists():
            return candidate
        pts = sorted(WEIGHTS_DIR.glob("*.pt"))
        if pts:
            logger.warning("Model %s not found; falling back to %s", model_name, pts[0].name)
            return pts[0]
        return None

    def _get_or_load(self, model_name: str) -> _LoadedModel | None:
        with self._lock:
            path = self._resolve_model_path(model_name)
            if path is None or not path.exists():
                return None
            if path.name in self._cache:
                return self._cache[path.name]
            logger.info("Loading YOLO model %s on %s (%s)", path.name, self.device, self.gpu_name)
            yolo = YOLO(str(path))
            raw_names = {int(k): str(v) for k, v in yolo.names.items()}
            class_map = {k: normalize_class_name(v) for k, v in raw_names.items()}
            canonical = {v for v in class_map.values() if v != "ignore"}
            loaded = _LoadedModel(
                name=path.name,
                yolo=yolo,
                raw_names=raw_names,
                class_map=class_map,
                canonical_set=canonical,
            )
            self._cache[path.name] = loaded
            logger.info("Loaded %s classes: %s", path.name, raw_names)
            return loaded

    def load_model(self, model_name: str) -> None:
        with self._lock:
            loaded = self._get_or_load(model_name)
            if loaded is None:
                return
            self.model = loaded.yolo
            self.model_name = loaded.name
            self.raw_names = loaded.raw_names
            self.class_map = loaded.class_map
            self.available_canonical_classes = set(loaded.canonical_set)

    def get_effective_classes(self, settings: dict[str, Any]) -> set[str]:
        """Return union of canonical classes across primary + enabled auxiliary specialist models."""
        classes = set(self.available_canonical_classes)
        if settings.get("aux_fall_harness_enabled", True):
            aux1 = self._get_or_load(str(settings.get("aux_fall_harness_model", "safetyvision_v2_yolov8s.pt")))
            if aux1:
                classes |= aux1.canonical_set
            # Also ensure equipment classes remain available if user set safetyvision as primary
            if "machinery" not in classes and (WEIGHTS_DIR / "ppe_construction_m.pt").exists():
                eq_m = self._get_or_load("ppe_construction_m.pt")
                if eq_m:
                    classes |= (eq_m.canonical_set & {"machinery", "vehicle", "safety_cone"})
        if settings.get("aux_fire_smoke_enabled", True):
            aux2 = self._get_or_load(str(settings.get("aux_fire_smoke_model", "fire_smoke_yolov8n.pt")))
            if aux2:
                classes |= (aux2.canonical_set & {"fire", "smoke"})
        if settings.get("aux_helmet_sticker_enabled", False):
            hs_name = str(settings.get("aux_helmet_sticker_model", "")).strip()
            if hs_name and (WEIGHTS_DIR / hs_name).exists():
                aux3 = self._get_or_load(hs_name)
                if aux3:
                    classes |= (aux3.canonical_set & {"helmet_sticker", "no_helmet_sticker"})
        return classes

    def _predict_single(
        self,
        loaded: _LoadedModel,
        frame: np.ndarray,
        *,
        conf: float,
        iou: float,
        imgsz: int,
        use_half: bool,
        allowed_keys: set[str] | None = None,
    ) -> list[Detection]:
        half = bool(use_half and self.device.startswith("cuda"))
        try:
            results = loaded.yolo.predict(
                frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=self.device,
                half=half,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("YOLO predict half failed on %s (%s), retrying FP32", loaded.name, exc)
            results = loaded.yolo.predict(
                frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=self.device,
                half=False,
                verbose=False,
            )

        out: list[Detection] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return out

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for idx in range(len(xyxy)):
            cid = int(clss[idx])
            key = loaded.class_map.get(cid, "ignore")
            if key == "ignore":
                continue
            if allowed_keys is not None and key not in allowed_keys:
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy[idx])
            out.append(
                Detection(
                    cls_key=key,
                    raw_name=loaded.raw_names.get(cid, str(cid)),
                    confidence=float(confs[idx]),
                    bbox=(x1, y1, x2, y2),
                    track_id=None,
                    source_model=loaded.name,
                )
            )
        return out

    def infer_ensemble(
        self,
        frame: np.ndarray,
        *,
        settings: dict[str, Any],
        run_aux: bool = True,
    ) -> tuple[list[Detection], list[Detection]]:
        """Run primary YOLO model + optional specialist Fall/Harness & Fire/Smoke models.

        Returns `(primary_detections, aux_detections)` so callers using `aux_stride` can
        cache `aux_detections` across intermediate frames on high-FPS multi-camera streams.
        """
        conf = float(settings.get("conf_threshold", 0.35))
        fire_conf = float(settings.get("fire_conf_threshold", 0.42))
        iou = float(settings.get("iou_threshold", 0.45))
        imgsz = int(settings.get("imgsz", 640))
        use_half = bool(settings.get("use_half", True))

        with self._lock:
            primary_name = str(settings.get("yolo_model", self.model_name or "ppe_construction_m.pt"))
            self.load_model(primary_name)
            primary_loaded = self._cache.get(self.model_name)
            if primary_loaded is None:
                return [], []

            primary_dets = self._predict_single(
                primary_loaded,
                frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                use_half=use_half,
            )

            aux_dets: list[Detection] = []
            if not run_aux:
                return primary_dets, aux_dets

            # Specialist 1: Fall-Detected & No_Harness (safetyvision_v2_yolov8s.pt)
            if settings.get("aux_fall_harness_enabled", True):
                fh_name = str(settings.get("aux_fall_harness_model", "safetyvision_v2_yolov8s.pt"))
                if fh_name != primary_loaded.name and (WEIGHTS_DIR / fh_name).exists():
                    fh_loaded = self._get_or_load(fh_name)
                    if fh_loaded:
                        wanted_fh = {"fall_detected", "no_harness", "harness"}
                        aux_dets.extend(
                            self._predict_single(
                                fh_loaded,
                                frame,
                                conf=max(0.32, conf),
                                iou=iou,
                                imgsz=imgsz,
                                use_half=use_half,
                                allowed_keys=wanted_fh,
                            )
                        )
                # Conversely, if primary lacks machinery/vehicle (e.g. safetyvision selected as primary),
                # pull machinery/vehicle/safety_cone from ppe_construction_m.pt
                if "machinery" not in primary_loaded.canonical_set and (WEIGHTS_DIR / "ppe_construction_m.pt").exists():
                    eq_loaded = self._get_or_load("ppe_construction_m.pt")
                    if eq_loaded:
                        aux_dets.extend(
                            self._predict_single(
                                eq_loaded,
                                frame,
                                conf=conf,
                                iou=iou,
                                imgsz=imgsz,
                                use_half=use_half,
                                allowed_keys={"machinery", "vehicle", "safety_cone"},
                            )
                        )

            # Specialist 2: Fire & Smoke (fire_smoke_yolov8n.pt / fire_smoke_yolov8s.pt)
            if settings.get("aux_fire_smoke_enabled", True) and settings.get("check_fire_smoke", True):
                fs_name = str(settings.get("aux_fire_smoke_model", "fire_smoke_yolov8n.pt"))
                if fs_name != primary_loaded.name and (WEIGHTS_DIR / fs_name).exists():
                    fs_loaded = self._get_or_load(fs_name)
                    if fs_loaded:
                        aux_dets.extend(
                            self._predict_single(
                                fs_loaded,
                                frame,
                                conf=max(0.35, fire_conf),
                                iou=iou,
                                imgsz=imgsz,
                                use_half=use_half,
                                allowed_keys={"fire", "smoke"},
                            )
                        )

            # Specialist 3 (optional): Custom YOLO Helmet Sticker / Safety Label Detector
            if settings.get("aux_helmet_sticker_enabled", False) and settings.get("check_helmet_stickers", True):
                hs_name = str(settings.get("aux_helmet_sticker_model", "")).strip()
                if hs_name and hs_name != primary_loaded.name and (WEIGHTS_DIR / hs_name).exists():
                    hs_loaded = self._get_or_load(hs_name)
                    if hs_loaded:
                        aux_dets.extend(
                            self._predict_single(
                                hs_loaded,
                                frame,
                                conf=max(0.25, conf - 0.05),
                                iou=iou,
                                imgsz=imgsz,
                                use_half=use_half,
                                allowed_keys={"helmet_sticker", "no_helmet_sticker"},
                            )
                        )

            return primary_dets, aux_dets

    def infer(
        self,
        frame: np.ndarray,
        *,
        conf: float = 0.35,
        iou: float = 0.45,
        imgsz: int = 640,
        use_half: bool = True,
        track: bool = False,
    ) -> list[Detection]:
        """Backward-compatible single-model inference helper."""
        with self._lock:
            loaded = self._cache.get(self.model_name)
            if loaded is None:
                return []
            return self._predict_single(loaded, frame, conf=conf, iou=iou, imgsz=imgsz, use_half=use_half)
