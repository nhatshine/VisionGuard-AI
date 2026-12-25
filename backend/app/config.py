"""Configuration, paths, Vietnamese safety labels, equipment metadata, and default settings."""
from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DATA_DIR = PROJECT_ROOT / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
UPLOADS_DIR = DATA_DIR / "uploads"
SAMPLES_DIR = DATA_DIR / "samples"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DB_PATH = DATA_DIR / "safety.db"

for _d in (WEIGHTS_DIR, DATA_DIR, SNAPSHOTS_DIR, UPLOADS_DIR, SAMPLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# Canonical violation codes -> Vietnamese metadata & QCVN 18:2021/BXD mapping
VIOLATION_META: dict[str, dict[str, str]] = {
    "NO_HARDHAT": {
        "label_vi": "Không đội mũ bảo hộ",
        "short_vi": "Thiếu mũ BH",
        "severity": "high",
        "category": "worker_ppe",
        "regulation": "QCVN 18:2021/BXD (Mục 2.19) — Bắt buộc đội mũ bảo hộ tại khu vực thi công",
        "voice_vi": "không đội mũ bảo hộ",
    },
    "HELMET_MISSING_STICKERS": {
        "label_vi": "Mũ bảo hộ thiếu tem dán / không đủ chuẩn an toàn",
        "short_vi": "Mũ thiếu tem AT",
        "severity": "high",
        "category": "worker_ppe",
        "regulation": "QCVN 18:2021/BXD (Mục 2.19) & QCVN 06:2012/BLĐTBXH — Mũ bảo hộ phải có đầy đủ tem kiểm định CR, tem huấn luyện ATLĐ và tem phản quang theo quy định công trường",
        "voice_vi": "đội mũ bảo hộ không đủ tem dán đảm bảo an toàn",
    },
    "NO_VEST": {
        "label_vi": "Không mặc áo phản quang",
        "short_vi": "Thiếu áo PQ",
        "severity": "medium",
        "category": "worker_ppe",
        "regulation": "QCVN 18:2021/BXD (Mục 2.19) — Bắt buộc mặc áo bảo hộ phản quang trên công trường",
        "voice_vi": "không mặc áo phản quang",
    },
    "NO_MASK": {
        "label_vi": "Không đeo khẩu trang bảo hộ",
        "short_vi": "Thiếu khẩu trang",
        "severity": "low",
        "category": "worker_ppe",
        "regulation": "QCVN 18:2021/BXD — Trang bị bảo vệ đường hô hấp tại khu vực bụi/hóa chất",
        "voice_vi": "không đeo khẩu trang bảo hộ",
    },
    "NO_HARNESS": {
        "label_vi": "Không đeo dây đai an toàn trên cao / giàn giáo",
        "short_vi": "Thiếu dây đai AT",
        "severity": "critical",
        "category": "height_fall",
        "regulation": "QCVN 18:2021/BXD (Mục 2.2) & QCVN 23:2014/BLĐTBXH — Bắt buộc đeo dây đai an toàn khi làm việc trên cao >= 2m",
        "voice_vi": "không đeo dây đai an toàn trên giàn giáo",
    },
    "FALL_DETECTED": {
        "label_vi": "Phát hiện ngã giàn giáo / té ngã tai nạn lao động",
        "short_vi": "NGÃ GIÀN GIÁO / TÉ NGÃ",
        "severity": "critical",
        "category": "height_fall",
        "regulation": "QCVN 18:2021/BXD (Mục 2.2) — Sự cố ngã cao / tai nạn lao động, kích hoạt ứng cứu khẩn cấp",
        "voice_vi": "khẩn cấp, phát hiện người bị ngã tại khu vực thi công",
    },
    "FIRE_DETECTED": {
        "label_vi": "Phát hiện đám cháy / ngọn lửa nguy hiểm",
        "short_vi": "PHÁT HIỆN CHÁY",
        "severity": "critical",
        "category": "fire_smoke",
        "regulation": "QCVN 18:2021/BXD (Mục 2.17) & QCVN 06:2022/BXD — Báo động phòng cháy chữa cháy công trường khẩn cấp",
        "voice_vi": "báo động khẩn cấp, phát hiện đám cháy trên công trường",
    },
    "SMOKE_DETECTED": {
        "label_vi": "Phát hiện khói bất thường / nguy cơ cháy nổ",
        "short_vi": "PHÁT HIỆN KHÓI",
        "severity": "high",
        "category": "fire_smoke",
        "regulation": "QCVN 18:2021/BXD (Mục 2.17) — Kiểm tra ngay nguồn phát sinh khói và thiết bị sinh nhiệt/hàn cắt",
        "voice_vi": "cảnh báo phát hiện khói bất thường trên công trường",
    },
    "ROI_INTRUSION": {
        "label_vi": "Xâm nhập vùng cấm / vùng nguy hiểm",
        "short_vi": "Vào vùng cấm",
        "severity": "critical",
        "category": "worker_ppe",
        "regulation": "QCVN 18:2021/BXD (Mục 2.1) — Nghiêm cấm người không nhiệm vụ vào vùng nguy hiểm",
        "voice_vi": "xâm nhập vùng nguy hiểm",
    },
    "MACHINERY_PROXIMITY": {
        "label_vi": "Đứng quá gần máy móc / vùng mù xe cơ giới thi công",
        "short_vi": "Gần máy móc",
        "severity": "critical",
        "category": "equipment",
        "regulation": "QCVN 18:2021/BXD (Mục 2.5) — Giữ khoảng cách an toàn ngoài tầm quay và điểm mù máy thi công",
        "voice_vi": "đứng quá gần máy móc thi công",
    },
    "EQUIPMENT_NO_BARRICADE": {
        "label_vi": "Máy móc vận hành thiếu cọc tiêu / rào chắn cảnh báo",
        "short_vi": "Thiết bị thiếu rào chắn",
        "severity": "medium",
        "category": "equipment",
        "regulation": "QCVN 18:2021/BXD (Mục 2.1 & 2.5) — Phải bố trí rào chắn, cọc tiêu cảnh báo quanh vùng máy hoạt động",
        "voice_vi": "thiết bị thi công vận hành thiếu cọc tiêu rào chắn cảnh báo",
    },
    "EQUIPMENT_UNSAFE_OP": {
        "label_vi": "Thiết bị quá hạn kiểm định / đang đình chỉ vẫn vận hành",
        "short_vi": "Thiết bị quá hạn KĐ",
        "severity": "critical",
        "category": "equipment",
        "regulation": "Nghị định 44/2016/NĐ-CP & QCVN 07:2012/BLĐTBXH — Nghiêm cấm vận hành thiết bị quá hạn kiểm định kỹ thuật ATLĐ",
        "voice_vi": "cảnh báo nghiêm trọng, phát hiện thiết bị quá hạn kiểm định đang vận hành",
    },
}

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}

ZONE_TYPE_META: dict[str, dict[str, str]] = {
    "restricted": {
        "label_vi": "Vùng cấm xâm nhập",
        "default_color": "#ef4444",
    },
    "scaffolding_height": {
        "label_vi": "Vùng giàn giáo / Làm việc trên cao (bắt buộc dây đai)",
        "default_color": "#a855f7",
    },
    "crane_danger": {
        "label_vi": "Vùng nguy hiểm cần cẩu / máy móc",
        "default_color": "#f97316",
    },
    "mandatory_ppe": {
        "label_vi": "Khu vực bắt buộc đủ PPE",
        "default_color": "#eab308",
    },
}

EQUIPMENT_CATEGORY_META: dict[str, dict[str, str]] = {
    "crane": {"label_vi": "Cần trục tháp / Xe cẩu", "icon": "🏗️", "strict_inspection": "true"},
    "excavator": {"label_vi": "Máy xúc / Máy đào / Máy ủi", "icon": "🚜", "strict_inspection": "true"},
    "scaffold": {"label_vi": "Hệ giàn giáo / Sàn treo Gondola", "icon": "🪜", "strict_inspection": "true"},
    "lifting": {"label_vi": "Vận thăng lồng / Xe nâng người", "icon": "🛗", "strict_inspection": "true"},
    "vehicle": {"label_vi": "Xe bồn bê tông / Xe tải ben", "icon": "🚛", "strict_inspection": "false"},
    "electrical": {"label_vi": "Tủ điện thi công / Máy hàn / Bình áp lực", "icon": "⚡", "strict_inspection": "true"},
}

DEFAULT_CAMERA_SLOTS: list[dict[str, Any]] = [
    {
        "slot_id": 1,
        "name": "CAM-01 Khu vực thi công chính",
        "source_type": "sample",
        "source_value": "hardhat_site_demo.mp4",
    },
    {
        "slot_id": 2,
        "name": "CAM-02 Khu giàn giáo tầng cao",
        "source_type": "sample",
        "source_value": "ppe_tracking_site2.mp4",
    },
    {
        "slot_id": 3,
        "name": "CAM-03 Bãi máy móc & Cần trục",
        "source_type": "sample",
        "source_value": "hardhat_site_demo.mp4",
    },
    {
        "slot_id": 4,
        "name": "CAM-04 Kho vật tư & PCCC",
        "source_type": "sample",
        "source_value": "ppe_tracking_site2.mp4",
    },
]


DEFAULT_SETTINGS: dict[str, Any] = {
    # Primary & Auxiliary Specialist YOLO Models
    "yolo_model": "ppe_construction_m.pt",
    "aux_fall_harness_enabled": True,
    "aux_fall_harness_model": "safetyvision_v2_yolov8s.pt",
    "aux_fire_smoke_enabled": True,
    "aux_fire_smoke_model": "fire_smoke_yolov8n.pt",
    "aux_helmet_sticker_enabled": False,
    "aux_helmet_sticker_model": "",
    "aux_stride": 2,
    "conf_threshold": 0.35,
    "fire_conf_threshold": 0.55,
    "iou_threshold": 0.45,
    "imgsz": 640,
    "use_half": True,
    "target_fps": 14,
    "hysteresis_window": 6,
    "hysteresis_min_hits": 3,
    "alert_cooldown_sec": 20,
    # Enabled safety checks (Worker PPE + Height/Fall + Fire/Smoke + Equipment)
    "check_no_hardhat": True,
    "check_helmet_stickers": True,
    "helmet_min_stickers": 2,
    "helmet_required_labels": "Tem huấn luyện ATLĐ, Tem phản quang, Tem kiểm định CR",
    "helmet_sticker_min_px": 36,
    "helmet_sticker_sensitivity": 0.50,
    "check_no_vest": True,
    "check_no_mask": False,
    "check_no_harness": True,
    "check_fall_detected": True,
    "check_fire_smoke": True,
    "check_roi_intrusion": True,
    "check_machinery_proximity": True,
    "check_equipment_barricade": False,
    "check_equipment_unsafe_op": True,
    "machinery_buffer_ratio": 0.30,
    # VLM / LLM Verification
    "vlm_enabled": True,
    "vlm_filter_false_positives": True,
    "vlm_provider": "ollama",  # ollama | openai | gemini
    "ollama_base_url": "http://127.0.0.1:11434",
    "ollama_model": "qwen4:35b-a3b",
    "ollama_think": False,
    "openai_base_url": "https://api.openai.com/v1",
    "openai_model": "gpt-4o-mini",
    "openai_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "gemini_api_key": "",
    "vlm_timeout_sec": 45,
    # Instant Alert Channels
    "ui_sound_enabled": True,
    "ui_tts_enabled": True,
    "telegram_enabled": False,
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "webhook_enabled": False,
    "webhook_url": "",
    "webhook_secret": "",
    "email_enabled": False,
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_user": "",
    "smtp_password": "",
    "email_to": "",
    # Site metadata
    "site_name": "Công trường Dự án Tòa nhà Trung tâm",
    "camera_name": "CAM-01 Khu vực thi công chính",
}
