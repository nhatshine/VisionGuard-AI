"""SQLite persistence layer for settings, 4-camera slots, ROI zones, violations,
and the dedicated Equipment Safety & Inspection Registry.
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH, DEFAULT_CAMERA_SLOTS, DEFAULT_SETTINGS, VIOLATION_META


class SafetyDatabase:
    """Thread-safe SQLite database wrapper for VisionGuard AI."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()
        self._seed_defaults()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS camera_slots (
                    slot_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'sample',
                    source_value TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS zones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_slot INTEGER NOT NULL DEFAULT 1,
                    name TEXT NOT NULL,
                    zone_type TEXT NOT NULL DEFAULT 'restricted',
                    points_json TEXT NOT NULL,
                    color TEXT NOT NULL DEFAULT '#ef4444',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    camera_slot INTEGER NOT NULL DEFAULT 1,
                    camera_name TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'worker_ppe',
                    equipment_code TEXT DEFAULT '',
                    track_id INTEGER,
                    violation_types_json TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending_vlm',
                    yolo_confidence REAL NOT NULL DEFAULT 0.0,
                    roi_name TEXT DEFAULT '',
                    snapshot_file TEXT DEFAULT '',
                    vlm_provider TEXT DEFAULT '',
                    vlm_model TEXT DEFAULT '',
                    vlm_confirmed INTEGER,
                    vlm_confidence REAL,
                    vlm_summary TEXT DEFAULT '',
                    vlm_recommendation TEXT DEFAULT '',
                    vlm_regulation TEXT DEFAULT '',
                    voice_alert TEXT DEFAULT '',
                    alert_channels_json TEXT NOT NULL DEFAULT '[]',
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    acknowledged_note TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS equipment (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'excavator',
                    camera_slot INTEGER NOT NULL DEFAULT 1,
                    serial_or_plate TEXT DEFAULT '',
                    operator_name TEXT DEFAULT '',
                    operator_cert TEXT DEFAULT '',
                    last_inspection_date TEXT NOT NULL,
                    next_inspection_date TEXT NOT NULL,
                    safety_radius_m REAL NOT NULL DEFAULT 5.0,
                    status TEXT NOT NULL DEFAULT 'active',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equipment_inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id INTEGER,
                    equipment_code TEXT DEFAULT '',
                    equipment_name TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    inspector_type TEXT NOT NULL DEFAULT 'vlm_ai',
                    result_status TEXT NOT NULL DEFAULT 'pass',
                    snapshot_file TEXT DEFAULT '',
                    yolo_findings_json TEXT NOT NULL DEFAULT '[]',
                    vlm_provider TEXT DEFAULT '',
                    vlm_model TEXT DEFAULT '',
                    summary_vi TEXT DEFAULT '',
                    defects_json TEXT NOT NULL DEFAULT '[]',
                    recommendation_vi TEXT DEFAULT '',
                    regulation_ref TEXT DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_violations_timestamp ON violations(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_violations_status ON violations(status);
                CREATE INDEX IF NOT EXISTS idx_equipment_insp_ts ON equipment_inspections(id DESC);
                """
            )
            # Safe schema migrations for existing v1 databases
            self._ensure_column(conn, "zones", "camera_slot", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "violations", "camera_slot", "INTEGER NOT NULL DEFAULT 1")
            self._ensure_column(conn, "violations", "category", "TEXT NOT NULL DEFAULT 'worker_ppe'")
            self._ensure_column(conn, "violations", "equipment_code", "TEXT DEFAULT ''")
            conn.commit()

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, column: str, col_def: str) -> None:
        cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")

    def _seed_defaults(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        today = date.today()
        with self._lock, self._connect() as conn:
            # Seed 4 camera slots
            existing_slots = conn.execute("SELECT COUNT(*) AS c FROM camera_slots").fetchone()["c"]
            if existing_slots == 0:
                for sl in DEFAULT_CAMERA_SLOTS:
                    conn.execute(
                        """
                        INSERT INTO camera_slots (slot_id, name, source_type, source_value, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (sl["slot_id"], sl["name"], sl["source_type"], sl["source_value"], now),
                    )

            # Seed realistic construction site equipment registry if empty
            eq_cnt = conn.execute("SELECT COUNT(*) AS c FROM equipment").fetchone()["c"]
            if eq_cnt == 0:
                seed_equipment = [
                    (
                        "TB-CT-01",
                        "Cần trục tháp Zoomlion TC6013-6",
                        "crane",
                        3,
                        "SN-ZL6013-2024",
                        "Nguyễn Văn Hùng",
                        "CCVH-CT-08821",
                        (today - timedelta(days=95)).isoformat(),
                        (today + timedelta(days=85)).isoformat(),
                        12.0,
                        "active",
                        "Kiểm định định kỳ 6 tháng — Đủ điều kiện vận hành nâng hạ khu B.",
                    ),
                    (
                        "TB-MX-02",
                        "Máy xúc đào bánh xích Kobelco SK200-10",
                        "excavator",
                        1,
                        "50XA-042.18",
                        "Trần Minh Đức",
                        "CCVH-MX-19402",
                        (today - timedelta(days=355)).isoformat(),
                        (today + timedelta(days=10)).isoformat(),
                        6.5,
                        "active",
                        "Sắp đến hạn kiểm định định kỳ — Cần đăng ký kiểm định lại trước 10 ngày.",
                    ),
                    (
                        "TB-GG-03",
                        "Hệ giàn giáo khung bao che mặt ngoài Tầng 5-12",
                        "scaffold",
                        2,
                        "GG-KHOIA-T512",
                        "Đội thi công kết cấu 2",
                        "BB-NTGG-2026-11",
                        (today - timedelta(days=15)).isoformat(),
                        (today + timedelta(days=45)).isoformat(),
                        3.0,
                        "active",
                        "Bắt buộc công nhân móc dây đai an toàn 2 móc vào dây cứu sinh độc lập.",
                    ),
                    (
                        "TB-VT-04",
                        "Vận thăng lồng đôi Alimak SC65/32",
                        "lifting",
                        3,
                        "SN-ALM-6532",
                        "Lê Quốc Bảo",
                        "CCVH-VT-03119",
                        (today - timedelta(days=190)).isoformat(),
                        (today - timedelta(days=5)).isoformat(),
                        4.5,
                        "active",
                        "QUÁ HẠN KIỂM ĐỊNH — Yêu cầu dừng vận hành chờ Trung tâm kiểm định ATLĐ.",
                    ),
                    (
                        "TB-TD-05",
                        "Tủ điện phân phối tổng MSB-01 & Trạm hàn hồ quang",
                        "electrical",
                        4,
                        "MSB-CT-01",
                        "Phạm Hoàng Nam",
                        "ATĐ-BAC4-7710",
                        (today - timedelta(days=60)).isoformat(),
                        (today + timedelta(days=120)).isoformat(),
                        2.5,
                        "maintenance",
                        "Đang bảo trì định kỳ chống rò RCCB và kiểm tra bình chữa cháy CO2 đi kèm.",
                    ),
                ]
                for item in seed_equipment:
                    conn.execute(
                        """
                        INSERT INTO equipment (
                            code, name, category, camera_slot, serial_or_plate,
                            operator_name, operator_cert, last_inspection_date, next_inspection_date,
                            safety_radius_m, status, notes, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (*item, now, now),
                    )
            conn.commit()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_settings(self) -> dict[str, Any]:
        merged = dict(DEFAULT_SETTINGS)
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
            for row in rows:
                try:
                    merged[row["key"]] = json.loads(row["value_json"])
                except json.JSONDecodeError:
                    pass
        return merged

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            for k, v in updates.items():
                if k not in DEFAULT_SETTINGS:
                    continue
                conn.execute(
                    """
                    INSERT INTO settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v, ensure_ascii=False), now),
                )
            conn.commit()
        return self.get_settings()

    # ------------------------------------------------------------------
    # Camera Slots (1..4 for 2x2 RTSP/Video Grid)
    # ------------------------------------------------------------------
    def list_camera_slots(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM camera_slots ORDER BY slot_id ASC").fetchall()
        return [dict(r) for r in rows]

    def get_camera_slot(self, slot_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM camera_slots WHERE slot_id = ?", (slot_id,)).fetchone()
        return dict(row) if row else None

    def upsert_camera_slot(
        self,
        slot_id: int,
        *,
        name: str | None = None,
        source_type: str | None = None,
        source_value: str | None = None,
    ) -> dict[str, Any]:
        if slot_id < 1 or slot_id > 4:
            raise ValueError("slot_id phải từ 1 đến 4")
        now = datetime.now(timezone.utc).isoformat()
        current = self.get_camera_slot(slot_id) or {
            "slot_id": slot_id,
            "name": f"CAM-0{slot_id}",
            "source_type": "sample",
            "source_value": "hardhat_site_demo.mp4",
        }
        new_name = (name.strip() if name else current["name"]) or f"CAM-0{slot_id}"
        new_type = source_type or current["source_type"]
        new_val = source_value if source_value is not None else current["source_value"]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO camera_slots (slot_id, name, source_type, source_value, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(slot_id) DO UPDATE SET
                    name = excluded.name,
                    source_type = excluded.source_type,
                    source_value = excluded.source_value,
                    updated_at = excluded.updated_at
                """,
                (slot_id, new_name, new_type, new_val, now),
            )
            conn.commit()
        return self.get_camera_slot(slot_id) or current

    # ------------------------------------------------------------------
    # Zones (ROI Polygons per Camera Slot)
    # ------------------------------------------------------------------
    def list_zones(self, *, enabled_only: bool = False, camera_slot: int | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if enabled_only:
            clauses.append("enabled = 1")
        if camera_slot is not None:
            clauses.append("camera_slot = ?")
            params.append(camera_slot)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM zones {where} ORDER BY id ASC", params).fetchall()
        return [self._row_to_zone(r) for r in rows]

    def create_zone(
        self,
        name: str,
        zone_type: str,
        points: list[list[float]],
        color: str = "#ef4444",
        enabled: bool = True,
        camera_slot: int = 1,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        slot = max(1, min(4, int(camera_slot)))
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO zones (camera_slot, name, zone_type, points_json, color, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (slot, name.strip(), zone_type, json.dumps(points), color, int(enabled), now),
            )
            zone_id = cur.lastrowid
            row = conn.execute("SELECT * FROM zones WHERE id = ?", (zone_id,)).fetchone()
            conn.commit()
        return self._row_to_zone(row)

    def update_zone(self, zone_id: int, updates: dict[str, Any]) -> dict[str, Any] | None:
        fields: list[str] = []
        params: list[Any] = []
        if "camera_slot" in updates and updates["camera_slot"] is not None:
            fields.append("camera_slot = ?")
            params.append(max(1, min(4, int(updates["camera_slot"]))))
        if "name" in updates and updates["name"] is not None:
            fields.append("name = ?")
            params.append(str(updates["name"]).strip())
        if "zone_type" in updates and updates["zone_type"] is not None:
            fields.append("zone_type = ?")
            params.append(str(updates["zone_type"]))
        if "points" in updates and updates["points"] is not None:
            fields.append("points_json = ?")
            params.append(json.dumps(updates["points"]))
        if "color" in updates and updates["color"] is not None:
            fields.append("color = ?")
            params.append(str(updates["color"]))
        if "enabled" in updates and updates["enabled"] is not None:
            fields.append("enabled = ?")
            params.append(int(bool(updates["enabled"])))
        if not fields:
            return self.get_zone(zone_id)
        params.append(zone_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE zones SET {', '.join(fields)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM zones WHERE id = ?", (zone_id,)).fetchone()
            conn.commit()
        return self._row_to_zone(row) if row else None

    def get_zone(self, zone_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM zones WHERE id = ?", (zone_id,)).fetchone()
        return self._row_to_zone(row) if row else None

    def delete_zone(self, zone_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM zones WHERE id = ?", (zone_id,))
            conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_to_zone(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "camera_slot": row["camera_slot"] if "camera_slot" in row.keys() else 1,
            "name": row["name"],
            "zone_type": row["zone_type"],
            "points": json.loads(row["points_json"]),
            "color": row["color"],
            "enabled": bool(row["enabled"]),
            "created_at": row["created_at"],
        }

    # ------------------------------------------------------------------
    # Equipment Safety Registry & VLM Equipment Inspections
    # ------------------------------------------------------------------
    def list_equipment(self, *, camera_slot: int | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM equipment"
        params: list[Any] = []
        if camera_slot is not None:
            query += " WHERE camera_slot = ?"
            params.append(camera_slot)
        query += " ORDER BY id ASC"
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_equipment(r) for r in rows]

    def get_equipment(self, equipment_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM equipment WHERE id = ?", (equipment_id,)).fetchone()
        return self._row_to_equipment(row) if row else None

    def create_equipment(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        today_s = date.today().isoformat()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO equipment (
                    code, name, category, camera_slot, serial_or_plate,
                    operator_name, operator_cert, last_inspection_date, next_inspection_date,
                    safety_radius_m, status, notes, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload["code"]).strip().upper(),
                    str(payload["name"]).strip(),
                    str(payload.get("category", "excavator")),
                    max(1, min(4, int(payload.get("camera_slot", 1)))),
                    str(payload.get("serial_or_plate", "")).strip(),
                    str(payload.get("operator_name", "")).strip(),
                    str(payload.get("operator_cert", "")).strip(),
                    str(payload.get("last_inspection_date") or today_s),
                    str(payload.get("next_inspection_date") or today_s),
                    float(payload.get("safety_radius_m", 5.0)),
                    str(payload.get("status", "active")),
                    str(payload.get("notes", "")).strip(),
                    now,
                    now,
                ),
            )
            eq_id = cur.lastrowid
            row = conn.execute("SELECT * FROM equipment WHERE id = ?", (eq_id,)).fetchone()
            conn.commit()
        return self._row_to_equipment(row)

    def update_equipment(self, equipment_id: int, updates: dict[str, Any]) -> dict[str, Any] | None:
        allowed = (
            "code",
            "name",
            "category",
            "camera_slot",
            "serial_or_plate",
            "operator_name",
            "operator_cert",
            "last_inspection_date",
            "next_inspection_date",
            "safety_radius_m",
            "status",
            "notes",
        )
        fields: list[str] = []
        params: list[Any] = []
        for k in allowed:
            if k in updates and updates[k] is not None:
                val = updates[k]
                if k == "code":
                    val = str(val).strip().upper()
                elif k == "camera_slot":
                    val = max(1, min(4, int(val)))
                elif k == "safety_radius_m":
                    val = float(val)
                else:
                    val = str(val).strip()
                fields.append(f"{k} = ?")
                params.append(val)
        if not fields:
            return self.get_equipment(equipment_id)
        fields.append("updated_at = ?")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(equipment_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE equipment SET {', '.join(fields)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM equipment WHERE id = ?", (equipment_id,)).fetchone()
            conn.commit()
        return self._row_to_equipment(row) if row else None

    def delete_equipment(self, equipment_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM equipment WHERE id = ?", (equipment_id,))
            conn.commit()
            return cur.rowcount > 0

    def get_unsafe_equipment_for_slot(self, camera_slot: int) -> list[dict[str, Any]]:
        """Return equipment assigned to `camera_slot` that is expired or suspended."""
        items = self.list_equipment(camera_slot=camera_slot)
        return [
            eq
            for eq in items
            if eq["category"] in ("crane", "excavator", "lifting", "vehicle")
            and (eq["inspection_health"] == "expired" or eq["status"] == "suspended")
        ]

    def create_equipment_inspection(
        self,
        *,
        equipment_id: int | None,
        equipment_code: str,
        equipment_name: str,
        inspector_type: str = "vlm_ai",
        result_status: str = "pass",
        snapshot_file: str = "",
        yolo_findings: list[str] | None = None,
        vlm_provider: str = "",
        vlm_model: str = "",
        summary_vi: str = "",
        defects: list[str] | None = None,
        recommendation_vi: str = "",
        regulation_ref: str = "",
    ) -> dict[str, Any]:
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO equipment_inspections (
                    equipment_id, equipment_code, equipment_name, timestamp,
                    inspector_type, result_status, snapshot_file, yolo_findings_json,
                    vlm_provider, vlm_model, summary_vi, defects_json,
                    recommendation_vi, regulation_ref
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    equipment_id,
                    equipment_code,
                    equipment_name,
                    now,
                    inspector_type,
                    result_status,
                    snapshot_file,
                    json.dumps(yolo_findings or [], ensure_ascii=False),
                    vlm_provider,
                    vlm_model,
                    summary_vi,
                    json.dumps(defects or [], ensure_ascii=False),
                    recommendation_vi,
                    regulation_ref,
                ),
            )
            iid = cur.lastrowid
            row = conn.execute("SELECT * FROM equipment_inspections WHERE id = ?", (iid,)).fetchone()
            conn.commit()
        return self._row_to_equipment_inspection(row)

    def list_equipment_inspections(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM equipment_inspections ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_equipment_inspection(r) for r in rows]

    def get_equipment_summary(self) -> dict[str, Any]:
        items = self.list_equipment()
        inspections = self.list_equipment_inspections(limit=50)
        with self._lock, self._connect() as conn:
            eq_viols = conn.execute(
                """
                SELECT COUNT(*) AS c FROM violations
                WHERE category = 'equipment' AND status != 'false_positive'
                """
            ).fetchone()["c"]

        valid = sum(1 for e in items if e["inspection_health"] == "valid" and e["status"] == "active")
        expiring = sum(1 for e in items if e["inspection_health"] == "expiring_soon")
        expired = sum(1 for e in items if e["inspection_health"] == "expired")
        maintenance = sum(1 for e in items if e["status"] in ("maintenance", "suspended"))
        failed_insp = sum(1 for i in inspections if i["result_status"] in ("fail", "warning"))

        return {
            "total_equipment": len(items),
            "active_valid": valid,
            "expiring_soon": expiring,
            "expired": expired,
            "maintenance_or_suspended": maintenance,
            "equipment_violations": eq_viols,
            "total_inspections": len(inspections),
            "flagged_inspections": failed_insp,
        }

    @staticmethod
    def _row_to_equipment(row: sqlite3.Row) -> dict[str, Any]:
        today = date.today()
        next_str = row["next_inspection_date"]
        try:
            next_dt = date.fromisoformat(next_str[:10])
            days_left = (next_dt - today).days
        except ValueError:
            days_left = 999

        if days_left < 0:
            health = "expired"
        elif days_left <= 15:
            health = "expiring_soon"
        else:
            health = "valid"

        return {
            "id": row["id"],
            "code": row["code"],
            "name": row["name"],
            "category": row["category"],
            "camera_slot": row["camera_slot"],
            "serial_or_plate": row["serial_or_plate"] or "",
            "operator_name": row["operator_name"] or "",
            "operator_cert": row["operator_cert"] or "",
            "last_inspection_date": row["last_inspection_date"],
            "next_inspection_date": row["next_inspection_date"],
            "days_until_expiry": days_left,
            "inspection_health": health,
            "safety_radius_m": row["safety_radius_m"],
            "status": row["status"],
            "notes": row["notes"] or "",
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_equipment_inspection(row: sqlite3.Row) -> dict[str, Any]:
        snap = row["snapshot_file"] or ""
        return {
            "id": row["id"],
            "equipment_id": row["equipment_id"],
            "equipment_code": row["equipment_code"] or "",
            "equipment_name": row["equipment_name"],
            "timestamp": row["timestamp"],
            "inspector_type": row["inspector_type"],
            "result_status": row["result_status"],
            "snapshot_file": snap,
            "snapshot_url": f"/snapshots/{snap}" if snap else "",
            "yolo_findings": json.loads(row["yolo_findings_json"]),
            "vlm_provider": row["vlm_provider"] or "",
            "vlm_model": row["vlm_model"] or "",
            "summary_vi": row["summary_vi"] or "",
            "defects": json.loads(row["defects_json"]),
            "recommendation_vi": row["recommendation_vi"] or "",
            "regulation_ref": row["regulation_ref"] or "",
        }

    # ------------------------------------------------------------------
    # Violations
    # ------------------------------------------------------------------
    @staticmethod
    def _derive_category(codes: list[str]) -> str:
        # Priority order: fire_smoke -> height_fall -> equipment -> worker_ppe
        cats = {VIOLATION_META.get(c, {}).get("category", "worker_ppe") for c in codes}
        for prio in ("fire_smoke", "height_fall", "equipment", "worker_ppe"):
            if prio in cats:
                return prio
        return "worker_ppe"

    def create_violation(
        self,
        *,
        camera_name: str,
        camera_slot: int = 1,
        track_id: int | None,
        violation_types: list[str],
        severity: str,
        status: str,
        yolo_confidence: float,
        roi_name: str = "",
        equipment_code: str = "",
        snapshot_file: str = "",
        voice_alert: str = "",
        vlm_summary: str = "",
        vlm_recommendation: str = "",
        vlm_regulation: str = "",
    ) -> dict[str, Any]:
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        category = self._derive_category(violation_types)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO violations (
                    timestamp, camera_slot, camera_name, category, equipment_code,
                    track_id, violation_types_json, severity, status, yolo_confidence,
                    roi_name, snapshot_file, voice_alert, vlm_summary,
                    vlm_recommendation, vlm_regulation
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    int(camera_slot),
                    camera_name,
                    category,
                    equipment_code,
                    track_id,
                    json.dumps(violation_types, ensure_ascii=False),
                    severity,
                    status,
                    round(float(yolo_confidence), 4),
                    roi_name,
                    snapshot_file,
                    voice_alert,
                    vlm_summary,
                    vlm_recommendation,
                    vlm_regulation,
                ),
            )
            vid = cur.lastrowid
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (vid,)).fetchone()
            conn.commit()
        return self._row_to_violation(row)

    def update_violation_vlm(
        self,
        violation_id: int,
        *,
        status: str,
        severity: str | None = None,
        vlm_provider: str = "",
        vlm_model: str = "",
        vlm_confirmed: bool | None = None,
        vlm_confidence: float | None = None,
        vlm_summary: str = "",
        vlm_recommendation: str = "",
        vlm_regulation: str = "",
        voice_alert: str = "",
        alert_channels: list[str] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (violation_id,)).fetchone()
            if not row:
                return None
            new_sev = severity or row["severity"]
            new_channels = (
                json.dumps(alert_channels, ensure_ascii=False)
                if alert_channels is not None
                else row["alert_channels_json"]
            )
            conn.execute(
                """
                UPDATE violations
                SET status = ?, severity = ?, vlm_provider = ?, vlm_model = ?,
                    vlm_confirmed = ?, vlm_confidence = ?, vlm_summary = ?,
                    vlm_recommendation = ?, vlm_regulation = ?, voice_alert = ?,
                    alert_channels_json = ?
                WHERE id = ?
                """,
                (
                    status,
                    new_sev,
                    vlm_provider,
                    vlm_model,
                    None if vlm_confirmed is None else int(vlm_confirmed),
                    vlm_confidence,
                    vlm_summary,
                    vlm_recommendation,
                    vlm_regulation,
                    voice_alert or row["voice_alert"],
                    new_channels,
                    violation_id,
                ),
            )
            updated = conn.execute("SELECT * FROM violations WHERE id = ?", (violation_id,)).fetchone()
            conn.commit()
        return self._row_to_violation(updated)

    def update_violation_channels(self, violation_id: int, channels: list[str]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE violations SET alert_channels_json = ? WHERE id = ?",
                (json.dumps(channels, ensure_ascii=False), violation_id),
            )
            conn.commit()

    def acknowledge_violation(self, violation_id: int, note: str = "") -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE violations SET acknowledged = 1, acknowledged_note = ? WHERE id = ?",
                (note.strip(), violation_id),
            )
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (violation_id,)).fetchone()
            conn.commit()
        return self._row_to_violation(row) if row else None

    def get_violation(self, violation_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM violations WHERE id = ?", (violation_id,)).fetchone()
        return self._row_to_violation(row) if row else None

    def list_violations(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
        severity: str | None = None,
        category: str | None = None,
        camera_slot: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if severity and severity != "all":
            clauses.append("severity = ?")
            params.append(severity)
        if category and category != "all":
            clauses.append("category = ?")
            params.append(category)
        if camera_slot is not None:
            clauses.append("camera_slot = ?")
            params.append(int(camera_slot))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM violations {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                params,
            ).fetchall()
        return [self._row_to_violation(r) for r in rows]

    def delete_violation(self, violation_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM violations WHERE id = ?", (violation_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_violations(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM violations")
            conn.commit()
            return cur.rowcount

    def get_stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM violations ORDER BY id DESC LIMIT 600").fetchall()

        total = len(rows)
        confirmed = 0
        false_positives = 0
        pending = 0
        acknowledged = 0
        by_severity = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        by_category = {"worker_ppe": 0, "height_fall": 0, "fire_smoke": 0, "equipment": 0}
        by_type: dict[str, int] = {}

        for r in rows:
            st = r["status"]
            if st in ("confirmed", "yolo_only"):
                confirmed += 1
            elif st == "false_positive":
                false_positives += 1
            elif st == "pending_vlm":
                pending += 1
            if r["acknowledged"]:
                acknowledged += 1
            if st != "false_positive":
                sev = r["severity"]
                if sev in by_severity:
                    by_severity[sev] += 1
                cat = r["category"] if "category" in r.keys() and r["category"] else "worker_ppe"
                by_category[cat] = by_category.get(cat, 0) + 1
                for vt in json.loads(r["violation_types_json"]):
                    by_type[vt] = by_type.get(vt, 0) + 1

        return {
            "total_records": total,
            "confirmed_violations": confirmed,
            "false_positives_filtered": false_positives,
            "pending_vlm": pending,
            "acknowledged": acknowledged,
            "unacknowledged": max(0, confirmed - acknowledged),
            "by_severity": by_severity,
            "by_category": by_category,
            "by_type": by_type,
        }

    def export_violations_csv(self) -> str:
        rows = self.list_violations(limit=1000)
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.writer(buf)
        writer.writerow(
            [
                "ID",
                "Thời gian",
                "Ô Camera",
                "Tên Camera",
                "Phân nhóm",
                "Mã thiết bị",
                "Mã đối tượng (Track ID)",
                "Loại vi phạm",
                "Mức độ",
                "Trạng thái",
                "Độ tin cậy YOLO",
                "Khu vực ROI",
                "VLM xác nhận",
                "Nhận định VLM",
                "Khuyến nghị xử lý",
                "Quy chuẩn tham chiếu",
                "Đã xử lý",
            ]
        )
        for v in rows:
            writer.writerow(
                [
                    v["id"],
                    v["timestamp"],
                    f"CAM-0{v['camera_slot']}",
                    v["camera_name"],
                    v["category"],
                    v["equipment_code"],
                    v["track_id"] if v["track_id"] is not None else "",
                    ", ".join(v["violation_types"]),
                    v["severity"],
                    v["status"],
                    f"{v['yolo_confidence']:.2f}",
                    v["roi_name"],
                    "" if v["vlm_confirmed"] is None else ("Có" if v["vlm_confirmed"] else "Báo động giả"),
                    v["vlm_summary"],
                    v["vlm_recommendation"],
                    v["vlm_regulation"],
                    "Đã xử lý" if v["acknowledged"] else "Chưa xử lý",
                ]
            )
        return buf.getvalue()

    @staticmethod
    def _row_to_violation(row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        codes = json.loads(row["violation_types_json"])
        cat = row["category"] if "category" in keys and row["category"] else SafetyDatabase._derive_category(codes)
        return {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "camera_slot": row["camera_slot"] if "camera_slot" in keys else 1,
            "camera_name": row["camera_name"],
            "category": cat,
            "equipment_code": (row["equipment_code"] or "") if "equipment_code" in keys else "",
            "track_id": row["track_id"],
            "violation_types": codes,
            "severity": row["severity"],
            "status": row["status"],
            "yolo_confidence": row["yolo_confidence"],
            "roi_name": row["roi_name"] or "",
            "snapshot_file": row["snapshot_file"] or "",
            "snapshot_url": f"/snapshots/{row['snapshot_file']}" if row["snapshot_file"] else "",
            "vlm_provider": row["vlm_provider"] or "",
            "vlm_model": row["vlm_model"] or "",
            "vlm_confirmed": None if row["vlm_confirmed"] is None else bool(row["vlm_confirmed"]),
            "vlm_confidence": row["vlm_confidence"],
            "vlm_summary": row["vlm_summary"] or "",
            "vlm_recommendation": row["vlm_recommendation"] or "",
            "vlm_regulation": row["vlm_regulation"] or "",
            "voice_alert": row["voice_alert"] or "",
            "alert_channels": json.loads(row["alert_channels_json"]),
            "acknowledged": bool(row["acknowledged"]),
            "acknowledged_note": row["acknowledged_note"] or "",
        }
