"""Asynchronous multi-channel safety alert dispatcher (Telegram, Webhook, SMTP Email)."""
from __future__ import annotations

import asyncio
import logging
import smtplib
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import httpx

from ..config import SNAPSHOTS_DIR, VIOLATION_META

logger = logging.getLogger(__name__)

SEVERITY_VI = {
    "critical": "NGUY HIỂM KHẨN CẤP",
    "high": "MỨC CAO",
    "medium": "MỨC TRUNG BÌNH",
    "low": "MỨC THẤP",
}


def format_violation_message(violation: dict[str, Any], site_name: str) -> str:
    codes = violation.get("violation_types") or []
    labels = [VIOLATION_META.get(c, {}).get("label_vi", c) for c in codes]
    sev_vi = SEVERITY_VI.get(violation.get("severity", "high"), "MỨC CAO")
    lines = [
        f"⚠️ CẢNH BÁO AN TOÀN LAO ĐỘNG — {sev_vi}",
        f"• Công trường: {site_name}",
        f"• Camera: {violation.get('camera_name', 'CAM-01')}",
        f"• Thời gian: {violation.get('timestamp', '')}",
        f"• Vi phạm: {', '.join(labels)}",
    ]
    if violation.get("track_id") is not None:
        lines.append(f"• Mã công nhân: #{violation['track_id']}")
    if violation.get("roi_name"):
        lines.append(f"• Khu vực ROI: {violation['roi_name']}")
    if violation.get("vlm_summary"):
        lines.append(f"• Phân tích VLM: {violation['vlm_summary']}")
    if violation.get("vlm_recommendation"):
        lines.append(f"• Khuyến nghị: {violation['vlm_recommendation']}")
    if violation.get("vlm_regulation"):
        lines.append(f"• Quy chuẩn: {violation['vlm_regulation']}")
    return "\n".join(lines)


class AlertDispatcher:
    """Dispatches confirmed safety alerts to Telegram, Webhooks, and SMTP Email."""

    async def dispatch_violation(
        self,
        violation: dict[str, Any],
        settings: dict[str, Any],
    ) -> list[str]:
        sent: list[str] = []
        site_name = str(settings.get("site_name", "Công trường"))
        message = format_violation_message(violation, site_name)
        snap_file = violation.get("snapshot_file") or ""
        snapshot_path = (SNAPSHOTS_DIR / snap_file) if snap_file else None
        if snapshot_path and not snapshot_path.exists():
            snapshot_path = None

        tasks: list[tuple[str, Any]] = []
        if settings.get("telegram_enabled") and settings.get("telegram_bot_token") and settings.get("telegram_chat_id"):
            tasks.append(("telegram", self._send_telegram(settings, message, snapshot_path)))
        if settings.get("webhook_enabled") and settings.get("webhook_url"):
            tasks.append(("webhook", self._send_webhook(settings, message, violation)))
        if (
            settings.get("email_enabled")
            and settings.get("smtp_host")
            and settings.get("smtp_user")
            and settings.get("email_to")
        ):
            tasks.append(("email", self._send_email(settings, message, violation, snapshot_path)))

        if not tasks:
            return sent

        results = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)
        for (channel, _), res in zip(tasks, results):
            if isinstance(res, Exception):
                logger.warning("Alert channel %s failed: %s", channel, res)
            elif res:
                sent.append(channel)
        return sent

    async def send_test_alert(self, channel: str, settings: dict[str, Any]) -> dict[str, Any]:
        sample_violation = {
            "id": 0,
            "timestamp": "Kiểm tra kết nối",
            "camera_name": settings.get("camera_name", "CAM-01"),
            "track_id": 1,
            "violation_types": ["NO_HARDHAT"],
            "severity": "high",
            "roi_name": "Khu vực thử nghiệm",
            "vlm_summary": "Tin nhắn kiểm tra kênh cảnh báo từ hệ thống VisionGuard AI (YOLO + VLM).",
            "vlm_recommendation": "Hệ thống đã kết nối thành công và sẵn sàng phát cảnh báo thực tế.",
            "vlm_regulation": "QCVN 18:2021/BXD",
        }
        msg = format_violation_message(sample_violation, str(settings.get("site_name", "VisionGuard AI")))
        try:
            if channel == "telegram":
                await self._send_telegram(settings, msg, None)
            elif channel == "webhook":
                await self._send_webhook(settings, msg, sample_violation)
            elif channel == "email":
                await self._send_email(settings, msg, sample_violation, None)
            else:
                return {"ok": False, "error": f"Kênh không hợp lệ: {channel}"}
            return {"ok": True, "channel": channel, "message": f"Đã gửi cảnh báo thử nghiệm tới {channel} thành công."}
        except Exception as exc:
            logger.warning("Test alert %s failed: %s", channel, exc)
            return {"ok": False, "channel": channel, "error": str(exc)}

    async def _send_telegram(
        self,
        settings: dict[str, Any],
        caption: str,
        snapshot_path: Path | None,
    ) -> bool:
        token = str(settings.get("telegram_bot_token", "")).strip()
        chat_id = str(settings.get("telegram_chat_id", "")).strip()
        if not token or not chat_id:
            raise ValueError("Thiếu Telegram Bot Token hoặc Chat ID")

        async with httpx.AsyncClient(timeout=15.0) as client:
            if snapshot_path and snapshot_path.exists():
                url = f"https://api.telegram.org/bot{token}/sendPhoto"
                with snapshot_path.open("rb") as f:
                    resp = await client.post(
                        url,
                        data={"chat_id": chat_id, "caption": caption[:1020]},
                        files={"photo": (snapshot_path.name, f, "image/jpeg")},
                    )
            else:
                url = f"https://api.telegram.org/bot{token}/sendMessage"
                resp = await client.post(url, json={"chat_id": chat_id, "text": caption})
            resp.raise_for_status()
        return True

    async def _send_webhook(
        self,
        settings: dict[str, Any],
        text: str,
        violation: dict[str, Any],
    ) -> bool:
        url = str(settings.get("webhook_url", "")).strip()
        if not url:
            raise ValueError("Thiếu Webhook URL")
        headers = {"Content-Type": "application/json"}
        secret = str(settings.get("webhook_secret", "")).strip()
        if secret:
            headers["X-SafeSite-Secret"] = secret
        payload = {
            "event": "safety_violation",
            "site_name": settings.get("site_name", ""),
            "text": text,  # Compatible with Slack/Teams/Discord simple webhooks
            "content": text,  # Compatible with Discord webhooks
            "violation": violation,
        }
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
        return True

    async def _send_email(
        self,
        settings: dict[str, Any],
        text: str,
        violation: dict[str, Any],
        snapshot_path: Path | None,
    ) -> bool:
        host = str(settings.get("smtp_host", "")).strip()
        port = int(settings.get("smtp_port", 587))
        user = str(settings.get("smtp_user", "")).strip()
        password = str(settings.get("smtp_password", "")).strip()
        to_addr = str(settings.get("email_to", "")).strip()
        if not (host and user and to_addr):
            raise ValueError("Thiếu thông tin SMTP (host, user hoặc email nhận)")

        def _blocking_send() -> None:
            msg = MIMEMultipart()
            sev = SEVERITY_VI.get(violation.get("severity", "high"), "MỨC CAO")
            msg["Subject"] = f"[VisionGuard AI] Cảnh báo ATLĐ ({sev}) - {violation.get('camera_name', '')}"
            msg["From"] = user
            msg["To"] = to_addr
            html_body = (
                "<div style='font-family:Segoe UI,Arial,sans-serif;line-height:1.5'>"
                f"<h2 style='color:#dc2626'>⚠️ Cảnh báo An toàn Lao động ({sev})</h2>"
                f"<pre style='background:#f8fafc;padding:12px;border-radius:8px;white-space:pre-wrap'>{text}</pre>"
                "</div>"
            )
            msg.attach(MIMEText(html_body, "html", "utf-8"))
            if snapshot_path and snapshot_path.exists():
                img_part = MIMEImage(snapshot_path.read_bytes(), name=snapshot_path.name)
                img_part.add_header("Content-Disposition", "attachment", filename=snapshot_path.name)
                msg.attach(img_part)

            with smtplib.SMTP(host, port, timeout=15) as server:
                server.ehlo()
                if port == 587:
                    server.starttls()
                    server.ehlo()
                if password:
                    server.login(user, password)
                recipients = [a.strip() for a in to_addr.split(",") if a.strip()]
                server.sendmail(user, recipients, msg.as_string())

        await asyncio.to_thread(_blocking_send)
        return True
