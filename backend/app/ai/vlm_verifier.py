"""VLM / LLM Vision Verification, Equipment Safety Technical Inspector, & Shift Report Generator.

Supports:
- Ollama local vision models (default: qwen4:35b-a3b)
- OpenAI-compatible Vision API (gpt-4o-mini / gpt-4o / vLLM / LM Studio)
- Google Gemini Vision API (gemini-2.5-flash)
"""
from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx

from ..config import EQUIPMENT_CATEGORY_META, VIOLATION_META

logger = logging.getLogger(__name__)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object out of raw LLM text (including markdown fences)."""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            pass
    return None


def _build_verification_prompt(
    *,
    violation_types: list[str],
    roi_name: str,
    camera_name: str,
    track_id: int | None,
    equipment_code: str = "",
    helmet_context: dict[str, Any] | None = None,
) -> str:
    labels = [VIOLATION_META.get(c, {}).get("label_vi", c) for c in violation_types]
    regs = [VIOLATION_META.get(c, {}).get("regulation", "") for c in violation_types]
    roi_line = f"- Vùng nguy hiểm / Giàn giáo liên quan: {roi_name}\n" if roi_name else ""
    eq_line = f"- Mã thiết bị liên quan: {equipment_code}\n" if equipment_code else ""
    has_helmet_sticker_issue = "HELMET_MISSING_STICKERS" in violation_types

    helmet_block = ""
    helmet_json_extra = ""
    if has_helmet_sticker_issue:
        hc = helmet_context or {}
        req_cnt = hc.get("required_stickers", 2)
        det_cnt = hc.get("detected_stickers")
        req_labels = hc.get("required_labels") or "Tem huấn luyện ATLĐ, Tem phản quang, Tem kiểm định CR"
        cv_note = hc.get("sticker_summary_vi") or (
            f"Bộ phân tích ảnh sơ bộ đếm được {det_cnt}/{req_cnt} tem" if det_cnt is not None else ""
        )
        helmet_block = (
            "- CHÍNH SÁCH TEM MŨ BẢO HỘ CÔNG TRƯỜNG:\n"
            f"  + Yêu cầu tối thiểu: {req_cnt} tem dán rõ ràng trên mũ ({req_labels}).\n"
            f"  + Kết quả quét sơ bộ: {cv_note or 'Nghi ngờ thiếu tem trên mũ bảo hộ'}.\n"
            "  + LƯU Ý QUAN TRỌNG: Ô PHÍA TRÊN BÊN PHẢI của ảnh là ảnh phóng to CẬN CẢNH CHIẾC MŨ BẢO HỘ. "
            "Hãy quan sát thật kỹ bề mặt mũ trong ô cận cảnh này: đếm số tem/nhãn/dải phản quang thực tế nhìn thấy, "
            "kiểm tra tem có bị thiếu, bong tróc, mờ mất thông tin hoặc mũ trơn không có tem hay không. "
            "Chỉ trả về confirmed=true nếu thấy rõ mũ KHÔNG ĐỦ số tem quy định; nếu thực tế mũ có đủ tem HOẶC góc chụp/ảnh quá mờ/lóa không thể xác định được bề mặt mũ thì trả về confirmed=false.\n"
        )
        helmet_json_extra = (
            '  "helmet_stickers_found": số nguyên (số lượng tem/dải phản quang thực tế nhìn thấy trên mũ),\n'
            '  "helmet_missing_labels": ["Tên loại tem còn thiếu 1", "Tên loại tem còn thiếu 2"],\n'
        )

    return (
        "Bạn là Kỹ sư Giám sát An toàn Lao động & Thiết bị Công trường (HSE) giàu kinh nghiệm tại Việt Nam, "
        "am hiểu QCVN 18:2021/BXD, QCVN 06:2012/BLĐTBXH (mũ bảo hộ công nghiệp), QCVN 23:2014/BLĐTBXH (làm việc trên cao), "
        "QCVN 06:2022/BXD (PCCC) và Nghị định 44/2016/NĐ-CP.\n"
        "Ảnh đính kèm gồm 2 phần: BÊN TRÁI là toàn cảnh camera công trường có khung đánh dấu từ YOLO; "
        "BÊN PHẢI là ảnh phóng to vùng nghi ngờ (riêng với cảnh báo thiếu tem mũ, GÓC TRÊN BÊN PHẢI là cận cảnh mũ bảo hộ, GÓC DƯỚI BÊN PHẢI là toàn thân công nhân).\n"
        f"- Camera: {camera_name}\n"
        f"- Mã theo dõi (Track ID): {track_id}\n"
        f"- Cảnh báo từ hệ thống: {', '.join(labels)} ({', '.join(violation_types)})\n"
        f"{roi_line}{eq_line}{helmet_block}"
        f"- Tham chiếu quy chuẩn: {'; '.join(regs)}\n\n"
        "NHIỆM VỤ: Quan sát kỹ ảnh phóng to bên phải và bối cảnh bên trái để KIỂM CHỨNG:\n"
        "- Với PPE / Dây đai an toàn (NO_HARDHAT, NO_VEST, NO_HARNESS): kiểm tra công nhân có thực sự thiếu mũ, áo phản quang hoặc dây đai an toàn trên cao không.\n"
        "- Với Mũ thiếu tem an toàn (HELMET_MISSING_STICKERS): đếm kỹ tem dán/tem phản quang/tem kiểm định CR/tem huấn luyện trên bề mặt mũ ở ảnh cận cảnh góc trên bên phải; phân biệt rõ mũ trơn thiếu tem với ảnh mờ/che khuất.\n"
        "- Với Ngã giàn giáo (FALL_DETECTED): kiểm tra người trong ảnh có thực sự bị ngã/nằm bất thường hay chỉ đang cúi/ngồi làm việc bình thường.\n"
        "- Với Cháy / Khói (FIRE_DETECTED, SMOKE_DETECTED): kiểm tra có đúng ngọn lửa/khói nguy hiểm hay chỉ là ánh đèn/áo màu cam/bụi nhẹ.\n"
        "- Với An toàn Thiết bị (MACHINERY_PROXIMITY, EQUIPMENT_NO_BARRICADE, EQUIPMENT_UNSAFE_OP): đánh giá mức độ nguy hiểm quanh máy móc/xe cơ giới.\n\n"
        "CHỈ TRẢ VỀ DUY NHẤT 1 OBJECT JSON HỢP LỆ (không thêm lời giải thích ngoài JSON):\n"
        "{\n"
        '  "confirmed": true hoặc false,\n'
        '  "severity": "critical" | "high" | "medium" | "low",\n'
        '  "confidence": số thực từ 0.0 đến 1.0,\n'
        f"{helmet_json_extra}"
        '  "summary_vi": "Mô tả ngắn gọn 1-2 câu bằng tiếng Việt về hiện trạng quan sát thực tế (nêu rõ số tem thấy trên mũ nếu là lỗi tem mũ)",\n'
        '  "recommendation_vi": "Hành động ứng phó / chấn chỉnh ngay lập tức cho giám sát viên công trường",\n'
        '  "regulation_ref": "Điều khoản QCVN 18:2021/BXD hoặc quy định ATLĐ/PCCC/Thiết bị phù hợp",\n'
        '  "voice_alert_vi": "Câu cảnh báo ngắn dưới 20 từ bằng tiếng Việt để phát loa công trường ngay"\n'
        "}"
    )


def _build_equipment_inspection_prompt(
    *,
    equipment: dict[str, Any] | None,
    yolo_summary: list[str],
) -> str:
    if equipment:
        cat_label = EQUIPMENT_CATEGORY_META.get(equipment["category"], {}).get("label_vi", equipment["category"])
        eq_context = (
            f"- Thiết bị kiểm tra: {equipment['code']} — {equipment['name']} ({cat_label})\n"
            f"- Hạn kiểm định kỹ thuật: {equipment['next_inspection_date']} "
            f"(trạng thái hạn: {equipment['inspection_health']}, còn {equipment['days_until_expiry']} ngày)\n"
            f"- Bán kính an toàn quy định: {equipment['safety_radius_m']} m\n"
        )
    else:
        eq_context = "- Thiết bị kiểm tra: Chẩn đoán tổng quát thiết bị / máy móc / giàn giáo công trường qua hình ảnh.\n"

    yolo_line = f"- Đối tượng YOLO phát hiện trong ảnh: {', '.join(yolo_summary) if yolo_summary else 'Không rõ'}\n"
    return (
        "Bạn là Kiểm định viên Kỹ thuật An toàn Thiết bị Xây dựng (theo Nghị định 44/2016/NĐ-CP, QCVN 18:2021/BXD, "
        "QCVN 07:2012/BLĐTBXH về thiết bị nâng và máy thi công).\n"
        f"{eq_context}{yolo_line}\n"
        "Hãy quan sát kỹ hình ảnh thiết bị / khu vực vận hành để đánh giá:\n"
        "1. Tình trạng kết cấu, chân chống, cáp/móc cẩu, ván sàn/lan can giàn giáo, tủ điện hoặc bộ phận che chắn.\n"
        "2. Bố trí rào chắn, cọc tiêu cảnh báo, biển báo và khoảng cách an toàn với công nhân xung quanh.\n"
        "3. Nguy cơ cháy nổ, rò rỉ hoặc mất ổn định thiết bị.\n\n"
        "CHỈ TRẢ VỀ DUY NHẤT 1 OBJECT JSON HỢP LỆ theo đúng mẫu sau:\n"
        "{\n"
        '  "result_status": "pass" (Đạt yêu cầu) | "warning" (Cần khắc phục/lưu ý) | "fail" (Không đạt - Đình chỉ vận hành),\n'
        '  "summary_vi": "Nhận định tổng quát 2-3 câu bằng tiếng Việt về tình trạng an toàn của thiết bị trong ảnh",\n'
        '  "defects": ["Điểm nguy cơ / lỗi kỹ thuật 1 (nếu có)", "Điểm nguy cơ 2"],\n'
        '  "recommendation_vi": "Khuyến nghị kỹ thuật cụ thể cho đội cơ giới / cán bộ HSE",\n'
        '  "regulation_ref": "Quy chuẩn áp dụng (ví dụ QCVN 18:2021/BXD Mục 2.5, Nghị định 44/2016/NĐ-CP)"\n'
        "}"
    )


class VLMVerifier:
    """Asynchronous VLM/LLM verifier, equipment inspector, and safety report synthesizer."""

    async def check_ollama(self, base_url: str) -> dict[str, Any]:
        url = base_url.rstrip("/") + "/api/tags"
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
                models = [
                    {
                        "name": m.get("name", ""),
                        "size_gb": round(float(m.get("size", 0)) / (1024**3), 1),
                    }
                    for m in data.get("models", [])
                ]
                return {"online": True, "models": models}
        except Exception as exc:
            return {"online": False, "models": [], "error": str(exc)}

    async def _dispatch_vision_prompt(self, prompt: str, img_b64: str, settings: dict[str, Any]) -> tuple[str, str, str]:
        """Returns `(provider, model_name, raw_text)`."""
        provider = str(settings.get("vlm_provider", "ollama")).lower()
        timeout = float(settings.get("vlm_timeout_sec", 45))

        if provider == "ollama":
            model = str(settings.get("ollama_model", "qwen4:35b-a3b"))
            text = await self._call_ollama_vision(
                base_url=str(settings.get("ollama_base_url", "http://127.0.0.1:11434")),
                model=model,
                prompt=prompt,
                img_b64=img_b64,
                think=bool(settings.get("ollama_think", False)),
                timeout=timeout,
            )
            return provider, model, text
        if provider == "openai":
            model = str(settings.get("openai_model", "gpt-4o-mini"))
            api_key = str(settings.get("openai_api_key", "")).strip()
            if not api_key:
                raise ValueError("Chưa cấu hình OpenAI API Key")
            text = await self._call_openai_vision(
                base_url=str(settings.get("openai_base_url", "https://api.openai.com/v1")),
                model=model,
                api_key=api_key,
                prompt=prompt,
                img_b64=img_b64,
                timeout=timeout,
            )
            return provider, model, text
        if provider == "gemini":
            model = str(settings.get("gemini_model", "gemini-2.5-flash"))
            api_key = str(settings.get("gemini_api_key", "")).strip()
            if not api_key:
                raise ValueError("Chưa cấu hình Gemini API Key")
            text = await self._call_gemini_vision(
                model=model,
                api_key=api_key,
                prompt=prompt,
                img_b64=img_b64,
                timeout=timeout,
            )
            return provider, model, text
        raise ValueError(f"Nhà cung cấp VLM không hợp lệ: {provider}")

    async def verify_violation(
        self,
        *,
        image_path: Path,
        violation_types: list[str],
        roi_name: str,
        camera_name: str,
        track_id: int | None,
        settings: dict[str, Any],
        equipment_code: str = "",
        helmet_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        provider = str(settings.get("vlm_provider", "ollama")).lower()
        if not image_path.exists():
            return {"ok": False, "error": "Snapshot image not found", "provider": provider}

        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        effective_helmet_ctx = dict(helmet_context or {})
        if "HELMET_MISSING_STICKERS" in violation_types:
            effective_helmet_ctx.setdefault("required_stickers", int(settings.get("helmet_min_stickers", 2)))
            effective_helmet_ctx.setdefault(
                "required_labels",
                str(settings.get("helmet_required_labels", "Tem huấn luyện ATLĐ, Tem phản quang, Tem kiểm định CR")),
            )
        prompt = _build_verification_prompt(
            violation_types=violation_types,
            roi_name=roi_name,
            camera_name=camera_name,
            track_id=track_id,
            equipment_code=equipment_code,
            helmet_context=effective_helmet_ctx or None,
        )

        try:
            provider, model, raw_text = await self._dispatch_vision_prompt(prompt, img_b64, settings)
            parsed = _extract_json_object(raw_text)
            if not parsed:
                return {
                    "ok": True,
                    "provider": provider,
                    "model": model,
                    "confirmed": True,
                    "severity": None,
                    "confidence": 0.7,
                    "summary_vi": raw_text.strip()[:400],
                    "recommendation_vi": "Kiểm tra trực tiếp hiện trường và xử lý theo quy định ATLĐ.",
                    "regulation_ref": VIOLATION_META.get(violation_types[0], {}).get("regulation", "QCVN 18:2021/BXD"),
                    "voice_alert_vi": "",
                }

            sev = str(parsed.get("severity", "")).lower()
            if sev not in ("critical", "high", "medium", "low"):
                sev = None

            summary_vi = str(parsed.get("summary_vi", "")).strip()
            missing_labels = parsed.get("helmet_missing_labels")
            if isinstance(missing_labels, list) and missing_labels:
                clean_missing = [str(x).strip() for x in missing_labels if str(x).strip()]
                if clean_missing and "thiếu" not in summary_vi.lower():
                    summary_vi = f"{summary_vi} (Thiếu: {', '.join(clean_missing)})".strip()

            return {
                "ok": True,
                "provider": provider,
                "model": model,
                "confirmed": bool(parsed.get("confirmed", True)),
                "severity": sev,
                "confidence": float(parsed.get("confidence", 0.85)),
                "helmet_stickers_found": parsed.get("helmet_stickers_found"),
                "helmet_missing_labels": missing_labels if isinstance(missing_labels, list) else [],
                "summary_vi": summary_vi,
                "recommendation_vi": str(parsed.get("recommendation_vi", "")).strip(),
                "regulation_ref": str(parsed.get("regulation_ref", "")).strip(),
                "voice_alert_vi": str(parsed.get("voice_alert_vi", "")).strip(),
            }
        except Exception as exc:
            logger.exception("VLM verification failed (%s): %s", provider, exc)
            return {"ok": False, "error": str(exc), "provider": provider}

    async def inspect_equipment_image(
        self,
        *,
        image_path: Path,
        equipment: dict[str, Any] | None,
        yolo_summary: list[str],
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        """Run VLM technical safety inspection on an equipment / scaffolding / crane photo."""
        provider = str(settings.get("vlm_provider", "ollama")).lower()
        if not image_path.exists():
            return {"ok": False, "error": "Không tìm thấy ảnh thiết bị", "provider": provider}

        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        prompt = _build_equipment_inspection_prompt(equipment=equipment, yolo_summary=yolo_summary)

        try:
            provider, model, raw_text = await self._dispatch_vision_prompt(prompt, img_b64, settings)
            parsed = _extract_json_object(raw_text)
            if not parsed:
                return {
                    "ok": True,
                    "provider": provider,
                    "model": model,
                    "result_status": "warning",
                    "summary_vi": raw_text.strip()[:500],
                    "defects": [],
                    "recommendation_vi": "Kiểm tra thực địa bởi cán bộ cơ giới & an toàn thiết bị.",
                    "regulation_ref": "QCVN 18:2021/BXD & Nghị định 44/2016/NĐ-CP",
                }
            st = str(parsed.get("result_status", "warning")).lower()
            if st not in ("pass", "warning", "fail"):
                st = "warning"
            # Force warning/fail if linked equipment is already expired
            if equipment and equipment.get("inspection_health") == "expired" and st == "pass":
                st = "fail"
            defects_raw = parsed.get("defects")
            defects = [str(x).strip() for x in defects_raw if str(x).strip()] if isinstance(defects_raw, list) else []
            if equipment and equipment.get("inspection_health") == "expired":
                defects.insert(0, f"Thiết bị {equipment['code']} đã quá hạn kiểm định kỹ thuật ATLĐ.")
            return {
                "ok": True,
                "provider": provider,
                "model": model,
                "result_status": st,
                "summary_vi": str(parsed.get("summary_vi", "")).strip(),
                "defects": defects,
                "recommendation_vi": str(parsed.get("recommendation_vi", "")).strip(),
                "regulation_ref": str(parsed.get("regulation_ref", "")).strip()
                or "QCVN 18:2021/BXD & Nghị định 44/2016/NĐ-CP",
            }
        except Exception as exc:
            logger.exception("Equipment VLM inspection failed: %s", exc)
            return {"ok": False, "error": str(exc), "provider": provider}

    async def generate_shift_summary(
        self,
        *,
        settings: dict[str, Any],
        stats: dict[str, Any],
        equipment_summary: dict[str, Any],
        violations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        provider = str(settings.get("vlm_provider", "ollama")).lower()
        timeout = max(30.0, float(settings.get("vlm_timeout_sec", 45)))

        compact_items = [
            {
                "id": v["id"],
                "time": v["timestamp"],
                "camera": v["camera_name"],
                "category": v["category"],
                "types": v["violation_types"],
                "severity": v["severity"],
                "status": v["status"],
                "roi": v["roi_name"],
                "equipment": v.get("equipment_code", ""),
                "summary": v["vlm_summary"],
            }
            for v in violations[:25]
        ]

        prompt = (
            "Bạn là Trưởng ban An toàn Lao động & Thiết bị Công trường (HSE). Hãy viết BÁO CÁO TỔNG HỢP AN TOÀN CA TRỰC "
            "bằng tiếng Việt súc tích, chuyên nghiệp dựa trên dữ liệu hệ thống đa camera AI dưới đây.\n"
            f"- Tên công trường: {settings.get('site_name', 'Công trường')}\n"
            f"- Thống kê vi phạm (PPE, Ngã cao/Dây đai, Cháy khói, Thiết bị): {json.dumps(stats, ensure_ascii=False)}\n"
            f"- Tình trạng hồ sơ kiểm định & an toàn thiết bị: {json.dumps(equipment_summary, ensure_ascii=False)}\n"
            f"- Danh sách sự cố gần nhất: {json.dumps(compact_items, ensure_ascii=False)}\n\n"
            "Hãy trình bày rõ ràng gồm 4 mục:\n"
            "1. Đánh giá chung mức độ tuân thủ ATLĐ trên hệ thống đa camera\n"
            "2. Phân tích rủi ro trọng điểm (PPE, Làm việc trên cao/Giàn giáo, PCCC Cháy khói, Vùng nguy hiểm)\n"
            "3. Đánh giá An toàn Thiết bị & Hồ sơ kiểm định (cảnh báo thiết bị quá hạn/sắp hết hạn)\n"
            "4. Chỉ đạo chấn chỉnh ca tiếp theo (gắn QCVN 18:2021/BXD & Nghị định 44/2016/NĐ-CP)"
        )

        try:
            if provider == "ollama":
                model = str(settings.get("ollama_model", "qwen4:35b-a3b"))
                text = await self._call_ollama_text(
                    base_url=str(settings.get("ollama_base_url", "http://127.0.0.1:11434")),
                    model=model,
                    prompt=prompt,
                    think=bool(settings.get("ollama_think", False)),
                    timeout=timeout,
                )
            elif provider == "openai":
                model = str(settings.get("openai_model", "gpt-4o-mini"))
                api_key = str(settings.get("openai_api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "error": "Chưa cấu hình OpenAI API Key"}
                text = await self._call_openai_text(
                    base_url=str(settings.get("openai_base_url", "https://api.openai.com/v1")),
                    model=model,
                    api_key=api_key,
                    prompt=prompt,
                    timeout=timeout,
                )
            elif provider == "gemini":
                model = str(settings.get("gemini_model", "gemini-2.5-flash"))
                api_key = str(settings.get("gemini_api_key", "")).strip()
                if not api_key:
                    return {"ok": False, "error": "Chưa cấu hình Gemini API Key"}
                text = await self._call_gemini_text(
                    model=model,
                    api_key=api_key,
                    prompt=prompt,
                    timeout=timeout,
                )
            else:
                return {"ok": False, "error": f"Nhà cung cấp không hợp lệ: {provider}"}

            cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            return {"ok": True, "provider": provider, "model": model, "report_markdown": cleaned}
        except Exception as exc:
            logger.exception("Shift report generation failed: %s", exc)
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # Provider HTTP adapters
    # ------------------------------------------------------------------
    async def _call_ollama_vision(
        self,
        *,
        base_url: str,
        model: str,
        prompt: str,
        img_b64: str,
        think: bool,
        timeout: float,
    ) -> str:
        url = base_url.rstrip("/") + "/api/chat"
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "think": think,
            "options": {"temperature": 0.1, "num_predict": 512},
            "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 400 and "think" in resp.text.lower():
                payload.pop("think", None)
                resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return str(resp.json().get("message", {}).get("content", ""))

    async def _call_ollama_text(
        self,
        *,
        base_url: str,
        model: str,
        prompt: str,
        think: bool,
        timeout: float,
    ) -> str:
        url = base_url.rstrip("/") + "/api/chat"
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "think": think,
            "options": {"temperature": 0.3, "num_predict": 1200},
            "messages": [{"role": "user", "content": prompt}],
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code == 400 and "think" in resp.text.lower():
                payload.pop("think", None)
                resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return str(resp.json().get("message", {}).get("content", ""))

    async def _call_openai_vision(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        prompt: str,
        img_b64: str,
        timeout: float,
    ) -> str:
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    ],
                }
            ],
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"])

    async def _call_openai_text(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        prompt: str,
        timeout: float,
    ) -> str:
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "temperature": 0.3,
            "max_tokens": 1200,
            "messages": [{"role": "user", "content": prompt}],
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"])

    async def _call_gemini_vision(
        self,
        *,
        model: str,
        api_key: str,
        prompt: str,
        img_b64: str,
        timeout: float,
    ) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)

    async def _call_gemini_text(
        self,
        *,
        model: str,
        api_key: str,
        prompt: str,
        timeout: float,
    ) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1200},
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)
