# VisionGuard AI v2 — Giám sát An toàn Lao động, PCCC & An toàn Thiết bị Công trường (YOLO + VLM/LLM)

> Bản fork từ [chaulecle16/VisionCON](https://github.com/chaulecle16/VisionCON). [Xem bản demo trên portfolio](https://nhatshine.github.io/projects/visionguard-ai/).

![VisionGuard AI chạy bốn luồng video mẫu](visionguard-demo.jpg)

### Chạy thử trên CPU

Ảnh chụp từ chế độ **Chạy 4 camera demo**. Hai video mẫu được phát lệch thời điểm để tạo bốn luồng. Cấu hình dùng `ppe_construction_n.pt` với kích thước đầu vào 480, bật mô hình té ngã và cháy khói, tắt VLM và thông báo bên ngoài. Giao diện nhận cập nhật qua WebSocket.

Bộ kiểm thử tự động đạt 29/29 với `python -m pytest -q`. Các cảnh báo trong ảnh là dự đoán của hệ thống trên video mẫu, chưa được đối chiếu với nhãn thực tế.


Ứng dụng Web giám sát an toàn công trường thời gian thực: **YOLO nhiều mô hình + theo dõi đối tượng + VLM/LLM kiểm chứng giảm báo động giả + cảnh báo đa kênh**, tiếng Việt, tham chiếu QCVN 18:2021/BXD.

## Tính năng
| Nhóm | Nội dung |
|---|---|
| **Lưới 4 camera 2×2** | 4 ô camera chạy đồng thời (RTSP / video / webcam / tải video lên), mỗi ô có tên, ROI và bộ theo dõi riêng; phóng to từng ô (⛶) |
| **PPE** | Mũ bảo hộ, áo phản quang, khẩu trang, gắn PPE với từng công nhân, xác nhận nhiều khung hình (hysteresis) |
| **Ngã giàn giáo / Dây đai** | Model `Fall-Detected` + `No_Harness` (safetyvision), động học ngã (đứng → nằm + rơi nhanh), vùng ROI "Giàn giáo" bắt buộc dây đai |
| **Cháy / Khói** | Model fire/smoke YOLOv8, loại trừ nhầm áo cam; VLM xác nhận |
| **An toàn Thiết bị (tab riêng)** | Sổ đăng ký thiết bị (cẩu, máy xúc, giàn giáo, vận thăng, tủ điện), hạn kiểm định (còn hạn / sắp hết / **quá hạn**), cảnh báo thiết bị quá hạn đang vận hành, thiếu cọc tiêu/rào chắn, công nhân gần máy móc, **kiểm tra kỹ thuật bằng ảnh (YOLO + VLM)** |
| **VLM/LLM** | Ollama local (mặc định `qwen4:35b-a3b`), OpenAI-compatible, Gemini; báo cáo ca trực bằng LLM |
| **Cảnh báo** | Còi + giọng nói tiếng Việt trên UI, Telegram, Webhook (Zalo/Slack/Teams/Discord), Email SMTP; lưu SQLite, xuất CSV |

## Nguồn tham khảo (GitHub / HuggingFace)
`Ansarimajid/Construction-PPE-Detection` (MIT) • `snehilsanyal/Construction-Site-Safety-PPE-Detection` • `karemdm/ppe-compliance-vlm` (safetyvision: Fall/Harness) • `VoxDroid/ppe-guard` • `yihong1120/Construction-Hazard-Detection` • `Abonia1/YOLOv8-Fire-and-Smoke-Detection` • `rabahdev/fire-smoke-yolov8n` (HF).
Kiểm tra giấy phép của từng trọng số trước khi dùng thương mại.

## Cài đặt & chạy
```powershell
conda create -n safety-ai python=3.11 -y
conda activate safety-ai
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU NVIDIA; bỏ qua nếu dùng CPU
pip install -r requirements.txt
powershell -File scripts/download_assets.ps1     # tải trọng số YOLO + video mẫu
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Hoặc dùng `start_app.bat` (sửa đường dẫn Python bên trong cho khớp máy). Mở http://127.0.0.1:8000, bấm **▶ Chạy 4 camera demo**.
VLM mặc định cần Ollama chạy tại `127.0.0.1:11434` với một model hỗ trợ Vision (đổi trong ⚙️ Cài đặt).

## Kiểm thử
```powershell
python -m pytest -v    # 18 test: luật PPE/ngã/dây đai/cháy khói/thiết bị, DB, API, chạy đồng thời 4 camera
```

## Lưu ý an toàn
Hệ thống hỗ trợ giám sát, **không thay thế** cán bộ ATLĐ và các quy trình kiểm định chính thức. Không commit khóa API/token; cấu hình lưu cục bộ trong `data/safety.db` (đã .gitignore).
