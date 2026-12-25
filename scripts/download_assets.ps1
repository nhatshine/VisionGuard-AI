# Tải trọng số YOLO & video/ảnh mẫu từ các repo GitHub/HuggingFace gốc (chạy 1 lần sau khi clone)
$root = Split-Path -Parent $PSScriptRoot
$w = Join-Path $root "weights"; $s = Join-Path $root "data\samples"
New-Item -ItemType Directory -Force -Path $w, $s | Out-Null
$items = @(
  @("$w\ppe_construction_m.pt", "https://github.com/Ansarimajid/Construction-PPE-Detection/raw/main/Model/ppe.pt"),
  @("$w\ppe_construction_n.pt", "https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection/raw/main/models/best.pt"),
  @("$w\safetyvision_v2_yolov8s.pt", "https://github.com/karemdm/ppe-compliance-vlm/raw/main/weights/safetyvision_v2_yolov8s.pt"),
  @("$w\fire_smoke_yolov8n.pt", "https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt"),
  @("$w\fire_smoke_yolov8s.pt", "https://github.com/Abonia1/YOLOv8-Fire-and-Smoke-Detection/raw/main/runs/detect/train/weights/best.pt"),
  @("$s\hardhat_site_demo.mp4", "https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection/raw/main/source_files/hardhat.mp4"),
  @("$s\ppe_tracking_site2.mp4", "https://github.com/Ansarimajid/Construction-PPE-Detection/raw/main/Visuals/ppe-detection-demo.mp4")
)
foreach ($i in $items) { if (-not (Test-Path $i[0])) { Write-Host "Downloading $($i[0])"; curl.exe -sL -o $i[0] $i[1] } }
Write-Host "Done."
