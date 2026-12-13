#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen, Request

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

# (filename, urls)
MODELS_TO_GET = [
    (
        "face_detection_yunet_2023mar.onnx",
        [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
        None,
    ),
    (
        "yolov8n.onnx",
        [
            # Ultralytics assets (common public location)
            "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.onnx",
            "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.onnx",
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.onnx",
            # huggingface mirror
            "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8n.onnx",
        ],
        None,
    ),
    (
        "license_plate_detector.onnx",
        [
            # Public small plate detector (keremberke yolov8n-license-plate export)
            "https://huggingface.co/keremberke/yolov8n-license-plate/resolve/main/best.onnx",
            # alternative
            "https://huggingface.co/ASAFAYA/yolov8n-license-plate/resolve/main/best.onnx",
        ],
        "optional",  # fallback exists in code
    ),
]


def download(url: str, dest: Path) -> None:
    req = Request(url, headers={"User-Agent": "nullframe-redactor/0.1"})
    with urlopen(req, timeout=120) as r:
        data = r.read()
    dest.write_bytes(data)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def main() -> int:
    ok = True
    for name, urls, mode in MODELS_TO_GET:
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[skip] {name} already exists ({dest.stat().st_size/1024:.1f} KB)")
            continue
        success = False
        for url in urls:
            try:
                print(f"[dl]   {name} <- {url}")
                download(url, dest)
                if dest.stat().st_size < 10_000:
                    print(f"       too small ({dest.stat().st_size} bytes), trying next...")
                    dest.unlink(missing_ok=True)
                    continue
                print(f"[ok]   {name} ({dest.stat().st_size/1024:.1f} KB) sha256:{sha256(dest)}")
                success = True
                break
            except Exception as e:
                print(f"       failed: {e}")
        if not success:
            if mode == "optional":
                print(f"[warn] {name} not downloaded; pipeline will use vehicle-ROI heuristic fallback.")
            else:
                print(f"[ERR]  {name} could not be downloaded.")
                ok = False
    # List models
    print("\nModels in", MODELS)
    for p in sorted(MODELS.glob("*")):
        print(f"  - {p.name}: {p.stat().st_size/1024:.1f} KB")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
