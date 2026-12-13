#!/usr/bin/env python3
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pii_redactor.pipeline import run_pipeline
from pii_redactor.blurrer import motion_blur_score

INPUT = ROOT.parent / 'test_samples' / 'india_dashcam_day_25s.mp4'
OUT_DIR = ROOT.parent / 'test_samples' / 'redacted'
QA_FRAMES_DIR = ROOT.parent / 'test_samples' / 'qa_frames'
MODELS_DIR = ROOT / 'models'

OUT_DIR.mkdir(parents=True, exist_ok=True)
QA_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

print('Input:', INPUT)
cap = cv2.VideoCapture(str(INPUT))
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
print(f'Resolution: {w}x{h} fps={fps} frames={n} duration={n/fps:.2f}s')

result = run_pipeline(
    input_video=INPUT,
    output_dir=OUT_DIR,
    models_dir=MODELS_DIR,
    blur_mode='gaussian',
    frame_skip=1,
    conf_low=0.30,
    conf_auto=0.65,
    motion_blur_threshold=60.0,
)

qa = json.loads(result.qa_json.read_text())
summary = qa['summary']
detections_by_frame = {f['frame_idx']: f for f in qa['frames']}

# sharpness scan: high sharpness (>250) but zero license_plate detections
cap = cv2.VideoCapture(str(INPUT))
frame_idx = 0
sharpness_high_no_plate = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    sharp = motion_blur_score(frame)
    rec = detections_by_frame.get(frame_idx)
    lp_count = sum(1 for d in rec['detections'] if d['class'] == 'license_plate') if rec else 0
    if sharp > 250 and lp_count == 0:
        sharpness_high_no_plate.append({
            'frame_idx': frame_idx,
            'sharpness': round(sharp, 2),
            'vehicle_dets': sum(1 for d in rec['detections'] if d['class'] == 'vehicle') if rec else 0,
            'total_dets': len(rec['detections']) if rec else 0,
        })
    frame_idx += 1
cap.release()

# 5 evenly spaced before/after side-by-side PNGs
cap_raw = cv2.VideoCapture(str(INPUT))
cap_red = cv2.VideoCapture(str(result.output_video))
total = int(cap_raw.get(cv2.CAP_PROP_FRAME_COUNT))
indices = [int(round(i * (total - 1) / 4)) for i in range(5)]
indices = sorted(set(indices))
print('Comparison frame indices:', indices)

def get_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, f = cap.read()
    return f if ret else None

for idx in indices:
    raw = get_frame(cap_raw, idx)
    red = get_frame(cap_red, idx)
    if raw is None or red is None:
        print('  skip frame', idx)
        continue
    target_h = 540
    scale = target_h / raw.shape[0]
    sw = int(raw.shape[1] * scale)
    raw_s = cv2.resize(raw, (sw, target_h))
    red_s = cv2.resize(red, (sw, target_h))
    def label(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (len(text) * 12 + 16, 32), (0, 0, 0), -1)
        cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return out
    raw_s = label(raw_s, f'RAW f={idx}')
    red_s = label(red_s, f'REDACTED f={idx}')
    composite = np.hstack([raw_s, red_s])
    rec = detections_by_frame.get(idx)
    if rec:
        counts = {}
        for d in rec['detections']:
            counts[d['class']] = counts.get(d['class'], 0) + 1
        summary_text = ' '.join([f"{k}:{v}" for k, v in sorted(counts.items())]) or 'no detections'
    else:
        summary_text = 'no detections'
    cv2.rectangle(composite, (0, target_h - 28), (composite.shape[1], target_h), (0, 0, 0), -1)
    cv2.putText(composite, f"Frame {idx} | {summary_text}", (8, target_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    out_path = QA_FRAMES_DIR / f'compare_f{idx:05d}.png'
    cv2.imwrite(str(out_path), composite)
    print('  wrote', out_path.name)

cap_raw.release(); cap_red.release()

plate_dets = sum(1 for f in qa['frames'] for d in f['detections'] if d['class'] == 'license_plate')
face_dets = sum(1 for f in qa['frames'] for d in f['detections'] if d['class'] == 'face')
vehicle_dets = sum(1 for f in qa['frames'] for d in f['detections'] if d['class'] == 'vehicle')
screen_dets = sum(1 for f in qa['frames'] for d in f['detections'] if d['class'] == 'screen')

metrics = {
    'input': str(INPUT),
    'output_video': str(result.output_video),
    'qa_json': str(result.qa_json),
    'resolution': f'{w}x{h}',
    'fps_video': fps,
    'frames_total': n,
    'frames_processed': result.frames_processed,
    'elapsed_sec': round(result.elapsed_sec, 2),
    'processing_fps': round(result.frames_processed / result.elapsed_sec, 3) if result.elapsed_sec else None,
    'peak_rss_mb': result.peak_rss_mb,
    'summary': summary,
    'detections_by_class': {
        'face': face_dets, 'license_plate': plate_dets, 'vehicle': vehicle_dets, 'screen': screen_dets,
    },
    'model_notes': {
        'face_detector': 'YuNet (face_detection_yunet_2023mar.onnx)',
        'coco_detector': 'yolov5n.onnx (COCO; screens+vehicles)',
        'license_plate_detector': 'license_plate_yolo11n.onnx NOT found in models/; used vehicle-ROI heuristic fallback' if not (MODELS_DIR / 'license_plate_yolo11n.onnx').exists() else 'license_plate_yolo11n.onnx',
    },
    'high_sharpness_zero_license_plate_frames_count': len(sharpness_high_no_plate),
    'high_sharpness_zero_license_plate_frames_first_50': sharpness_high_no_plate[:50],
}
(Path(OUT_DIR) / 'metrics_log.json').write_text(json.dumps(metrics, indent=2))

print('\n=== REPORT ===')
print(f'Resolution: {w}x{h} @ {fps} fps')
print(f'Total frames: {n}')
print(f'Frames processed: {result.frames_processed}')
print(f'Processing FPS: {metrics["processing_fps"]}')
print(f'Peak RAM (MB): {metrics["peak_rss_mb"]}')
print(f'Total detections: {summary["total_detections"]} (auto={summary["auto_redacted"]}, needs_qa={summary["needs_qa"]})')
print(f'By class: face={face_dets} license_plate={plate_dets} vehicle={vehicle_dets} screen={screen_dets}')
print(f'High-sharpness (Laplacian>250) frames with ZERO license_plate detections: {len(sharpness_high_no_plate)} / {n}')
print(f'Sample (first 20): {sharpness_high_no_plate[:20]}')
print(f'Output video: {result.output_video}')
print(f'QA JSON: {result.qa_json}')
print(f'Metrics log: {OUT_DIR / "metrics_log.json"}')
print(f'Comparison frames: {QA_FRAMES_DIR}')
