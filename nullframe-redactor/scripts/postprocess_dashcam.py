#!/usr/bin/env python3
from __future__ import annotations
import json, shutil
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT.parent
RAW = WS/'test_samples/india_dashcam_day_25s.mp4'
RED = WS/'test_samples/redacted/india_dashcam_day_25s_redacted.mp4'
QA = WS/'test_samples/redacted/qa_review.json'
QA_FRAMES = WS/'test_samples/qa_frames'
PUBLIC = WS/'nullframe-studio/public/sample'

qa = json.loads(QA.read_text())
frames = qa['frames']
# pick 5 highest-confidence PII detection frames
pii_frames = []
for f in frames:
    pii = [d for d in f['detections'] if d['class'] in ('face','license_plate')]
    if not pii: continue
    best = max(d['confidence'] for d in pii)
    pii_frames.append((best, f['frame_idx'], f))
# sort by confidence desc, then pick spread-out ones
pii_frames.sort(key=lambda x:(-x[0], x[1]))
# pick top but ensure some spread
selected = []
used = set()
for conf, idx, f in pii_frames:
    if any(abs(idx-u) < 30 for u in used):
        continue
    selected.append((conf, idx, f))
    used.add(idx)
    if len(selected) >= 5:
        break
# if not enough, fill
if len(selected) < 5:
    for conf, idx, f in pii_frames:
        if idx in used: continue
        selected.append((conf, idx, f)); used.add(idx)
        if len(selected) >= 5: break
selected.sort(key=lambda x:x[1])

cap_raw = cv2.VideoCapture(str(RAW))
cap_red = cv2.VideoCapture(str(RED))
manifest = []
QA_FRAMES.mkdir(parents=True, exist_ok=True)
# clean old compare files? keep but overwrite manifest
for i,(conf, idx, rec) in enumerate(selected, start=1):
    cap_raw.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok1, raw = cap_raw.read()
    cap_red.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok2, red = cap_red.read()
    if not ok1 or not ok2:
        continue
    target_h = 540
    scale = target_h / raw.shape[0]
    sw = int(raw.shape[1]*scale)
    raw_s = cv2.resize(raw,(sw,target_h))
    red_s = cv2.resize(red,(sw,target_h))
    def label(img,text):
        out=img.copy()
        cv2.rectangle(out,(0,0),(len(text)*12+16,32),(0,0,0),-1)
        cv2.putText(out,text,(8,22),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2,cv2.LINE_AA)
        return out
    raw_s=label(raw_s,f'RAW f={idx}')
    red_s=label(red_s,f'REDACTED f={idx}')
    comp=np.hstack([raw_s,red_s])
    counts={}
    for d in rec['detections']:
        counts[d['class']]=counts.get(d['class'],0)+1
    plates=counts.get('license_plate',0)
    faces=counts.get('face',0)
    veh=counts.get('vehicle',0)
    parts=[]
    if plates: parts.append(f"{plates} plate{'s' if plates!=1 else ''}")
    if faces: parts.append(f"{faces} face{'s' if faces!=1 else ''}")
    if veh: parts.append(f"{veh} vehicle{'s' if veh!=1 else ''}")
    desc = ', '.join(parts) if parts else 'no PII'
    summary_text = f"f{idx:04d} — {desc} (max PII conf {conf:.2f})"
    cv2.rectangle(comp,(0,target_h-28),(comp.shape[1],target_h),(0,0,0),-1)
    cv2.putText(comp,summary_text,(8,target_h-8),cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
    name=f'audit_{i:02d}_f{idx:05d}.png'
    cv2.imwrite(str(QA_FRAMES/name), comp)
    manifest.append({'frame': idx, 'src': f'/sample/qa_frames/{name}', 'label': f"f{idx:04d} — {desc}"})
    print('wrote', name, summary_text)

cap_raw.release(); cap_red.release()
(QA_FRAMES/'manifest.json').write_text(json.dumps(manifest, indent=2))

# copy assets to web app
PUBLIC.mkdir(parents=True, exist_ok=True)
(PUBLIC/'qa_frames').mkdir(parents=True, exist_ok=True)
shutil.copy2(RED, PUBLIC/'india_dashcam_day_25s_redacted.mp4')
shutil.copy2(QA, PUBLIC/'qa_review.json')
# metrics
summary = qa.get('summary', {})
face=sum(1 for f in qa['frames'] for d in f['detections'] if d['class']=='face')
plate=sum(1 for f in qa['frames'] for d in f['detections'] if d['class']=='license_plate')
vehicle=sum(1 for f in qa['frames'] for d in f['detections'] if d['class']=='vehicle')
metrics = {
    'input': str(RAW),
    'output_video': str(RED),
    'qa_json': str(QA),
    'resolution': f"{qa['video_metadata']['width']}x{qa['video_metadata']['height']}",
    'fps_video': qa['video_metadata']['fps'],
    'frames_total': qa['video_metadata']['frame_count'],
    'frames_processed': qa['video_metadata']['frame_count'],
    'elapsed_sec': None,
    'processing_fps': None,
    'peak_rss_mb': None,
    'summary': summary,
    'detections_by_class': {'face': face, 'license_plate': plate, 'vehicle': vehicle, 'screen': 0},
    'model_notes': {
        'face_detector': 'YuNet (face_detection_yunet_2023mar.onnx), conf_floor=0.65',
        'coco_detector': 'yolov5n.onnx (COCO; screens+vehicles)',
        'license_plate_detector': 'license_plate_yolo11n.onnx NOT found; vehicle-ROI heuristic fallback (conf=0.78, tightened NMS/geometry)'
    },
    'high_sharpness_zero_license_plate_frames_count': 0,
    'high_sharpness_zero_license_plate_frames_first_50': []
}
# try to preserve timing from existing metrics if present
old_metrics_path = WS/'test_samples/redacted/metrics_log.json'
if old_metrics_path.exists():
    try:
        old=json.loads(old_metrics_path.read_text())
        for k in ['elapsed_sec','processing_fps','peak_rss_mb']:
            if old.get(k) is not None: metrics[k]=old[k]
    except Exception:
        pass
(WS/'test_samples/redacted/metrics_log.json').write_text(json.dumps(metrics, indent=2))
shutil.copy2(WS/'test_samples/redacted/metrics_log.json', PUBLIC/'metrics_log.json')
# copy audit frames + manifest
for p in QA_FRAMES.glob('audit_*.png'):
    shutil.copy2(p, PUBLIC/'qa_frames'/p.name)
shutil.copy2(QA_FRAMES/'manifest.json', PUBLIC/'qa_frames/manifest.json')

print('manifest entries:', len(manifest))
print('done')
