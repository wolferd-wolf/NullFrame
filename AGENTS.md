# NullFrame — Agent Memory

This file is the working memory for the NullFrame repo. Read it before making changes.

## Project identity
- **Name:** NullFrame
- **Purpose:** Local, CPU-only system for PII redaction + human review of robotics/egocentric road video datasets.
- **Repo root:** `/home/wolf/QA-system` (local working dir name may still be `QA-system`; project/repo is NullFrame)
- **GitHub:** `https://github.com/wolferd-wolf/NullFrame` (remote `origin`, branch `main`)

## System architecture (2 stages)
1. **`nullframe-redactor/` (Stage 1, Python CLI)**
   - Detects/redacts PII in video: faces, screens/monitors, vehicles/license-plate regions.
   - Outputs browser-playable H.264 MP4 (`libx264`, `yuv420p`, `+faststart`) + `qa_review.json`.
   - CPU-only. No PyTorch/TensorFlow.
2. **`nullframe-studio/` (Stage 2, Vite + React + TS, zero backend)**
   - Local browser app for review/export.
   - Loads redacted MP4 + `qa_review.json`, supports frame review, box edits, action tagging, validation, and exports.

## Key paths
- Redactor package: `nullframe-redactor/src/pii_redactor/` (`cli.py`, `detectors.py`, `blurrer.py`, `pipeline.py`, `schema.py`)
- Redactor scripts: `nullframe-redactor/scripts/` (`download_models.py`, `generate_sample.py`, `run_dashcam_eval.py`, `postprocess_dashcam.py`)
- Studio app: `nullframe-studio/src/App.tsx` + `components/` + `types/schema.ts` + `styles.css`
- Bundled studio sample: `nullframe-studio/public/sample/`
  - `india_dashcam_day_25s_raw.mp4`
  - `india_dashcam_day_25s_redacted.mp4`
  - `qa_review.json`
  - `metrics_log.json`
  - `qa_frames/manifest.json` + `audit_*.png`
- Test assets: `test_samples/` (India dashcam source/segment, redacted outputs, qa frames)

## Redactor behavior (current)
- CLI: `python -m pii_redactor.cli redact --input <video> --output-dir <dir> [--blur-mode gaussian|pixelate] [--frame-skip 1]`
- Inference cap: `max(w,h) <= 640` (letterbox, CPU-friendly for 720p/1080p/portrait).
- Models: YuNet face ONNX + YOLOv5n COCO ONNX (screens/vehicles). `license_plate_yolo11n.onnx` is supported if placed in `nullframe-redactor/models/`; fallback is tightened vehicle-ROI heuristic.
- Thresholds/routing (current calibrated):
  - Face floor: `0.65` (YuNet)
  - Plate floor: `0.50` (real plate model); heuristic fallback uses stricter geometry/density and auto-redacts (conf ~0.78)
  - Auto-redact PII: `>= 0.72`
  - `needs_qa`: only uncertain **PII** detections in `0.50–0.72` (or tracking gap). No QA flag for zero-PII/context-only/high-confidence auto-redactions.
  - NMS IoU: `0.45`
- Frame skip interpolation: linear velocity `(dx, dy)` between keyframes (matched by class+IoU).
- Motion blur flag: low Laplacian variance frames flagged (`motion_blur` reason).

## Latest benchmark (India dashcam 25s segment)
- Input: `test_samples/india_dashcam_day_25s.mp4` (1440x1080, 30fps, 750 frames)
- Stage 1 result (`test_samples/redacted/metrics_log.json` / `qa_review.json`):
  - Frames processed: 750/750
  - CPU FPS: ~2.97
  - Peak RAM: ~298 MB
  - Total detections: 9347 (auto 9339, needs_qa 8)
  - PII detections: 5355 (license_plate 5342, face 13); vehicle context 3992
  - needs_qa frames (sparse): [230, 382, 645, 651, 657, 662, 664, 716]
  - High-sharpness (>250) frames with zero plate detections: 13

## Studio behavior (current)
- Load Sample Dataset loads bundled raw+redacted+`qa_review.json`+metrics+audit manifest.
- Raw/Redacted toggle preserves playback time/frame.
- Overlay: crisp 1.5px boxes; PII amber (`#f59e0b`), context cyan (`#38bdf8`); compact micro-tags (expand on hover/selection).
- Review queue shows `f#### • MM:SS.t` badge, PII/CTX counts, approve/unapprove, class edit/delete.
- Timeline shows sparse review markers + action segments.
- Before/After Frame Audit strip is toggleable (collapsed by default) and driven by `qa_frames/manifest.json`.
- Actions are pre-seeded on sample load (6 inspect segments) and editable/exportable.
- Exports: `qa_verified_redactions.json`, `coco_pii_annotations.json`, `robotics_actions.jsonl`.

## Commands
```bash
# Redactor setup
cd nullframe-redactor
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_models.py

# Redactor test/run
.venv/bin/python -m pytest -v
.venv/bin/python -m pii_redactor.cli redact --input ../test_samples/india_dashcam_day_25s.mp4 --output-dir ../test_samples/redacted --blur-mode gaussian --frame-skip 1

# Studio
cd ../nullframe-studio
npm install
npm run build
npm run dev -- --host 0.0.0.0 --port 5173
```

## Caveats / decisions
- Do **not** use company branding names (QCS/RoboEra/QA-system branding) in NullFrame project files/UI; keep naming NullFrame.
- `qa_review.json` / `needs_qa` are internal schema field names (kept for compatibility); UI labels were renamed to “Review”.
- `license_plate_yolo11n.onnx` was not publicly downloadable in this environment; pipeline supports it as drop-in model. Current run used heuristic fallback.
- Venv/node_modules/dist are not committed. Large source download `test_samples/Egv4FMYSMd8_1080p.mp4` is ignored.
- If dev server dies after restart, rerun: `cd nullframe-studio && npm run dev -- --host 0.0.0.0 --port 5173`.
