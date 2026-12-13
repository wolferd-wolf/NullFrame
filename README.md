# NullFrame

NullFrame is a local, end-to-end system for privacy redaction and human review of robotics/egocentric video datasets. It is designed for CPU-only laptops (8 GB RAM, no CUDA) and keeps data on-device.

## What NullFrame does

NullFrame runs in two stages:

1. **NullFrame Redactor (`nullframe-redactor/`, Stage 1)** — a Python CLI pipeline that detects PII in raw video (faces, screens/monitors, vehicle/license-plate regions), applies blur/pixelation, and exports a browser-playable H.264 MP4 plus a frame-level review report (`qa_review.json`).
2. **NullFrame Studio (`nullframe-studio/`, Stage 2)** — a zero-backend Vite + React + TypeScript web app for reviewing Stage 1 output. Reviewers can inspect flagged frames, draw missing redaction boxes, approve frames, tag hand-object action intervals, run pre-export validation, and export review/annotation/action datasets.

## System flow

```text
Raw video
  -> NullFrame Redactor (CPU, ONNX/OpenCV)
     -> <name>_redacted.mp4 (H.264, yuv420p, faststart)
     -> qa_review.json (detections + frame review flags)
        -> NullFrame Studio (local browser app)
           -> verified redactions / COCO annotations / robotics action JSONL
```

## Repository layout

```text
.
├── README.md
├── nullframe-redactor/      # Stage 1: Python PII redaction pipeline (CPU-only)
│   ├── src/pii_redactor/    # detectors, blur, pipeline, schema, CLI
│   ├── scripts/             # model download, sample generation, eval helpers
│   ├── tests/               # pytest suite
│   └── models/              # ONNX models (downloaded locally)
├── nullframe-studio/        # Stage 2: local review studio (Vite + React + TS)
│   ├── src/                 # UI, timeline, canvas overlay, export logic
│   └── public/sample/       # bundled sample (raw + redacted + report + audit frames)
└── test_samples/            # local benchmark inputs/outputs (optional)
```

## Stage 1 — NullFrame Redactor

### Setup

```bash
cd nullframe-redactor
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_models.py
```

### Run

```bash
python -m pii_redactor.cli redact \
  --input ../test_samples/india_dashcam_day_25s.mp4 \
  --output-dir ../test_samples/redacted \
  --blur-mode gaussian \
  --frame-skip 1
```

### Output

- `<output-dir>/<name>_redacted.mp4` — browser-playable H.264 (`libx264`, `yuv420p`, `+faststart`)
- `<output-dir>/qa_review.json` — video metadata, summary, per-frame detections, and review flags

### Detection & redaction behavior

- CPU-only inference (ONNX Runtime + OpenCV). No PyTorch/TensorFlow.
- Inference capped to `max(w,h) <= 640` for speed (works for landscape and portrait).
- Detectors: YuNet (faces) + YOLO ONNX (screen/vehicle classes) + license-plate model support / vehicle-ROI fallback.
- Confidence routing (PII): `>= 0.72` auto-redacted, `0.50–0.72` flagged for review, below floor discarded.
- Blur modes: `gaussian` or `pixelate` (12% padding).
- Frame skip with linear velocity interpolation `(dx, dy)` to keep boxes centered on moving objects.
- Motion blur frames flagged using Laplacian variance.

## Stage 2 — NullFrame Studio

### Setup

```bash
cd nullframe-studio
npm install
npm run dev -- --host 0.0.0.0 --port 5173
```

Open `http://localhost:5173`.

### Studio capabilities

- Load bundled sample or local redacted MP4 + `qa_review.json`.
- Raw/Redacted view toggle (synchronized frame/time) for verification.
- Canvas overlay with PII vs context boxes (compact tags, hover/selection details).
- Timeline scrubber with sparse review markers and action segments.
- Frame review queue (approve/unapprove, edit/delete/add boxes).
- Action tagging (`I`/`O` in/out) with export to JSONL.
- Pre-export validation and local downloads:
  - `qa_verified_redactions.json`
  - `coco_pii_annotations.json`
  - `robotics_actions.jsonl`

## Privacy & local-first design

- Processing is local. No cloud upload is required by the pipeline or studio.
- The studio runs fully in-browser (static frontend).
- Sample media can be replaced with your own local datasets.

## Development notes

- Run redactor tests: `cd nullframe-redactor && .venv/bin/python -m pytest -v`
- Build studio: `cd nullframe-studio && npm run build`
- Large model/media files should be managed intentionally; `node_modules/`, `.venv/`, and build outputs are ignored by git.
