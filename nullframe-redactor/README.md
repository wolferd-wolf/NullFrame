# NullFrame Redactor

CPU-only Stage 1 pipeline for NullFrame. Detects and redacts PII (faces, screens, vehicle/license-plate regions) in video and exports a browser-playable MP4 plus a frame-level review report.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_models.py
python -m pii_redactor.cli redact --input ../test_samples/india_dashcam_day_25s.mp4 --output-dir out
```

Outputs:
- `<output-dir>/<name>_redacted.mp4` (H.264, browser-playable)
- `<output-dir>/qa_review.json` (detections + review routing)
