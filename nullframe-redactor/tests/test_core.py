from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pii_redactor.blurrer import motion_blur_score, redact_frame
from pii_redactor.detectors import RawDetection, clamp_box, expand_box, iou, nms
from pii_redactor.pipeline import run_pipeline
from pii_redactor.schema import build_qa_review, FrameRecord, Detection


def test_iou_and_nms():
    a = RawDetection("vehicle", 0.9, [10, 10, 100, 100])
    b = RawDetection("vehicle", 0.8, [12, 12, 98, 98])
    c = RawDetection("vehicle", 0.7, [200, 200, 300, 300])
    assert iou(a.bbox_xyxy, b.bbox_xyxy) > 0.7
    kept = nms([b, a, c], iou_thresh=0.45)
    assert len(kept) == 2
    # best of overlapping pair kept
    classes = {(d.bbox_xyxy[0], d.bbox_xyxy[1]) for d in kept}
    assert (10, 10) in classes


def test_expand_and_clamp():
    box = clamp_box([10.2, 10.7, 50.1, 60.9], 100, 100)
    assert box == [10, 11, 50, 61]
    expanded = expand_box([40, 40, 60, 60], 100, 100, pad_pct=0.12)
    # 20px wide => 2.4px pad
    assert expanded[0] < 40
    assert expanded[2] > 60
    assert expanded[0] >= 0 and expanded[3] <= 99


def test_blur_changes_pixels():
    frame = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
    orig = frame.copy()
    out = redact_frame(frame, [[30, 30, 90, 90]], mode="gaussian", pad_pct=0.0)
    assert not np.array_equal(out[30:90, 30:90], orig[30:90, 30:90])
    # outside box mostly unchanged
    assert np.array_equal(out[0:10, 0:10], orig[0:10, 0:10])

    frame2 = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
    orig2 = frame2.copy()
    out2 = redact_frame(frame2, [[30, 30, 90, 90]], mode="pixelate", pad_pct=0.0)
    assert not np.array_equal(out2[30:90, 30:90], orig2[30:90, 30:90])


def test_motion_blur_score():
    sharp = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(sharp, (20, 20), (180, 180), (255, 255, 255), 2)
    cv2.line(sharp, (0, 100), (200, 100), (255, 255, 255), 1)
    blurry = cv2.GaussianBlur(sharp, (31, 31), 0)
    assert motion_blur_score(sharp) > motion_blur_score(blurry)


def test_schema_build():
    fr = FrameRecord(
        frame_idx=10,
        timestamp_sec=0.333,
        needs_qa=True,
        flag_reasons=["motion_blur"],
        detections=[
            Detection("f000010_d00_face", "face", 0.55, "needs_qa", [1, 2, 3, 4])
        ],
    )
    qa = build_qa_review(
        video_path="in.mp4",
        width=1280,
        height=720,
        fps=30.0,
        frame_count=100,
        blur_mode="gaussian",
        frame_skip=1,
        frames=[fr],
    )
    assert qa["schema_version"] == "1.0"
    assert qa["summary"]["total_detections"] == 1
    assert qa["summary"]["needs_qa"] == 1
    assert qa["summary"]["auto_redacted"] == 0
    assert qa["frames"][0]["detections"][0]["class"] == "face"


def _make_tiny_video(path: Path, frames: int = 30, fps: int = 15, w: int = 320, h: int = 240) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(frames):
        frame = np.full((h, w, 3), (50, 60, 55), dtype=np.uint8)
        # moving rectangle (vehicle-like)
        x = 20 + i * 5
        cv2.rectangle(frame, (x, 120), (x + 120, 200), (80, 120, 200), -1)
        cv2.rectangle(frame, (x + 30, 160), (x + 90, 190), (240, 240, 240), -1)  # plate-like
        cv2.putText(frame, "AB12CD", (x + 35, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        # screen-like rectangle
        cv2.rectangle(frame, (20, 20), (120, 90), (20, 20, 20), -1)
        cv2.rectangle(frame, (25, 25), (115, 75), (80, 140, 220), -1)
        writer.write(frame)
    writer.release()
    return path


def test_pipeline_end_to_end(tmp_path: Path):
    models_dir = Path(__file__).resolve().parents[1] / "models"
    if not (models_dir / "face_detection_yunet_2023mar.onnx").exists():
        import pytest
        pytest.skip("models not downloaded")

    inp = _make_tiny_video(tmp_path / "in.mp4")
    out_dir = tmp_path / "out"
    result = run_pipeline(
        input_video=inp,
        output_dir=out_dir,
        models_dir=models_dir,
        blur_mode="gaussian",
        frame_skip=2,
        conf_low=0.30,
        conf_auto=0.65,
        motion_blur_threshold=0.0,  # don't flag motion blur on synthetic
    )
    assert result.output_video.exists()
    assert result.qa_json.exists()
    qa = json.loads(result.qa_json.read_text())
    assert qa["schema_version"] == "1.0"
    assert "video_metadata" in qa
    assert "summary" in qa
    assert "frames" in qa
    assert qa["video_metadata"]["frame_count"] == 30
    assert qa["redaction_config"]["frame_skip"] == 2
    # video should be readable
    cap = cv2.VideoCapture(str(result.output_video))
    assert cap.isOpened()
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert frame_count > 0
